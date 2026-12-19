"""Unit tests for filters, gestures, hold/cooldown/swipe trackers, config, and controller."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from hand_control.camera import CameraInfo, select_camera_index
from hand_control.config import Config
from hand_control.filters import OneEuroFilter, PointFilter2D
from hand_control.gestures import (
    CooldownManager,
    GestureClassifier,
    GestureType,
    HoldTracker,
    SwipeDetector,
)
from hand_control.mac_actions import MacController


def make_hand_landmarks(
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    thumb_mode: str = "closed",  # "closed", "out", "up", "down"
    pinch_index: bool = False,
    pinch_middle: bool = False,
) -> list[tuple[float, float]]:
    """Construct a synthetic 21-landmark hand pose in normalized [0, 1] space."""
    pts: list[tuple[float, float]] = [(0.50, 0.78)] * 21

    # Wrist
    pts[0] = (0.50, 0.80)

    # Knuckle bases (MCPs)
    pts[5] = (0.42, 0.56)   # index MCP
    pts[9] = (0.48, 0.54)   # middle MCP
    pts[13] = (0.54, 0.56)  # ring MCP
    pts[17] = (0.60, 0.60)  # pinky MCP

    def set_finger(mcp_i: int, up: bool, x_offset: float) -> None:
        mx, my = pts[mcp_i]
        if up:
            pts[mcp_i + 1] = (mx + x_offset * 0.1, my - 0.10)
            pts[mcp_i + 2] = (mx + x_offset * 0.15, my - 0.18)
            pts[mcp_i + 3] = (mx + x_offset * 0.2, my - 0.26)
        else:
            # Curled back toward palm
            pts[mcp_i + 1] = (mx, my - 0.03)
            pts[mcp_i + 2] = (mx, my + 0.02)
            pts[mcp_i + 3] = (mx, my + 0.05)

    set_finger(5, index_up, -0.02)
    set_finger(9, middle_up, 0.0)
    set_finger(13, ring_up, 0.02)
    set_finger(17, pinky_up, 0.04)

    # Thumb
    pts[1] = (0.44, 0.72)
    pts[2] = (0.39, 0.64)
    if thumb_mode == "closed":
        pts[3] = (0.42, 0.58)
        pts[4] = (0.46, 0.57)
    elif thumb_mode == "out":
        pts[3] = (0.33, 0.60)
        pts[4] = (0.28, 0.56)
    elif thumb_mode == "up":
        pts[3] = (0.37, 0.54)
        pts[4] = (0.36, 0.44)
    elif thumb_mode == "down":
        pts[2] = (0.39, 0.60)
        pts[3] = (0.38, 0.70)
        pts[4] = (0.37, 0.81)

    if pinch_index:
        pts[4] = (pts[8][0] + 0.008, pts[8][1] + 0.005)
    if pinch_middle:
        pts[4] = (pts[12][0] + 0.008, pts[12][1] + 0.005)
    return pts


class TestFilters(unittest.TestCase):
    def test_one_euro_smooths_jitter_and_tracks_step(self) -> None:
        f = OneEuroFilter(min_cutoff=1.2, beta=0.05)
        t = 0.0
        outputs = []
        for i in range(20):
            noisy = 100.0 + (2.0 if i % 2 == 0 else -2.0)
            outputs.append(f.filter(noisy, t))
            t += 1 / 30.0
        # Variance of filtered output should be well below raw +/-2 jitter
        mean = sum(outputs) / len(outputs)
        self.assertLess(max(abs(v - mean) for v in outputs[5:]), 1.6)

        # Tracks large fast jump quickly
        for _ in range(15):
            val = f.filter(500.0, t)
            t += 1 / 30.0
        self.assertGreater(val, 490.0)

    def test_point_filter_deadzone(self) -> None:
        pf = PointFilter2D(deadzone_px=5.0)
        p0 = pf.filter(100.0, 100.0, 0.0)
        p1 = pf.filter(101.0, 101.0, 0.033)
        self.assertEqual(p0, p1)


class TestGestures(unittest.TestCase):
    def setUp(self) -> None:
        self.clf = GestureClassifier()

    def test_point(self) -> None:
        snap = self.clf.classify(make_hand_landmarks(index_up=True, thumb_mode="closed"))
        self.assertEqual(snap.gesture, GestureType.POINT)

    def test_peace(self) -> None:
        snap = self.clf.classify(make_hand_landmarks(index_up=True, middle_up=True))
        self.assertEqual(snap.gesture, GestureType.PEACE)

    def test_three_fingers(self) -> None:
        snap = self.clf.classify(
            make_hand_landmarks(index_up=True, middle_up=True, ring_up=True)
        )
        self.assertEqual(snap.gesture, GestureType.THREE_FINGERS)

    def test_open_palm(self) -> None:
        snap = self.clf.classify(
            make_hand_landmarks(
                index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_mode="out"
            )
        )
        self.assertEqual(snap.gesture, GestureType.OPEN_PALM)

    def test_fist(self) -> None:
        snap = self.clf.classify(make_hand_landmarks(thumb_mode="closed"))
        self.assertEqual(snap.gesture, GestureType.FIST)

    def test_shaka(self) -> None:
        snap = self.clf.classify(make_hand_landmarks(pinky_up=True, thumb_mode="out"))
        self.assertEqual(snap.gesture, GestureType.SHAKA)

    def test_thumbs_up_and_down(self) -> None:
        up = self.clf.classify(make_hand_landmarks(thumb_mode="up"))
        self.assertEqual(up.gesture, GestureType.THUMBS_UP)
        down = self.clf.classify(make_hand_landmarks(thumb_mode="down"))
        self.assertEqual(down.gesture, GestureType.THUMBS_DOWN)

    def test_pinch_index_and_middle(self) -> None:
        snap_i = self.clf.classify(make_hand_landmarks(index_up=True, pinch_index=True))
        self.assertEqual(snap_i.gesture, GestureType.PINCH_INDEX)
        self.assertTrue(snap_i.is_pinching_index)

        self.clf.reset()
        snap_m = self.clf.classify(
            make_hand_landmarks(index_up=True, middle_up=True, pinch_middle=True)
        )
        self.assertEqual(snap_m.gesture, GestureType.PINCH_MIDDLE)
        self.assertTrue(snap_m.is_pinching_middle)

    def test_pinch_hysteresis(self) -> None:
        snap1 = self.clf.classify(make_hand_landmarks(index_up=True, pinch_index=True))
        self.assertTrue(snap1.is_pinching_index)
        # Move thumb tip slightly away (between engage=0.34 and release=0.44 ratio)
        lm = make_hand_landmarks(index_up=True)
        # palm_width is approx dist((0.42,0.56),(0.60,0.60)) ≈ 0.184
        palm_w = math.hypot(0.60 - 0.42, 0.60 - 0.56)
        lm[4] = (lm[8][0] + 0.39 * palm_w, lm[8][1])
        snap2 = self.clf.classify(lm)
        self.assertTrue(snap2.is_pinching_index)

    def test_hold_tracker(self) -> None:
        ht = HoldTracker()
        prog, fired = ht.update("fist", 1.0, 0.0)
        self.assertEqual((prog, fired), (0.0, False))
        prog, fired = ht.update("fist", 1.0, 0.5)
        self.assertAlmostEqual(prog, 0.5, places=2)
        self.assertFalse(fired)
        prog, fired = ht.update("fist", 1.0, 1.05)
        self.assertEqual((prog, fired), (1.0, True))
        # Does not re-fire while held
        prog, fired = ht.update("fist", 1.0, 1.5)
        self.assertEqual((prog, fired), (1.0, False))

    def test_cooldown_manager(self) -> None:
        cm = CooldownManager()
        self.assertTrue(cm.try_acquire("click", 0.5, 1.0))
        self.assertFalse(cm.try_acquire("click", 0.5, 1.2))
        self.assertTrue(cm.try_acquire("click", 0.5, 1.6))

    def test_swipe_detector(self) -> None:
        sd = SwipeDetector(velocity_threshold=1.2, min_displacement=0.16, cooldown_seconds=0.5)
        detected = None
        for i in range(6):
            r = sd.update(0.2 + i * 0.06, 0.5, i * 0.03)
            if r is not None:
                detected = r
        self.assertEqual(detected, "right")
        # Cooldown blocks immediate second swipe
        self.assertIsNone(sd.update(0.6, 0.5, 0.25))


class TestConfigAndCameraSelection(unittest.TestCase):
    def test_config_roundtrip(self) -> None:
        cfg = Config()
        cfg.camera.prefer_external = True
        cfg.mode = "system"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "config.json"
            cfg.save(p)
            loaded = Config.load(p)
        self.assertTrue(loaded.camera.prefer_external)
        self.assertEqual(loaded.mode, "system")

    def test_select_external_sony(self) -> None:
        cams = [
            CameraInfo(index=0, name="FaceTime HD Camera", is_external=False),
            CameraInfo(index=1, name="Sony ZV-E10 USB Video", is_external=True),
        ]
        idx, name = select_camera_index(cams, prefer_external=True)
        self.assertEqual(idx, 1)
        self.assertIn("Sony ZV-E10", name)

    def test_dry_run_controller(self) -> None:
        ctrl = MacController(dry_run=True)
        ctrl.move_cursor(100, 200)
        self.assertEqual(ctrl.left_click(), "Left Click")
        self.assertEqual(ctrl.start_drag(), "Drag Start")
        self.assertTrue(ctrl.is_dragging)
        self.assertEqual(ctrl.end_drag(), "Drag Drop")
        self.assertFalse(ctrl.is_dragging)
        self.assertIn("Volume", ctrl.change_volume(4))
        self.assertIn("Space", ctrl.next_space())
        self.assertIn("Screenshot", ctrl.take_screenshot())
        self.assertIn("YouTube", ctrl.open_url("https://www.youtube.com"))
        self.assertAlmostEqual(ctrl.set_brightness(0.62), 0.62, places=2)
        self.assertAlmostEqual(ctrl.set_brightness(0.0), 0.05, places=2)
        self.assertAlmostEqual(ctrl.set_brightness(2.0), 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
