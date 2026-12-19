"""Streamlined 4-gesture Computer Vision mode for MacBook Pro (no pointer)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp

from .camera import ThreadedCamera, discover_cameras, select_camera_index
from .config import DEFAULT_CONFIG_PATH, Config
from .gestures import (
    CooldownManager,
    GestureClassifier,
    GestureType,
    HandSnapshot,
    HoldTracker,
)
from .hud import HudRenderer, HudState
from .mac_actions import MacController

# Pinch ratio mapped to [min, max] display brightness
_BRIGHTNESS_RATIO_MIN = 0.22
_BRIGHTNESS_RATIO_MAX = 1.25


def _ratio_to_brightness(ratio: float) -> float:
    t = (ratio - _BRIGHTNESS_RATIO_MIN) / (_BRIGHTNESS_RATIO_MAX - _BRIGHTNESS_RATIO_MIN)
    t = max(0.0, min(1.0, t))
    return 0.05 + t * 0.95


class HandControlApp:
    def __init__(self, cfg: Config, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.cfg = cfg
        self.cfg.hud.show_help = True
        self.config_path = config_path

        self.cameras = discover_cameras(external_keywords=cfg.camera.external_keywords)
        cam_idx, cam_name = select_camera_index(
            self.cameras,
            requested_index=cfg.camera.index if cfg.camera.index is not None else None,
            prefer_external=cfg.camera.prefer_external,
        )
        self.camera_pos = self._find_camera_pos(cam_idx)
        self.camera = ThreadedCamera(
            index=cam_idx,
            width=cfg.camera.width,
            height=cfg.camera.height,
            fps=cfg.camera.fps,
            name=cam_name,
        )

        self.controller = MacController(dry_run=cfg.dry_run)
        self.classifier = GestureClassifier(cfg.gestures)
        self.hold_tracker = HoldTracker()
        self.cooldowns = CooldownManager()
        self.hud = HudRenderer(cfg.hud, cfg.tracking)

        self.toast_text = ""
        self.toast_until = 0.0
        self.should_exit = False
        self._brightness: Optional[float] = self.controller.get_brightness()
        self._brightness_active = False

    def _find_camera_pos(self, cam_index: int) -> int:
        for i, cam in enumerate(self.cameras):
            if cam.index == cam_index:
                return i
        return 0

    def _notify(self, text: str) -> None:
        if not text:
            return
        self.toast_text = text
        self.toast_until = time.monotonic() + self.cfg.hud.toast_seconds

    def _cycle_camera(self) -> None:
        self.cameras = discover_cameras(external_keywords=self.cfg.camera.external_keywords)
        if len(self.cameras) <= 1:
            self._notify("Only 1 camera detected")
            return
        next_pos = (self.camera_pos + 1) % len(self.cameras)
        cam = self.cameras[next_pos]
        self.camera.close()
        new_cam = ThreadedCamera(
            index=cam.index,
            width=self.cfg.camera.width,
            height=self.cfg.camera.height,
            fps=self.cfg.camera.fps,
            name=cam.name,
        )
        try:
            new_cam.open()
            self.camera = new_cam
            self.camera_pos = next_pos
            self.cfg.camera.index = cam.index
            self._notify(f"Camera: {cam.name}")
        except Exception as exc:
            self._notify(f"Camera switch failed: {exc}")
            try:
                self.camera.open()
            except Exception:
                pass

    def _process_snapshot(self, snap: HandSnapshot, now: float) -> tuple[str, float, str]:
        """Handle the 4 gestures.

        Returns (gesture_label, hold_progress, hold_label).
        """
        g = snap.gesture
        thumb_up, index_up, middle_up, ring_up, pinky_up = snap.fingers_up
        self._brightness_active = False

        # 1. Thumbs Up (hold 0.70s) -> Close CV Mode
        if g == GestureType.THUMBS_UP:
            progress, fired = self.hold_tracker.update("exit", 0.70, now)
            if fired:
                self._notify("Closing CV Mode...")
                self.should_exit = True
            return "THUMBS UP", progress, "CLOSING"

        # 2. Index + Middle up (Peace, hold 0.55s) -> Open YouTube
        if g == GestureType.PEACE:
            progress, fired = self.hold_tracker.update("youtube", 0.55, now)
            if fired and self.cooldowns.try_acquire("youtube", 2.5, now):
                self._notify(self.controller.open_url("https://www.youtube.com"))
            return "PEACE", progress, "YOUTUBE"

        # 3. Brightness control: Thumb + Index active (thumb out or pinched, not Peace/Fist/ThumbsUp)
        #    Keeping middle/ring/pinky out OR tucked both work as long as thumb + index are engaged.
        is_brightness_pose = (
            (snap.is_pinching_index)
            or (thumb_up and index_up and not (middle_up and not ring_up and not pinky_up))
        )
        if is_brightness_pose and g != GestureType.OPEN_PALM:
            self.hold_tracker.reset()
            self._brightness_active = True
            target = _ratio_to_brightness(snap.pinch_index_ratio)
            if self._brightness is None:
                self._brightness = target
            else:
                self._brightness = 0.75 * self._brightness + 0.25 * target
            if self.cooldowns.try_acquire("brightness", 0.04, now):
                self._brightness = self.controller.set_brightness(self._brightness)
            return "BRIGHTNESS", 0.0, ""

        # 4. Index finger up ONLY (thumb tucked) -> Screenshot (hold 0.55s)
        if g == GestureType.POINT and not thumb_up:
            progress, fired = self.hold_tracker.update("screenshot", 0.55, now)
            if fired and self.cooldowns.try_acquire(
                "screenshot", self.cfg.gestures.screenshot_cooldown_seconds, now
            ):
                self._notify(self.controller.take_screenshot())
            return "INDEX UP", progress, "SCREENSHOT"

        self.hold_tracker.reset()
        return g.value, 0.0, ""

    def _handle_key(self, key: int) -> bool:
        if key in (ord("q"), ord("Q"), 27):
            return False
        if key in (ord("c"), ord("C")):
            self._cycle_camera()
        elif key in (ord("h"), ord("H")):
            self.cfg.hud.show_help = not self.cfg.hud.show_help
        elif key in (ord("d"), ord("D")):
            self.controller.dry_run = not self.controller.dry_run
            self._notify(f"Dry-Run: {'ON' if self.controller.dry_run else 'OFF'}")
        elif key in (ord("x"), ord("X")):
            self._notify(self.controller.take_screenshot())
        return True

    def run(self) -> None:
        self.camera.open()
        win = self.cfg.hud.window_name
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=self.cfg.tracking.model_complexity,
            min_detection_confidence=self.cfg.tracking.min_detection_confidence,
            min_tracking_confidence=self.cfg.tracking.min_tracking_confidence,
        )

        fps_smooth = 0.0
        last_tick = time.monotonic()

        print(f"CV Mode started on {self.camera.name} ({self.camera.actual_resolution})")
        print("Gestures: Index=Screenshot | Peace=YouTube | Thumb+Index gap=Brightness | ThumbsUp=Close")

        try:
            while not self.should_exit:
                ok, frame, frame_time = self.camera.read(timeout=1.0)
                if not ok or frame is None:
                    continue

                if self.cfg.camera.mirror:
                    frame = cv2.flip(frame, 1)

                now = frame_time or time.monotonic()
                dt = max(1e-4, now - last_tick)
                last_tick = now
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)

                fh, fw = frame.shape[:2]
                inf_w = self.cfg.camera.inference_width
                if fw > inf_w > 0:
                    scale = inf_w / float(fw)
                    inf_frame = cv2.resize(frame, (inf_w, int(fh * scale)), interpolation=cv2.INTER_LINEAR)
                else:
                    inf_frame = frame

                rgb = cv2.cvtColor(inf_frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = hands.process(rgb)

                landmarks = None
                snapshot: Optional[HandSnapshot] = None
                gesture_label = "NONE"
                hold_progress = 0.0
                hold_label = ""

                if result.multi_hand_landmarks:
                    landmarks = result.multi_hand_landmarks[0].landmark
                    snapshot = self.classifier.classify(landmarks)
                    gesture_label, hold_progress, hold_label = self._process_snapshot(snapshot, now)
                else:
                    self.classifier.reset()
                    self.hold_tracker.reset()
                    self._brightness_active = False

                hud_state = HudState(
                    camera_name=self.camera.name,
                    camera_res=self.camera.actual_resolution,
                    fps=fps_smooth,
                    gesture_label=gesture_label,
                    brightness=self._brightness,
                    brightness_active=self._brightness_active,
                    dry_run=self.controller.dry_run,
                    hold_progress=hold_progress,
                    hold_label=hold_label,
                    toast_text=self.toast_text,
                    toast_until=self.toast_until,
                )
                self.hud.render(frame, hud_state, landmarks=landmarks, snapshot=snapshot)
                cv2.imshow(win, frame)

                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self._handle_key(key):
                    break
        except KeyboardInterrupt:
            pass
        finally:
            hands.close()
            self.camera.close()
            cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hand-control",
        description="4-gesture Computer Vision mode for MacBook Pro (Screenshot, YouTube, Brightness, Exit).",
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    p.add_argument("--list-cameras", action="store_true", help="List detected cameras and exit")
    p.add_argument("--camera", type=int, default=None, help="Camera index to open (e.g. 0, 1)")
    p.add_argument("--external", action="store_true", help="Prefer Sony ZV-E10 / external camera")
    p.add_argument("--width", type=int, default=None, help="Requested capture width")
    p.add_argument("--height", type=int, default=None, help="Requested capture height")
    p.add_argument("--dry-run", action="store_true", help="Preview gestures without changing brightness/opening URLs")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config.load(args.config)

    if args.list_cameras:
        cams = discover_cameras(external_keywords=cfg.camera.external_keywords)
        if not cams:
            print("No cameras detected.")
            return 0
        print("Detected cameras:")
        for c in cams:
            tag = " [external]" if c.is_external else ""
            print(f"  [{c.index}] {c.name}{tag}")
        return 0

    if args.camera is not None:
        cfg.camera.index = args.camera
        cfg.camera.prefer_external = False
    if args.external:
        cfg.camera.prefer_external = True
    if args.width is not None:
        cfg.camera.width = args.width
    if args.height is not None:
        cfg.camera.height = args.height
    if args.dry_run:
        cfg.dry_run = True

    app = HandControlApp(cfg, config_path=args.config)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
