"""Clean, minimal HUD for the 4-gesture macOS Computer Vision mode."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import HudConfig, TrackingConfig
from .gestures import GestureType, HandSnapshot

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

COLOR_BG = (20, 22, 28)
COLOR_TEXT = (244, 246, 250)
COLOR_MUTED = (165, 172, 185)
COLOR_ACCENT = (115, 225, 145)     # Mint green
COLOR_BRIGHT = (80, 220, 255)      # Warm amber-gold (BGR)
COLOR_EXIT = (95, 110, 245)        # Coral red

GESTURE_LEGEND = [
    ("1  Index Up (hold)", "Screenshot -> Desktop"),
    ("2  Peace Sign (hold)", "Open YouTube"),
    ("L  Thumb + Index gap", "Brightness (close=dim, wide=bright)"),
    ("👍 Thumbs Up (hold)", "Close CV Mode"),
]

# OpenCV Hershey font does not render emoji, so keep plain ASCII labels on screen
LEGEND_ASCII = [
    ("Index Up (hold)", "Screenshot"),
    ("Index + Middle (hold)", "Open YouTube"),
    ("Thumb + Index gap", "Brightness"),
    ("Thumbs Up (hold)", "Close App"),
]


@dataclass
class HudState:
    camera_name: str
    camera_res: Tuple[int, int]
    fps: float
    gesture_label: str
    brightness: Optional[float] = None
    brightness_active: bool = False
    dry_run: bool = False
    hold_progress: float = 0.0
    hold_label: str = ""
    toast_text: str = ""
    toast_until: float = 0.0


def _draw_panel(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int] = COLOR_BG,
    alpha: float = 0.65,
) -> None:
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(img.shape[1], pt2[0]), min(img.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)


class HudRenderer:
    def __init__(self, hud_cfg: HudConfig, track_cfg: Optional[TrackingConfig] = None) -> None:
        self.hud_cfg = hud_cfg
        self.track_cfg = track_cfg

    def render(
        self,
        frame: np.ndarray,
        state: HudState,
        landmarks: Optional[Sequence] = None,
        snapshot: Optional[HandSnapshot] = None,
    ) -> np.ndarray:
        canvas = frame
        h, w = canvas.shape[:2]

        accent = COLOR_EXIT if state.hold_label == "CLOSING" else (
            COLOR_BRIGHT if state.brightness_active else COLOR_ACCENT
        )

        # Hand skeleton
        if self.hud_cfg.show_landmarks and landmarks is not None:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
            for a, b in HAND_CONNECTIONS:
                cv2.line(canvas, pts[a], pts[b], (210, 220, 235), 2, cv2.LINE_AA)
            for idx, (px, py) in enumerate(pts):
                r = 6 if idx in (4, 8) else (5 if idx in (12, 16, 20) else 3)
                col = accent if idx in (4, 8) else (245, 245, 245)
                cv2.circle(canvas, (px, py), r, col, -1, cv2.LINE_AA)

            if snapshot is not None:
                # Distance gauge line between thumb tip & index tip
                if state.brightness_active:
                    tx, ty = int(snapshot.thumb_tip[0] * w), int(snapshot.thumb_tip[1] * h)
                    ix, iy = int(snapshot.index_tip[0] * w), int(snapshot.index_tip[1] * h)
                    cv2.line(canvas, (tx, ty), (ix, iy), COLOR_BRIGHT, 4, cv2.LINE_AA)
                    if state.brightness is not None:
                        mx, my = (tx + ix) // 2, (ty + iy) // 2
                        pct = int(round(state.brightness * 100))
                        cv2.putText(
                            canvas, f"{pct}%", (mx + 10, my - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, COLOR_BRIGHT, 2, cv2.LINE_AA,
                        )

                # Hold progress ring near palm center
                if state.hold_progress > 0.02:
                    px, py = int(snapshot.palm_center[0] * w), int(snapshot.palm_center[1] * h)
                    end_angle = int(360 * state.hold_progress)
                    cv2.circle(canvas, (px, py), 38, (60, 65, 75), 3, cv2.LINE_AA)
                    cv2.ellipse(
                        canvas, (px, py), (38, 38), -90, 0, end_angle, accent, 6, cv2.LINE_AA
                    )
                    if state.hold_label:
                        cv2.putText(
                            canvas, state.hold_label, (px - 52, py - 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.56, COLOR_TEXT, 2, cv2.LINE_AA,
                        )

        # Top status bar
        _draw_panel(canvas, (0, 0), (w, 50), COLOR_BG, alpha=0.70)
        cv2.circle(canvas, (22, 25), 7, accent, -1, cv2.LINE_AA)
        cv2.putText(
            canvas, "CV MODE", (38, 31),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, COLOR_TEXT, 2, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"Active: {state.gesture_label}", (160, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, accent, 1, cv2.LINE_AA,
        )
        right = f"{state.camera_name} ({state.camera_res[0]}x{state.camera_res[1]})  |  {state.fps:4.1f} FPS"
        (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.putText(
            canvas, right, (max(420, w - tw - 18), 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_MUTED, 1, cv2.LINE_AA,
        )

        # Vertical brightness bar on right edge
        if state.brightness is not None:
            bx1, bx2 = w - 42, w - 18
            by1, by2 = 90, h - 90
            _draw_panel(canvas, (bx1 - 6, by1 - 28), (bx2 + 6, by2 + 30), COLOR_BG, alpha=0.68)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (80, 88, 102), 1, cv2.LINE_AA)
            fill_h = int((by2 - by1) * max(0.0, min(1.0, state.brightness)))
            bar_col = COLOR_BRIGHT if state.brightness_active else (190, 200, 215)
            if fill_h > 0:
                cv2.rectangle(canvas, (bx1 + 2, by2 - fill_h), (bx2 - 2, by2), bar_col, -1)
            cv2.putText(
                canvas, "BRT", (bx1 - 2, by1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_MUTED, 1, cv2.LINE_AA,
            )
            cv2.putText(
                canvas, f"{int(round(state.brightness * 100))}%", (bx1 - 4, by2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, bar_col, 1, cv2.LINE_AA,
            )

        # Compact always-visible gesture legend (bottom-left)
        if self.hud_cfg.show_help:
            panel_w, panel_h = 370, 122
            px1, py1 = 14, h - panel_h - 42
            _draw_panel(canvas, (px1, py1), (px1 + panel_w, py1 + panel_h), COLOR_BG, alpha=0.72)
            y = py1 + 26
            for cue, action in LEGEND_ASCII:
                cv2.putText(
                    canvas, cue, (px1 + 14, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, COLOR_TEXT, 1, cv2.LINE_AA,
                )
                cv2.putText(
                    canvas, action, (px1 + 225, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, COLOR_ACCENT, 1, cv2.LINE_AA,
                )
                y += 26

        # Action toast
        if state.toast_text and time.monotonic() < state.toast_until:
            (ttw, tth), _ = cv2.getTextSize(state.toast_text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            tx1 = (w - ttw) // 2 - 22
            tx2 = (w + ttw) // 2 + 22
            ty1 = h - 102
            ty2 = ty1 + tth + 24
            _draw_panel(canvas, (tx1, ty1), (tx2, ty2), COLOR_BG, alpha=0.82)
            cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), accent, 2, cv2.LINE_AA)
            cv2.putText(
                canvas, state.toast_text, (tx1 + 22, ty2 - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, COLOR_TEXT, 2, cv2.LINE_AA,
            )

        # Bottom keys bar
        _draw_panel(canvas, (0, h - 32), (w, h), COLOR_BG, alpha=0.68)
        cv2.putText(
            canvas, "KEYS: [C] Camera  [H] Legend  [X] Snap  [D] Dry-Run  [Q] Quit",
            (16, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COLOR_MUTED, 1, cv2.LINE_AA,
        )
        return canvas
