"""Pure, scale-invariant hand landmark geometry and gesture detection."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Deque, Dict, Optional, Sequence, Tuple

from .config import GestureConfig

# MediaPipe Hands landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

Point2D = Tuple[float, float]


class GestureType(str, Enum):
    NONE = "NONE"
    POINT = "POINT"
    PINCH_INDEX = "PINCH_INDEX"
    PINCH_MIDDLE = "PINCH_MIDDLE"
    PEACE = "PEACE"
    THREE_FINGERS = "THREE_FINGERS"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    SHAKA = "SHAKA"
    THUMBS_UP = "THUMBS_UP"
    THUMBS_DOWN = "THUMBS_DOWN"


@dataclass(frozen=True)
class HandSnapshot:
    gesture: GestureType
    fingers_up: Tuple[bool, bool, bool, bool, bool]  # thumb, index, middle, ring, pinky
    palm_center: Point2D
    palm_scale: float
    index_tip: Point2D
    index_mcp: Point2D
    thumb_tip: Point2D
    middle_tip: Point2D
    pinch_index_ratio: float
    pinch_middle_ratio: float
    is_pinching_index: bool
    is_pinching_middle: bool


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _extract_xy(landmarks: Sequence) -> list[Point2D]:
    """Convert MediaPipe landmark objects or (x, y[, z]) tuples into (x, y) pairs."""
    pts: list[Point2D] = []
    for lm in landmarks:
        if hasattr(lm, "x") and hasattr(lm, "y"):
            pts.append((float(lm.x), float(lm.y)))
        else:
            pts.append((float(lm[0]), float(lm[1])))
    return pts


def _finger_extended(pts: Sequence[Point2D], tip: int, pip: int, mcp: int) -> bool:
    """Distance-from-wrist check works across moderate hand tilts."""
    wrist = pts[WRIST]
    tip_d = _dist(pts[tip], wrist)
    pip_d = _dist(pts[pip], wrist)
    mcp_d = _dist(pts[mcp], wrist)
    return tip_d > pip_d * 1.07 and tip_d > mcp_d * 1.18


def _thumb_extended(pts: Sequence[Point2D], palm_scale: float) -> bool:
    pinky_mcp = pts[PINKY_MCP]
    index_mcp = pts[INDEX_MCP]
    tip_to_pinky = _dist(pts[THUMB_TIP], pinky_mcp)
    ip_to_pinky = _dist(pts[THUMB_IP], pinky_mcp)
    tip_to_index_mcp = _dist(pts[THUMB_TIP], index_mcp)
    return (tip_to_pinky > ip_to_pinky * 1.08) and (tip_to_index_mcp > palm_scale * 0.45)


class GestureClassifier:
    """Classifies a single hand's 21 landmarks with pinch hysteresis."""

    def __init__(self, cfg: Optional[GestureConfig] = None) -> None:
        self.cfg = cfg or GestureConfig()
        self._pinching_index = False
        self._pinching_middle = False

    def reset(self) -> None:
        self._pinching_index = False
        self._pinching_middle = False

    def classify(self, landmarks: Sequence) -> HandSnapshot:
        pts = _extract_xy(landmarks)
        if len(pts) != 21:
            raise ValueError(f"Expected 21 hand landmarks, got {len(pts)}")

        # Scale reference: distance between index MCP and pinky MCP (with fallback)
        palm_width = _dist(pts[INDEX_MCP], pts[PINKY_MCP])
        palm_height = _dist(pts[WRIST], pts[MIDDLE_MCP])
        palm_scale = max(palm_width, palm_height * 0.72, 1e-4)

        palm_center = (
            (pts[WRIST][0] + pts[INDEX_MCP][0] + pts[MIDDLE_MCP][0] + pts[PINKY_MCP][0]) / 4.0,
            (pts[WRIST][1] + pts[INDEX_MCP][1] + pts[MIDDLE_MCP][1] + pts[PINKY_MCP][1]) / 4.0,
        )

        index_up = _finger_extended(pts, INDEX_TIP, INDEX_PIP, INDEX_MCP)
        middle_up = _finger_extended(pts, MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
        ring_up = _finger_extended(pts, RING_TIP, RING_PIP, RING_MCP)
        pinky_up = _finger_extended(pts, PINKY_TIP, PINKY_PIP, PINKY_MCP)
        thumb_up = _thumb_extended(pts, palm_scale)

        pinch_index_ratio = _dist(pts[THUMB_TIP], pts[INDEX_TIP]) / palm_scale
        pinch_middle_ratio = _dist(pts[THUMB_TIP], pts[MIDDLE_TIP]) / palm_scale

        # Only initiate a pinch when the target finger is not tightly curled into the palm
        # (prevents Fist -> PINCH_INDEX and Point -> PINCH_MIDDLE false positives)
        wrist = pts[WRIST]
        index_clear = _dist(pts[INDEX_TIP], wrist) > _dist(pts[INDEX_MCP], wrist) * 1.18
        middle_clear = _dist(pts[MIDDLE_TIP], wrist) > _dist(pts[MIDDLE_MCP], wrist) * 1.18

        # Hysteresis prevents rapid chatter near the pinch threshold
        if self._pinching_index:
            self._pinching_index = pinch_index_ratio < self.cfg.pinch_release_ratio
        else:
            self._pinching_index = index_clear and (pinch_index_ratio < self.cfg.pinch_engage_ratio)

        if self._pinching_middle:
            self._pinching_middle = pinch_middle_ratio < self.cfg.pinch_release_ratio
        else:
            self._pinching_middle = (
                (not self._pinching_index)
                and middle_clear
                and (pinch_middle_ratio < self.cfg.pinch_engage_ratio)
            )

        fingers_up = (thumb_up, index_up, middle_up, ring_up, pinky_up)
        gesture = self._resolve_gesture(pts, fingers_up, palm_scale)

        return HandSnapshot(
            gesture=gesture,
            fingers_up=fingers_up,
            palm_center=palm_center,
            palm_scale=palm_scale,
            index_tip=pts[INDEX_TIP],
            index_mcp=pts[INDEX_MCP],
            thumb_tip=pts[THUMB_TIP],
            middle_tip=pts[MIDDLE_TIP],
            pinch_index_ratio=pinch_index_ratio,
            pinch_middle_ratio=pinch_middle_ratio,
            is_pinching_index=self._pinching_index,
            is_pinching_middle=self._pinching_middle,
        )

    def _resolve_gesture(
        self,
        pts: Sequence[Point2D],
        fingers: Tuple[bool, bool, bool, bool, bool],
        palm_scale: float,
    ) -> GestureType:
        thumb_up, index_up, middle_up, ring_up, pinky_up = fingers
        other_four = (index_up, middle_up, ring_up, pinky_up)

        if self._pinching_index:
            return GestureType.PINCH_INDEX
        if self._pinching_middle:
            return GestureType.PINCH_MIDDLE

        # Shaka (call-me): thumb + pinky extended, middle three curled
        if thumb_up and pinky_up and not index_up and not middle_up and not ring_up:
            return GestureType.SHAKA
        # Thumbs up / down: only thumb extended, clearly pointing vertically
        if thumb_up and not any(other_four):
            dy = pts[THUMB_TIP][1] - pts[THUMB_MCP][1]
            dx = pts[THUMB_TIP][0] - pts[THUMB_MCP][0]
            if abs(dy) > palm_scale * 0.30 and abs(dy) > abs(dx) * 1.15:
                return GestureType.THUMBS_UP if dy < 0 else GestureType.THUMBS_DOWN

        if all(other_four) and thumb_up:
            return GestureType.OPEN_PALM
        if index_up and middle_up and ring_up and not pinky_up:
            return GestureType.THREE_FINGERS
        if index_up and middle_up and not ring_up and not pinky_up:
            return GestureType.PEACE
        if index_up and not middle_up and not ring_up and not pinky_up:
            return GestureType.POINT
        if not any(other_four) and not thumb_up:
            return GestureType.FIST
        return GestureType.NONE


class HoldTracker:
    """Tracks continuous hold duration for a gesture and returns progress [0, 1]."""

    def __init__(self) -> None:
        self._active_key: Optional[str] = None
        self._started_at: float = 0.0
        self._fired_for_hold: bool = False

    def reset(self) -> None:
        self._active_key = None
        self._started_at = 0.0
        self._fired_for_hold = False

    def update(self, key: Optional[str], duration: float, now: float) -> Tuple[float, bool]:
        """Return (progress_0_to_1, fired_now)."""
        if key is None or duration <= 0:
            self.reset()
            return 0.0, False

        if key != self._active_key:
            self._active_key = key
            self._started_at = now
            self._fired_for_hold = False
            return 0.0, False

        elapsed = max(0.0, now - self._started_at)
        progress = min(1.0, elapsed / duration)
        if elapsed >= duration and not self._fired_for_hold:
            self._fired_for_hold = True
            return 1.0, True
        return progress, False


class CooldownManager:
    """Simple per-action cooldown gate."""

    def __init__(self) -> None:
        self._last_fired: Dict[str, float] = {}

    def ready(self, action: str, cooldown: float, now: float) -> bool:
        last = self._last_fired.get(action, -1e9)
        return (now - last) >= cooldown

    def mark(self, action: str, now: float) -> None:
        self._last_fired[action] = now

    def try_acquire(self, action: str, cooldown: float, now: float) -> bool:
        if self.ready(action, cooldown, now):
            self.mark(action, now)
            return True
        return False


class SwipeDetector:
    """Detects fast directional hand swipes over a short rolling window."""

    def __init__(
        self,
        velocity_threshold: float = 1.35,
        min_displacement: float = 0.18,
        window_seconds: float = 0.28,
        cooldown_seconds: float = 0.75,
    ) -> None:
        self.velocity_threshold = velocity_threshold
        self.min_displacement = min_displacement
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._history: Deque[Tuple[float, float, float]] = deque()
        self._last_swipe_at: float = -1e9

    def reset(self) -> None:
        self._history.clear()

    def update(self, x: float, y: float, now: float) -> Optional[str]:
        """Feed normalized palm position and return 'left'/'right'/'up'/'down' or None."""
        self._history.append((now, x, y))
        cutoff = now - self.window_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        if len(self._history) < 3:
            return None
        if (now - self._last_swipe_at) < self.cooldown_seconds:
            return None

        t0, x0, y0 = self._history[0]
        dt = now - t0
        if dt < 0.08:
            return None

        dx = x - x0
        dy = y - y0
        vx = dx / dt
        vy = dy / dt

        direction: Optional[str] = None
        if abs(dx) >= abs(dy) * 1.25:
            if abs(dx) >= self.min_displacement and abs(vx) >= self.velocity_threshold:
                direction = "right" if dx > 0 else "left"
        else:
            if abs(dy) >= self.min_displacement and abs(vy) >= self.velocity_threshold:
                direction = "down" if dy > 0 else "up"

        if direction is not None:
            self._last_swipe_at = now
            self._history.clear()
        return direction
