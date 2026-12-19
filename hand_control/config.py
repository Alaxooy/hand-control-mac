"""Configuration model and JSON persistence for HandControl."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


@dataclass
class CameraConfig:
    index: int = 0
    prefer_external: bool = False
    width: int = 1280
    height: int = 720
    fps: int = 30
    inference_width: int = 640
    mirror: bool = True
    # Keywords used when prefer_external=True (e.g. Sony ZV-E10, Cam Link)
    external_keywords: list[str] = field(
        default_factory=lambda: ["zv-e10", "sony", "cam link", "elgato", "capture", "usb video"]
    )


@dataclass
class TrackingConfig:
    max_num_hands: int = 1
    model_complexity: int = 1  # 0 = fastest, 1 = balanced (great on M1 Pro)
    min_detection_confidence: float = 0.65
    min_tracking_confidence: float = 0.60
    # Active tracking box inside the normalized [0, 1] camera frame
    zone_left: float = 0.14
    zone_right: float = 0.86
    zone_top: float = 0.14
    zone_bottom: float = 0.84
    # One-Euro filter tuning for cursor movement (lower min_cutoff = steadier hover)
    filter_min_cutoff: float = 0.55
    filter_beta: float = 0.04
    filter_d_cutoff: float = 1.0
    deadzone_px: float = 4.5
    # Freeze cursor while thumb approaches index finger so clicks never slip off buttons
    pinch_lock_ratio: float = 0.54
    # Cursor anchor: "index_mcp" (steadiest during pinch) or "index_tip"
    cursor_anchor: str = "index_mcp"


@dataclass
class GestureConfig:
    # Pinch ratios relative to palm width (scale-invariant)
    pinch_engage_ratio: float = 0.34
    pinch_release_ratio: float = 0.44
    # Hold durations (seconds)
    drag_hold_seconds: float = 0.35
    play_pause_hold_seconds: float = 0.65
    screenshot_hold_seconds: float = 0.65
    toggle_pause_hold_seconds: float = 1.1
    # Cooldowns (seconds)
    click_cooldown_seconds: float = 0.25
    media_cooldown_seconds: float = 0.9
    screenshot_cooldown_seconds: float = 1.5
    swipe_cooldown_seconds: float = 0.75
    volume_interval_seconds: float = 0.14
    # Scroll tuning
    scroll_sensitivity: float = 95.0
    scroll_deadzone: float = 0.008
    # Swipe detection (normalized palm X/Y per second)
    swipe_velocity_threshold: float = 1.35
    swipe_min_displacement: float = 0.18
    # Volume step per gesture tick (0-100 scale)
    volume_step: int = 4


@dataclass
class HudConfig:
    show_landmarks: bool = True
    show_zone: bool = True
    show_help: bool = False
    window_name: str = "HandControl macOS"
    toast_seconds: float = 1.6


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    gestures: GestureConfig = field(default_factory=GestureConfig)
    hud: HudConfig = field(default_factory=HudConfig)
    mode: str = "mouse"  # "mouse" or "system"
    dry_run: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: Path | str = DEFAULT_CONFIG_PATH) -> Path:
        target = Path(path)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "Config":
        target = Path(path)
        if not target.exists():
            return cls()
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return cls()
        return cls(
            camera=_merge_dataclass(CameraConfig, raw.get("camera")),
            tracking=_merge_dataclass(TrackingConfig, raw.get("tracking")),
            gestures=_merge_dataclass(GestureConfig, raw.get("gestures")),
            hud=_merge_dataclass(HudConfig, raw.get("hud")),
            mode=str(raw.get("mode", "mouse")) if raw.get("mode") in ("mouse", "system") else "mouse",
            dry_run=bool(raw.get("dry_run", False)),
        )


def _merge_dataclass(cls_type: type, data: Any) -> Any:
    if not isinstance(data, dict):
        return cls_type()
    valid_fields = {f.name for f in cls_type.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls_type(**filtered)
