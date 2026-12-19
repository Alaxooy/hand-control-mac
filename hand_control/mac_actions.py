"""Native macOS system & mouse actions via CoreGraphics ctypes + osascript."""

from __future__ import annotations

import ctypes
import ctypes.util
import platform
import subprocess
from typing import Optional, Tuple

# CoreGraphics constants
_KCG_EVENT_LEFT_MOUSE_DOWN = 1
_KCG_EVENT_LEFT_MOUSE_UP = 2
_KCG_EVENT_RIGHT_MOUSE_DOWN = 3
_KCG_EVENT_RIGHT_MOUSE_UP = 4
_KCG_EVENT_MOUSE_MOVED = 5
_KCG_EVENT_LEFT_MOUSE_DRAGGED = 6

_KCG_MOUSE_BUTTON_LEFT = 0
_KCG_MOUSE_BUTTON_RIGHT = 1

_KCG_HID_EVENT_TAP = 0
_KCG_SCROLL_EVENT_UNIT_PIXEL = 0

_KCG_EVENT_FLAG_MASK_CONTROL = 0x00040000

# macOS virtual key codes
_VK_LEFT = 123
_VK_RIGHT = 124
_VK_DOWN = 125
_VK_UP = 126


class _CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


def is_accessibility_trusted() -> bool:
    """Return True if this process has macOS Accessibility permission."""
    if platform.system() != "Darwin":
        return False
    try:
        lib_path = ctypes.util.find_library("ApplicationServices")
        if not lib_path:
            return False
        as_lib = ctypes.cdll.LoadLibrary(lib_path)
        as_lib.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(as_lib.AXIsProcessTrusted())
    except Exception:
        return False


class _CoreGraphicsBridge:
    """Minimal ctypes wrapper over macOS CoreGraphics mouse/scroll/key events."""

    def __init__(self) -> None:
        self.available = False
        self._cg = None
        self._cf = None
        self.screen_w = 1440.0
        self.screen_h = 900.0

        if platform.system() != "Darwin":
            return

        try:
            cg_path = ctypes.util.find_library("CoreGraphics")
            cf_path = ctypes.util.find_library("CoreFoundation")
            if not cg_path or not cf_path:
                return

            cg = ctypes.cdll.LoadLibrary(cg_path)
            cf = ctypes.cdll.LoadLibrary(cf_path)

            cg.CGMainDisplayID.restype = ctypes.c_uint32
            cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
            cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
            cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
            cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t

            cg.CGEventCreateMouseEvent.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                _CGPoint,
                ctypes.c_uint32,
            ]
            cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p

            cg.CGEventCreateScrollWheelEvent.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_int32,
            ]
            cg.CGEventCreateScrollWheelEvent.restype = ctypes.c_void_p

            cg.CGEventCreateKeyboardEvent.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint16,
                ctypes.c_bool,
            ]
            cg.CGEventCreateKeyboardEvent.restype = ctypes.c_void_p

            cg.CGEventSetFlags.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            did = cg.CGMainDisplayID()
            self.screen_w = float(cg.CGDisplayPixelsWide(did))
            self.screen_h = float(cg.CGDisplayPixelsHigh(did))

            self._cg = cg
            self._cf = cf
            self.available = True
        except Exception:
            self.available = False

    def _post_and_release(self, event: int) -> None:
        if not event or self._cg is None or self._cf is None:
            return
        self._cg.CGEventPost(_KCG_HID_EVENT_TAP, event)
        self._cf.CFRelease(event)

    def move_mouse(self, x: float, y: float, dragging: bool = False) -> None:
        if not self.available:
            return
        etype = _KCG_EVENT_LEFT_MOUSE_DRAGGED if dragging else _KCG_EVENT_MOUSE_MOVED
        pt = _CGPoint(float(x), float(y))
        ev = self._cg.CGEventCreateMouseEvent(None, etype, pt, _KCG_MOUSE_BUTTON_LEFT)
        self._post_and_release(ev)

    def mouse_down(self, x: float, y: float, button: str = "left") -> None:
        if not self.available:
            return
        is_right = button == "right"
        etype = _KCG_EVENT_RIGHT_MOUSE_DOWN if is_right else _KCG_EVENT_LEFT_MOUSE_DOWN
        btn = _KCG_MOUSE_BUTTON_RIGHT if is_right else _KCG_MOUSE_BUTTON_LEFT
        pt = _CGPoint(float(x), float(y))
        ev = self._cg.CGEventCreateMouseEvent(None, etype, pt, btn)
        self._post_and_release(ev)

    def mouse_up(self, x: float, y: float, button: str = "left") -> None:
        if not self.available:
            return
        is_right = button == "right"
        etype = _KCG_EVENT_RIGHT_MOUSE_UP if is_right else _KCG_EVENT_LEFT_MOUSE_UP
        btn = _KCG_MOUSE_BUTTON_RIGHT if is_right else _KCG_MOUSE_BUTTON_LEFT
        pt = _CGPoint(float(x), float(y))
        ev = self._cg.CGEventCreateMouseEvent(None, etype, pt, btn)
        self._post_and_release(ev)

    def scroll_pixels(self, dy: int) -> None:
        if not self.available or dy == 0:
            return
        ev = self._cg.CGEventCreateScrollWheelEvent(
            None, _KCG_SCROLL_EVENT_UNIT_PIXEL, 1, int(dy)
        )
        self._post_and_release(ev)

    def key_combo(self, key_code: int, flags: int = 0) -> None:
        if not self.available:
            return
        down = self._cg.CGEventCreateKeyboardEvent(None, key_code, True)
        if down:
            if flags:
                self._cg.CGEventSetFlags(down, flags)
            self._post_and_release(down)
        up = self._cg.CGEventCreateKeyboardEvent(None, key_code, False)
        if up:
            if flags:
                self._cg.CGEventSetFlags(up, flags)
            self._post_and_release(up)


class MacController:
    """High-level controller for macOS brightness, screenshots, URLs, and system actions."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._cg = _CoreGraphicsBridge()
        self._ds = self._load_display_services()
        self.cursor_x = self._cg.screen_w / 2.0
        self.cursor_y = self._cg.screen_h / 2.0
        self.is_dragging = False
        self.action_log: list[str] = []

    @staticmethod
    def _load_display_services():
        if platform.system() != "Darwin":
            return None
        try:
            ds = ctypes.cdll.LoadLibrary(
                "/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices"
            )
            ds.DisplayServicesGetBrightness.argtypes = [
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float),
            ]
            ds.DisplayServicesGetBrightness.restype = ctypes.c_int
            ds.DisplayServicesSetBrightness.argtypes = [ctypes.c_uint32, ctypes.c_float]
            ds.DisplayServicesSetBrightness.restype = ctypes.c_int
            return ds
        except Exception:
            return None

    def get_brightness(self) -> Optional[float]:
        """Return current main display brightness in [0.0, 1.0], or None if unavailable."""
        if self._ds is None or not self._cg.available:
            return None
        try:
            val = ctypes.c_float()
            rc = self._ds.DisplayServicesGetBrightness(
                self._cg._cg.CGMainDisplayID(), ctypes.byref(val)
            )
            return float(val.value) if rc == 0 else None
        except Exception:
            return None

    def set_brightness(self, level: float) -> float:
        """Set main display brightness clamped to [0.05, 1.0] (never fully black)."""
        clamped = max(0.05, min(1.0, float(level)))
        if not self.dry_run and self._ds is not None and self._cg.available:
            try:
                self._ds.DisplayServicesSetBrightness(
                    self._cg._cg.CGMainDisplayID(), ctypes.c_float(clamped)
                )
            except Exception:
                pass
        return clamped

    def open_url(self, url: str = "https://www.youtube.com") -> str:
        """Open a URL in the default macOS browser."""
        label = "Opening YouTube" if "youtube" in url.lower() else f"Opening {url}"
        self._record(label)
        if not self.dry_run:
            try:
                subprocess.Popen(
                    ["open", url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                return "Failed to Open URL"
        return label

    @property
    def screen_size(self) -> Tuple[int, int]:
        return (int(self._cg.screen_w), int(self._cg.screen_h))

    @property
    def accessibility_ok(self) -> bool:
        return is_accessibility_trusted()

    def _record(self, label: str) -> None:
        self.action_log.append(label)
        if len(self.action_log) > 50:
            self.action_log.pop(0)

    def move_cursor(self, x: float, y: float) -> None:
        cx = max(0.0, min(self._cg.screen_w - 1.0, float(x)))
        cy = max(0.0, min(self._cg.screen_h - 1.0, float(y)))
        self.cursor_x, self.cursor_y = cx, cy
        if not self.dry_run:
            self._cg.move_mouse(cx, cy, dragging=self.is_dragging)

    def left_click(self) -> str:
        self._record("Left Click")
        if not self.dry_run:
            self._cg.mouse_down(self.cursor_x, self.cursor_y, "left")
            self._cg.mouse_up(self.cursor_x, self.cursor_y, "left")
        return "Left Click"

    def right_click(self) -> str:
        self._record("Right Click")
        if not self.dry_run:
            self._cg.mouse_down(self.cursor_x, self.cursor_y, "right")
            self._cg.mouse_up(self.cursor_x, self.cursor_y, "right")
        return "Right Click"

    def start_drag(self) -> str:
        if self.is_dragging:
            return ""
        self.is_dragging = True
        self._record("Drag Start")
        if not self.dry_run:
            self._cg.mouse_down(self.cursor_x, self.cursor_y, "left")
        return "Drag Start"

    def end_drag(self) -> str:
        if not self.is_dragging:
            return ""
        self.is_dragging = False
        self._record("Drag Drop")
        if not self.dry_run:
            self._cg.mouse_up(self.cursor_x, self.cursor_y, "left")
        return "Drag Drop"

    def scroll(self, dy_pixels: int) -> None:
        if dy_pixels == 0:
            return
        if not self.dry_run:
            self._cg.scroll_pixels(int(dy_pixels))

    def _run_osascript(self, script: str) -> None:
        if self.dry_run:
            return
        try:
            subprocess.Popen(
                ["osascript", "-e", script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

    def play_pause(self) -> str:
        self._record("Play / Pause")
        # Uses Music/Spotify if running; falls back gracefully
        script = (
            'if application "Spotify" is running then\n'
            '  tell application "Spotify" to playpause\n'
            'else if application "Music" is running then\n'
            '  tell application "Music" to playpause\n'
            'else\n'
            '  tell application "System Events" to key code 49\n'
            'end if'
        )
        self._run_osascript(script)
        return "Play / Pause"

    def next_track(self) -> str:
        self._record("Next Track")
        script = (
            'if application "Spotify" is running then\n'
            '  tell application "Spotify" to next track\n'
            'else if application "Music" is running then\n'
            '  tell application "Music" to next track\n'
            'end if'
        )
        self._run_osascript(script)
        return "Next Track"

    def prev_track(self) -> str:
        self._record("Previous Track")
        script = (
            'if application "Spotify" is running then\n'
            '  tell application "Spotify" to previous track\n'
            'else if application "Music" is running then\n'
            '  tell application "Music" to previous track\n'
            'end if'
        )
        self._run_osascript(script)
        return "Previous Track"

    def change_volume(self, delta: int) -> str:
        sign = "+" if delta > 0 else ""
        label = f"Volume {sign}{delta}%"
        self._record(label)
        if delta > 0:
            script = (
                f"set v to (output volume of (get volume settings)) + {int(delta)}\n"
                "if v > 100 then set v to 100\n"
                "set volume output volume v"
            )
        else:
            step = abs(int(delta))
            script = (
                f"set v to (output volume of (get volume settings)) - {step}\n"
                "if v < 0 then set v to 0\n"
                "set volume output volume v"
            )
        self._run_osascript(script)
        return label

    def toggle_mute(self) -> str:
        self._record("Toggle Mute")
        script = (
            "set isMuted to output muted of (get volume settings)\n"
            "set volume output muted (not isMuted)"
        )
        self._run_osascript(script)
        return "Mute Toggled"

    def next_space(self) -> str:
        self._record("Next Space")
        if not self.dry_run:
            self._cg.key_combo(_VK_RIGHT, _KCG_EVENT_FLAG_MASK_CONTROL)
        return "Next Space →"

    def prev_space(self) -> str:
        self._record("Prev Space")
        if not self.dry_run:
            self._cg.key_combo(_VK_LEFT, _KCG_EVENT_FLAG_MASK_CONTROL)
        return "← Prev Space"

    def mission_control(self) -> str:
        self._record("Mission Control")
        if not self.dry_run:
            self._cg.key_combo(_VK_UP, _KCG_EVENT_FLAG_MASK_CONTROL)
        return "Mission Control"

    def app_expose(self) -> str:
        self._record("App Exposé")
        if not self.dry_run:
            self._cg.key_combo(_VK_DOWN, _KCG_EVENT_FLAG_MASK_CONTROL)
        return "App Exposé"

    def take_screenshot(self) -> str:
        """Capture the full screen to ~/Desktop using macOS screencapture."""
        from datetime import datetime
        from pathlib import Path

        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        dest = Path.home() / "Desktop" / f"HandControl_{ts}.png"
        label = f"Screenshot → {dest.name}"
        self._record(label)
        if not self.dry_run:
            try:
                subprocess.Popen(
                    ["screencapture", "-x", str(dest)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                return "Screenshot Failed"
        return label
