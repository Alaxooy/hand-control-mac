"""Camera discovery (FaceTime HD + Sony ZV-E10 / USB / Capture Card) and threaded capture."""

from __future__ import annotations

import json
import platform
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraInfo:
    index: int
    name: str
    is_external: bool = False


def list_macos_camera_names() -> List[str]:
    """Query macOS system_profiler for friendly camera names."""
    if platform.system() != "Darwin":
        return []
    try:
        proc = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        data = json.loads(proc.stdout)
        items = data.get("SPCameraDataType", [])
        names: List[str] = []
        for item in items:
            if isinstance(item, dict) and item.get("_name"):
                names.append(str(item["_name"]))
        return names
    except Exception:
        return []


def _is_external_name(name: str, keywords: Sequence[str]) -> bool:
    lower = name.lower()
    if any(kw.lower() in lower for kw in keywords):
        return True
    if "facetime" in lower or "built-in" in lower:
        return False
    return False


def discover_cameras(
    max_probe: int = 4,
    external_keywords: Sequence[str] = (
        "zv-e10",
        "sony",
        "cam link",
        "elgato",
        "capture",
        "usb video",
    ),
) -> List[CameraInfo]:
    """List available cameras, combining friendly macOS names with OpenCV indices."""
    names = list_macos_camera_names()
    cameras: List[CameraInfo] = []

    if names:
        for idx, name in enumerate(names):
            cameras.append(
                CameraInfo(
                    index=idx,
                    name=name,
                    is_external=_is_external_name(name, external_keywords),
                )
            )
        return cameras

    # Fallback: probe indices directly with OpenCV
    backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
    for idx in range(max_probe):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                cameras.append(CameraInfo(index=idx, name=f"Camera {idx}", is_external=False))
        cap.release()
    return cameras


def select_camera_index(
    cameras: Sequence[CameraInfo],
    requested_index: Optional[int] = None,
    prefer_external: bool = False,
) -> Tuple[int, str]:
    """Choose the best camera index and display name."""
    if requested_index is not None:
        for cam in cameras:
            if cam.index == requested_index:
                return cam.index, cam.name
        return requested_index, f"Camera {requested_index}"

    if prefer_external:
        for cam in cameras:
            if cam.is_external:
                return cam.index, cam.name

    if cameras:
        return cameras[0].index, cameras[0].name
    return 0, "Default Camera 0"


class ThreadedCamera:
    """Continuously grabs the latest camera frame on a background thread.

    Eliminates buffer lag when using high-bandwidth cameras such as the
    Sony ZV-E10 over USB streaming or an HDMI capture card.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        name: Optional[str] = None,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.name = name or f"Camera {index}"

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_time: float = 0.0
        self._seq: int = 0
        self._last_read_seq: int = -1
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def open(self) -> None:
        backend = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Could not open camera index {self.index} ({self.name}). "
                "Check System Settings → Privacy & Security → Camera, or verify the cable connection."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self._cap = cap
        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._frame_time = time.monotonic()
                self._seq += 1

    def read(self, timeout: float = 1.0) -> Tuple[bool, Optional[np.ndarray], float]:
        """Return the newest unread frame (ok, frame_bgr, monotonic_timestamp)."""
        deadline = time.monotonic() + timeout
        while self._running:
            with self._lock:
                if self._frame is not None and self._seq != self._last_read_seq:
                    self._last_read_seq = self._seq
                    return True, self._frame.copy(), self._frame_time
            if time.monotonic() >= deadline:
                break
            time.sleep(0.002)
        return False, None, 0.0

    @property
    def actual_resolution(self) -> Tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
