#!/usr/bin/env python3
"""Quick diagnostic script for dependencies, cameras, and macOS permissions."""

import platform
import sys

from hand_control.camera import discover_cameras
from hand_control.mac_actions import MacController, is_accessibility_trusted


def main() -> int:
    print(f"OS: {platform.system()} {platform.mac_ver()[0]} ({platform.machine()})")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")

    for mod in ("cv2", "mediapipe", "numpy"):
        try:
            m = __import__(mod)
            print(f"  [OK] {mod} {getattr(m, '__version__', '')}")
        except Exception as exc:
            print(f"  [MISSING] {mod}: {exc}")

    ctrl = MacController(dry_run=True)
    print(f"Logical display: {ctrl.screen_size[0]}x{ctrl.screen_size[1]}")
    acc = is_accessibility_trusted()
    print(f"Accessibility permission: {'OK' if acc else 'NOT GRANTED (needed for live mouse/keys)'}")
    if not acc:
        print("  → System Settings → Privacy & Security → Accessibility → enable Terminal (or your IDE)")

    cams = discover_cameras()
    if cams:
        print("Detected cameras:")
        for c in cams:
            tag = " [external]" if c.is_external else ""
            print(f"  [{c.index}] {c.name}{tag}")
    else:
        print("No cameras reported yet (sandboxed shells cannot see cameras; run this in Terminal).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
