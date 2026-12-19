#!/usr/bin/env python3
"""Global macOS hotkey launcher for HandControl CV Mode (default: Command + A).

Requires Accessibility permission for the app running this script.
Press Command + A anywhere on macOS to open Computer Vision Mode.
(Use --shift for Command+Shift+A or --option for Command+Option+A if you want
to keep the default Cmd+A Select All shortcut untouched.)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from AppKit import (
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSEvent,
    NSEventMaskKeyDown,
    NSEventModifierFlagCommand,
    NSEventModifierFlagOption,
    NSEventModifierFlagShift,
)

PROJECT_DIR = Path(__file__).resolve().parent
RUN_SCRIPT = PROJECT_DIR / "run.py"

# macOS virtual key code for 'A'
VK_A = 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Global hotkey launcher for CV Mode")
    parser.add_argument("--shift", action="store_true", help="Require Shift (Cmd+Shift+A)")
    parser.add_argument("--option", action="store_true", help="Require Option (Cmd+Option+A)")
    parser.add_argument("--external", action="store_true", help="Launch CV mode preferring external camera")
    args = parser.parse_args(argv)

    required_mods = NSEventModifierFlagCommand
    combo_parts = ["Cmd"]
    if args.shift:
        required_mods |= NSEventModifierFlagShift
        combo_parts.append("Shift")
    if args.option:
        required_mods |= NSEventModifierFlagOption
        combo_parts.append("Option")
    combo_parts.append("A")
    combo_label = "+".join(combo_parts)

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    state: dict = {"proc": None, "last_trigger": 0.0}

    def on_key_event(event) -> None:
        if event.keyCode() != VK_A:
            return
        flags = event.modifierFlags()
        # Mask to Cmd / Shift / Option only
        mask = NSEventModifierFlagCommand | NSEventModifierFlagShift | NSEventModifierFlagOption
        if (flags & mask) != required_mods:
            return

        now = time.monotonic()
        if now - state["last_trigger"] < 1.0:
            return
        state["last_trigger"] = now

        proc = state["proc"]
        if proc is not None and proc.poll() is None:
            print(f"[{combo_label}] CV Mode is already running.")
            return

        cmd = [sys.executable, str(RUN_SCRIPT)]
        if args.external:
            cmd.append("--external")
        print(f"[{combo_label}] Launching Computer Vision Mode...")
        state["proc"] = subprocess.Popen(cmd, cwd=str(PROJECT_DIR))

    monitor = NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(
        NSEventMaskKeyDown, on_key_event
    )
    if monitor is None:
        print("Failed to register global hotkey monitor. Check Accessibility permission.")
        return 1

    print(f"Hotkey launcher active! Press [{combo_label}] anywhere on macOS to open CV Mode.")
    print("Note: Give a Thumbs Up inside CV Mode to close it. Press Ctrl+C here to stop launcher.")

    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        NSEvent.removeMonitor_(monitor)
        proc = state["proc"]
        if proc is not None and proc.poll() is None:
            proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
