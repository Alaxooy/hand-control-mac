# HandControl macOS — Gesture CV Mode

Simple, fast, **no-pointer** Computer Vision mode for **MacBook Pro (M1 Pro)** supporting both the **built-in FaceTime HD Camera** and your **Sony ZV-E10**.

Press **`Command + A`** anywhere on macOS to open Computer Vision Mode!

---

## The 4 Gestures

| Hand Sign | Action |
| --- | --- |
| **Index finger up only** *(hold ~0.55s)* | **Screenshot** saved to `~/Desktop/HandControl_<timestamp>.png` |
| **Index + Middle finger up (Peace)** *(hold ~0.55s)* | **Open YouTube** in your default browser |
| **Thumb + Index distance** *(pinch close ↔ open wide)* | **Reduce / Increase Brightness** natively via M1 Pro `DisplayServices` |
| **Thumbs Up** *(hold ~0.70s)* | **Close CV Mode** cleanly |

---

## Run It

```bash
cd /Users/apple/.gemini/antigravity/scratch/hand-control-mac

# 1. Start the Command + A global hotkey launcher (keep running in background)
/opt/homebrew/bin/python3.11 hotkey_launcher.py

# Tip: if you want to keep Cmd+A for Select All, use Cmd+Shift+A or Cmd+Option+A:
/opt/homebrew/bin/python3.11 hotkey_launcher.py --shift
/opt/homebrew/bin/python3.11 hotkey_launcher.py --option

# Or launch CV Mode directly:
/opt/homebrew/bin/python3.11 run.py
# Prefer Sony ZV-E10 / external camera:
/opt/homebrew/bin/python3.11 run.py --external
```

### Window Shortcuts
- `C` — Switch between FaceTime HD and Sony ZV-E10
- `H` — Show/hide the gesture legend
- `X` — Instant screenshot
- `D` — Toggle dry-run preview
- `Q` / `Esc` — Quit

### Note on `Command + A`
Because `Command + A` is macOS's normal **Select All** shortcut, the launcher listens globally and opens CV Mode whenever you press `Cmd+A` (it does not block Select All inside apps since `NSEvent` global monitor is passive). If that ever feels annoying while typing/editing, stop it and pass `--shift` (`Cmd+Shift+A`) or `--option` (`Cmd+Option+A`).

---

## Unit Tests

```bash
/opt/homebrew/bin/python3.11 -m unittest discover -s tests -v
```
