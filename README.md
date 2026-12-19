# HandControl macOS — Gesture CV Mode

Simple, fast, **no-pointer** Computer Vision mode for **MacBook Pro (M1 Pro)** supporting both the **built-in FaceTime HD Camera**.

Press **`Command + A`** anywhere on macOS to open Computer Vision Mode!

---

### The 4 Gestures

| Hand Sign | Action |
| --- | --- |
| **Index finger up only** *(hold ~0.55s)* | **Screenshot** saved to `~/Desktop/HandControl_<timestamp>.png` |
| **Index + Middle finger up (Peace)** *(hold ~0.55s)* | **Open YouTube** in your default browser |
| **Thumb + Index distance** *(pinch close ↔ open wide)* | **Reduce / Increase Brightness** natively via M1 Pro `DisplayServices` |
| **Thumbs Up** *(hold ~0.70s)* | **Close CV Mode** cleanly |

---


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
