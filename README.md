# Hand-sign PC controller (Windows 11, dual camera)

## Install
```
pip install opencv-python mediapipe numpy pynput pycaw comtypes
```
Python 3.10-3.12 recommended. tkinter ships with the python.org installer.
The two MediaPipe `.task` models download automatically into `models/` on first run.

## Run
```
python camera_test.py     # confirm which index is the laptop cam / external cam, edit config.py
python main.py            # --preview for debug windows, --start-state pc to skip the wake sign
```
Quit: **Ctrl+Shift+Q**. Recalibrate desk: **Ctrl+Shift+C** or `--recalibrate`.

## Gestures
| State | Sign | Action |
|---|---|---|
| SLEEP | Open palm held still 1.5 s (or Peace/Victory 1.2 s) | -> PC CONTROL |
| PC | Index pointing, quick flick UP / DOWN | Down / Up arrow |
| PC | Closed fist held 0.5 s | Space |
| PC | Pinch (thumb+index, other fingers open) and move hand up/down | Master volume |
| PC | Index+middle up, swipe LEFT / RIGHT | Ctrl+Shift+Tab / Ctrl+Tab (`SWIPE_MODE="apps"` = Alt+Tab) |
| PC | Shaka (thumb+pinky) or 3 fingers up, held 1 s | -> DESK KEYBOARD |
| PC | Thumbs down held 1.5 s | -> SLEEP |
| DESK | Tap fingers on the desk | Types on the focused app |
| DESK | Open palm flat and still 1.5 s (or Shaka 1 s) | -> PC CONTROL |

## Desk calibration
On first entry a window shows camera 1. Click the typing-zone corners in order **top-left, top-right,
bottom-right, bottom-left**, check the warped keyboard preview, press Enter. Saved to `desk_calibration.json`.
After calibration click your target app once so it has keyboard focus.

## Tuning
Everything is in `config.py`. Most useful: `TAP_VEL_DOWN`, `TAP_STOP_VEL`, `TAP_Z_SIGN`, `FLICK_MIN_SPEED`,
`SWIPE_MIN_DISP`, `PINCH_ON/OFF`, `COOLDOWN_S`.
