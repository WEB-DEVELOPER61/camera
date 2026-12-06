"""List which camera indices (0, 1, 2) work, so you can tell the laptop cam from the external one.

Usage:
    python camera_test.py              # probe + live preview of each working camera
    python camera_test.py --no-preview # just print the probe results
In the preview window: press N for next camera, Q to quit.
"""
from __future__ import annotations

import argparse
import time

import cv2

import config as cfg

INDICES = (0, 1, 2)


def probe(index: int):
    backend = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}.get(cfg.CAM_BACKEND, cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    if cfg.USE_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    frame = None
    for _ in range(8):                      # let auto-exposure settle
        ok, frame = cap.read()
        if not ok:
            frame = None
    if frame is None:
        cap.release()
        return None
    n, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < 1.0:
        ok, _ = cap.read()
        n += int(ok)
    fps = n / (time.monotonic() - t0)
    h, w = frame.shape[:2]
    info = {"index": index, "width": w, "height": h, "fps": fps, "brightness": float(frame.mean())}
    cap.release()
    return info


def preview(index: int) -> bool:
    """Return True to continue to the next camera, False to quit."""
    backend = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}.get(cfg.CAM_BACKEND, cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return True
    win = f"Camera index {index}"
    result = True
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.putText(frame, f"index {index}  |  N = next, Q = quit", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("n"), ord("N")):
            break
        if key in (ord("q"), ord("Q"), 27):
            result = False
            break
    cap.release()
    cv2.destroyWindow(win)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()

    found = []
    for i in INDICES:
        info = probe(i)
        if info is None:
            print(f"index {i}: not available")
        else:
            found.append(i)
            print(f"index {i}: OK  {info['width']}x{info['height']}  ~{info['fps']:.0f} FPS  "
                  f"avg brightness {info['brightness']:.0f}")
    if not found:
        print("\nNo cameras found. Close other apps that use the camera and check Windows privacy settings.")
        return
    print("\nCurrent config.py:  LAPTOP_CAM_INDEX =", cfg.LAPTOP_CAM_INDEX, " DESK_CAM_INDEX =", cfg.DESK_CAM_INDEX)
    if args.no_preview:
        return
    print("Opening previews. Wave at each camera to see which one it is.")
    for i in found:
        if not preview(i):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
