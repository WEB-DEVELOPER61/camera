"""Shared helpers: model download, threaded low-latency camera, hand-pose geometry, timers."""
from __future__ import annotations

import threading
import time
import urllib.request

import cv2
import numpy as np

import config as cfg


# ----------------------------------------------------------------------------
# Model download
# ----------------------------------------------------------------------------
def ensure_models() -> None:
    """Download the MediaPipe .task files on first run."""
    cfg.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for url, path in (
        (cfg.GESTURE_RECOGNIZER_URL, cfg.GESTURE_RECOGNIZER_PATH),
        (cfg.HAND_LANDMARKER_URL, cfg.HAND_LANDMARKER_PATH),
    ):
        if path.exists() and path.stat().st_size > 100_000:
            continue
        print(f"[models] downloading {path.name} ...")
        tmp = path.with_suffix(".tmp")
        last = {"pct": -10}

        def hook(blocks, block_size, total, _last=last):
            if total > 0:
                pct = int(blocks * block_size * 100 / total)
                if pct >= _last["pct"] + 10:
                    _last["pct"] = pct
                    print(f"[models]   {min(pct, 100)}%")

        try:
            urllib.request.urlretrieve(url, tmp, hook)
            tmp.replace(path)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Could not download {url}\n  ({exc})\n"
                f"Download it manually and save it as: {path}"
            ) from exc


# ----------------------------------------------------------------------------
# Threaded camera that always hands out the NEWEST frame (no buffer lag)
# ----------------------------------------------------------------------------
class CameraStream:
    def __init__(self, index: int, size: tuple[int, int], fps: float, name: str = "cam", flip: bool = False):
        self.index = index
        self.size = size
        self.name = name
        self.flip = flip
        self._target_fps = float(fps)
        self._default_fps = float(fps)
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._ts = 0.0
        self._running = False
        self._next_retrieve = 0.0

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        backend = {"DSHOW": cv2.CAP_DSHOW, "MSMF": cv2.CAP_MSMF}.get(cfg.CAM_BACKEND, cv2.CAP_ANY)
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Camera index {self.index} ({self.name}) could not be opened. "
                f"Run camera_test.py and fix the indices in config.py."
            )
        if cfg.USE_MJPG:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._seq = 0
        self._frame = None
        self._target_fps = self._default_fps
        self._next_retrieve = 0.0
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"{self.name}-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._thread = None
        with self._cond:
            self._frame = None
            self._cond.notify_all()

    def set_fps(self, fps: float) -> None:
        self._target_fps = max(1.0, float(fps))

    def _loop(self) -> None:
        fails = 0
        cap = self._cap
        while self._running and cap is not None:
            if not cap.grab():          # grab is cheap: it just drains the driver buffer
                fails += 1
                if fails > 200:
                    print(f"[{self.name}] camera stopped delivering frames")
                    break
                time.sleep(0.01)
                continue
            fails = 0
            now = time.monotonic()
            if self._target_fps < 25 and now < self._next_retrieve:
                continue                # low-rate mode: skip the expensive decode
            self._next_retrieve = now + 1.0 / self._target_fps - 0.015
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            if self.flip:
                frame = cv2.flip(frame, 1)
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._ts = now
                self._cond.notify_all()

    def wait_frame(self, last_seq: int, timeout: float = 0.1):
        """Return (frame, seq, timestamp) if a frame newer than last_seq exists, else None."""
        with self._cond:
            if self._seq == last_seq and timeout > 0:
                self._cond.wait(timeout)
            if self._seq == last_seq or self._frame is None:
                return None
            return self._frame, self._seq, self._ts


# ----------------------------------------------------------------------------
# Hand geometry
# ----------------------------------------------------------------------------
FINGERS = {"index": (8, 6), "middle": (12, 10), "ring": (16, 14), "pinky": (20, 18)}  # (tip, pip)

_REC_MAP = {
    "Open_Palm": "open",
    "Closed_Fist": "fist",
    "Thumb_Down": "thumb_down",
    "Victory": "two",
    "Pointing_Up": "point",
}


def lm_array(landmarks, aspect: float = 1.0) -> np.ndarray:
    """MediaPipe landmarks -> (21,3) array. x is scaled by aspect so x/y distances are comparable."""
    arr = np.empty((21, 3), np.float32)
    for i, p in enumerate(landmarks):
        arr[i] = (p.x * aspect, p.y, p.z)
    return arr


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def palm_size(pts: np.ndarray) -> float:
    return max(dist(pts[0], pts[9]), 1e-6)


def finger_states(pts: np.ndarray) -> dict:
    wrist = pts[0]
    return {
        name: dist(pts[tip], wrist) > dist(pts[pip], wrist) * cfg.FINGER_EXT_RATIO
        for name, (tip, pip) in FINGERS.items()
    }


def thumb_extended(pts: np.ndarray) -> bool:
    return dist(pts[4], pts[5]) / palm_size(pts) > cfg.THUMB_EXT_RATIO


def pinch_ratio(pts: np.ndarray) -> float:
    return dist(pts[4], pts[8]) / palm_size(pts)


def classify_pose(pts: np.ndarray, rec_name: str | None = None) -> str:
    """Return one of: fist, thumb_up, thumb_down, point, two, three, open, shaka, other."""
    s = finger_states(pts)
    thumb = thumb_extended(pts)
    pat = (s["index"], s["middle"], s["ring"], s["pinky"])
    palm = palm_size(pts)

    if pat == (False, False, False, False):
        if rec_name == "Thumb_Down":
            return "thumb_down"
        if rec_name == "Closed_Fist":
            return "fist"
        if thumb:
            if pts[4][1] - pts[2][1] > cfg.THUMB_DOWN_MARGIN * palm:
                return "thumb_down"
            return "thumb_up"
        return "fist"
    if pat == (True, False, False, False):
        return "point"
    if pat == (True, True, False, False):
        return "two"
    if pat == (True, True, True, False):
        return "three"
    if pat == (True, True, True, True):
        return "open"
    if pat == (False, False, False, True) and thumb:
        return "shaka"
    return _REC_MAP.get(rec_name or "", "other")


# ----------------------------------------------------------------------------
# Timers
# ----------------------------------------------------------------------------
class HoldTimer:
    """Fires once after a pose has been held for `duration` seconds.

    * `grace` lets the pose flicker briefly without resetting the hold.
    * `still_radius` restarts the hold if the hand drifts too far.
    * After firing, the pose must be released for > grace before it can fire again.
    """

    def __init__(self, duration: float, grace: float = 0.2, still_radius: float | None = None):
        self.duration = duration
        self.grace = grace
        self.still_radius = still_radius
        self.reset()

    def reset(self) -> None:
        self.start = None
        self.anchor = None
        self.last_active = 0.0
        self.done = False
        self._prog = 0.0

    def update(self, active: bool, now: float, pos=None):
        if active:
            self.last_active = now
            if self.done:
                return False, 0.0
            if self.start is None:
                self.start = now
                self.anchor = None if pos is None else np.asarray(pos, float)
            elif self.still_radius is not None and pos is not None and self.anchor is not None:
                if np.linalg.norm(np.asarray(pos, float) - self.anchor) > self.still_radius:
                    self.start = now
                    self.anchor = np.asarray(pos, float)
            self._prog = (now - self.start) / self.duration
            if self._prog >= 1.0:
                self.done = True
                self._prog = 0.0
                return True, 0.0
            return False, self._prog
        if self.start is not None and now - self.last_active > self.grace:
            self.reset()
            return False, 0.0
        return False, self._prog if self.start is not None and not self.done else 0.0


class Cooldown:
    def __init__(self, seconds: float = cfg.COOLDOWN_S):
        self.seconds = seconds
        self._last: dict[str, float] = {}

    def ready(self, name: str, now: float) -> bool:
        return now - self._last.get(name, -1e9) >= self.seconds

    def mark(self, name: str, now: float) -> None:
        self._last[name] = now


# ----------------------------------------------------------------------------
# Audio feedback
# ----------------------------------------------------------------------------
def beep_async(freq: int = 1200, ms: int = 120) -> None:
    try:
        import winsound
    except ImportError:
        return
    threading.Thread(target=winsound.Beep, args=(int(freq), int(ms)), daemon=True).start()
