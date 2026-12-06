"""STATE 1 (SLEEP) and STATE 2 (PC CONTROL) logic, driven by camera 0.

Uses the MediaPipe Tasks GestureRecognizer (landmarks + canned gestures) and our own
geometric pose classifier for the custom signs (shaka, three fingers, pinch, ...).
"""
from __future__ import annotations

import time
from collections import deque
from ctypes import POINTER, cast

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pynput.keyboard import Controller, Key

import config as cfg
from common import (
    CameraStream,
    Cooldown,
    HoldTimer,
    classify_pose,
    finger_states,
    lm_array,
    pinch_ratio,
)


# ----------------------------------------------------------------------------
# Windows master volume (pycaw)
# ----------------------------------------------------------------------------
class VolumeControl:
    def __init__(self) -> None:
        self.endpoint = None
        try:
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            speakers = AudioUtilities.GetSpeakers()
            if hasattr(speakers, "EndpointVolume"):         # newer pycaw
                self.endpoint = speakers.EndpointVolume
            else:                                            # older pycaw
                iface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self.endpoint = cast(iface, POINTER(IAudioEndpointVolume))
        except Exception as exc:  # noqa: BLE001
            print(f"[volume] pycaw unavailable, pinch-volume disabled: {exc}")

    @property
    def available(self) -> bool:
        return self.endpoint is not None

    def get(self) -> float:
        try:
            return float(self.endpoint.GetMasterVolumeLevelScalar())
        except Exception:  # noqa: BLE001
            return 0.0

    def set(self, value: float) -> None:
        try:
            self.endpoint.SetMasterVolumeLevelScalar(float(min(1.0, max(0.0, value))), None)
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------
# MediaPipe GestureRecognizer wrapper
# ----------------------------------------------------------------------------
class HandGestureEngine:
    def __init__(self) -> None:
        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(cfg.GESTURE_RECOGNIZER_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=cfg.MIN_DETECT_CONF,
            min_hand_presence_confidence=cfg.MIN_PRESENCE_CONF,
            min_tracking_confidence=cfg.MIN_TRACK_CONF,
        )
        self._rec = vision.GestureRecognizer.create_from_options(options)
        self._last_ts = 0

    def process(self, bgr, aspect: float):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(self._last_ts + 1, int(time.monotonic() * 1000))
        self._last_ts = ts
        res = self._rec.recognize_for_video(image, ts)
        if not res.hand_landmarks:
            return None
        pts = lm_array(res.hand_landmarks[0], aspect)
        name = None
        if res.gestures and res.gestures[0]:
            top = res.gestures[0][0]
            if top.score >= 0.5:
                name = top.category_name
        return pts, name

    def close(self) -> None:
        try:
            self._rec.close()
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------
class PCController:
    def __init__(self, cam: CameraStream, hud, preview: bool = False) -> None:
        self.cam = cam
        self.hud = hud
        self.preview = preview
        self.engine = HandGestureEngine()
        self.kb = Controller()
        self.volume = VolumeControl()
        self.cd = Cooldown(cfg.COOLDOWN_S)
        self._seq = 0

        g = cfg.HOLD_GRACE_S
        self.wake_timers = {
            pose: HoldTimer(dur, g, cfg.WAKE_STILL_RADIUS) for pose, dur in cfg.WAKE_SIGNS.items()
        }
        self.fist_timer = HoldTimer(cfg.FIST_HOLD_S, g)
        self.toggle_timer = HoldTimer(cfg.TOGGLE_HOLD_S, g, cfg.TOGGLE_STILL_RADIUS)
        self.sleep_timer = HoldTimer(cfg.SLEEP_HOLD_S, g, cfg.TOGGLE_STILL_RADIUS)

        self.flick_buf: deque = deque()
        self.swipe_buf: deque = deque()
        self.flick_armed = True
        self.swipe_armed = True

        self.pinching = False
        self.pinch_y0 = 0.0
        self.vol0 = 0.0
        self.vol_cur = 0.0
        self.vol_last = -1.0

        self.ignore_until = 0.0

    # ------------------------------------------------------------------ lifecycle
    def _reset_all(self) -> None:
        for t in (*self.wake_timers.values(), self.fist_timer, self.toggle_timer, self.sleep_timer):
            t.reset()
        self._clear_motion()
        self.pinching = False
        self.hud.set_progress(0)

    def enter_sleep(self) -> None:
        self._seq = 0
        self._reset_all()

    def enter_pc(self) -> None:
        self._seq = 0
        self._reset_all()
        self.ignore_until = time.monotonic() + cfg.POST_TRANSITION_IGNORE_S

    def close(self) -> None:
        self.engine.close()

    # ------------------------------------------------------------------ frame helper
    def _analyze(self):
        item = self.cam.wait_frame(self._seq, timeout=0.15)
        if item is None:
            return False, None, None
        frame, self._seq, _ = item
        h, w = frame.shape[:2]
        hand = self.engine.process(frame, w / h)
        return True, hand, frame

    def _show(self, frame, hand, label: str) -> None:
        if not self.preview or frame is None:
            return
        img = frame.copy()
        h, w = img.shape[:2]
        if hand is not None:
            asp = w / h
            for p in hand[0]:
                cv2.circle(img, (int(p[0] / asp * w), int(p[1] * h)), 3, (0, 255, 0), -1)
        cv2.putText(img, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.imshow("PC control preview", img)

    # ------------------------------------------------------------------ STATE 1: SLEEP
    def step_sleep(self):
        ok, hand, frame = self._analyze()
        if not ok:
            return None
        now = time.monotonic()
        pose, pos = None, None
        if hand is not None:
            pts, name = hand
            pose = classify_pose(pts, name)
            pos = pts[0, :2]
        best, fired_any = 0.0, False
        for wake_pose, timer in self.wake_timers.items():
            fired, prog = timer.update(pose == wake_pose, now, pos)
            best = max(best, prog)
            fired_any = fired_any or fired
        self.hud.set_progress(best)
        self._show(frame, hand, f"SLEEP  pose={pose}")
        if fired_any:
            self.hud.set_progress(0)
            return cfg.STATE_PC
        return None

    # ------------------------------------------------------------------ STATE 2: PC CONTROL
    def step_pc(self):
        ok, hand, frame = self._analyze()
        if not ok:
            return None
        now = time.monotonic()

        if hand is None:
            self._no_hand(now)
            self._show(frame, None, "PC  no hand")
            return None

        pts, name = hand
        pose = classify_pose(pts, name)

        # Pinch has priority over everything else
        if self._update_pinch(pts, now):
            self._apply_volume(pts)
            self._clear_motion()
            self._update_holds(None, now, pts)
            self._show(frame, hand, "PC  PINCH -> volume")
            return None

        active_pose = pose if now >= self.ignore_until else None
        action = self._update_holds(active_pose, now, pts)
        self._show(frame, hand, f"PC  pose={pose}")

        if action == "toggle":
            return cfg.STATE_DESK
        if action == "sleep":
            return cfg.STATE_SLEEP
        if action == "fist" and self.cd.ready("fist", now):
            self._tap("space")
            self.cd.mark("fist", now)
            self.hud.flash()

        if active_pose is None:
            self._clear_motion()
            return None

        if active_pose == "point":
            self._flick(pts, now)
        else:
            self.flick_buf.clear()
        if active_pose == "two":
            self._swipe(pts, now)
        else:
            self.swipe_buf.clear()
        return None

    def peek_exit(self) -> bool:
        """Non-blocking toggle-sign check on camera 0 while in DESK KEYBOARD (optional)."""
        item = self.cam.wait_frame(self._seq, timeout=0.0)
        if item is None:
            return False
        frame, self._seq, _ = item
        h, w = frame.shape[:2]
        hand = self.engine.process(frame, w / h)
        now = time.monotonic()
        pose, pos = None, None
        if hand is not None:
            pose = classify_pose(hand[0], hand[1])
            pos = hand[0][0, :2]
        fired, prog = self.toggle_timer.update(pose in cfg.TOGGLE_POSES, now, pos)
        self.hud.set_progress(prog)
        return fired

    # ------------------------------------------------------------------ helpers
    def _no_hand(self, now: float) -> None:
        self._update_holds(None, now, None)
        self._clear_motion()
        if self.pinching:
            self._end_pinch(now)

    def _clear_motion(self) -> None:
        self.flick_buf.clear()
        self.swipe_buf.clear()

    def _update_holds(self, pose, now: float, pts):
        wrist = pts[0, :2] if pts is not None else None
        action, prog = None, 0.0
        fired, p = self.fist_timer.update(pose == "fist", now, wrist)
        prog = max(prog, p)
        if fired:
            action = "fist"
        fired, p = self.toggle_timer.update(pose in cfg.TOGGLE_POSES, now, wrist)
        prog = max(prog, p)
        if fired:
            action = "toggle"
        fired, p = self.sleep_timer.update(pose == "thumb_down", now, wrist)
        prog = max(prog, p)
        if fired:
            action = "sleep"
        self.hud.set_progress(prog)
        return action

    # -- pinch / volume
    def _update_pinch(self, pts, now: float) -> bool:
        ratio = pinch_ratio(pts)
        if not self.pinching:
            states = finger_states(pts)
            others = sum(states[k] for k in ("middle", "ring", "pinky"))
            if ratio < cfg.PINCH_ON and others >= 2 and now >= self.ignore_until:
                self.pinching = True
                self.pinch_y0 = float((pts[4][1] + pts[8][1]) / 2)
                self.vol0 = self.volume.get() if self.volume.available else 0.0
                self.vol_cur = self.vol0
                self.vol_last = -1.0
        elif ratio > cfg.PINCH_OFF:
            self._end_pinch(now)
        return self.pinching

    def _end_pinch(self, now: float) -> None:
        self.pinching = False
        self.ignore_until = now + cfg.PINCH_RELEASE_IGNORE_S
        self.hud.set_hint("")

    def _apply_volume(self, pts) -> None:
        if not self.volume.available:
            self.hud.set_hint("no audio device")
            return
        y = float((pts[4][1] + pts[8][1]) / 2)
        dy = self.pinch_y0 - y            # hand moving UP => positive => louder
        if abs(dy) < cfg.VOLUME_DEADZONE:
            dy = 0.0
        else:
            dy -= np.sign(dy) * cfg.VOLUME_DEADZONE
        target = min(1.0, max(0.0, self.vol0 + dy * cfg.VOLUME_GAIN))
        self.vol_cur += (target - self.vol_cur) * cfg.VOLUME_SMOOTH
        if abs(self.vol_cur - self.vol_last) >= 0.004:
            self.volume.set(self.vol_cur)
            self.vol_last = self.vol_cur
            self.hud.set_hint(f"VOL {int(round(self.vol_cur * 100))}%")

    # -- flick / swipe
    def _flick(self, pts, now: float) -> None:
        y = float(pts[8][1])
        buf = self.flick_buf
        buf.append((now, y))
        while buf and now - buf[0][0] > cfg.FLICK_WINDOW_S:
            buf.popleft()
        if len(buf) < 3:
            return
        recent = [(t, v) for t, v in buf if now - t <= 0.12]
        if len(recent) >= 2:
            speed = abs(recent[-1][1] - recent[0][1]) / max(recent[-1][0] - recent[0][0], 1e-3)
            if speed < cfg.FLICK_REARM_SPEED:
                self.flick_armed = True
        if not self.flick_armed or not self.cd.ready("flick", now):
            return
        t0, y0 = buf[0]
        dt = now - t0
        disp = y - y0
        if dt < 0.05:
            return
        if abs(disp) >= cfg.FLICK_MIN_DISP and abs(disp) / dt >= cfg.FLICK_MIN_SPEED:
            self._tap(cfg.FLICK_UP_KEY if disp < 0 else cfg.FLICK_DOWN_KEY)
            self.cd.mark("flick", now)
            self.flick_armed = False
            buf.clear()
            self.hud.flash()

    def _swipe(self, pts, now: float) -> None:
        x = float((pts[8][0] + pts[12][0]) / 2)
        buf = self.swipe_buf
        buf.append((now, x))
        while buf and now - buf[0][0] > cfg.SWIPE_WINDOW_S:
            buf.popleft()
        if len(buf) < 3:
            return
        recent = [(t, v) for t, v in buf if now - t <= 0.12]
        if len(recent) >= 2:
            speed = abs(recent[-1][1] - recent[0][1]) / max(recent[-1][0] - recent[0][0], 1e-3)
            if speed < cfg.SWIPE_REARM_SPEED:
                self.swipe_armed = True
        if not self.swipe_armed or not self.cd.ready("swipe", now):
            return
        t0, x0 = buf[0]
        dt = now - t0
        disp = x - x0
        if dt < 0.05:
            return
        if abs(disp) >= cfg.SWIPE_MIN_DISP and abs(disp) / dt >= cfg.SWIPE_MIN_SPEED:
            self._switch(right=disp > 0)
            self.cd.mark("swipe", now)
            self.swipe_armed = False
            buf.clear()
            self.hud.flash()

    # -- key injection
    def _tap(self, name: str) -> None:
        key = getattr(Key, name, name)
        self.kb.press(key)
        self.kb.release(key)

    def _switch(self, right: bool) -> None:
        mod = Key.alt if cfg.SWIPE_MODE == "apps" else Key.ctrl
        if right:
            with self.kb.pressed(mod):
                self.kb.press(Key.tab)
                self.kb.release(Key.tab)
        else:
            with self.kb.pressed(mod, Key.shift):
                self.kb.press(Key.tab)
                self.kb.release(Key.tab)
