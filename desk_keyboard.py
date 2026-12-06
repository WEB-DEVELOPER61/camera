"""STATE 3 (DESK KEYBOARD): calibration, homography to a virtual QWERTY grid, tap detection, typing.

Pipeline per frame (camera 1 only):
  HandLandmarker -> fingertip landmarks -> EMA smoothing -> tap state machine
  -> perspectiveTransform of the tap point through the calibrated homography
  -> key lookup in the virtual QWERTY grid -> pynput keystroke to the focused window.
"""
from __future__ import annotations

import json
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pynput.keyboard import Controller, Key

import config as cfg
from common import CameraStream, HoldTimer, beep_async, classify_pose, lm_array

IDLE, ARMED, LOCKED = 0, 1, 2


# ----------------------------------------------------------------------------
# Virtual QWERTY grid in the warped (top-down) coordinate system
# ----------------------------------------------------------------------------
class VirtualKeyboard:
    def __init__(self, width: int, height: int) -> None:
        self.w, self.h = width, height
        total_units = max(off + sum(wid for _, wid in keys) for off, keys in cfg.QWERTY_LAYOUT)
        unit = width / total_units
        row_h = height / len(cfg.QWERTY_LAYOUT)
        self.keys: list[tuple[str, float, float, float, float]] = []
        for r, (off, keys) in enumerate(cfg.QWERTY_LAYOUT):
            x = off * unit
            for label, wid in keys:
                self.keys.append((label, x, r * row_h, x + wid * unit, (r + 1) * row_h))
                x += wid * unit

    def hit(self, x: float, y: float):
        for label, x0, y0, x1, y1 in self.keys:
            if x0 <= x < x1 and y0 <= y < y1:
                return label
        return None

    def draw(self, img, highlight: str | None = None) -> None:
        for label, x0, y0, x1, y1 in self.keys:
            p0, p1 = (int(x0) + 1, int(y0) + 1), (int(x1) - 1, int(y1) - 1)
            if label == highlight:
                cv2.rectangle(img, p0, p1, (0, 200, 255), -1)
            cv2.rectangle(img, p0, p1, (255, 255, 255), 1)
            scale = 0.8 if len(label) == 1 else 0.55
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            cv2.putText(img, label, (int((x0 + x1) / 2 - tw / 2), int((y0 + y1) / 2 + th / 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Per-finger tracking
# ----------------------------------------------------------------------------
class FingerTracker:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.x = self.y = self.z = None
        self.vy = 0.0
        self.vz = 0.0
        self.vrel = 0.0
        self.t = None
        self.state = IDLE
        self.armed_t = 0.0
        self.armed_y0 = 0.0
        self.z_armed = False
        self.peak = 0.0
        self.stop_frames = 0
        self.tap_x = 0.0
        self.tap_y = 0.0
        self.lock_t = 0.0

    def update(self, x: float, y: float, z: float, now: float) -> None:
        if self.x is None:
            self.x, self.y, self.z, self.t = x, y, z, now
            return
        dt = max(now - self.t, 1e-3)
        a = cfg.EMA_ALPHA
        nx = a * x + (1 - a) * self.x
        ny = a * y + (1 - a) * self.y
        nz = a * z + (1 - a) * self.z
        b = cfg.VEL_ALPHA
        self.vy = b * ((ny - self.y) / dt) + (1 - b) * self.vy
        self.vz = b * ((nz - self.z) / dt) + (1 - b) * self.vz
        self.x, self.y, self.z, self.t = nx, ny, nz, now


def _new_slot() -> dict:
    return {
        "t": None,
        "wrist": None,
        "block": 0.0,
        "wrist_tr": FingerTracker(),
        "trackers": {tip: FingerTracker() for tip in cfg.TYPING_TIPS},
    }


class DeskKeyboard:
    def __init__(self, cam: CameraStream, hud, should_stop, preview: bool = False) -> None:
        self.cam = cam
        self.hud = hud
        self.should_stop = should_stop
        self.preview = preview or cfg.DESK_PREVIEW
        self.kb = Controller()
        self.vk = VirtualKeyboard(*cfg.DESK_WARP_SIZE)
        self.landmarker = None
        self.M = None
        self.quad = None
        self.active = False
        self._force_cal = False
        self._seq = 0
        self._last_ts = 0
        self.slots = [_new_slot(), _new_slot()]
        self.exit_open = HoldTimer(cfg.DESK_EXIT_HOLD_S, cfg.HOLD_GRACE_S, cfg.DESK_EXIT_STILL_RADIUS)
        self.exit_shaka = HoldTimer(cfg.TOGGLE_HOLD_S, cfg.HOLD_GRACE_S, cfg.TOGGLE_STILL_RADIUS)
        self._hint_until = 0.0
        self._last_label = None

    # ------------------------------------------------------------------ lifecycle
    def request_recalibration(self) -> None:
        self._force_cal = True

    def enter(self) -> bool:
        """Open the typing session. Returns False if calibration was cancelled / failed."""
        self._seq = 0
        item = None
        deadline = time.monotonic() + 6
        while item is None and time.monotonic() < deadline and not self.should_stop():
            item = self.cam.wait_frame(0, timeout=0.2)
        if item is None:
            print("[desk] camera 1 delivered no frames")
            return False
        h, w = item[0].shape[:2]

        quad = None if self._force_cal else self._load_calibration(w, h)
        if quad is None:
            if not self.calibrate():
                return False
        else:
            self._set_quad(quad)

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(cfg.HAND_LANDMARKER_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=cfg.MIN_DETECT_CONF,
            min_hand_presence_confidence=cfg.MIN_PRESENCE_CONF,
            min_tracking_confidence=cfg.MIN_TRACK_CONF,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = 0
        self._seq = 0
        self.slots = [_new_slot(), _new_slot()]
        self.exit_open.reset()
        self.exit_shaka.reset()
        self.active = True
        return True

    def exit(self) -> None:
        self.active = False
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:  # noqa: BLE001
                pass
            self.landmarker = None
        if self.preview:
            try:
                cv2.destroyWindow("Desk keyboard (virtual)")
            except cv2.error:
                pass
        self.hud.set_progress(0)

    # ------------------------------------------------------------------ calibration
    def _load_calibration(self, w: int, h: int):
        try:
            data = json.loads(cfg.CALIBRATION_FILE.read_text())
            pts = np.array(data["points"], np.float32)
            fw, fh = data["frame_size"]
            if pts.shape != (4, 2):
                return None
            pts[:, 0] *= w / fw
            pts[:, 1] *= h / fh
            return pts
        except Exception:  # noqa: BLE001
            return None

    def _set_quad(self, quad: np.ndarray) -> None:
        W, H = cfg.DESK_WARP_SIZE
        self.quad = np.asarray(quad, np.float32)
        dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        self.M = cv2.getPerspectiveTransform(self.quad, dst)

    def calibrate(self) -> bool:
        """Click 4 corners of the typing zone: TOP-LEFT, TOP-RIGHT, BOTTOM-RIGHT, BOTTOM-LEFT."""
        win, prev = "Desk calibration", "Keyboard preview"
        pts: list[tuple[int, int]] = []

        def on_mouse(event, x, y, flags, param):  # noqa: ANN001
            if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
                pts.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN and pts:
                pts.pop()

        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, on_mouse)
        self.hud.set_hint("click 4 desk corners")
        beep_async(900, 80)
        print("[desk] Calibration: click TL, TR, BR, BL corners of your typing zone.")
        print("       Enter/Space = save, R = reset, right-click = undo, Esc/Q = cancel.")

        seq, last, ok_result, msg = 0, None, False, ""
        labels = ["1 TOP-LEFT", "2 TOP-RIGHT", "3 BOTTOM-RIGHT", "4 BOTTOM-LEFT"]
        W, H = cfg.DESK_WARP_SIZE
        while not self.should_stop():
            item = self.cam.wait_frame(seq, timeout=0.05)
            if item is not None:
                last, seq, _ = item
            if last is None:
                cv2.waitKey(30)
                continue
            disp = last.copy()
            h, w = disp.shape[:2]
            for i, p in enumerate(pts):
                cv2.circle(disp, p, 6, (0, 255, 255), -1)
                cv2.putText(disp, labels[i], (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
            if len(pts) > 1:
                cv2.polylines(disp, [np.array(pts, np.int32)], len(pts) == 4, (0, 255, 0), 2)
            if len(pts) < 4:
                text = f"Click corner {labels[len(pts)]}"
            else:
                text = "Looks right? Enter = save   R = redo"
            cv2.putText(disp, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            if msg:
                cv2.putText(disp, msg, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if len(pts) == 4:
                quad = np.float32(pts)
                dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
                M = cv2.getPerspectiveTransform(quad, dst)
                warped = cv2.warpPerspective(last, M, (W, H))
                self.vk.draw(warped)
                cv2.imshow(prev, warped)
            cv2.imshow(win, disp)

            key = cv2.waitKey(1) & 0xFF
            if key in (13, 32) and len(pts) == 4:
                quad = np.float32(pts)
                if not cv2.isContourConvex(quad.reshape(-1, 1, 2)) or cv2.contourArea(quad) < 0.02 * w * h:
                    msg = "Corners must go TL > TR > BR > BL and form a big convex shape"
                    pts.clear()
                    cv2.destroyWindow(prev)
                    continue
                cfg.CALIBRATION_FILE.write_text(json.dumps(
                    {"frame_size": [w, h], "points": [[float(x), float(y)] for x, y in pts]}, indent=2))
                self._set_quad(quad)
                self._force_cal = False
                ok_result = True
                print(f"[desk] calibration saved to {cfg.CALIBRATION_FILE.name}")
                break
            if key in (ord("r"), ord("R")):
                pts.clear()
                msg = ""
                try:
                    cv2.destroyWindow(prev)
                except cv2.error:
                    pass
            if key in (27, ord("q"), ord("Q")):
                break

        for name in (win, prev):
            try:
                cv2.destroyWindow(name)
            except cv2.error:
                pass
        cv2.waitKey(1)
        if ok_result:
            beep_async(1400, 120)
            self.hud.set_hint("click your target app")
            self._hint_until = time.monotonic() + 3.0
        else:
            self.hud.set_hint("")
        return ok_result

    # ------------------------------------------------------------------ main step
    def step(self):
        if self._force_cal and self.active:
            self.calibrate()
            self.slots = [_new_slot(), _new_slot()]
            return None

        item = self.cam.wait_frame(self._seq, timeout=0.1)
        if item is None:
            return None
        frame, self._seq, _ = item
        h, w = frame.shape[:2]
        aspect = w / h

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(self._last_ts + 1, int(time.monotonic() * 1000))
        self._last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        now = time.monotonic()

        hands = []
        for lm in result.hand_landmarks:
            pts = lm_array(lm, aspect)
            hands.append({"pts": pts, "wrist": pts[0, :2].copy()})

        assignment = self._assign_slots(hands, now)
        candidates: dict[int, list] = {}
        tips_px: list[tuple[float, float]] = []

        for i, s in assignment.items():
            slot = self.slots[s]
            pts = hands[i]["pts"]
            slot["t"] = now
            slot["wrist"] = hands[i]["wrist"]
            wtr = slot["wrist_tr"]
            wtr.update(pts[0][0], pts[0][1], pts[0][2], now)
            for tip, tr in slot["trackers"].items():
                tr.update(pts[tip][0], pts[tip][1], pts[tip][2], now)
                tr.vrel = tr.vy - cfg.TAP_WRIST_COMP * wtr.vy
                if self.preview and tr.x is not None:
                    tips_px.append((tr.x / aspect * w, tr.y * h))
                peak = self._tap_logic(tr, now, now < slot["block"])
                if peak is not None:
                    candidates.setdefault(s, []).append((peak, tip, tr))

        # drop trackers of hands that disappeared
        for s, slot in enumerate(self.slots):
            if s not in assignment.values() and slot["t"] is not None and now - slot["t"] > cfg.HAND_LOST_S:
                self.slots[s] = _new_slot()

        # fire at most one tap per hand per frame (the strongest one) -> kills finger cross-talk
        label_fired = None
        for s, cands in candidates.items():
            cands.sort(key=lambda c: -c[0])
            _, _, tr = cands[0]
            slot = self.slots[s]
            for other in slot["trackers"].values():
                if other is not tr and other.state == ARMED:
                    other.state = IDLE
            slot["block"] = now + cfg.CROSSTALK_S
            tr.state = LOCKED
            tr.tap_x, tr.tap_y, tr.lock_t = tr.x, tr.y, now
            label = self._key_at(tr.x / aspect * w, tr.y * h)
            if label:
                self._press(label)
                label_fired = label

        self._update_hint(now)
        if self._exit_requested(hands, now):
            return cfg.STATE_PC

        if self.preview:
            self._draw_preview(frame, tips_px, label_fired)
        return None

    # ------------------------------------------------------------------ tap state machine
    def _tap_logic(self, tr: FingerTracker, now: float, hand_blocked: bool):
        """Return the tap's peak speed when a tap should fire this frame, else None."""
        if tr.x is None:
            return None

        if tr.state == LOCKED:
            lifted = tr.y < tr.tap_y - cfg.TAP_RELEASE_RISE
            moved = abs(tr.x - tr.tap_x) > cfg.TAP_RELEASE_MOVE
            if now - tr.lock_t > cfg.TAP_MIN_LOCK_S and (lifted or moved):
                tr.state = IDLE
            return None

        if tr.state == IDLE:
            if hand_blocked:
                return None
            down = tr.vrel > cfg.TAP_VEL_DOWN
            zdown = cfg.TAP_USE_Z and tr.vz * cfg.TAP_Z_SIGN > cfg.TAP_Z_VEL
            if down or zdown:
                tr.state = ARMED
                tr.armed_t = now
                tr.armed_y0 = tr.y
                tr.z_armed = zdown and not down
                tr.peak = max(tr.vrel, 0.0)
                tr.stop_frames = 0
            return None

        # ARMED: wait for the finger to stop (contact with the desk)
        tr.peak = max(tr.peak, tr.vrel)
        if now - tr.armed_t > cfg.TAP_WINDOW_S or hand_blocked:
            tr.state = IDLE
            return None
        if tr.z_armed:
            stopped = abs(tr.vz) < cfg.TAP_Z_STOP_VEL and tr.vrel < cfg.TAP_STOP_VEL
        else:
            stopped = tr.vrel < cfg.TAP_STOP_VEL
        tr.stop_frames = tr.stop_frames + 1 if stopped else 0
        if tr.stop_frames >= cfg.TAP_STOP_FRAMES:
            travelled = tr.y - tr.armed_y0
            if tr.z_armed or travelled >= cfg.TAP_MIN_TRAVEL:
                return tr.peak
            tr.state = IDLE
        return None

    # ------------------------------------------------------------------ hand slots
    def _assign_slots(self, hands: list, now: float) -> dict:
        assignment: dict[int, int] = {}
        taken: set[int] = set()
        for i in sorted(range(len(hands)), key=lambda k: hands[k]["wrist"][0]):
            wrist = hands[i]["wrist"]
            best, best_d = None, 1e9
            for s in (0, 1):
                slot = self.slots[s]
                if s in taken or slot["t"] is None or now - slot["t"] > cfg.HAND_LOST_S:
                    continue
                d = float(np.hypot(*(wrist - slot["wrist"])))
                if d < best_d and d < 0.35:
                    best, best_d = s, d
            if best is None:
                for s in (0, 1):
                    slot = self.slots[s]
                    if s not in taken and (slot["t"] is None or now - slot["t"] > cfg.HAND_LOST_S):
                        best = s
                        break
            if best is None:
                continue
            taken.add(best)
            assignment[i] = best
        return assignment

    # ------------------------------------------------------------------ mapping + typing
    def _key_at(self, px: float, py: float):
        p = cv2.perspectiveTransform(np.array([[[px, py]]], np.float32), self.M)[0, 0]
        return self.vk.hit(float(p[0]), float(p[1]))

    def _press(self, label: str) -> None:
        special = cfg.SPECIAL_KEYS.get(label)
        key = getattr(Key, special) if special else label.lower()
        self.kb.press(key)
        self.kb.release(key)
        self._last_label = label
        self.hud.set_hint(label)
        self.hud.flash()
        self._hint_until = time.monotonic() + 0.6

    def _update_hint(self, now: float) -> None:
        if self._hint_until and now > self._hint_until:
            self._hint_until = 0.0
            self.hud.set_hint("")

    # ------------------------------------------------------------------ leaving the mode
    def _exit_requested(self, hands: list, now: float) -> bool:
        poses = [classify_pose(h["pts"]) for h in hands]
        open_idx = [i for i, p in enumerate(poses) if p == "open"]
        fired_open, prog_open = self.exit_open.update(
            bool(open_idx), now, hands[open_idx[0]]["wrist"] if open_idx else None)
        prog = prog_open
        fired_shaka = False
        if cfg.DESK_EXIT_ALSO_TOGGLE:
            sh_idx = [i for i, p in enumerate(poses) if p == "shaka"]
            fired_shaka, prog_sh = self.exit_shaka.update(
                bool(sh_idx), now, hands[sh_idx[0]]["wrist"] if sh_idx else None)
            prog = max(prog, prog_sh)
        self.hud.set_progress(prog)
        return fired_open or fired_shaka

    # ------------------------------------------------------------------ debug preview
    def _draw_preview(self, frame, tips_px: list, highlight) -> None:
        W, H = cfg.DESK_WARP_SIZE
        warped = cv2.warpPerspective(frame, self.M, (W, H))
        self.vk.draw(warped, highlight)
        if tips_px:
            mapped = cv2.perspectiveTransform(np.array([tips_px], np.float32), self.M)[0]
            for x, y in mapped:
                cv2.circle(warped, (int(x), int(y)), 8, (0, 255, 0), -1)
        cv2.imshow("Desk keyboard (virtual)", warped)
