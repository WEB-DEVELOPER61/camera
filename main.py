"""Hand-sign PC controller: 3-state machine (SLEEP -> PC CONTROL <-> DESK KEYBOARD).

Run:   python main.py
Exit:  Ctrl+Shift+Q  (or Ctrl+C in the console)
Recalibrate desk zone: Ctrl+Shift+C  (or start with --recalibrate)
"""
from __future__ import annotations

import argparse
import ctypes
import threading
import time
import traceback

import cv2
from pynput import keyboard

import config as cfg
from common import CameraStream, beep_async, ensure_models
from desk_keyboard import DeskKeyboard
from hud import Hud
from pc_controller import PCController


class App:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stop_evt = threading.Event()
        self.hud = Hud()
        self.cam0 = CameraStream(cfg.LAPTOP_CAM_INDEX, cfg.LAPTOP_CAM_RES, cfg.SLEEP_FPS,
                                 name="laptop-cam", flip=cfg.FLIP_LAPTOP_CAM)
        self.cam1 = CameraStream(cfg.DESK_CAM_INDEX, cfg.DESK_CAM_RES, cfg.DESK_FPS,
                                 name="desk-cam", flip=cfg.FLIP_DESK_CAM)
        self.pc: PCController | None = None
        self.desk: DeskKeyboard | None = None
        self.state = cfg.STATE_SLEEP
        self.hotkeys: keyboard.GlobalHotKeys | None = None

    # ------------------------------------------------------------------ setup / teardown
    def setup(self) -> None:
        ensure_models()
        self.hud.start()
        self.pc = PCController(self.cam0, self.hud, preview=self.args.preview)
        self.desk = DeskKeyboard(self.cam1, self.hud, self.stop_evt.is_set, preview=self.args.preview)
        if self.args.recalibrate:
            self.desk.request_recalibration()
        self.hotkeys = keyboard.GlobalHotKeys({
            "<ctrl>+<shift>+q": self.stop_evt.set,
            "<ctrl>+<shift>+c": self.desk.request_recalibration,
        })
        self.hotkeys.start()

    def teardown(self) -> None:
        for fn in (
            lambda: self.desk and self.desk.exit(),
            lambda: self.cam1.stop(),
            lambda: self.cam0.stop(),
            lambda: self.pc and self.pc.close(),
            lambda: self.hotkeys and self.hotkeys.stop(),
            lambda: self.hud.stop(),
            lambda: cv2.destroyAllWindows(),
        ):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ state machine
    def _set_state(self, new: str) -> None:
        self.state = new
        self.hud.set_state(new)

    def _transition(self, new: str) -> None:
        old = self.state
        if new == old:
            return
        if old == cfg.STATE_SLEEP and new == cfg.STATE_PC:
            self.cam0.set_fps(cfg.PC_FPS)
            self.pc.enter_pc()
            self._set_state(new)
            beep_async(1400, 140)
            self.hud.flash()
        elif old == cfg.STATE_PC and new == cfg.STATE_SLEEP:
            self.cam0.set_fps(cfg.SLEEP_FPS)
            self.pc.enter_sleep()
            self._set_state(new)
            beep_async(500, 160)
            self.hud.flash()
        elif old == cfg.STATE_PC and new == cfg.STATE_DESK:
            self._enter_desk()
        elif old == cfg.STATE_DESK and new == cfg.STATE_PC:
            self._leave_desk()

    def _enter_desk(self) -> None:
        self.hud.set_hint("starting camera...")
        try:
            self.cam1.start()
        except RuntimeError as exc:
            print(f"[main] {exc}")
            self.hud.set_hint("desk cam missing")
            beep_async(300, 250)
            self.pc.enter_pc()
            return
        try:
            ok = self.desk.enter()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            ok = False
        if not ok:
            self.cam1.stop()
            self.hud.set_hint("")
            beep_async(300, 250)
            self.pc.enter_pc()
            return
        if cfg.DESK_EXIT_VIA_CAM0:
            self.cam0.set_fps(cfg.DESK_CAM0_FPS)
            self.pc.toggle_timer.reset()
            self.pc._seq = 0
        else:
            self.cam0.stop()                    # only the active camera runs
        self._set_state(cfg.STATE_DESK)
        beep_async(1000, 100)
        self.hud.flash()

    def _leave_desk(self) -> None:
        self.desk.exit()
        self.cam1.stop()
        try:
            if not self.cam0.running:
                self.cam0.start()
        except RuntimeError as exc:
            print(f"[main] {exc}")
        self.cam0.set_fps(cfg.PC_FPS)
        self.pc.enter_pc()
        self._set_state(cfg.STATE_PC)
        beep_async(1400, 140)
        self.hud.flash()

    def _tick(self) -> None:
        if self.state == cfg.STATE_SLEEP:
            nxt = self.pc.step_sleep()
        elif self.state == cfg.STATE_PC:
            nxt = self.pc.step_pc()
        else:
            nxt = self.desk.step()
            if nxt is None and cfg.DESK_EXIT_VIA_CAM0 and self.pc.peek_exit():
                nxt = cfg.STATE_PC
        if self.args.preview:
            cv2.waitKey(1)
        if nxt:
            self._transition(nxt)

    # ------------------------------------------------------------------ main loop
    def run(self) -> int:
        try:
            self.setup()
            self.cam0.start()
        except Exception as exc:  # noqa: BLE001
            print(f"[main] startup failed: {exc}")
            self.teardown()
            return 1

        self.cam0.set_fps(cfg.SLEEP_FPS)
        self._set_state(cfg.STATE_SLEEP)
        start = {"sleep": cfg.STATE_SLEEP, "pc": cfg.STATE_PC, "desk": cfg.STATE_DESK}[self.args.start_state]
        if start != cfg.STATE_SLEEP:
            self._transition(cfg.STATE_PC)
            if start == cfg.STATE_DESK:
                self._transition(cfg.STATE_DESK)

        print("[main] running. Hold an OPEN PALM for 1.5 s to wake. Ctrl+Shift+Q to quit.")
        errors = 0
        try:
            while not self.stop_evt.is_set():
                try:
                    self._tick()
                    errors = 0
                except Exception:  # noqa: BLE001
                    errors += 1
                    traceback.print_exc()
                    if errors > 30:
                        print("[main] too many consecutive errors, exiting")
                        break
                    time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self.teardown()
        print("[main] bye")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Hand-sign PC controller")
    parser.add_argument("--preview", action="store_true",
                        help="show debug windows (uses more CPU; windows can take keyboard focus)")
    parser.add_argument("--recalibrate", action="store_true", help="redo desk calibration on next desk entry")
    parser.add_argument("--start-state", choices=["sleep", "pc", "desk"], default="sleep",
                        help="skip the wake gesture while testing")
    args = parser.parse_args()

    try:                                    # accurate HUD placement on scaled displays
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        pass
    return App(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
