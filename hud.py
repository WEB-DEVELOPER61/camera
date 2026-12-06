"""Tiny always-on-top, click-through, never-focus-stealing status pill (tkinter).

Runs its own Tk mainloop in a background thread; all public methods are thread-safe
(they just enqueue messages), so the vision loop is never blocked by the GUI.
"""
from __future__ import annotations

import ctypes
import queue
import threading
import time
import tkinter as tk

import config as cfg

_STYLE = {
    cfg.STATE_SLEEP: ("#4b5160", "#e5e7eb"),
    cfg.STATE_PC: ("#15803d", "#ffffff"),
    cfg.STATE_DESK: ("#1d4ed8", "#ffffff"),
}
_TRANSPARENT = "#010203"
_W, _H = 300, 36


class Hud:
    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._last_progress = -1.0
        self.ok = False

    # ------------------------------------------------------------------ public API
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="hud", daemon=True)
        self._thread.start()
        self._ready.wait(5)

    def set_state(self, state: str) -> None:
        self._q.put(("state", state))

    def set_hint(self, text: str) -> None:
        self._q.put(("hint", text or ""))

    def set_progress(self, p: float) -> None:
        p = round(max(0.0, min(1.0, p)) * 20) / 20
        if p != self._last_progress:
            self._last_progress = p
            self._q.put(("progress", p))

    def flash(self) -> None:
        self._q.put(("flash", None))

    def stop(self) -> None:
        self._q.put(("quit", None))
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    # ------------------------------------------------------------------ Tk thread
    def _run(self) -> None:
        try:
            root = tk.Tk()
        except Exception as exc:  # noqa: BLE001
            print(f"[hud] tkinter unavailable ({exc}); running without status pill")
            self._ready.set()
            return

        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.configure(bg=_TRANSPARENT)
        try:
            root.attributes("-transparentcolor", _TRANSPARENT)
        except tk.TclError:
            pass
        try:
            root.attributes("-alpha", 0.92)
        except tk.TclError:
            pass
        sw = root.winfo_screenwidth()
        root.geometry(f"{_W}x{_H}+{sw - _W - cfg.HUD_MARGIN_RIGHT}+{cfg.HUD_MARGIN_TOP}")

        canvas = tk.Canvas(root, width=_W, height=_H, bg=_TRANSPARENT, highlightthickness=0, bd=0)
        canvas.pack()
        r = _H // 2
        left = canvas.create_oval(0, 0, _H, _H, outline="")
        right = canvas.create_oval(_W - _H, 0, _W, _H, outline="")
        mid = canvas.create_rectangle(r, 0, _W - r, _H, outline="")
        bar = canvas.create_rectangle(r, _H - 6, r, _H - 3, outline="", fill="#ffffff")
        text = canvas.create_text(_W // 2, _H // 2 - 1, text="", font=("Segoe UI", 11, "bold"))

        root.update()
        _make_click_through(root)

        st = {"state": cfg.STATE_SLEEP, "hint": "", "progress": 0.0, "flash_until": 0.0, "n": 0}

        def render() -> None:
            bg, fg = _STYLE.get(st["state"], ("#444444", "#ffffff"))
            if time.monotonic() < st["flash_until"]:
                bg, fg = "#fbbf24", "#111111"
            for item in (left, right, mid):
                canvas.itemconfig(item, fill=bg)
            label = f"[{st['state']}]" + (f"  {st['hint']}" if st["hint"] else "")
            canvas.itemconfig(text, text=label, fill=fg)
            width = int((_W - 2 * r) * st["progress"])
            canvas.coords(bar, r, _H - 6, r + width, _H - 3)

        def poll() -> None:
            quit_now = False
            dirty = False
            try:
                while True:
                    kind, val = self._q.get_nowait()
                    if kind == "state":
                        st["state"], st["hint"], st["progress"] = val, "", 0.0
                    elif kind == "hint":
                        st["hint"] = val
                    elif kind == "progress":
                        st["progress"] = val
                    elif kind == "flash":
                        st["flash_until"] = time.monotonic() + 0.25
                    elif kind == "quit":
                        quit_now = True
                    dirty = True
            except queue.Empty:
                pass
            if quit_now:
                root.destroy()
                return
            if dirty or time.monotonic() < st["flash_until"] + 0.05:
                render()
            st["n"] += 1
            if st["n"] % 100 == 0:          # keep the pill above other topmost windows
                root.attributes("-topmost", True)
            root.after(30, poll)

        render()
        self.ok = True
        self._ready.set()
        root.after(30, poll)
        try:
            root.mainloop()
        except Exception:  # noqa: BLE001
            pass


def _make_click_through(root: tk.Tk) -> None:
    """Make the pill transparent to mouse clicks and unable to take keyboard focus."""
    try:
        GWL_EXSTYLE = -20
        WS_EX_TRANSPARENT = 0x00000020
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_LAYERED = 0x00080000
        WS_EX_NOACTIVATE = 0x08000000
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        user32.SetWindowLongW(
            hwnd, GWL_EXSTYLE,
            style | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
        )
    except Exception:  # noqa: BLE001
        pass
