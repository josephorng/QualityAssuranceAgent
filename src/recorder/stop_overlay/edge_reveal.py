"""Base class for controls hidden until the cursor hits the top edge."""

from __future__ import annotations

from typing import Any

import customtkinter as ctk
import pyautogui

from src.recorder.stop_overlay._constants import (
    _EDGE_TRIGGER_PX,
    _HIDE_DELAY_MS,
    _POLL_MS,
)
from src.recorder.stop_overlay.geometry import (
    _cached_monitors,
    _monitor_for_point,
    _top_center_geometry,
    _fallback_monitor,
)


class _EdgeRevealOverlay:
    """Topmost window that appears only when the mouse touches the top edge."""

    def __init__(self, master: Any) -> None:
        self._master = master
        self._window: ctk.CTkToplevel | None = None
        self._visible = False
        self._hide_after_id: str | None = None
        self._poll_after_id: str | None = None
        self._destroyed = False
        self._pinned = False
        self._width = 200
        self._height = 100
        self._build(master)
        self._measure_and_hide()
        self._schedule_poll()

    def _build(self, master: Any) -> None:
        raise NotImplementedError

    def _min_size(self) -> tuple[int, int]:
        return (200, 100)

    def _measure_and_hide(self) -> None:
        win = self._window
        if win is None:
            return
        try:
            win.update_idletasks()
            min_width, min_height = self._min_size()
            self._width = max(int(win.winfo_reqwidth()), min_width)
            self._height = max(int(win.winfo_reqheight()), min_height)
        except Exception:
            pass
        try:
            win.withdraw()
        except Exception:
            pass

    def _schedule_poll(self) -> None:
        if self._destroyed or self._window is None:
            return
        try:
            self._poll_after_id = self._master.after(_POLL_MS, self._poll_cursor)
        except Exception:
            self._poll_after_id = None

    def _cancel_poll(self) -> None:
        after_id = self._poll_after_id
        self._poll_after_id = None
        if after_id is None:
            return
        try:
            self._master.after_cancel(after_id)
        except Exception:
            pass

    def _cancel_hide(self) -> None:
        after_id = self._hide_after_id
        self._hide_after_id = None
        if after_id is None:
            return
        try:
            self._master.after_cancel(after_id)
        except Exception:
            pass

    def _poll_cursor(self) -> None:
        self._poll_after_id = None
        if self._destroyed or self._window is None:
            return
        try:
            pos = pyautogui.position()
            x, y = int(pos.x), int(pos.y)
        except Exception:
            self._schedule_poll()
            return

        if self._pinned:
            self._cancel_hide()
            if not self._visible:
                self._reveal_near_cursor(x, y)
            self._schedule_poll()
            return

        at_top = self._cursor_at_top_edge(x, y)
        over_overlay = self._cursor_over_overlay(x, y)
        if at_top or over_overlay:
            self._cancel_hide()
            self._reveal_near_cursor(x, y)
        elif self._visible:
            self._schedule_hide()
        self._schedule_poll()

    def _monitors(self) -> list[dict[str, int]]:
        return _cached_monitors()

    def _monitor_for_point(self, x: int, y: int) -> dict[str, int] | None:
        return _monitor_for_point(x, y)

    def _cursor_at_top_edge(self, x: int, y: int) -> bool:
        mon = self._monitor_for_point(x, y)
        if mon is None:
            return y <= _EDGE_TRIGGER_PX
        return y <= int(mon["top"]) + _EDGE_TRIGGER_PX

    def _cursor_over_overlay(self, x: int, y: int) -> bool:
        if not self._visible:
            return False
        rect = self.ignore_rect()
        if rect is None:
            return False
        left, top, width, height = rect
        return left <= x < left + width and top <= y < top + height

    def _reveal_near_cursor(self, x: int, y: int) -> None:
        win = self._window
        if win is None:
            return
        mon = self._monitor_for_point(x, y) or _fallback_monitor(win)
        width, height, ox, oy = _top_center_geometry(mon, self._width, self._height)
        try:
            win.geometry(f"{width}x{height}+{ox}+{oy}")
            win.attributes("-topmost", True)
            if not self._visible:
                win.deiconify()
                win.lift()
            self._visible = True
        except Exception:
            pass

    def _schedule_hide(self) -> None:
        if self._hide_after_id is not None or not self._visible:
            return
        try:
            self._hide_after_id = self._master.after(_HIDE_DELAY_MS, self._hide)
        except Exception:
            self._hide_after_id = None

    def _hide(self) -> None:
        self._hide_after_id = None
        if self._destroyed or not self._visible:
            return
        win = self._window
        if win is None:
            return
        try:
            win.withdraw()
        except Exception:
            pass
        self._visible = False

    def reveal(self) -> None:
        """Show the overlay on the monitor under the cursor."""
        if self._destroyed or self._window is None:
            return
        self._cancel_hide()
        try:
            pos = pyautogui.position()
            x, y = int(pos.x), int(pos.y)
        except Exception:
            x, y = 0, 0
        self._reveal_near_cursor(x, y)

    def ignore_rect(self) -> tuple[int, int, int, int] | None:
        """Only ignore clicks while the overlay is actually visible."""
        win = self._window
        if win is None or not self._visible:
            return None
        try:
            if not win.winfo_exists() or not win.winfo_viewable():
                return None
            width = int(win.winfo_width())
            height = int(win.winfo_height())
            if width <= 1 or height <= 1:
                width = self._width
                height = self._height
            if width <= 0 or height <= 0:
                return None
            return (
                int(win.winfo_rootx()),
                int(win.winfo_rooty()),
                width,
                height,
            )
        except Exception:
            return None

    def destroy(self) -> None:
        self._destroyed = True
        self._cancel_poll()
        self._cancel_hide()
        win = self._window
        self._window = None
        self._visible = False
        if win is None:
            return
        try:
            win.destroy()
        except Exception:
            pass
