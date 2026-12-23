"""Colored frame around the monitor(s) being replayed."""

from __future__ import annotations

import ctypes
import time
from typing import Any

import customtkinter as ctk
import pyautogui

from src.recorder.stop_overlay._constants import (
    _SW_HIDE,
    _SW_SHOWNA,
    _REPLAY_BADGE_AVOID_REACH_PX,
    _REPLAY_BADGE_AVOID_HOLD_S,
    _REPLAY_BADGE_POLL_MS,
    _REPLAY_FRAME_COLOR,
    _REPLAY_FRAME_YOLO_OCR_COLOR,
    _REPLAY_FRAME_BADGE_TEXT,
    _REPLAY_FRAME_BADGE_FG,
    _REPLAY_FRAME_HARDEN_MS,
    _REPLAY_FRAME_BADGE_MIN_WIDTH,
    _REPLAY_FRAME_BADGE_MIN_HEIGHT,
)
from src.recorder.stop_overlay.geometry import (
    replay_frame_badge_origin,
    replay_badge_slot_for_point,
    _fallback_monitor,
    resolve_replay_frame_monitors,
    replay_frame_strip_geometries,
)
from src.recorder.stop_overlay.win32_helpers import (
    _toplevel_hwnd,
    _apply_exclude_from_capture,
    _capture_hidden_hwnds,
    _display_affinity_excludes,
    _register_replay_overlay,
    _unregister_replay_overlay,
    _apply_click_through,
)


def replay_frame_color_for_path(path_text: str) -> str:
    """Return the replay overlay color for the active vision path."""
    if str(path_text or "").strip().upper() == "YOLO+OCR":
        return _REPLAY_FRAME_YOLO_OCR_COLOR
    return _REPLAY_FRAME_COLOR


class ReplayMonitorFrameOverlay:
    """Always-on-top frame + badge on selected monitors during replay (amber, pink on YOLO+OCR)."""

    def __init__(
        self,
        master: Any,
        *,
        monitor_indices: list[int] | None = None,
    ) -> None:
        self._master = master
        self._destroyed = False
        self._windows: list[Any] = []
        self._colored_frames: list[Any] = []
        self._badges: list[dict[str, Any]] = []
        self._current_color = _REPLAY_FRAME_COLOR
        self._step_text = _REPLAY_FRAME_BADGE_TEXT
        self._path_text = ""
        self._efp_target_text = ""
        self._yolo_ocr_target_text = ""
        self._phase_text = ""
        self._elapsed_text = ""
        self._poll_after_id: str | None = None
        self._avoid_point: tuple[int, int] | None = None
        self._avoid_until = 0.0
        self._hwnds_cache: list[int] = []
        self._hidden_hwnds: list[int] = []
        self._capture_hidden = False
        mons = resolve_replay_frame_monitors(monitor_indices)
        if not mons:
            mons = [_fallback_monitor(master)]
        for mon in mons:
            self._build_monitor(master, mon)
        _register_replay_overlay(self)
        self._harden_all()
        try:
            # Re-assert after map/layout settles (affinity + click-through).
            master.after(_REPLAY_FRAME_HARDEN_MS, self._harden_all)
        except Exception:
            pass
        self._schedule_badge_poll()

    def _build_monitor(self, master: Any, mon: dict[str, int]) -> None:
        for width, height, ox, oy in replay_frame_strip_geometries(mon):
            if width <= 0 or height <= 0:
                continue
            self._spawn_colored_window(
                master,
                width=width,
                height=height,
                ox=ox,
                oy=oy,
                title="replay-frame",
            )
        self._spawn_badge(master, mon)

    def _spawn_colored_window(
        self,
        master: Any,
        *,
        width: int,
        height: int,
        ox: int,
        oy: int,
        title: str,
        content: Any | None = None,
    ) -> Any | None:
        if self._destroyed:
            return None
        try:
            win = ctk.CTkToplevel(master)
        except Exception:
            return None
        self._windows.append(win)
        win.title(title)
        try:
            win.resizable(False, False)
        except Exception:
            pass
        # Do NOT transient() to the hub: the hub is iconified during replay.
        try:
            win.overrideredirect(True)
        except Exception:
            pass
        try:
            win.attributes("-topmost", True)
        except Exception:
            pass
        if content is None:
            color = getattr(self, "_current_color", _REPLAY_FRAME_COLOR)
            frame = ctk.CTkFrame(
                win,
                corner_radius=0,
                fg_color=(color, color),
                border_width=0,
            )
            frame.pack(fill="both", expand=True)
            self._colored_frames.append(frame)
        else:
            content(win)
        try:
            win.geometry(f"{int(width)}x{int(height)}+{int(ox)}+{int(oy)}")
            win.deiconify()
            win.lift()
        except Exception:
            pass
        # Exclude/click-through before the first YOLO mss grab can race the
        # deferred harden timer.
        _apply_exclude_from_capture(win)
        _apply_click_through(win)
        self._remember_hwnds()
        return win

    def _spawn_badge(self, master: Any, mon: dict[str, int]) -> None:
        ox, oy = replay_frame_badge_origin(mon)
        title_label: ctk.CTkLabel | None = None
        path_label: ctk.CTkLabel | None = None
        efp_target_label: ctk.CTkLabel | None = None
        yolo_ocr_target_label: ctk.CTkLabel | None = None
        phase_label: ctk.CTkLabel | None = None
        elapsed_label: ctk.CTkLabel | None = None

        def _content(win: Any) -> None:
            nonlocal title_label, path_label, efp_target_label, yolo_ocr_target_label, phase_label, elapsed_label
            color = getattr(self, "_current_color", _REPLAY_FRAME_COLOR)
            frame = ctk.CTkFrame(
                win,
                corner_radius=6,
                fg_color=(color, color),
                border_width=0,
            )
            frame.pack(fill="both", expand=True, padx=1, pady=1)
            self._colored_frames.append(frame)
            title_label = ctk.CTkLabel(
                frame,
                text=_REPLAY_FRAME_BADGE_TEXT,
                font=ctk.CTkFont(size=12, weight="bold"),
                text_color=(_REPLAY_FRAME_BADGE_FG, _REPLAY_FRAME_BADGE_FG),
                anchor="w",
                justify="left",
            )
            title_label.pack(anchor="w", padx=10, pady=(4, 0))
            path_label = ctk.CTkLabel(
                frame,
                text="",
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=(_REPLAY_FRAME_BADGE_FG, _REPLAY_FRAME_BADGE_FG),
                anchor="w",
                justify="left",
            )
            efp_target_label = ctk.CTkLabel(
                frame,
                text="",
                font=ctk.CTkFont(size=11),
                text_color=(_REPLAY_FRAME_BADGE_FG, _REPLAY_FRAME_BADGE_FG),
                anchor="w",
                justify="left",
            )
            yolo_ocr_target_label = ctk.CTkLabel(
                frame,
                text="",
                font=ctk.CTkFont(size=11),
                text_color=(_REPLAY_FRAME_BADGE_FG, _REPLAY_FRAME_BADGE_FG),
                anchor="w",
                justify="left",
            )
            phase_label = ctk.CTkLabel(
                frame,
                text="",
                font=ctk.CTkFont(size=11),
                text_color=(_REPLAY_FRAME_BADGE_FG, _REPLAY_FRAME_BADGE_FG),
                anchor="w",
                justify="left",
            )
            elapsed_label = ctk.CTkLabel(
                frame,
                text="",
                font=ctk.CTkFont(size=11),
                text_color=(_REPLAY_FRAME_BADGE_FG, _REPLAY_FRAME_BADGE_FG),
                anchor="w",
                justify="left",
            )

        win = self._spawn_colored_window(
            master,
            width=_REPLAY_FRAME_BADGE_MIN_WIDTH,
            height=_REPLAY_FRAME_BADGE_MIN_HEIGHT,
            ox=ox,
            oy=oy,
            title="replay-badge",
            content=_content,
        )
        if win is None:
            return
        self._badges.append(
            {
                "win": win,
                "mon": dict(mon),
                "slot": "left",
                "width": _REPLAY_FRAME_BADGE_MIN_WIDTH,
                "height": _REPLAY_FRAME_BADGE_MIN_HEIGHT,
                "title": title_label,
                "path": path_label,
                "efp_target": efp_target_label,
                "yolo_ocr_target": yolo_ocr_target_label,
                "phase": phase_label,
                "elapsed": elapsed_label,
            }
        )
        self._resize_badge(self._badges[-1])

    def _pack_optional_label(
        self,
        label: ctk.CTkLabel | None,
        *,
        text: str,
        after: Any | None = None,
    ) -> None:
        if label is None:
            return
        cleaned = str(text or "").strip()
        try:
            if cleaned:
                label.configure(text=cleaned)
                if not label.winfo_ismapped():
                    pack_kwargs: dict[str, Any] = {
                        "anchor": "w",
                        "padx": 10,
                        "pady": (0, 0),
                    }
                    if after is not None:
                        pack_kwargs["after"] = after
                    label.pack(**pack_kwargs)
            else:
                label.configure(text="")
                if label.winfo_ismapped():
                    label.pack_forget()
        except Exception:
            pass

    def _display_path_text(self) -> str:
        """UIA / YOLO+OCR row: known path, or ``…`` while a step is in progress."""
        if self._path_text:
            return self._path_text
        if (
            self._phase_text
            or self._elapsed_text
            or self._step_text != _REPLAY_FRAME_BADGE_TEXT
        ):
            return "…"
        return ""

    def _resize_badge(self, badge: dict[str, Any]) -> None:
        win = badge.get("win")
        mon = badge.get("mon")
        if win is None or not isinstance(mon, dict):
            return
        if getattr(self, "_capture_hidden", False):
            self._force_hidden()
            return
        try:
            win.update_idletasks()
            width = max(int(win.winfo_reqwidth()), _REPLAY_FRAME_BADGE_MIN_WIDTH)
            height = max(int(win.winfo_reqheight()), _REPLAY_FRAME_BADGE_MIN_HEIGHT)
        except Exception:
            width = max(
                int(badge.get("width") or 0), _REPLAY_FRAME_BADGE_MIN_WIDTH
            )
            height = max(
                int(badge.get("height") or 0), _REPLAY_FRAME_BADGE_MIN_HEIGHT
            )
        badge["width"] = width
        badge["height"] = height
        slot = str(badge.get("slot") or "left")
        ox, oy = replay_frame_badge_origin(
            mon, slot=slot, width=width, height=height
        )
        try:
            win.geometry(f"{width}x{height}+{ox}+{oy}")
        except Exception:
            pass
        if getattr(self, "_capture_hidden", False):
            self._force_hidden()

    def avoid_pointer(self, x: int, y: int) -> None:
        """Move badges to the top-middle when a click would land on the default corner."""
        if self._destroyed:
            return
        self._avoid_point = (int(x), int(y))
        self._avoid_until = time.monotonic() + _REPLAY_BADGE_AVOID_HOLD_S
        self._apply_badge_slots(self._avoid_point)

    def _cursor_xy(self) -> tuple[int, int] | None:
        try:
            pos = pyautogui.position()
            return int(pos.x), int(pos.y)
        except Exception:
            return None

    def _clear_point_for_badges(self) -> tuple[int, int] | None:
        avoid = self._avoid_point
        cursor = self._cursor_xy()
        if avoid is None:
            return cursor
        if time.monotonic() >= float(self._avoid_until):
            self._avoid_point = None
            return cursor
        if cursor is not None:
            dx = abs(int(cursor[0]) - int(avoid[0]))
            dy = abs(int(cursor[1]) - int(avoid[1]))
            if dx <= _REPLAY_BADGE_AVOID_REACH_PX and dy <= _REPLAY_BADGE_AVOID_REACH_PX:
                self._avoid_point = None
                return cursor
        return avoid

    def _apply_badge_slots(self, point: tuple[int, int] | None) -> None:
        for badge in list(self._badges):
            mon = badge.get("mon")
            if not isinstance(mon, dict):
                continue
            width = max(
                int(badge.get("width") or 0), _REPLAY_FRAME_BADGE_MIN_WIDTH
            )
            height = max(
                int(badge.get("height") or 0), _REPLAY_FRAME_BADGE_MIN_HEIGHT
            )
            slot = "left"
            if point is not None:
                slot = replay_badge_slot_for_point(
                    mon, width, height, int(point[0]), int(point[1])
                )
            if slot == badge.get("slot"):
                continue
            badge["slot"] = slot
            self._resize_badge(badge)

    def _schedule_badge_poll(self) -> None:
        if self._destroyed:
            return
        try:
            self._poll_after_id = self._master.after(
                _REPLAY_BADGE_POLL_MS, self._poll_badge_cursor
            )
        except Exception:
            self._poll_after_id = None

    def _cancel_badge_poll(self) -> None:
        after_id = getattr(self, "_poll_after_id", None)
        self._poll_after_id = None
        if after_id is None:
            return
        try:
            self._master.after_cancel(after_id)
        except Exception:
            pass

    def _poll_badge_cursor(self) -> None:
        self._poll_after_id = None
        if self._destroyed:
            return
        self._apply_badge_slots(self._clear_point_for_badges())
        self._schedule_badge_poll()

    def _apply_frame_color(self, color: str) -> None:
        if getattr(self, "_current_color", None) == color:
            return
        self._current_color = color
        for frame in list(getattr(self, "_colored_frames", ())):
            try:
                frame.configure(fg_color=(color, color))
            except Exception:
                pass

    def set_progress(
        self,
        *,
        step_text: str | None = None,
        path_text: str | None = None,
        efp_target: str | None = None,
        yolo_ocr_target: str | None = None,
        phase: str | None = None,
        elapsed_text: str | None = None,
    ) -> None:
        """Update every monitor badge with step title, path, targets, coarse phase, and elapsed."""
        if self._destroyed:
            return
        if step_text is not None:
            cleaned = str(step_text).strip() or _REPLAY_FRAME_BADGE_TEXT
            self._step_text = cleaned
        if path_text is not None:
            self._path_text = str(path_text).strip()
        self._apply_frame_color(replay_frame_color_for_path(self._path_text))
        if efp_target is not None:
            self._efp_target_text = str(efp_target).strip()
        if yolo_ocr_target is not None:
            self._yolo_ocr_target_text = str(yolo_ocr_target).strip()
        if phase is not None:
            self._phase_text = str(phase).strip()
        if elapsed_text is not None:
            self._elapsed_text = str(elapsed_text).strip()
        display_path = self._display_path_text()
        efp_text = getattr(self, "_efp_target_text", "")
        yolo_text = getattr(self, "_yolo_ocr_target_text", "")
        efp_row = f"EFP: {efp_text}" if efp_text else ""
        yolo_row = f"YOLO+OCR: {yolo_text}" if yolo_text else ""
        for badge in list(self._badges):
            title = badge.get("title")
            path_label = badge.get("path")
            efp_label = badge.get("efp_target")
            yolo_label = badge.get("yolo_ocr_target")
            phase_label = badge.get("phase")
            elapsed_label = badge.get("elapsed")
            try:
                if title is not None:
                    title.configure(text=self._step_text)
            except Exception:
                pass
            # Always keep the UIA / YOLO+OCR row while a step is active.
            self._pack_optional_label(path_label, text=display_path, after=title)
            prev_widget: Any = path_label if display_path else title
            if efp_label is not None:
                self._pack_optional_label(efp_label, text=efp_row, after=prev_widget)
                if efp_row:
                    prev_widget = efp_label
            if yolo_label is not None:
                self._pack_optional_label(yolo_label, text=yolo_row, after=prev_widget)
                if yolo_row:
                    prev_widget = yolo_label
            self._pack_optional_label(
                phase_label, text=self._phase_text, after=prev_widget
            )
            if self._phase_text:
                prev_widget = phase_label
            self._pack_optional_label(
                elapsed_label,
                text=self._elapsed_text,
                after=prev_widget,
            )
            self._resize_badge(badge)
        if display_path or efp_row or yolo_row or self._phase_text or self._elapsed_text:
            self._harden_all()

    def clear_progress(self) -> None:
        """Reset badges to the plain「重播中」title."""
        self.set_progress(
            step_text=_REPLAY_FRAME_BADGE_TEXT,
            path_text="",
            efp_target="",
            yolo_ocr_target="",
            phase="",
            elapsed_text="",
        )

    def _remember_hwnds(self) -> None:
        """Cache outer HWNDs on the Tk thread for capture-time hide/show."""
        if self._destroyed:
            return
        hwnds: list[int] = []
        for win in list(self._windows):
            try:
                if not win.winfo_exists():
                    continue
            except Exception:
                continue
            hwnd = _toplevel_hwnd(win)
            if hwnd > 0:
                hwnds.append(int(hwnd))
        self._hwnds_cache = hwnds

    def _excluded_by_display_affinity(self) -> bool:
        hwnds = [int(hwnd) for hwnd in self._hwnds_cache if int(hwnd) > 0]
        if not hwnds:
            return False
        return all(_display_affinity_excludes(hwnd) for hwnd in hwnds)

    def _hide_now(self) -> None:
        """Hide frame strips + badge for one mss BitBlt (capture thread safe)."""
        if self._destroyed or self._capture_hidden:
            return
        hwnds = [int(hwnd) for hwnd in self._hwnds_cache if int(hwnd) > 0]
        if not hwnds:
            return
        for hwnd in hwnds:
            _capture_hidden_hwnds.add(hwnd)
        self._hidden_hwnds = hwnds
        self._capture_hidden = True
        user32 = ctypes.windll.user32
        for hwnd in hwnds:
            try:
                user32.ShowWindow(hwnd, _SW_HIDE)
            except Exception:
                pass

    def _show_now(self) -> None:
        """Restore frame strips + badge after a grab."""
        hwnds = [int(hwnd) for hwnd in self._hidden_hwnds if int(hwnd) > 0]
        self._hidden_hwnds = []
        self._capture_hidden = False
        for hwnd in hwnds:
            _capture_hidden_hwnds.discard(hwnd)
        if self._destroyed:
            return
        user32 = ctypes.windll.user32
        for hwnd in hwnds:
            try:
                user32.ShowWindow(hwnd, _SW_SHOWNA)
            except Exception:
                pass

    def _force_hidden(self) -> None:
        if not self._capture_hidden:
            return
        user32 = ctypes.windll.user32
        for hwnd in list(self._hidden_hwnds):
            try:
                user32.ShowWindow(int(hwnd), _SW_HIDE)
            except Exception:
                pass

    def _harden_all(self) -> None:
        if self._destroyed:
            return
        if self._capture_hidden:
            self._force_hidden()
            return
        for win in list(self._windows):
            try:
                if not win.winfo_exists():
                    continue
            except Exception:
                continue
            try:
                win.attributes("-topmost", True)
                win.lift()
            except Exception:
                pass
            _apply_exclude_from_capture(win)
            _apply_click_through(win)
            try:
                win.attributes("-topmost", True)
                win.lift()
            except Exception:
                pass
        self._remember_hwnds()

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        _unregister_replay_overlay(self)
        for hwnd in list(getattr(self, "_hidden_hwnds", ())):
            _capture_hidden_hwnds.discard(int(hwnd))
        self._hidden_hwnds = []
        self._capture_hidden = False
        self._hwnds_cache = []
        self._cancel_badge_poll()
        self._avoid_point = None
        self._badges = []
        self._colored_frames = []
        windows = list(self._windows)
        self._windows = []
        for win in windows:
            try:
                win.destroy()
            except Exception:
                pass
