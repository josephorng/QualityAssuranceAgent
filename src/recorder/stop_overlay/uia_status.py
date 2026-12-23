"""Recording HUD: UIA status LED, EFP strip, and cursor ring."""

from __future__ import annotations

import ctypes
from typing import Any

import customtkinter as ctk
import tkinter as tk
import pyautogui

from src.recorder.stop_overlay._constants import (
    _SW_HIDE,
    _SW_SHOWNA,
    _UIA_LED_COLORS,
    _UIA_LED_PULSE_COLORS,
    _UIA_LED_SIZE,
    _UIA_STATUS_PULSE_MS,
    _UIA_CURSOR_RING_SIZE,
    _UIA_CURSOR_RING_STROKE,
    _UIA_CURSOR_RING_POLL_MS,
    _UIA_CURSOR_RING_CHROMA,
    _UIA_EFP_LABEL_WIDTH,
    _UIA_BG_LABEL_WIDTH,
    _UIA_BG_LABEL_COLOR,
    _UIA_STATUS_MIN_WIDTH,
    _UIA_STATUS_MIN_HEIGHT,
    _UIA_STATUS_POLL_MS,
    _OVERLAY_MARGIN,
)
from src.recorder.stop_overlay.geometry import (
    _monitor_for_point,
    _monitor_key,
    _top_edge_geometry,
    _uia_status_slot_for_cursor,
    _fallback_monitor,
)
from src.recorder.stop_overlay.win32_helpers import (
    _toplevel_hwnd,
    _apply_exclude_from_capture,
    _capture_hidden_hwnds,
    _display_affinity_excludes,
    _register_recording_hud,
    _unregister_recording_hud,
    _apply_click_through,
    _pin_window_topmost,
)


class RecordingUiaStatusOverlay:
    """Always-on-top settle-UIA LED + idle ElementFromPoint control_type/Name/Value.

    Also owns a click-through hollow ring centered on the cursor tip that
    mirrors the LED / pulse colors for live recording feedback.
    """

    def __init__(self, master: Any) -> None:
        self._master = master
        self._window: ctk.CTkToplevel | None = None
        self._led: ctk.CTkLabel | None = None
        self._bg_label: ctk.CTkLabel | None = None
        self._label: ctk.CTkLabel | None = None
        self._row: ctk.CTkFrame | None = None
        self._ring_window: tk.Toplevel | None = None
        self._ring_canvas: tk.Canvas | None = None
        self._ring_oval_id: int | None = None
        self._ring_color = _UIA_LED_COLORS["red"]
        self._ring_poll_after_id: str | None = None
        self._state = "red"
        self._bg_text = ""
        self._pulse_after_id: str | None = None
        self._poll_after_id: str | None = None
        self._destroyed = False
        self._placed_monitor_key: tuple[int, int, int, int] | None = None
        self._placed_slot = "center"
        self._last_width = _UIA_STATUS_MIN_WIDTH
        self._last_height = _UIA_STATUS_MIN_HEIGHT
        self._efp_text = "—"
        self._capture_hidden = False
        self._led_hwnd = 0
        self._ring_hwnd = 0
        self._hidden_hwnds: list[int] = []
        self._build(master)
        _register_recording_hud(self)

    def _build(self, master: Any) -> None:
        win = ctk.CTkToplevel(master)
        self._window = win
        win.title("UIA")
        win.resizable(False, False)
        # Do NOT transient() to the hub: recording iconifies the hub, and a
        # transient child is hidden with its master.
        try:
            win.overrideredirect(True)
        except Exception:
            pass
        try:
            win.attributes("-topmost", True)
        except Exception:
            pass

        frame = ctk.CTkFrame(win, corner_radius=8, fg_color=("#2c3e50", "#2c3e50"))
        frame.pack(fill="both", expand=True, padx=2, pady=2)

        row = ctk.CTkFrame(frame, fg_color="transparent")
        row.pack(padx=10, pady=6)
        self._row = row

        self._led = ctk.CTkLabel(
            row,
            text="●",
            width=_UIA_LED_SIZE + 4,
            font=ctk.CTkFont(size=_UIA_LED_SIZE + 2),
            text_color=_UIA_LED_COLORS["red"],
        )
        self._led.pack(side="left", padx=(0, 8))
        self._bg_label = ctk.CTkLabel(
            row,
            text="",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_UIA_BG_LABEL_COLOR,
            anchor="w",
        )
        # Packed only while background work is active (see set_bg_activities).
        self._label = ctk.CTkLabel(
            row,
            text="—",
            font=ctk.CTkFont(size=12),
            text_color=("#ecf0f1", "#ecf0f1"),
            anchor="w",
        )
        self._label.pack(side="left")

        self._build_cursor_ring(master)

        self.ensure_visible(force=True)
        self._schedule_poll()
        self._schedule_ring_poll()
        self._remember_hwnds()
        # hwnd is valid after map; apply capture-exclude + click-through.
        try:
            win.after(50, lambda: self._harden_window(win))
        except Exception:
            self._harden_window(win)

    def _build_cursor_ring(self, master: Any) -> None:
        """Tiny chromakey ring window centered on the cursor tip."""
        size = int(_UIA_CURSOR_RING_SIZE)
        chroma = _UIA_CURSOR_RING_CHROMA
        color = self._ring_color
        # Plain Tk toplevel: CTk nested frames break ``-transparentcolor``.
        ring = tk.Toplevel(master)
        self._ring_window = ring
        ring.title("UIA cursor")
        ring.resizable(False, False)
        try:
            ring.overrideredirect(True)
        except Exception:
            pass
        try:
            ring.attributes("-topmost", True)
        except Exception:
            pass
        try:
            # Tk chromakey: fill matches transparentcolor so only the stroke shows.
            ring.configure(bg=chroma)
        except Exception:
            pass
        try:
            ring.wm_attributes("-transparentcolor", chroma)
        except Exception:
            pass

        pad = max(1, int(_UIA_CURSOR_RING_STROKE))
        canvas = tk.Canvas(
            ring,
            width=size,
            height=size,
            highlightthickness=0,
            bd=0,
            bg=chroma,
        )
        canvas.pack(fill="both", expand=True)
        oval_id = canvas.create_oval(
            pad,
            pad,
            size - pad,
            size - pad,
            outline=color,
            width=int(_UIA_CURSOR_RING_STROKE),
            fill=chroma,
        )
        self._ring_canvas = canvas
        self._ring_oval_id = int(oval_id)

        xy = self._cursor_xy()
        if xy is not None:
            self._place_cursor_ring(xy[0], xy[1])
        try:
            ring.deiconify()
            ring.lift()
            ring.attributes("-topmost", True)
        except Exception:
            pass
        try:
            ring.after(50, lambda: self._harden_ring_window(ring))
        except Exception:
            self._harden_ring_window(ring)

    def _harden_ring_window(self, win: Any) -> None:
        if self._destroyed:
            return
        _apply_exclude_from_capture(win)
        _apply_click_through(win)
        # Re-assert chromakey after layered-style changes.
        try:
            win.wm_attributes("-transparentcolor", _UIA_CURSOR_RING_CHROMA)
        except Exception:
            pass
        xy = self._cursor_xy()
        if xy is not None:
            self._place_cursor_ring(xy[0], xy[1])
        else:
            _pin_window_topmost(win)
        self._remember_hwnds()

    def _cursor_xy(self) -> tuple[int, int] | None:
        try:
            pos = pyautogui.position()
            return int(pos.x), int(pos.y)
        except Exception:
            return None

    def _measure(self, mon: dict[str, int] | None = None) -> tuple[int, int]:
        win = self._window
        if win is None:
            return self._last_width, self._last_height
        try:
            win.update_idletasks()
            width = max(int(win.winfo_reqwidth()), _UIA_STATUS_MIN_WIDTH)
            height = max(int(win.winfo_reqheight()), _UIA_STATUS_MIN_HEIGHT)
            if mon is not None:
                # Keep the plate on-screen; long EFP strips can exceed a
                # narrow monitor once the label is fully expanded.
                max_w = max(
                    _UIA_STATUS_MIN_WIDTH,
                    int(mon["width"]) - 2 * _OVERLAY_MARGIN,
                )
                if width > max_w:
                    width = max_w
            self._last_width = width
            self._last_height = height
        except Exception:
            pass
        return self._last_width, self._last_height

    def _refit_to_content(self) -> None:
        """Grow/shrink the plate after label text changes; no-op when size holds."""
        if self._destroyed or self._window is None:
            return
        prev_w, prev_h = self._last_width, self._last_height
        width, height = self._measure()
        if (
            width == prev_w
            and height == prev_h
            and self._placed_monitor_key is not None
        ):
            return
        self._placed_monitor_key = None
        self.ensure_visible(force=True)

    def _place_on_monitor(
        self,
        mon: dict[str, int],
        *,
        force: bool = False,
        cursor: tuple[int, int] | None = None,
    ) -> bool:
        """Move to a top-edge slot on ``mon``. Returns True when geometry changed."""
        win = self._window
        if win is None:
            return False
        key = _monitor_key(mon)
        width, height = self._measure(mon)
        if cursor is None:
            slot = "center"
        else:
            slot = _uia_status_slot_for_cursor(
                mon, width, height, int(cursor[0]), int(cursor[1])
            )
        if (
            not force
            and key is not None
            and key == self._placed_monitor_key
            and slot == self._placed_slot
        ):
            return False
        _w, _h, ox, oy = _top_edge_geometry(mon, width, height, slot)
        try:
            win.geometry(f"{width}x{height}+{ox}+{oy}")
        except Exception:
            return False
        self._placed_monitor_key = key
        self._placed_slot = slot
        return True

    def ensure_visible(self, *, force: bool = False) -> None:
        """Show and pin topmost on the monitor under the cursor."""
        if self._destroyed:
            return
        win = self._window
        if win is None:
            return
        xy = self._cursor_xy()
        if xy is None:
            mon = _fallback_monitor(win)
        else:
            mon = _monitor_for_point(xy[0], xy[1]) or _fallback_monitor(win)
        self._place_on_monitor(mon, force=force, cursor=xy)
        if getattr(self, "_capture_hidden", False):
            self._force_hidden()
            return
        try:
            win.deiconify()
            win.lift()
            win.attributes("-topmost", True)
        except Exception:
            pass

    def _schedule_poll(self) -> None:
        if self._destroyed or self._window is None:
            return
        try:
            self._poll_after_id = self._master.after(
                _UIA_STATUS_POLL_MS,
                self._poll_cursor_monitor,
            )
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

    def _poll_cursor_monitor(self) -> None:
        self._poll_after_id = None
        if self._destroyed or self._window is None:
            return
        xy = self._cursor_xy()
        if xy is not None:
            mon = _monitor_for_point(xy[0], xy[1])
            if mon is not None:
                moved = self._place_on_monitor(mon, cursor=xy)
                if moved and not getattr(self, "_capture_hidden", False):
                    try:
                        self._window.attributes("-topmost", True)
                    except Exception:
                        pass
        self._remember_hwnds()
        self._schedule_poll()

    def _place_cursor_ring(self, x: int, y: int) -> None:
        ring = self._ring_window
        if ring is None or self._destroyed:
            return
        size = int(_UIA_CURSOR_RING_SIZE)
        ox = int(x) - size // 2
        oy = int(y) - size // 2
        # Win32 pin+move every tick so context menus cannot bury the ring.
        if _pin_window_topmost(ring, x=ox, y=oy, width=size, height=size):
            return
        if getattr(self, "_capture_hidden", False):
            self._force_hidden()
            return
        try:
            ring.geometry(f"{size}x{size}+{ox}+{oy}")
            ring.attributes("-topmost", True)
            ring.lift()
        except Exception:
            return

    def _schedule_ring_poll(self) -> None:
        if self._destroyed or self._ring_window is None:
            return
        try:
            self._ring_poll_after_id = self._master.after(
                _UIA_CURSOR_RING_POLL_MS,
                self._poll_cursor_ring,
            )
        except Exception:
            self._ring_poll_after_id = None

    def _cancel_ring_poll(self) -> None:
        after_id = self._ring_poll_after_id
        self._ring_poll_after_id = None
        if after_id is None:
            return
        try:
            self._master.after_cancel(after_id)
        except Exception:
            pass

    def _poll_cursor_ring(self) -> None:
        self._ring_poll_after_id = None
        if self._destroyed or self._ring_window is None:
            return
        xy = self._cursor_xy()
        if xy is not None:
            self._place_cursor_ring(xy[0], xy[1])
        else:
            _pin_window_topmost(self._ring_window)
        self._remember_hwnds()
        self._schedule_ring_poll()

    def _harden_window(self, win: Any) -> None:
        if self._destroyed:
            return
        self.ensure_visible(force=True)
        _apply_exclude_from_capture(win)
        _apply_click_through(win)
        # Click-through / affinity can reorder Z; pin again.
        self.ensure_visible(force=True)
        ring = self._ring_window
        if ring is not None:
            self._harden_ring_window(ring)
        self._remember_hwnds()

    def set_state(self, state: str) -> None:
        if self._destroyed:
            return
        key = str(state or "red").strip().lower()
        if key not in _UIA_LED_COLORS:
            key = "red"
        self._state = key
        self._apply_led_color(_UIA_LED_COLORS[key])

    def pulse(self, kind: str | None) -> None:
        if self._destroyed or not kind:
            return
        color = _UIA_LED_PULSE_COLORS.get(str(kind).strip().lower())
        if not color:
            return
        self._cancel_pulse()
        self._apply_led_color(color)

        def _restore() -> None:
            self._pulse_after_id = None
            if self._destroyed:
                return
            self._apply_led_color(_UIA_LED_COLORS.get(self._state, _UIA_LED_COLORS["red"]))

        try:
            self._pulse_after_id = self._master.after(_UIA_STATUS_PULSE_MS, _restore)
        except Exception:
            _restore()

    def set_efp_label(
        self,
        name: str | None,
        value: str | None,
        *,
        control_type: str | None = None,
        scroll: str | None = None,
        efp_parent: str | None = None,
        pending: bool = False,
    ) -> None:
        """Paint EFP strip (label / parent / scroll).

        Missing non-pending uses ``(empty)``; an in-flight EFP probe uses ``…``.
        Parent tokens append as ``· ⌂{parent}``.
        """
        if self._destroyed or self._label is None:
            return
        name_s = str(name or "").strip()
        value_s = str(value or "").strip()
        type_s = str(control_type or "").strip()
        scroll_s = str(scroll or "").strip()
        efp_parent_s = str(efp_parent or "").strip()
        if pending and not name_s and not value_s and not scroll_s:
            efp_text = "…"
        elif name_s and value_s:
            efp_text = f"{name_s} | {value_s}"
        elif name_s:
            efp_text = name_s
        elif value_s:
            efp_text = value_s
        elif type_s:
            efp_text = type_s
        elif scroll_s:
            efp_text = scroll_s
        else:
            efp_text = ""
        if type_s and efp_text and efp_text not in ("…", type_s):
            efp_text = f"{type_s} · {efp_text}"
        if scroll_s and efp_text and efp_text not in ("…", scroll_s) and scroll_s not in efp_text:
            efp_text = f"{efp_text} · {scroll_s}"
        if efp_parent_s and efp_text and efp_text != "…":
            efp_text = f"{efp_text} · ⌂{efp_parent_s}"
        if efp_text:
            text = f"EFP {efp_text}"
        elif pending:
            text = "EFP …"
        else:
            text = "EFP (empty)"
        if len(text) > _UIA_EFP_LABEL_WIDTH:
            text = text[: _UIA_EFP_LABEL_WIDTH - 1] + "…"
        if text == getattr(self, "_efp_text", None):
            return
        self._efp_text = text
        try:
            self._label.configure(text=text)
        except Exception:
            pass
        # Reqwidth grows with the EFP strip; remeasure the plate.
        self._refit_to_content()

    def set_bg_activities(self, activities: list[str] | tuple[str, ...] | None) -> None:
        """Show active background UIA work (``EFP``) beside the LED."""
        if self._destroyed or self._bg_label is None:
            return
        parts: list[str] = []
        if isinstance(activities, (list, tuple)):
            for raw in activities:
                label = str(raw or "").strip()
                if label and label not in parts:
                    parts.append(label)
        text = " · ".join(parts)
        if len(text) > _UIA_BG_LABEL_WIDTH:
            text = text[: _UIA_BG_LABEL_WIDTH - 1] + "…"
        if text == self._bg_text:
            return
        self._bg_text = text
        try:
            self._bg_label.configure(text=text)
        except Exception:
            pass
        try:
            if text:
                # Keep order: LED, bg, EFP name strip.
                self._bg_label.pack(side="left", padx=(0, 8), before=self._label)
            else:
                self._bg_label.pack_forget()
        except Exception:
            pass
        # Geometry may grow/shrink; re-place on the current monitor.
        self._refit_to_content()

    def apply_status(self, payload: dict[str, Any] | None) -> None:
        """Apply a RecordingSession UIA status payload on the Tk thread."""
        if not isinstance(payload, dict) or self._destroyed:
            return
        state = payload.get("state")
        if isinstance(state, str) and state:
            self.set_state(state)
        pulse = payload.get("pulse")
        if isinstance(pulse, str) and pulse:
            self.pulse(pulse)
        bg = payload.get("bg")
        if isinstance(bg, (list, tuple)):
            self.set_bg_activities(bg)
        elif "bg" in payload:
            self.set_bg_activities(None)
        self.set_efp_label(
            str(payload.get("efp_name") or ""),
            str(payload.get("efp_value") or ""),
            control_type=str(payload.get("efp_control_type") or ""),
            scroll=str(payload.get("efp_scroll") or ""),
            efp_parent=str(payload.get("efp_parent") or ""),
            pending=bool(payload.get("efp_pending")),
        )

    def _apply_led_color(self, color: str) -> None:
        self._ring_color = str(color)
        if self._led is not None:
            try:
                self._led.configure(text_color=color)
            except Exception:
                pass
        canvas = self._ring_canvas
        oval_id = self._ring_oval_id
        if canvas is None or oval_id is None:
            return
        try:
            canvas.itemconfigure(oval_id, outline=color)
        except Exception:
            pass

    def _cancel_pulse(self) -> None:
        after_id = self._pulse_after_id
        self._pulse_after_id = None
        if after_id is None:
            return
        try:
            self._master.after_cancel(after_id)
        except Exception:
            pass

    def _remember_hwnds(self) -> None:
        """Cache outer HWNDs on the Tk thread for capture-time hide/affinity checks."""
        if self._destroyed:
            return
        try:
            led = _toplevel_hwnd(self._window) if self._window is not None else 0
        except Exception:
            led = 0
        try:
            ring = _toplevel_hwnd(self._ring_window) if self._ring_window is not None else 0
        except Exception:
            ring = 0
        self._led_hwnd = int(led)
        self._ring_hwnd = int(ring)

    def _excluded_by_display_affinity(self) -> bool:
        """True when both HUD windows are already left out of BitBlt captures."""
        hwnds = (int(self._led_hwnd), int(self._ring_hwnd))
        if any(hwnd <= 0 for hwnd in hwnds):
            return False
        return all(_display_affinity_excludes(hwnd) for hwnd in hwnds)

    def _hide_now(self) -> None:
        """Hide the LED and cursor ring. Capture thread; uses cached HWNDs only."""
        if self._destroyed or self._capture_hidden:
            return
        hwnds = [hwnd for hwnd in (int(self._led_hwnd), int(self._ring_hwnd)) if hwnd > 0]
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
        """Restore the LED and cursor ring after a grab."""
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

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        _unregister_recording_hud(self)
        for hwnd in list(self._hidden_hwnds):
            _capture_hidden_hwnds.discard(int(hwnd))
        self._hidden_hwnds = []
        self._capture_hidden = False
        self._cancel_poll()
        self._cancel_ring_poll()
        self._cancel_pulse()
        win = self._window
        ring = self._ring_window
        self._window = None
        self._ring_window = None
        self._ring_canvas = None
        self._ring_oval_id = None
        self._led = None
        self._bg_label = None
        self._label = None
        self._row = None
        if ring is not None:
            try:
                ring.destroy()
            except Exception:
                pass
        if win is None:
            return
        try:
            win.destroy()
        except Exception:
            pass
