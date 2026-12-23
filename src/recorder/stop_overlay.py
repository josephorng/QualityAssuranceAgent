"""Edge-reveal controls: hidden until the cursor hits the top screen border."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable

import customtkinter as ctk
import tkinter as tk
import mss
import pyautogui

from src.recorder.hotkey import RECORDING_HOTKEY_DISPLAY

# Windows: keep recording HUD out of BitBlt/mss screenshots (Win10 2004+).
# Skip on RDP / Enhanced Session / VM guests — those view paths treat the
# affinity as "not on a monitor", so the UIA LED + EFP strip vanish.
# While affinity is off, mss grabs hide the LED and cursor ring for the
# BitBlt itself so the recording still does not contain them.
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_SW_HIDE = 0
_SW_SHOWNA = 8
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_LWA_ALPHA = 0x00000002
_SM_REMOTESESSION = 0x1000
# Keep the cursor ring above context menus / 快顯視窗 in the topmost band.
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_SWP_NOOWNERZORDER = 0x0200
# "0" / "false" / "no" forces the strip into capture (and onto RDP/VM viewers).
_UIA_STATUS_EXCLUDE_FROM_CAPTURE_ENV = "CUA_UIA_STATUS_EXCLUDE_FROM_CAPTURE"
_VM_PRODUCT_MARKERS = (
    "virtual",
    "vmware",
    "virtualbox",
    "vbox",
    "hyper-v",
    "hyperv",
    "kvm",
    "qemu",
    "xen",
    "parallels",
    "bochs",
)

_UIA_LED_COLORS = {
    "red": "#e74c3c",
    "yellow": "#f1c40f",
    "green": "#2ecc71",
}
_UIA_LED_PULSE_COLORS = {
    "attach": "#27ae60",
    "miss": "#e67e22",
}
_UIA_LED_SIZE = 14
_UIA_STATUS_PULSE_MS = 350
# Hollow ring that tracks the cursor tip and mirrors LED / pulse colors.
_UIA_CURSOR_RING_SIZE = 24
_UIA_CURSOR_RING_STROKE = 3
_UIA_CURSOR_RING_POLL_MS = 50
# Chromakey for Tk ``-transparentcolor`` (must not match ring outline colors).
_UIA_CURSOR_RING_CHROMA = "#ff00ff"
# EFP (+ parent/scroll) strip; keep generous so the plate can grow to fit.
_UIA_EFP_LABEL_WIDTH = 256
_UIA_BG_LABEL_WIDTH = 36
_UIA_BG_LABEL_COLOR = "#f39c12"
_UIA_STATUS_MIN_WIDTH = 240
_UIA_STATUS_MIN_HEIGHT = 32

_EDGE_TRIGGER_PX = 4
_HIDE_DELAY_MS = 450
_POLL_MS = 80
_UIA_STATUS_POLL_MS = 120
_OVERLAY_MARGIN = 16
_UIA_STATUS_CURSOR_PAD_PX = 20
_UIA_STATUS_SLOTS = ("center", "left", "right")
# Inflate overlay rects so a click target is treated as overlapping before it is fully covered.
_REPLAY_OVERLAY_POINTER_PAD_PX = 20
_REPLAY_CONTROL_SLOTS = ("center", "left", "right")
_REPLAY_BADGE_SLOTS = ("left", "center")
_REPLAY_BADGE_AVOID_REACH_PX = 8
_REPLAY_BADGE_AVOID_HOLD_S = 2.0
_REPLAY_BADGE_POLL_MS = 80
_MONITORS_CACHE_TTL_S = 2.0
_STEP_SNIPPET_LIMIT = 42
_STEP_ERROR_LIMIT = 160
_ERROR_SHOW_MS = 3000

_REPLAY_FRAME_COLOR = "#e6a700"
_REPLAY_FRAME_YOLO_OCR_COLOR = "#f472b6"
_REPLAY_FRAME_THICKNESS = 4
_REPLAY_FRAME_BADGE_TEXT = "重播中"
_REPLAY_FRAME_BADGE_MARGIN = 12
_REPLAY_FRAME_BADGE_FG = "#1a1a1a"
_REPLAY_FRAME_HARDEN_MS = 50
_REPLAY_FRAME_BADGE_MIN_WIDTH = 120
_REPLAY_FRAME_BADGE_MIN_HEIGHT = 28

_monitors_cache: list[dict[str, int]] = []
_monitors_cache_at = 0.0


def clip_step_snippet(text: str, *, limit: int = _STEP_SNIPPET_LIMIT) -> str:
    """Collapse whitespace and shorten a step instruction for the overlay label."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 1:
        return "…"
    return cleaned[: limit - 1] + "…"


def _read_monitors() -> list[dict[str, int]]:
    try:
        with mss.mss() as sct:
            return [
                {
                    "left": int(mon["left"]),
                    "top": int(mon["top"]),
                    "width": int(mon["width"]),
                    "height": int(mon["height"]),
                }
                for mon in sct.monitors[1:]
            ]
    except Exception:
        return []


def _cached_monitors(*, force: bool = False) -> list[dict[str, int]]:
    import time

    global _monitors_cache, _monitors_cache_at
    now = time.monotonic()
    if force or not _monitors_cache or now - _monitors_cache_at > _MONITORS_CACHE_TTL_S:
        _monitors_cache = _read_monitors()
        _monitors_cache_at = now
    return _monitors_cache


def _monitor_for_point(
    x: int,
    y: int,
    *,
    monitors: list[dict[str, int]] | None = None,
) -> dict[str, int] | None:
    rows = monitors if monitors is not None else _cached_monitors()
    for mon in rows:
        left = int(mon["left"])
        top = int(mon["top"])
        width = int(mon["width"])
        height = int(mon["height"])
        if left <= x < left + width and top <= y < top + height:
            return mon
    return rows[0] if rows else None


def _monitor_key(mon: dict[str, int] | None) -> tuple[int, int, int, int] | None:
    if mon is None:
        return None
    return (
        int(mon["left"]),
        int(mon["top"]),
        int(mon["width"]),
        int(mon["height"]),
    )


def _top_center_geometry(
    mon: dict[str, int],
    width: int,
    height: int,
    *,
    margin: int = _OVERLAY_MARGIN,
) -> tuple[int, int, int, int]:
    """Return (width, height, x, y) for a top-centered strip on ``mon``."""
    ox = int(mon["left"]) + max(margin, (int(mon["width"]) - width) // 2)
    oy = int(mon["top"]) + margin
    return width, height, ox, oy


def _top_edge_geometry(
    mon: dict[str, int],
    width: int,
    height: int,
    slot: str = "center",
    *,
    margin: int = _OVERLAY_MARGIN,
) -> tuple[int, int, int, int]:
    """Return (width, height, x, y) for a top-edge strip slot on ``mon``."""
    key = str(slot or "center").strip().lower()
    if key not in _UIA_STATUS_SLOTS:
        key = "center"
    left = int(mon["left"])
    top = int(mon["top"])
    mon_w = int(mon["width"])
    oy = top + margin
    if key == "left":
        ox = left + margin
    elif key == "right":
        ox = left + max(margin, mon_w - width - margin)
    else:
        ox = left + max(margin, (mon_w - width) // 2)
    return width, height, ox, oy


def _rect_contains(
    x: int,
    y: int,
    ox: int,
    oy: int,
    width: int,
    height: int,
    *,
    pad: int = 0,
) -> bool:
    """True when ``(x, y)`` lies inside the rect inflated by ``pad``."""
    pad_i = max(0, int(pad))
    return (
        int(ox) - pad_i <= int(x) < int(ox) + int(width) + pad_i
        and int(oy) - pad_i <= int(y) < int(oy) + int(height) + pad_i
    )


def replay_control_geometry(
    mon: dict[str, int],
    width: int,
    height: int,
    slot: str = "center",
    *,
    margin: int = _OVERLAY_MARGIN,
) -> tuple[int, int, int, int]:
    """Return (width, height, x, y) for a top-edge replay control strip slot."""
    key = str(slot or "center").strip().lower()
    if key not in _REPLAY_CONTROL_SLOTS:
        key = "center"
    return _top_edge_geometry(mon, width, height, key, margin=margin)


def replay_control_slot_for_point(
    mon: dict[str, int],
    width: int,
    height: int,
    x: int,
    y: int,
    *,
    pad: int = _REPLAY_OVERLAY_POINTER_PAD_PX,
    margin: int = _OVERLAY_MARGIN,
) -> str:
    """Keep the replay control strip on the top edge, preferring top-middle.

    When a click would land on the centered strip, shift along the top so the
    overlay stays above the bottom border.
    """
    _w, _h, ox, oy = replay_control_geometry(
        mon, width, height, "center", margin=margin
    )
    if not _rect_contains(x, y, ox, oy, width, height, pad=pad):
        return "center"
    for slot in ("right", "left"):
        _sw, _sh, sox, soy = replay_control_geometry(
            mon, width, height, slot, margin=margin
        )
        if not _rect_contains(x, y, sox, soy, width, height, pad=pad):
            return slot
    return "center"


def replay_frame_badge_origin(
    mon: dict[str, int],
    *,
    margin: int = _REPLAY_FRAME_BADGE_MARGIN,
    slot: str = "left",
    width: int | None = None,
    height: int | None = None,
) -> tuple[int, int]:
    """Top-edge screen origin for the replay badge on ``mon``."""
    del height
    key = str(slot or "left").strip().lower()
    if key not in _REPLAY_BADGE_SLOTS:
        key = "left"
    left = int(mon["left"])
    top = int(mon["top"])
    pad = max(0, int(margin))
    oy = top + pad
    if key == "center":
        badge_w = max(0, int(width or _REPLAY_FRAME_BADGE_MIN_WIDTH))
        ox = left + max(pad, (int(mon["width"]) - badge_w) // 2)
    else:
        ox = left + pad
    return ox, oy


def replay_badge_slot_for_point(
    mon: dict[str, int],
    width: int,
    height: int,
    x: int,
    y: int,
    *,
    pad: int = _REPLAY_OVERLAY_POINTER_PAD_PX,
    margin: int = _REPLAY_FRAME_BADGE_MARGIN,
) -> str:
    """Keep the replay badge top-left unless a click would land on it."""
    ox, oy = replay_frame_badge_origin(mon, margin=margin, slot="left")
    if not _rect_contains(x, y, ox, oy, width, height, pad=pad):
        return "left"
    return "center"


def _uia_status_slot_for_cursor(
    mon: dict[str, int],
    width: int,
    height: int,
    cx: int,
    cy: int,
    *,
    pad: int = _UIA_STATUS_CURSOR_PAD_PX,
    margin: int = _OVERLAY_MARGIN,
) -> str:
    """Pick a top-edge slot that keeps the strip clear of the cursor."""
    _w, _h, ox, oy = _top_edge_geometry(
        mon, width, height, "center", margin=margin
    )
    if not _rect_contains(cx, cy, ox, oy, width, height, pad=pad):
        return "center"

    left = int(mon["left"])
    mon_w = int(mon["width"])
    center_x = left + mon_w / 2.0
    # Prefer the side farther from the cursor so the strip jumps away once.
    primary = "left" if float(cx) >= center_x else "right"
    secondary = "right" if primary == "left" else "left"
    for slot in (primary, secondary):
        _w, _h, sox, soy = _top_edge_geometry(
            mon, width, height, slot, margin=margin
        )
        if not _rect_contains(cx, cy, sox, soy, width, height, pad=pad):
            return slot
    return primary


def _fallback_monitor(win: Any | None = None) -> dict[str, int]:
    if win is not None:
        try:
            return {
                "left": 0,
                "top": 0,
                "width": int(win.winfo_screenwidth()),
                "height": int(win.winfo_screenheight()),
            }
        except Exception:
            pass
    return {"left": 0, "top": 0, "width": 1280, "height": 720}


def resolve_replay_frame_monitors(
    monitor_indices: list[int] | None,
    *,
    monitors: list[dict[str, int]] | None = None,
) -> list[dict[str, int]]:
    """Map 1-based mss indices to physical monitor rects; empty indices → all."""
    rows = list(monitors) if monitors is not None else list(_cached_monitors(force=True))
    if not rows:
        return []
    if not monitor_indices:
        return rows
    out: list[dict[str, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for raw in monitor_indices:
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            continue
        pos = idx - 1
        if pos < 0 or pos >= len(rows):
            continue
        mon = rows[pos]
        key = _monitor_key(mon)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(mon)
    return out if out else rows


def replay_frame_strip_geometries(
    mon: dict[str, int],
    *,
    thickness: int = _REPLAY_FRAME_THICKNESS,
) -> list[tuple[int, int, int, int]]:
    """Return ``(width, height, x, y)`` for top, bottom, left, right edge strips."""
    left = int(mon["left"])
    top = int(mon["top"])
    width = max(0, int(mon["width"]))
    height = max(0, int(mon["height"]))
    t = max(1, int(thickness))
    if width <= 0 or height <= 0:
        return []
    t = min(t, max(1, width // 2), max(1, height // 2))
    side_h = max(0, height - 2 * t)
    return [
        (width, t, left, top),
        (width, t, left, top + height - t),
        (t, side_h, left, top + t),
        (t, side_h, left + width - t, top + t),
    ]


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


class RecordingStopOverlay(_EdgeRevealOverlay):
    """Topmost stop control that appears only when the mouse touches the top edge."""

    def __init__(
        self,
        master: Any,
        *,
        on_stop: Callable[[], None],
        hotkey_hint: str = RECORDING_HOTKEY_DISPLAY,
    ) -> None:
        self._on_stop = on_stop
        self._hotkey_hint = hotkey_hint
        super().__init__(master)

    def _build(self, master: Any) -> None:
        win = ctk.CTkToplevel(master)
        self._window = win
        win.title("錄製中")
        win.resizable(False, False)
        win.attributes("-topmost", True)
        try:
            win.overrideredirect(True)
        except Exception:
            pass
        try:
            win.transient(master.winfo_toplevel())
        except Exception:
            pass

        frame = ctk.CTkFrame(win, corner_radius=10)
        frame.pack(fill="both", expand=True, padx=2, pady=2)

        ctk.CTkLabel(
            frame,
            text="錄製中",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 2))
        ctk.CTkLabel(
            frame,
            text=f"按 {self._hotkey_hint} 也可停止",
            font=ctk.CTkFont(size=11),
            text_color=("gray30", "gray65"),
        ).pack(anchor="w", pady=(0, 10), padx=14)

        ctk.CTkButton(
            frame,
            text="停止錄製",
            width=160,
            height=34,
            fg_color=("#c0392b", "#a93226"),
            hover_color=("#a93226", "#922b21"),
            command=self._handle_stop,
        ).pack(padx=14, pady=(0, 14))

    def _handle_stop(self) -> None:
        try:
            self._on_stop()
        except Exception:
            pass


def _toplevel_hwnd(win: Any) -> int:
    """Outer Win32 HWND for a Tk/CTk window (``winfo_id`` is often an inner frame)."""
    if os.name != "nt":
        return 0
    try:
        hwnd = int(win.winfo_id())
    except Exception:
        return 0
    if hwnd <= 0:
        return 0
    try:
        # GA_ROOT = 2
        root = int(ctypes.windll.user32.GetAncestor(hwnd, 2))
        if root > 0:
            return root
    except Exception:
        pass
    return hwnd


def _env_flag_disabled(name: str) -> bool:
    raw = str(os.environ.get(name, "") or "").strip().lower()
    return raw in {"0", "false", "no", "off"}


def _is_remote_display_session() -> bool:
    """True for RDP and Hyper-V Enhanced Session (capture-style remoting)."""
    if os.name != "nt":
        return False
    try:
        if int(ctypes.windll.user32.GetSystemMetrics(_SM_REMOTESESSION)):
            return True
    except Exception:
        pass
    session = str(os.environ.get("SESSIONNAME", "") or "").strip().upper()
    return session.startswith("RDP-")


def _is_virtual_machine_guest() -> bool:
    """Best-effort guest hypervisor detection via SystemProductName."""
    if os.name != "nt":
        return False
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\SystemInformation",
        ) as key:
            product, _ = winreg.QueryValueEx(key, "SystemProductName")
    except OSError:
        return False
    blob = str(product or "").strip().lower()
    if not blob:
        return False
    return any(marker in blob for marker in _VM_PRODUCT_MARKERS)


def _should_exclude_uia_status_from_capture() -> bool:
    """Whether the UIA status strip may use WDA_EXCLUDEFROMCAPTURE."""
    if _env_flag_disabled(_UIA_STATUS_EXCLUDE_FROM_CAPTURE_ENV):
        return False
    if _is_remote_display_session():
        return False
    if _is_virtual_machine_guest():
        return False
    return True


def _apply_exclude_from_capture(win: Any) -> None:
    if not _should_exclude_uia_status_from_capture():
        return
    hwnd = _toplevel_hwnd(win)
    if hwnd <= 0:
        return
    try:
        ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, _WDA_EXCLUDEFROMCAPTURE)
    except Exception:
        pass


# HWNDs hidden for an in-flight mss grab. Pin/show paths must not reveal them.
_capture_hidden_hwnds: set[int] = set()
_live_recording_huds: list[Any] = []
_live_replay_overlays: list[Any] = []
_hud_registry_lock = threading.Lock()
_hud_capture_lock = threading.RLock()
_hud_capture_depth = 0
_mss_grab_wrapped = False


def _display_affinity_excludes(hwnd: int) -> bool:
    """True when ``hwnd`` is already omitted from BitBlt/mss captures."""
    if os.name != "nt" or int(hwnd) <= 0:
        return False
    affinity = ctypes.c_uint(0)
    try:
        ok = ctypes.windll.user32.GetWindowDisplayAffinity(int(hwnd), ctypes.byref(affinity))
    except Exception:
        return False
    return bool(ok) and int(affinity.value) == _WDA_EXCLUDEFROMCAPTURE


def _install_mss_grab_guard() -> None:
    """Hide a visible recording HUD for the duration of each mss grab."""
    global _mss_grab_wrapped
    if _mss_grab_wrapped:
        return
    from mss.base import MSSBase

    original_grab = MSSBase.grab

    def grab(self: Any, monitor: Any, /) -> Any:
        with _suspend_recording_hud_for_capture():
            return original_grab(self, monitor)

    MSSBase.grab = grab  # type: ignore[method-assign]
    _mss_grab_wrapped = True


def _register_recording_hud(hud: Any) -> None:
    with _hud_registry_lock:
        if hud not in _live_recording_huds:
            _live_recording_huds.append(hud)
    if os.name == "nt":
        try:
            _install_mss_grab_guard()
        except Exception:
            pass


def _unregister_recording_hud(hud: Any) -> None:
    with _hud_registry_lock:
        _live_recording_huds[:] = [item for item in _live_recording_huds if item is not hud]


def _register_replay_overlay(overlay: Any) -> None:
    with _hud_registry_lock:
        if overlay not in _live_replay_overlays:
            _live_replay_overlays.append(overlay)
    if os.name == "nt":
        try:
            _install_mss_grab_guard()
        except Exception:
            pass


def _unregister_replay_overlay(overlay: Any) -> None:
    with _hud_registry_lock:
        _live_replay_overlays[:] = [
            item for item in _live_replay_overlays if item is not overlay
        ]


@contextmanager
def _suspend_recording_hud_for_capture():
    """Drop recording HUD / replay overlays out of one BitBlt when needed.

    Recording HUD hides only when display-affinity exclusion is missing.
    Replay overlays always hide for the grab: affinity alone has left the
    amber/pink badge inside ``yolo_ocr`` captures on this machine.
    """
    with _hud_registry_lock:
        huds = [hud for hud in _live_recording_huds if not getattr(hud, "_destroyed", False)]
        replays = [
            o for o in _live_replay_overlays if not getattr(o, "_destroyed", False)
        ]
    needs_hide: list[Any] = []
    for hud in huds:
        try:
            excluded = bool(hud._excluded_by_display_affinity())
        except Exception:
            excluded = False
        if not excluded:
            needs_hide.append(hud)
    # Always suspend replay frames/badge for the BitBlt itself.
    needs_hide.extend(replays)
    if not needs_hide:
        yield
        return
    global _hud_capture_depth
    with _hud_capture_lock:
        _hud_capture_depth += 1
        if _hud_capture_depth == 1:
            for hud in needs_hide:
                try:
                    hud._hide_now()
                except Exception:
                    pass
        try:
            yield
        finally:
            _hud_capture_depth -= 1
            if _hud_capture_depth == 0:
                for hud in needs_hide:
                    try:
                        hud._show_now()
                    except Exception:
                        pass


def _apply_click_through(win: Any) -> None:
    hwnd = _toplevel_hwnd(win)
    if hwnd <= 0:
        return
    try:
        user32 = ctypes.windll.user32
        style = int(user32.GetWindowLongW(hwnd, _GWL_EXSTYLE))
        style |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW
        user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style)
        # Setting WS_EX_LAYERED without an alpha update can blank the window on
        # some VM display adapters; keep the strip fully opaque.
        user32.SetLayeredWindowAttributes(hwnd, 0, 255, _LWA_ALPHA)
    except Exception:
        pass


def _pin_window_topmost(
    win: Any,
    *,
    x: int | None = None,
    y: int | None = None,
    width: int | None = None,
    height: int | None = None,
) -> bool:
    """Force ``win`` to the top of the topmost Z-band (above 快顯視窗).

    Optional geometry args move/resize in the same ``SetWindowPos`` call so a
    follow-tick cannot leave the ring buried under a newly raised popup.
    """
    if os.name != "nt":
        return False
    hwnd = _toplevel_hwnd(win)
    if hwnd <= 0:
        return False
    flags = _SWP_NOACTIVATE | _SWP_SHOWWINDOW | _SWP_NOOWNERZORDER
    if hwnd in _capture_hidden_hwnds:
        flags &= ~_SWP_SHOWWINDOW
    ox = 0 if x is None else int(x)
    oy = 0 if y is None else int(y)
    ow = 0 if width is None else int(width)
    oh = 0 if height is None else int(height)
    if x is None or y is None:
        flags |= _SWP_NOMOVE
    if width is None or height is None:
        flags |= _SWP_NOSIZE
    try:
        ok = bool(
            ctypes.windll.user32.SetWindowPos(
                hwnd,
                _HWND_TOPMOST,
                ox,
                oy,
                ow,
                oh,
                flags,
            )
        )
    except Exception:
        return False
    if not ok:
        return False
    if hwnd in _capture_hidden_hwnds:
        try:
            ctypes.windll.user32.ShowWindow(hwnd, _SW_HIDE)
        except Exception:
            pass
        return True
    try:
        win.attributes("-topmost", True)
    except Exception:
        pass
    return True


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


class ReplayControlOverlay(_EdgeRevealOverlay):
    """Pause, stop, and edit controls for a replay, revealed at the top screen edge."""

    def __init__(
        self,
        master: Any,
        *,
        on_pause: Callable[[], None],
        on_resume: Callable[[], None],
        on_stop: Callable[[], None],
        on_edit: Callable[[], None],
        on_previous: Callable[[], None],
        on_next: Callable[[], None],
        on_delete: Callable[[], None] | None = None,
        on_rerecord: Callable[[], None] | None = None,
        on_insert_rerecord: Callable[[], None] | None = None,
        on_cancel_rerecord: Callable[[], None] | None = None,
        on_finish_rerecord: Callable[[], None] | None = None,
        on_hold_pause: Callable[[], None] | None = None,
        on_save_edit: Callable[[str, list[str], bool, bool], bool] | None = None,
        on_open_report: Callable[[], None] | None = None,
        edit_enabled: bool = False,
    ) -> None:
        self._on_pause = on_pause
        self._on_resume = on_resume
        self._on_stop = on_stop
        self._on_edit = on_edit
        self._on_delete = on_delete
        self._on_rerecord = on_rerecord
        self._on_insert_rerecord = on_insert_rerecord
        self._on_cancel_rerecord = on_cancel_rerecord
        self._on_finish_rerecord = on_finish_rerecord
        self._on_previous = on_previous
        self._on_next = on_next
        self._on_hold_pause = on_hold_pause
        self._on_save_edit = on_save_edit
        self._on_open_report = on_open_report
        self._paused = False
        self._editing = False
        self._rerecording = False
        self._edit_enabled = edit_enabled
        self._shown_error = ""
        self._error_show_after_id: str | None = None
        self._countdown_active = False
        self._slot = "center"
        self._countdown_label: ctk.CTkLabel | None = None
        self._nav_index: int | None = None
        self._nav_total = 0
        self._step_label: ctk.CTkLabel | None = None
        self._error_label: ctk.CTkLabel | None = None
        self._nav_frame: ctk.CTkFrame | None = None
        self._pause_btn: ctk.CTkButton | None = None
        self._hold_pause_btn: ctk.CTkButton | None = None
        self._stop_btn: ctk.CTkButton | None = None
        self._edit_btn: ctk.CTkButton | None = None
        self._rerecord_btn: ctk.CTkButton | None = None
        self._insert_rerecord_btn: ctk.CTkButton | None = None
        self._cancel_rerecord_btn: ctk.CTkButton | None = None
        self._finish_rerecord_btn: ctk.CTkButton | None = None
        self._delete_btn: ctk.CTkButton | None = None
        self._prev_btn: ctk.CTkButton | None = None
        self._next_btn: ctk.CTkButton | None = None
        self._edit_frame: ctk.CTkFrame | None = None
        self._instruction_box: ctk.CTkTextbox | None = None
        self._checks_empty: ctk.CTkLabel | None = None
        self._checks_scroll: ctk.CTkScrollableFrame | None = None
        self._check_vars: list[tuple[tk.BooleanVar, str]] = []
        self._skip_on_fail_var: tk.BooleanVar | None = None
        self._continue_only_on_fail_var: tk.BooleanVar | None = None
        self._fail_policy_frame: ctk.CTkFrame | None = None
        self._edit_message: ctk.CTkLabel | None = None
        self._rerecord_status: ctk.CTkLabel | None = None
        super().__init__(master)

    def _min_size(self) -> tuple[int, int]:
        return (620, 196)

    def _build(self, master: Any) -> None:
        win = ctk.CTkToplevel(master)
        self._window = win
        win.title("執行中")
        win.resizable(False, False)
        win.attributes("-topmost", True)
        try:
            win.overrideredirect(True)
        except Exception:
            pass
        try:
            win.transient(master.winfo_toplevel())
        except Exception:
            pass

        frame = ctk.CTkFrame(win, corner_radius=10)
        frame.pack(fill="both", expand=True, padx=2, pady=2)

        ctk.CTkLabel(
            frame,
            text="執行中",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 2))
        self._step_label = ctk.CTkLabel(
            frame,
            text="尚未開始",
            font=ctk.CTkFont(size=11),
            text_color=("gray30", "gray65"),
            wraplength=292,
            justify="left",
            anchor="w",
        )
        self._step_label.pack(anchor="w", padx=14, pady=(0, 8), fill="x")
        self._error_label = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("#b91c1c", "#f87171"),
            wraplength=292,
            justify="left",
            anchor="w",
        )
        self._countdown_label = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=("#9a6700", "#d4a72c"),
            anchor="w",
        )

        nav = ctk.CTkFrame(frame, fg_color="transparent")
        self._nav_frame = nav
        nav.pack(padx=14, pady=(0, 8), fill="x")
        self._prev_btn = ctk.CTkButton(
            nav,
            text="上一步",
            width=100,
            height=32,
            command=self._handle_previous,
            state="disabled",
        )
        self._prev_btn.pack(side="left", padx=(0, 8))
        self._next_btn = ctk.CTkButton(
            nav,
            text="下一步",
            width=100,
            height=32,
            command=self._handle_next,
            state="disabled",
        )
        self._next_btn.pack(side="left")

        edit = ctk.CTkFrame(frame, fg_color="transparent")
        self._edit_frame = edit
        ctk.CTkLabel(edit, text="指令", anchor="w").pack(anchor="w")
        self._instruction_box = ctk.CTkTextbox(edit, width=312, height=52)
        self._instruction_box.pack(fill="x", pady=(0, 6))
        policy = ctk.CTkFrame(edit, fg_color="transparent")
        self._fail_policy_frame = policy
        policy.pack(anchor="w", fill="x", pady=(0, 6))
        ctk.CTkLabel(policy, text="步驟選項", anchor="w").pack(anchor="w")
        self._skip_on_fail_var = tk.BooleanVar(master=win, value=False)
        self._continue_only_on_fail_var = tk.BooleanVar(master=win, value=False)
        ctk.CTkCheckBox(
            policy,
            text="失敗可跳過",
            variable=self._skip_on_fail_var,
            command=self._on_skip_on_fail_toggled,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(2, 0))
        ctk.CTkCheckBox(
            policy,
            text="失敗才繼續",
            variable=self._continue_only_on_fail_var,
            command=self._on_continue_only_on_fail_toggled,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(2, 0))
        ctk.CTkLabel(edit, text="驗證檢查", anchor="w").pack(anchor="w")
        self._checks_empty = ctk.CTkLabel(
            edit,
            text="這個步驟沒有驗證檢查",
            font=ctk.CTkFont(size=11),
            text_color=("gray30", "gray65"),
            anchor="w",
        )
        self._edit_message = ctk.CTkLabel(
            edit,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("#b91c1c", "#f87171"),
            wraplength=292,
            justify="left",
            anchor="w",
        )
        self._edit_message.pack(anchor="w", fill="x", pady=(0, 6))
        edit_buttons = ctk.CTkFrame(edit, fg_color="transparent")
        edit_buttons.pack(anchor="w")
        ctk.CTkButton(
            edit_buttons,
            text="儲存",
            width=88,
            height=32,
            command=self._handle_save_edit,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            edit_buttons,
            text="取消",
            width=88,
            height=32,
            command=self._handle_cancel_edit,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            edit_buttons,
            text="完整報告",
            width=100,
            height=32,
            command=self._handle_open_report,
        ).pack(side="left")

        buttons = ctk.CTkFrame(frame, fg_color="transparent")
        buttons.pack(padx=14, pady=(0, 14), fill="x")
        self._pause_btn = ctk.CTkButton(
            buttons,
            text="暫停",
            width=88,
            height=34,
            command=self._handle_pause,
        )
        self._pause_btn.pack(side="left", padx=(0, 8))
        self._hold_pause_btn = ctk.CTkButton(
            buttons,
            text="停止倒數",
            width=100,
            height=34,
            command=self._handle_hold_pause,
        )
        self._stop_btn = ctk.CTkButton(
            buttons,
            text="停止",
            width=88,
            height=34,
            fg_color=("#c0392b", "#a93226"),
            hover_color=("#a93226", "#922b21"),
            command=self._handle_stop,
        )
        self._stop_btn.pack(side="left", padx=(0, 8))
        self._edit_btn = ctk.CTkButton(
            buttons,
            text="編輯步驟",
            width=100,
            height=34,
            command=self._handle_edit,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._edit_btn.pack(side="left", padx=(0, 8))
        self._rerecord_btn = ctk.CTkButton(
            buttons,
            text="重新錄製",
            width=100,
            height=34,
            command=self._handle_rerecord,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._rerecord_btn.pack(side="left", padx=(0, 8))
        self._insert_rerecord_btn = ctk.CTkButton(
            buttons,
            text="插入錄製",
            width=100,
            height=34,
            command=self._handle_insert_rerecord,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._insert_rerecord_btn.pack(side="left", padx=(0, 8))
        self._finish_rerecord_btn = ctk.CTkButton(
            buttons,
            text="完成錄製",
            width=100,
            height=34,
            fg_color=("#1f6feb", "#1f6feb"),
            hover_color=("#1158c7", "#1158c7"),
            command=self._handle_finish_rerecord,
        )
        self._cancel_rerecord_btn = ctk.CTkButton(
            buttons,
            text="取消錄製",
            width=100,
            height=34,
            fg_color=("#6e7781", "#6e7781"),
            hover_color=("#57606a", "#57606a"),
            command=self._handle_cancel_rerecord,
        )
        self._delete_btn = ctk.CTkButton(
            buttons,
            text="刪除步驟",
            width=100,
            height=34,
            fg_color=("#7f1d1d", "#7f1d1d"),
            hover_color=("#991b1b", "#991b1b"),
            command=self._handle_delete,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._delete_btn.pack(side="left")
        self._rerecord_status = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("#0969da", "#58a6ff"),
            wraplength=292,
            justify="left",
            anchor="w",
        )

    def _reveal_near_cursor(self, x: int, y: int) -> None:
        win = self._window
        if win is None:
            return
        mon = self._monitor_for_point(x, y) or _fallback_monitor(win)
        self._place_on_monitor(mon, reveal=True)

    def _place_on_monitor(self, mon: dict[str, int], *, reveal: bool = False) -> None:
        win = self._window
        if win is None:
            return
        width, height, ox, oy = replay_control_geometry(
            mon, self._width, self._height, self._slot
        )
        try:
            win.geometry(f"{width}x{height}+{ox}+{oy}")
            if reveal or self._visible:
                win.attributes("-topmost", True)
            if reveal and not self._visible:
                win.deiconify()
                win.lift()
                self._visible = True
        except Exception:
            pass

    def avoid_pointer(self, x: int, y: int) -> None:
        """Keep the strip on the top edge and off the click point."""
        if self._destroyed:
            return
        win = self._window
        mon = self._monitor_for_point(int(x), int(y)) or _fallback_monitor(win)
        self._slot = replay_control_slot_for_point(
            mon, self._width, self._height, int(x), int(y)
        )
        if self._visible:
            self._place_on_monitor(mon, reveal=False)

    def _hide(self) -> None:
        was_visible = self._visible
        super()._hide()
        if was_visible and not self._visible:
            self._slot = "center"

    def set_paused(self, paused: bool) -> None:
        """Switch the pause button between 暫停 and 繼續."""
        self._paused = paused
        button = self._pause_btn
        if button is None or self._destroyed:
            return
        if paused:
            button.configure(text="繼續", command=self._handle_resume)
        else:
            button.configure(text="暫停", command=self._handle_pause)

    def set_countdown(self, seconds: int | None) -> None:
        """Show ``N 秒後繼續`` and keep the overlay up until the countdown ends."""
        label = self._countdown_label
        if label is None or self._destroyed:
            return
        if seconds is None or seconds <= 0:
            self._countdown_active = False
            try:
                label.pack_forget()
            except Exception:
                pass
            self._set_hold_pause_visible(False)
            self._measure_and_hide_if_hidden()
            if not self.is_editing():
                self._pinned = False
                self._hide_if_cursor_away()
            return
        self._cancel_error_show()
        self._countdown_active = True
        self._pinned = True
        label.configure(text=f"{int(seconds)} 秒後繼續")
        try:
            if not label.winfo_ismapped():
                pack_kwargs: dict[str, Any] = {
                    "anchor": "w",
                    "padx": 14,
                    "pady": (0, 8),
                    "fill": "x",
                }
                if self._nav_frame is not None:
                    pack_kwargs["before"] = self._nav_frame
                label.pack(**pack_kwargs)
        except Exception:
            pass
        self._measure_and_hide_if_hidden()
        self._set_hold_pause_visible(True)
        if not self._visible:
            self.reveal()

    def _set_hold_pause_visible(self, visible: bool) -> None:
        button = self._hold_pause_btn
        if button is None or self._destroyed:
            return
        try:
            if visible:
                if not button.winfo_ismapped():
                    pack_kwargs: dict[str, Any] = {"side": "left", "padx": (0, 8)}
                    if self._stop_btn is not None:
                        pack_kwargs["before"] = self._stop_btn
                    button.pack(**pack_kwargs)
            else:
                button.pack_forget()
        except Exception:
            pass

    def _hide_if_cursor_away(self) -> None:
        try:
            pos = pyautogui.position()
            x, y = int(pos.x), int(pos.y)
        except Exception:
            self._hide()
            return
        if self._cursor_at_top_edge(x, y) or self._cursor_over_overlay(x, y):
            return
        self._hide()

    def set_edit_enabled(self, enabled: bool) -> None:
        """Enable edit/delete/re-record only when the running script is a recording folder."""
        self._edit_enabled = enabled
        self._sync_action_buttons()

    def _sync_action_buttons(self) -> None:
        """Enable/disable edit, delete, and re-record from current mode flags."""
        if self._destroyed:
            return
        editing = self.is_editing()
        rerecording = self.is_rerecording()
        base = "normal" if self._edit_enabled else "disabled"
        for button in (
            self._edit_btn,
            self._delete_btn,
            self._rerecord_btn,
            self._insert_rerecord_btn,
        ):
            if button is None:
                continue
            if not self._edit_enabled or editing or rerecording:
                button.configure(state="disabled")
            else:
                button.configure(state=base)
        pause = self._pause_btn
        if pause is not None:
            try:
                pause.configure(state="disabled" if rerecording else "normal")
            except Exception:
                pass
        finish = self._finish_rerecord_btn
        cancel = self._cancel_rerecord_btn
        try:
            if rerecording:
                if finish is not None and not finish.winfo_ismapped():
                    pack_kwargs: dict[str, Any] = {"side": "left", "padx": (0, 8)}
                    if self._delete_btn is not None:
                        pack_kwargs["before"] = self._delete_btn
                    finish.pack(**pack_kwargs)
                if cancel is not None and not cancel.winfo_ismapped():
                    pack_kwargs = {"side": "left", "padx": (0, 8)}
                    if self._delete_btn is not None:
                        pack_kwargs["before"] = self._delete_btn
                    cancel.pack(**pack_kwargs)
            else:
                if finish is not None:
                    finish.pack_forget()
                if cancel is not None:
                    cancel.pack_forget()
        except Exception:
            pass

    def set_step(
        self,
        index: int | None,
        snippet: str,
        total: int = 0,
        error: str = "",
    ) -> None:
        """Show the selected step as ``步驟 N / total`` plus a short instruction."""
        label = self._step_label
        if label is None or self._destroyed:
            return
        self._nav_index = index
        self._nav_total = max(0, int(total))
        if index is None:
            text = f"尚未開始 / {self._nav_total}" if self._nav_total else "尚未開始"
        else:
            text = f"步驟 {index + 1}"
            if self._nav_total:
                text = f"{text} / {self._nav_total}"
            clipped = clip_step_snippet(snippet)
            if clipped:
                text = f"{text}：{clipped}"
        label.configure(text=text)
        self._apply_error(error)
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if self._pinned and not self._visible:
            self.reveal()

    def destroy(self) -> None:
        self._cancel_error_show()
        if self.is_rerecording():
            try:
                if self._on_cancel_rerecord is not None:
                    self._on_cancel_rerecord()
            except Exception:
                pass
            self._rerecording = False
        super().destroy()

    def _apply_error(self, text: str) -> None:
        """Show ``text`` under the step, and keep the overlay up for a few seconds."""
        label = self._error_label
        if label is None or self._destroyed:
            return
        cleaned = clip_step_snippet(text, limit=_STEP_ERROR_LIMIT)
        if not cleaned:
            if (
                not self._countdown_active
                and not self.is_editing()
                and not self.is_rerecording()
            ):
                self._pinned = False
            self._shown_error = ""
            self._cancel_error_show()
            self._cancel_hide()
            try:
                label.pack_forget()
            except Exception:
                pass
            return
        label.configure(text=cleaned)
        try:
            if not label.winfo_ismapped():
                pack_kwargs: dict[str, Any] = {
                    "anchor": "w",
                    "padx": 14,
                    "pady": (0, 8),
                    "fill": "x",
                }
                if self._nav_frame is not None:
                    pack_kwargs["before"] = self._nav_frame
                label.pack(**pack_kwargs)
        except Exception:
            pass
        if cleaned == self._shown_error:
            return
        self._shown_error = cleaned
        self._begin_error_show()

    def _begin_error_show(self) -> None:
        """Pin the overlay, then let the normal edge hide resume after three seconds."""
        self._cancel_error_show()
        self._pinned = True
        try:
            self._error_show_after_id = self._master.after(_ERROR_SHOW_MS, self._end_error_show)
        except Exception:
            self._error_show_after_id = None

    def _cancel_error_show(self) -> None:
        after_id = self._error_show_after_id
        self._error_show_after_id = None
        if after_id is None:
            return
        try:
            self._master.after_cancel(after_id)
        except Exception:
            pass

    def _end_error_show(self) -> None:
        self._error_show_after_id = None
        if (
            self._destroyed
            or self._countdown_active
            or self.is_editing()
            or self.is_rerecording()
        ):
            return
        self._pinned = False
        self._hide_if_cursor_away()

    def is_editing(self) -> bool:
        """True while the instruction and verification checks are open."""
        return bool(getattr(self, "_editing", False))

    def is_rerecording(self) -> bool:
        """True while waiting for the user to perform a replacement gesture."""
        return bool(getattr(self, "_rerecording", False))

    def begin_rerecord(
        self,
        message: str = "請執行正確動作，完成後按「完成錄製」（Esc 取消）",
    ) -> None:
        """Pin the overlay and wait for live gestures until 完成錄製."""
        if self._destroyed:
            return
        if self.is_editing():
            self.end_edit()
        self._rerecording = True
        self._pinned = True
        self._cancel_error_show()
        self.set_rerecord_message(message)
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._visible:
            self.reveal()

    def end_rerecord(self) -> None:
        """Leave re-record mode without changing the recording."""
        self._rerecording = False
        label = self._rerecord_status
        if label is not None:
            try:
                label.pack_forget()
                label.configure(text="")
            except Exception:
                pass
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._countdown_active and not self.is_editing():
            self._pinned = False
            self._hide_if_cursor_away()

    def set_rerecord_message(self, text: str) -> None:
        """Show status under the step while re-recording."""
        label = self._rerecord_status
        if label is None or self._destroyed:
            return
        cleaned = " ".join(str(text or "").split())
        try:
            label.configure(text=cleaned)
            if cleaned:
                if not label.winfo_ismapped():
                    pack_kwargs: dict[str, Any] = {
                        "anchor": "w",
                        "padx": 14,
                        "pady": (0, 8),
                        "fill": "x",
                    }
                    if self._nav_frame is not None:
                        pack_kwargs["before"] = self._nav_frame
                    label.pack(**pack_kwargs)
            else:
                label.pack_forget()
        except Exception:
            pass
        self._measure_and_hide_if_hidden()

    def begin_edit(
        self,
        instruction: str,
        checks: list[tuple[str, int | None, str, str, bool]],
        *,
        skip_on_fail: bool = False,
        continue_only_on_fail: bool = False,
    ) -> None:
        """Pin the overlay and show the instruction and verification checks."""
        if self._destroyed or self._edit_frame is None:
            return
        if self.is_rerecording():
            self.end_rerecord()
        self._editing = True
        self._pinned = True
        self._cancel_error_show()
        self._set_textbox(self._instruction_box, instruction)
        if continue_only_on_fail:
            skip_on_fail = False
        self._set_fail_policy_vars(
            skip_on_fail=bool(skip_on_fail),
            continue_only_on_fail=bool(continue_only_on_fail),
        )
        self._fill_verify_checks(checks)
        self.set_edit_message("")
        try:
            if not self._edit_frame.winfo_ismapped():
                pack_kwargs: dict[str, Any] = {"padx": 14, "pady": (0, 8), "fill": "x"}
                if self._nav_frame is not None:
                    pack_kwargs["before"] = self._nav_frame
                self._edit_frame.pack(**pack_kwargs)
        except Exception:
            pass
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._visible:
            self.reveal()
        win = self._window
        if win is not None:
            try:
                win.focus_force()
            except Exception:
                pass
        box = self._instruction_box
        if box is not None:
            try:
                box.focus_set()
            except Exception:
                pass

    def end_edit(self) -> None:
        """Close the editor. Unsaved text is dropped."""
        if not self.is_editing() and (
            self._edit_frame is None or not self._edit_frame.winfo_ismapped()
        ):
            self._editing = False
            return
        self._editing = False
        frame = self._edit_frame
        if frame is not None:
            try:
                frame.pack_forget()
            except Exception:
                pass
        self.set_edit_message("")
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._countdown_active and not self.is_rerecording():
            self._pinned = False
            self._hide_if_cursor_away()

    def set_edit_message(self, text: str) -> None:
        """Show a save error under the verification checks."""
        label = self._edit_message
        if label is None or self._destroyed:
            return
        try:
            label.configure(text=text)
        except Exception:
            pass

    def _set_textbox(self, box: ctk.CTkTextbox | None, text: str) -> None:
        if box is None:
            return
        try:
            box.delete("1.0", "end")
            if text:
                box.insert("1.0", text)
        except Exception:
            pass

    def _destroy_checks_scroll(self) -> None:
        """Drop the checklist scroll area, including CTkScrollableFrame's parent.

        ``CTkScrollableFrame.pack()`` packs ``_parent_frame``, and ``destroy()``
        only removes the inner frame, so a plain ``destroy()`` leaves an empty
        checklist shell behind. Re-opening edit then stacks another section.
        """
        old = self._checks_scroll
        self._checks_scroll = None
        if old is None:
            return
        parent = getattr(old, "_parent_frame", None)
        try:
            if parent is not None:
                parent.destroy()
            else:
                old.destroy()
        except Exception:
            try:
                old.destroy()
            except Exception:
                pass

    def _fill_verify_checks(
        self,
        checks: list[tuple[str, int | None, str, str, bool]],
    ) -> None:
        """Rebuild the checklist. Unchecked rows are skipped on replay."""
        self._destroy_checks_scroll()
        self._check_vars = []
        empty = self._checks_empty
        message = self._edit_message
        frame = self._edit_frame
        if frame is None:
            return
        if not checks:
            if empty is not None:
                try:
                    empty.configure(text="這個步驟沒有驗證檢查")
                    if not empty.winfo_ismapped():
                        pack_kwargs: dict[str, Any] = {
                            "anchor": "w",
                            "fill": "x",
                            "pady": (0, 6),
                        }
                        if message is not None:
                            pack_kwargs["before"] = message
                        empty.pack(**pack_kwargs)
                except Exception:
                    pass
            return
        if empty is not None:
            try:
                empty.pack_forget()
            except Exception:
                pass
        height = min(200, max(56, 48 * len(checks)))
        scroll = ctk.CTkScrollableFrame(
            frame,
            width=300,
            height=height,
            fg_color="transparent",
        )
        try:
            pack_kwargs = {"fill": "x", "pady": (0, 6)}
            if message is not None:
                pack_kwargs["before"] = message
            scroll.pack(**pack_kwargs)
        except Exception:
            return
        self._checks_scroll = scroll
        master = self._window
        for key, index, label, value, enabled in checks:
            selector = key if index is None else f"{key}:{index}"
            text = " ".join(f"{label}：{value}".split())
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", pady=1)
            var = tk.BooleanVar(master=master, value=bool(enabled))
            ctk.CTkCheckBox(row, text="", variable=var, width=24).pack(
                side="left", anchor="n", padx=(0, 4)
            )
            caption = ctk.CTkLabel(
                row,
                text=text,
                font=ctk.CTkFont(size=11),
                wraplength=250,
                justify="left",
                anchor="w",
            )
            caption.pack(side="left", fill="x", expand=True)

            def _toggle(_event: object, target: tk.BooleanVar = var) -> None:
                try:
                    target.set(not bool(target.get()))
                except Exception:
                    pass

            try:
                caption.bind("<Button-1>", _toggle)
            except Exception:
                pass
            self._check_vars.append((var, selector))

    def _set_fail_policy_vars(
        self,
        *,
        skip_on_fail: bool,
        continue_only_on_fail: bool,
    ) -> None:
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is None or cont_var is None:
            return
        try:
            skip_var.set(bool(skip_on_fail) and not continue_only_on_fail)
            cont_var.set(bool(continue_only_on_fail))
        except Exception:
            pass

    def _on_skip_on_fail_toggled(self) -> None:
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is None or cont_var is None:
            return
        try:
            if bool(skip_var.get()):
                cont_var.set(False)
        except Exception:
            pass

    def _on_continue_only_on_fail_toggled(self) -> None:
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is None or cont_var is None:
            return
        try:
            if bool(cont_var.get()):
                skip_var.set(False)
        except Exception:
            pass

    def _edit_values(self) -> tuple[str, list[str], bool, bool]:
        instruction = ""
        if self._instruction_box is not None:
            instruction = self._instruction_box.get("1.0", "end").strip()
        disabled: list[str] = []
        for var, selector in self._check_vars:
            try:
                checked = bool(var.get())
            except Exception:
                continue
            if not checked:
                disabled.append(selector)
        skip_on_fail = False
        continue_only_on_fail = False
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is not None:
            try:
                skip_on_fail = bool(skip_var.get())
            except Exception:
                skip_on_fail = False
        if cont_var is not None:
            try:
                continue_only_on_fail = bool(cont_var.get())
            except Exception:
                continue_only_on_fail = False
        if continue_only_on_fail:
            skip_on_fail = False
        return instruction, disabled, skip_on_fail, continue_only_on_fail

    def _sync_nav_buttons(self) -> None:
        editing = self.is_editing() or self.is_rerecording()
        previous = self._prev_btn
        nxt = self._next_btn
        if previous is not None and not self._destroyed:
            can_go_back = (
                not editing and self._nav_index is not None and self._nav_index > 0
            )
            previous.configure(state="normal" if can_go_back else "disabled")
        if nxt is not None and not self._destroyed:
            can_go_forward = (
                not editing
                and self._nav_index is not None
                and self._nav_total > 0
                and self._nav_index < self._nav_total - 1
            )
            nxt.configure(state="normal" if can_go_forward else "disabled")

    def _measure_and_hide_if_hidden(self) -> None:
        """Grow to fit the step label without revealing a hidden overlay."""
        was_visible = self._visible
        win = self._window
        if win is None:
            return
        try:
            win.update_idletasks()
            min_width, min_height = self._min_size()
            self._width = max(int(win.winfo_reqwidth()), min_width)
            self._height = max(int(win.winfo_reqheight()), min_height)
            if was_visible:
                mon = (
                    self._monitor_for_point(
                        int(win.winfo_rootx()), int(win.winfo_rooty())
                    )
                    or _fallback_monitor(win)
                )
                self._place_on_monitor(mon, reveal=False)
        except Exception:
            pass

    def _handle_pause(self) -> None:
        try:
            self._on_pause()
        except Exception:
            pass

    def _handle_resume(self) -> None:
        try:
            self._on_resume()
        except Exception:
            pass

    def _handle_hold_pause(self) -> None:
        try:
            if self._on_hold_pause is not None:
                self._on_hold_pause()
        except Exception:
            pass

    def _handle_stop(self) -> None:
        try:
            self._on_stop()
        except Exception:
            pass

    def _handle_edit(self) -> None:
        if self.is_editing() or self.is_rerecording():
            return
        try:
            self._on_edit()
        except Exception:
            pass

    def _handle_rerecord(self) -> None:
        if self.is_editing() or self.is_rerecording():
            return
        try:
            if self._on_rerecord is not None:
                self._on_rerecord()
        except Exception:
            pass

    def _handle_insert_rerecord(self) -> None:
        if self.is_editing() or self.is_rerecording():
            return
        try:
            if self._on_insert_rerecord is not None:
                self._on_insert_rerecord()
        except Exception:
            pass

    def _handle_cancel_rerecord(self) -> None:
        if not self.is_rerecording():
            return
        try:
            if self._on_cancel_rerecord is not None:
                self._on_cancel_rerecord()
        except Exception:
            pass
        self.end_rerecord()

    def _handle_finish_rerecord(self) -> None:
        if not self.is_rerecording():
            return
        try:
            if self._on_finish_rerecord is not None:
                self._on_finish_rerecord()
        except Exception:
            pass

    def _handle_delete(self) -> None:
        if self.is_rerecording():
            return
        try:
            if self._on_delete is not None:
                self._on_delete()
        except Exception:
            pass

    def _handle_save_edit(self) -> None:
        instruction, disabled, skip_on_fail, continue_only_on_fail = self._edit_values()
        try:
            if self._on_save_edit is None:
                saved = True
            else:
                saved = bool(
                    self._on_save_edit(
                        instruction,
                        disabled,
                        skip_on_fail,
                        continue_only_on_fail,
                    )
                )
        except Exception:
            return
        if saved:
            self.end_edit()

    def _handle_cancel_edit(self) -> None:
        self.end_edit()

    def _handle_open_report(self) -> None:
        try:
            if self._on_open_report is not None:
                self._on_open_report()
        except Exception:
            pass

    def _handle_previous(self) -> None:
        if self.is_editing():
            return
        try:
            self._on_previous()
        except Exception:
            pass

    def _handle_next(self) -> None:
        if self.is_editing():
            return
        try:
            self._on_next()
        except Exception:
            pass
