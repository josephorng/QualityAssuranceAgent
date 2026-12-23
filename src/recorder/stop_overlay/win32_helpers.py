"""Win32 window helpers: capture exclusion, HUD hiding during grabs, topmost pinning."""

from __future__ import annotations

import ctypes
import os
import threading
from contextlib import contextmanager
from typing import Any

from src.recorder.stop_overlay._constants import (
    _WDA_EXCLUDEFROMCAPTURE,
    _SW_HIDE,
    _GWL_EXSTYLE,
    _WS_EX_LAYERED,
    _WS_EX_TRANSPARENT,
    _WS_EX_TOOLWINDOW,
    _LWA_ALPHA,
    _SM_REMOTESESSION,
    _HWND_TOPMOST,
    _SWP_NOSIZE,
    _SWP_NOMOVE,
    _SWP_NOACTIVATE,
    _SWP_SHOWWINDOW,
    _SWP_NOOWNERZORDER,
    _UIA_STATUS_EXCLUDE_FROM_CAPTURE_ENV,
    _VM_PRODUCT_MARKERS,
)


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
