"""Enumerate top-level windows and find the window at a point."""

from __future__ import annotations

import ctypes
import os
from dataclasses import replace
from src.recorder.window_snapshot._constants import (
    _GA_ROOT,
)
from src.recorder.window_snapshot.types import (
    WindowInfo,
)
from src.recorder.window_snapshot.win32 import (
    _pid_for_hwnd,
    _is_zoomed,
    _is_iconic,
    _window_class_name,
    _process_name_for_pid,
    _is_flyout_window,
    _hwnd_still_valid,
)


def _make_window_info(
    *,
    hwnd: int,
    title: str,
    pid: int | None,
    left: int,
    top: int,
    width: int,
    height: int,
    is_minimized: bool,
    is_maximized: bool,
    class_name: str = "",
    process_name: str | None = None,
) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=pid,
        left=left,
        top=top,
        width=width,
        height=height,
        is_minimized=is_minimized,
        is_maximized=is_maximized,
        class_name=class_name,
        process_name=process_name,
    )


def snapshot_top_level_windows() -> list[WindowInfo]:
    """Return visible top-level windows (Windows only).

    Enumerates hwnds and reads each window's title and rectangle directly.
    Caption-button bounds are filled later, only for a title-bar hit test.
    """
    if os.name != "nt":
        return []
    user32 = ctypes.windll.user32
    hwnds: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    def _collect(hwnd: int, _lparam: int) -> int:
        try:
            hwnds.append(int(hwnd or 0))
        except Exception:
            return 1
        return 1

    try:
        if not user32.EnumWindows(_collect, 0):
            return []
    except Exception:
        return []

    out: list[WindowInfo] = []
    seen: set[int] = set()
    for hwnd in hwnds:
        if hwnd == 0 or hwnd in seen:
            continue
        seen.add(hwnd)
        try:
            visible = bool(user32.IsWindowVisible(hwnd))
        except Exception:
            continue
        if not visible:
            continue
        info = _window_info_from_hwnd(hwnd)
        if info is not None:
            out.append(info)
    return _attach_process_names(out)


def _attach_process_names(windows: list[WindowInfo]) -> list[WindowInfo]:
    """Set each window's executable name from one process snapshot.

    ``appeared``, ``disappeared``, and ``state`` copy this name. A missing pid
    in that snapshot falls back to ``OpenProcess`` for that pid only.
    """
    if not windows:
        return windows
    from src.recorder.verify_signals.win32_reads import _process_names_by_pid

    names = _process_names_by_pid()
    filled: list[WindowInfo] = []
    for win in windows:
        if win.process_name or not win.pid:
            filled.append(win)
            continue
        name = names.get(int(win.pid)) or _process_name_for_pid(win.pid)
        if not name:
            filled.append(win)
            continue
        filled.append(replace(win, process_name=name))
    return filled


def window_at_point(x: int, y: int) -> WindowInfo | None:
    """Return the root top-level window under a desktop point (Windows only).

    Reads that hwnd directly. A full ``getAllWindows`` scan here blocks the
    mouse hook long enough for Windows to drop the matching mouse-up.
    """
    if os.name != "nt":
        return None
    user32 = ctypes.windll.user32

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    pt = POINT(int(x), int(y))
    hwnd = int(user32.WindowFromPoint(pt))
    if hwnd == 0:
        return None
    root = int(user32.GetAncestor(hwnd, _GA_ROOT))
    if root == 0:
        root = hwnd
    return _window_info_from_hwnd(root)


def _window_info_from_hwnd(hwnd: int) -> WindowInfo | None:
    if not _hwnd_still_valid(hwnd):
        return None
    user32 = ctypes.windll.user32
    length = user32.GetWindowTextLengthW(int(hwnd))
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(int(hwnd), buf, length + 1)
    title = buf.value.strip()
    try:
        from ctypes import wintypes

        rect = wintypes.RECT()
        user32.GetWindowRect(int(hwnd), ctypes.byref(rect))
        left, top = int(rect.left), int(rect.top)
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
    except Exception:
        return None
    pid = _pid_for_hwnd(int(hwnd))
    class_name = _window_class_name(int(hwnd))
    process_name = (
        _process_name_for_pid(pid)
        if _is_flyout_window(class_name=class_name, title=title)
        else None
    )
    return _make_window_info(
        hwnd=int(hwnd),
        title=title,
        pid=pid,
        left=left,
        top=top,
        width=width,
        height=height,
        is_minimized=_is_iconic(int(hwnd)),
        is_maximized=_is_zoomed(int(hwnd)),
        class_name=class_name,
        process_name=process_name,
    )
