"""Small Win32 reads and writes for one hwnd: pid, class, process name, show state."""

from __future__ import annotations

import ctypes
import os
from src.recorder.window_snapshot._constants import (
    _FALLBACK_CAPTION_HEIGHT,
    _TASKBAR_CLASS_NAMES,
    _FLYOUT_CLASS_NAMES,
    _FLYOUT_TITLES,
    DESKTOP_SHELL_CLASS_NAMES,
)


def _pid_for_hwnd(hwnd: int) -> int | None:
    if os.name != "nt" or hwnd == 0:
        return None
    pid = ctypes.c_ulong()
    ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
    return int(pid.value) if pid.value else None


def _is_zoomed(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    return bool(ctypes.windll.user32.IsZoomed(int(hwnd)))


def _is_iconic(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    return bool(ctypes.windll.user32.IsIconic(int(hwnd)))


def _show_window(hwnd: int, cmd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    try:
        return bool(ctypes.windll.user32.ShowWindow(int(hwnd), int(cmd)))
    except Exception:
        return False


def _sm_cycaption() -> int:
    if os.name != "nt":
        return _FALLBACK_CAPTION_HEIGHT
    try:
        value = int(ctypes.windll.user32.GetSystemMetrics(4))  # SM_CYCAPTION
        return value if value > 0 else _FALLBACK_CAPTION_HEIGHT
    except Exception:
        return _FALLBACK_CAPTION_HEIGHT


def _window_class_name(hwnd: int) -> str:
    if os.name != "nt" or hwnd == 0:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetClassNameW(int(hwnd), buf, 256)
        return str(buf.value or "")
    except Exception:
        return ""


def _process_name_for_pid(pid: int | None) -> str | None:
    if os.name != "nt" or pid is None or int(pid) <= 0:
        return None
    try:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            return None
        try:
            size = ctypes.c_ulong(260)
            buf = ctypes.create_unicode_buffer(size.value)
            ok = ctypes.windll.kernel32.QueryFullProcessImageNameW(
                handle, 0, buf, ctypes.byref(size)
            )
            if not ok:
                return None
            path = str(buf.value or "").strip()
            if not path:
                return None
            return os.path.basename(path)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        return None


def _is_taskbar_class(class_name: str) -> bool:
    return class_name in _TASKBAR_CLASS_NAMES


def _is_flyout_window(*, class_name: str, title: str) -> bool:
    if title.strip() in _FLYOUT_TITLES:
        return True
    return class_name in _FLYOUT_CLASS_NAMES


def _is_desktop_shell_class(class_name: str | None) -> bool:
    return str(class_name or "").strip() in DESKTOP_SHELL_CLASS_NAMES


def _hwnd_is_visible(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    try:
        return bool(ctypes.windll.user32.IsWindowVisible(int(hwnd)))
    except Exception:
        return False


def _hwnd_still_valid(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    try:
        return bool(ctypes.windll.user32.IsWindow(int(hwnd)))
    except Exception:
        return False
