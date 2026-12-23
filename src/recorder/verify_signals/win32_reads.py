"""Light Win32 reads: clipboard text, caret position, process names."""

from __future__ import annotations

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from typing import Any, Callable

from src.recorder.window_snapshot import (
    _pid_for_hwnd,
    _process_name_for_pid,
    _window_class_name,
)
from src.recorder.verify_signals._constants import (
    _CLIPBOARD_MAX_CHARS,
    _TH32CS_SNAPPROCESS,
)


def _read_clipboard() -> str | None:
    """Read clipboard text. A clipboard owner can block, so give up quickly."""
    import threading

    result: list[str | None] = []

    def _read() -> None:
        try:
            import pyperclip

            text = pyperclip.paste()
        except Exception:
            result.append(None)
            return
        if text is None:
            result.append("")
            return
        value = str(text)
        if len(value) > _CLIPBOARD_MAX_CHARS:
            value = value[:_CLIPBOARD_MAX_CHARS]
        result.append(value)

    worker = threading.Thread(target=_read, name="verify-clipboard", daemon=True)
    worker.start()
    worker.join(0.25)
    if not result:
        return None
    return result[0]


def _caret_snapshot() -> dict[str, Any] | None:
    if os.name != "nt":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        thread_id = user32.GetWindowThreadProcessId(hwnd, None)
        if not thread_id:
            return None
        from src.recorder.focus_point import _GUITHREADINFO

        info = _GUITHREADINFO()
        info.cbSize = ctypes.sizeof(_GUITHREADINFO)
        if not user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)):
            return None
        if not info.hwndCaret:
            return None
        client = info.rcCaret
        if client.right <= client.left or client.bottom <= client.top:
            return None
        top_left = wintypes.POINT(client.left, client.top)
        bottom_right = wintypes.POINT(client.right, client.bottom)
        if not user32.ClientToScreen(info.hwndCaret, ctypes.byref(top_left)):
            return None
        if not user32.ClientToScreen(info.hwndCaret, ctypes.byref(bottom_right)):
            return None
        hwnd = int(info.hwndCaret)
        return {
            "rect": [
                int(top_left.x),
                int(top_left.y),
                int(bottom_right.x),
                int(bottom_right.y),
            ],
            "hwnd": hwnd,
            "class_name": _window_class_name(hwnd).strip(),
            "process_name": (_process_name_for_pid(_pid_for_hwnd(hwnd)) or "").strip(),
        }
    except Exception:
        return None


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def _kernel32_fn(name: str, restype: Any, *argtypes: Any) -> Callable[..., Any]:
    # Bind a private prototype. Setting argtypes on the shared kernel32 DLL
    # would change every other caller in the process.
    prototype = ctypes.WINFUNCTYPE(restype, *argtypes)
    return prototype((name, ctypes.windll.kernel32))


def _process_names_by_pid() -> dict[int, str]:
    if os.name != "nt":
        return {}
    create_snapshot = _kernel32_fn(
        "CreateToolhelp32Snapshot",
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
    )
    process_first = _kernel32_fn(
        "Process32FirstW",
        wintypes.BOOL,
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESSENTRY32W),
    )
    process_next = _kernel32_fn(
        "Process32NextW",
        wintypes.BOOL,
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESSENTRY32W),
    )
    close_handle = _kernel32_fn("CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    snapshot = create_snapshot(_TH32CS_SNAPPROCESS, 0)
    invalid = int(wintypes.HANDLE(-1).value)
    if not snapshot or int(snapshot) == invalid:
        return {}
    names: dict[int, str] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not process_first(snapshot, ctypes.byref(entry)):
            return {}
        while True:
            pid = int(entry.th32ProcessID)
            name = str(entry.szExeFile or "").strip()
            if pid > 0 and name:
                names[pid] = name
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            if not process_next(snapshot, ctypes.byref(entry)):
                break
    except Exception:
        return names
    finally:
        close_handle(snapshot)
    return names
