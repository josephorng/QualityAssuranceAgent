"""Low-level input hooks: probing, listener startup, and error diagnosis."""

from __future__ import annotations

import ctypes
import os
import time

from pynput import keyboard, mouse

from src.recorder.capture._constants import (
    _LISTENER_STARTUP_TIMEOUT_S,
)


def _windows_is_admin() -> bool | None:
    if os.name != "nt":
        return None
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return None


def _format_windows_error(code: int) -> str:
    if code == 0:
        return "unknown error"
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_unicode_buffer(512)
    chars = kernel32.FormatMessageW(0x00001000, None, code, 0, buf, len(buf), None)
    if chars:
        return buf.value.strip()
    return f"Win32 error {code}"


# Windows low-level hook ids (winuser.h).
_WH_KEYBOARD_LL = 13
_WH_MOUSE_LL = 14
_KEYBOARD_RESTART_COOLDOWN_S = 2.0

# Stable HOOKPROC class for probe installs. pynput binds SetWindowsHookExW.argtypes
# to *its* WINFUNCTYPE subclass; a one-off WINFUNCTYPE() here is rejected as
# "expected WinFunctionType instance instead of WinFunctionType".
_LL_HOOKPROC = ctypes.WINFUNCTYPE(
    ctypes.c_long, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p
)


def _probe_low_level_hook(hook_id: int = _WH_MOUSE_LL) -> tuple[bool, int | None]:
    """Install and remove a low-level hook to detect hook blocking.

    ``hook_id`` is ``WH_MOUSE_LL`` (14) or ``WH_KEYBOARD_LL`` (13).
    """
    if os.name != "nt":
        return True, None
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    hook_proc = _LL_HOOKPROC(lambda *_args: 0)
    set_hook = user32.SetWindowsHookExW
    prev_argtypes = getattr(set_hook, "argtypes", None)
    prev_restype = getattr(set_hook, "restype", None)
    try:
        # Temporarily own argtypes so our HOOKPROC instance type-checks even
        # after pynput has bound SetWindowsHookExW to a different HOOKPROC.
        set_hook.argtypes = (
            ctypes.c_int,
            _LL_HOOKPROC,
            ctypes.c_void_p,
            ctypes.c_uint,
        )
        set_hook.restype = ctypes.c_void_p
        hook = set_hook(int(hook_id), hook_proc, None, 0)
    finally:
        set_hook.argtypes = prev_argtypes
        set_hook.restype = prev_restype
    if not hook:
        return False, int(kernel32.GetLastError())
    user32.UnhookWindowsHookEx(hook)
    return True, None



def _listener_thread_error(
    listener: mouse.Listener | keyboard.Listener,
    *,
    timeout_s: float = 0.05,
) -> str | None:
    try:
        listener.join(timeout=timeout_s)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _diagnose_listener_startup(
    label: str,
    listener: mouse.Listener | keyboard.Listener,
    *,
    timeout_s: float = _LISTENER_STARTUP_TIMEOUT_S,
) -> str | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not listener.is_alive():
            detail = _listener_thread_error(listener)
            if detail:
                return f"{label} listener 執行緒已結束 ({detail})"
            return f"{label} listener 執行緒已結束"
        if listener.running:
            detail = _listener_thread_error(listener)
            if detail:
                return f"{label} listener 啟動失敗 ({detail})"
            return None
        time.sleep(0.05)

    if not listener.is_alive():
        detail = _listener_thread_error(listener)
        if detail:
            return f"{label} listener 執行緒已結束 ({detail})"
        return f"{label} listener 執行緒已結束"
    if not listener.running:
        return f"{label} listener 未進入 running 狀態 (等待 {timeout_s:.1f}s 逾時)"
    return None


def _build_input_listener_error(issues: list[str]) -> str:
    lines = ["無法啟動全域輸入監聽。"]
    lines.extend(issues)

    if os.name == "nt":
        admin = _windows_is_admin()
        if admin is not None:
            lines.append(f"目前程序管理員權限：{'是' if admin else '否'}")

    lines.append(
        "可能原因：防毒軟體封鎖 keyboard/mouse hook、公司安全政策、或 listener 執行緒異常退出。"
    )
    if os.name == "nt" and _windows_is_admin() is False:
        lines.append("若僅在操作「以系統管理員執行」的程式時失敗，可嘗試以系統管理員身分執行此程式。")
    return "\n".join(lines)


def _probe_input_hooks() -> list[str]:
    """Probe WH_MOUSE_LL and WH_KEYBOARD_LL; return human-readable failure lines."""
    if os.name != "nt":
        return []
    issues: list[str] = []
    for hook_id, label in (
        (_WH_MOUSE_LL, "滑鼠 WH_MOUSE_LL"),
        (_WH_KEYBOARD_LL, "鍵盤 WH_KEYBOARD_LL"),
    ):
        ok, err_code = _probe_low_level_hook(hook_id)
        if ok:
            continue
        detail = (
            _format_windows_error(err_code)
            if err_code is not None
            else "unknown error"
        )
        issues.append(f"{label} 探測失敗：{detail}")
    return issues


def _wait_for_input_listeners(
    mouse_listener: mouse.Listener,
    keyboard_listener: keyboard.Listener,
) -> list[str]:
    issues: list[str] = []
    for label, listener in (("滑鼠", mouse_listener), ("鍵盤", keyboard_listener)):
        issue = _diagnose_listener_startup(label, listener)
        if issue:
            issues.append(issue)
    # pynput may report running=True even when SetWindowsHookEx failed; probe
    # both low-level hook ids independently and treat failures as startup errors.
    issues.extend(_probe_input_hooks())
    return issues
