from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from tempfile import mkdtemp
from time import sleep
from typing import Any
# import tkinter as tk
import pyperclip

import pyautogui
import pygetwindow as gw
from src.common.io_utils import imread_bgr, read_clipboard_text
from cua_mcp.llm_json import parse_json_object
from src.common.llm_factory import get_llm_client
from src.common.llm_text import strip_llm_quote_wrappers
from src.common.prompting import get_prompt
from src.common.run_control import notify_pointer_target, notify_step_progress
from src.common.settings import load_settings
from src.eye.capture import capture_active_monitor_to_file


def _notify_click_phase(x: int | None = None, y: int | None = None) -> None:
    """Mark the replay badge as acting and dodge overlays off the click point."""
    try:
        notify_step_progress("點擊")
    except Exception:
        pass
    try:
        if x is None or y is None:
            pos = pyautogui.position()
            px, py = int(pos.x), int(pos.y)
        else:
            px, py = int(x), int(y)
        notify_pointer_target(px, py)
    except Exception:
        pass


def _normalize_hotkey_token(key: str) -> str:
    """Normalize odd wrappers that can appear in model output."""
    cleaned = strip_llm_quote_wrappers(key).strip()
    cleaned = cleaned.strip("\"'").strip()
    # pyautogui key tokens are lowercase (e.g. "f6", "enter", "pagedown")
    return cleaned.lower()


def _normalize_button(button: str | int) -> str | int:
    """Normalize odd wrappers that can appear in model output for mouse buttons."""
    if isinstance(button, int):
        return button
    cleaned = strip_llm_quote_wrappers(str(button)).strip()
    cleaned = cleaned.strip("\"'").strip()
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned.lower()


def _normalize_typed_text(text: str) -> str:
    """Strip model quote wrappers from typed text without removing intentional quotes."""
    return strip_llm_quote_wrappers(str(text))


KEY_ALIASES = {
    "control": "ctrl",
    "command": "win",
    "cmd": "win",
    "windows": "win",
    "option": "alt",
    "return": "enter",
    "esc": "escape",
}


def _canonicalize_key(key: str) -> str:
    token = _normalize_hotkey_token(key)
    return KEY_ALIASES.get(token, token)


def _parse_hotkey_keys(keys: list[str] | str) -> list[str]:
    """Normalize model-supplied hotkey args into a list of key names."""
    if isinstance(keys, list):
        return [str(item) for item in keys]

    raw = keys.strip()
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except json.JSONDecodeError:
            pass
        inner = raw[1:-1].strip()
        if inner:
            return [part.strip() for part in inner.split(",") if part.strip()]
        return []

    if "+" in raw:
        return [part.strip() for part in raw.split("+") if part.strip()]
    if "," in raw:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return [raw]


def _press_time_point_window(x: int, y: int) -> dict[str, Any] | None:
    """Root window under ``(x, y)`` before the mouse button goes down."""
    try:
        from src.recorder.verify_signals import identity_from_window
        from src.recorder.window_snapshot import window_at_point

        return identity_from_window(window_at_point(int(x), int(y)))
    except Exception:
        return None


def _primary_screen_size() -> tuple[int, int]:
    """Primary monitor size in pixels (PyAutoGUI fail-safe corners use this)."""
    size = pyautogui.size()
    return int(size[0]), int(size[1])


def _is_pyautogui_failsafe_corner(x: int, y: int) -> bool:
    """True when ``(x, y)`` is one of the four primary-monitor fail-safe corners."""
    width, height = _primary_screen_size()
    if width <= 0 or height <= 0:
        return False
    corners = {
        (0, 0),
        (width - 1, 0),
        (0, height - 1),
        (width - 1, height - 1),
    }
    return (int(x), int(y)) in corners


def _nudge_cursor_off_failsafe_corner() -> bool:
    """Move one pixel inward if the cursor is on a fail-safe corner. Return True if nudged."""
    pos = pyautogui.position()
    x, y = int(pos.x), int(pos.y)
    if not _is_pyautogui_failsafe_corner(x, y):
        return False
    width, height = _primary_screen_size()
    nx = 1 if x <= 0 else (width - 2 if x >= width - 1 else x)
    ny = 1 if y <= 0 else (height - 2 if y >= height - 1 else y)
    if (nx, ny) == (x, y):
        return False
    # Escaping the corner itself would also trip FAILSAFE; disable briefly.
    previous = bool(pyautogui.FAILSAFE)
    pyautogui.FAILSAFE = False
    try:
        pyautogui.moveTo(x=nx, y=ny, duration=0)
    finally:
        pyautogui.FAILSAFE = previous
    return True


_WM_LBUTTONDOWN = 0x0201
_WM_LBUTTONUP = 0x0202
_WM_LBUTTONDBLCLK = 0x0203
_MK_LBUTTON = 0x0001
_MK_SHIFT = 0x0004
_MK_CONTROL = 0x0008
_SMTO_ABORTIFHUNG = 0x0002
_DOUBLE_CLICK_MSG_TIMEOUT_MS = 1000
_LEFT_DOUBLE_CLICK_MESSAGES = (
    _WM_LBUTTONDOWN,
    _WM_LBUTTONUP,
    _WM_LBUTTONDBLCLK,
    _WM_LBUTTONUP,
)


def _is_left_button(button: str | int) -> bool:
    return button in ("left", 1)


def _is_left_double_click(button: str | int, clicks: int) -> bool:
    try:
        count = int(clicks)
    except (TypeError, ValueError):
        return False
    return _is_left_button(button) and count == 2


def _child_hwnd_at_point(x: int, y: int) -> int:
    """Return the child window under a screen point, or 0 when none is found.

    Desktop shortcuts are hit on ``SysListView32``, not the ``Progman`` /
    ``WorkerW`` root, so this keeps the ``WindowFromPoint`` hwnd.
    """
    if os.name != "nt":
        return 0
    try:
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = POINT(int(x), int(y))
        return int(ctypes.windll.user32.WindowFromPoint(pt) or 0)
    except Exception:
        return 0


def _screen_to_client(hwnd: int, x: int, y: int) -> tuple[int, int] | None:
    """Convert a screen point into ``hwnd`` client coordinates."""
    if os.name != "nt" or int(hwnd) == 0:
        return None
    try:
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = POINT(int(x), int(y))
        if not ctypes.windll.user32.ScreenToClient(int(hwnd), ctypes.byref(pt)):
            return None
        return int(pt.x), int(pt.y)
    except Exception:
        return None


def _mouse_message_lparam(x: int, y: int) -> int:
    """Pack client coordinates into a mouse-message lParam."""
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def _double_click_wparam(held: list[str]) -> int:
    """Build MK_LBUTTON plus held Ctrl/Shift flags for a left double-click."""
    wparam = _MK_LBUTTON
    tokens = {str(key).strip().lower() for key in held}
    if "ctrl" in tokens:
        wparam |= _MK_CONTROL
    if "shift" in tokens:
        wparam |= _MK_SHIFT
    return wparam


def _send_message_timeout_sender():
    """Bound ``SendMessageTimeoutW`` prototype, or None when it cannot be built."""
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        proto = ctypes.WINFUNCTYPE(
            ctypes.c_void_p,
            wintypes.HWND,
            wintypes.UINT,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_size_t),
        )
        return proto(("SendMessageTimeoutW", ctypes.windll.user32))
    except Exception:
        return None


def _send_mouse_message(
    send,
    hwnd: int,
    message: int,
    wparam: int,
    lparam: int,
) -> bool:
    """Send one mouse message and return True when the window answers in time."""
    if send is None or int(hwnd) == 0:
        return False
    try:
        from ctypes import wintypes

        result = ctypes.c_size_t(0)
        ok = send(
            wintypes.HWND(int(hwnd)),
            wintypes.UINT(int(message)),
            ctypes.c_size_t(int(wparam)),
            ctypes.c_ssize_t(int(lparam)),
            wintypes.UINT(_SMTO_ABORTIFHUNG),
            wintypes.UINT(_DOUBLE_CLICK_MSG_TIMEOUT_MS),
            ctypes.byref(result),
        )
        return bool(ok)
    except Exception:
        return False


def _deliver_left_double_click_messages(
    x: int,
    y: int,
    held: list[str],
) -> str:
    """Post a left double-click sequence to the child window under ``(x, y)``.

    Returns ``ok`` when every message is accepted, ``not_started`` when the
    path cannot begin, and ``partial`` when a later send fails after earlier
    messages were already delivered.
    """
    hwnd = _child_hwnd_at_point(x, y)
    if hwnd == 0:
        return "not_started"
    client = _screen_to_client(hwnd, x, y)
    if client is None:
        return "not_started"
    send = _send_message_timeout_sender()
    if send is None:
        return "not_started"
    wparam = _double_click_wparam(held)
    lparam = _mouse_message_lparam(client[0], client[1])
    sent = 0
    for message in _LEFT_DOUBLE_CLICK_MESSAGES:
        if not _send_mouse_message(send, hwnd, message, wparam, lparam):
            return "partial" if sent else "not_started"
        sent += 1
    return "ok"


def click(
    x: int | None = None,
    y: int | None = None,
    button: str = "left",
    clicks: int = 1,
    interval: float = 0.0,
    modifiers: list[str] | None = None,
) -> dict[str, Any]:
    """Click a screen coordinate, or the current cursor if x and y are omitted.

    Optional ``modifiers`` (e.g. ``["ctrl"]``, ``["shift"]``) are held via
    keyDown for the duration of the click, then released in reverse order.
    The root window under the click point is read before the button goes down.
    Left double-clicks post ``WM_LBUTTONDBLCLK`` to the child window under the
    cursor, then fall back to the PyAutoGUI mouse double-click when that
    message path cannot start.
    """
    button = _normalize_button(button)
    held = [_canonicalize_key(m) for m in (modifiers or []) if str(m).strip()]
    if x is not None and y is not None:
        rx, ry = int(x), int(y)
        if _is_pyautogui_failsafe_corner(rx, ry):
            raise ValueError(
                f"Refusing to click PyAutoGUI fail-safe corner ({rx}, {ry})"
            )
    else:
        pos = pyautogui.position()
        rx, ry = int(pos.x), int(pos.y)
    _notify_click_phase(rx, ry)
    point_window = _press_time_point_window(rx, ry)
    for key in held:
        pyautogui.keyDown(key)
    click_delivery: str | None = None
    try:
        used_message_path = False
        if _is_left_double_click(button, clicks):
            move(rx, ry, duration=0.0)
            delivery = _deliver_left_double_click_messages(rx, ry, held)
            if delivery == "ok":
                used_message_path = True
                click_delivery = "wm_lbuttondblclk"
            elif delivery == "partial":
                # Earlier messages already reached the window; a mouse
                # fallback would mix two incomplete gestures.
                used_message_path = True
                click_delivery = "wm_lbuttondblclk"
            else:
                click_delivery = "mouse_fallback"
        if not used_message_path:
            try:
                pyautogui.click(x=rx, y=ry, button=button, clicks=clicks, interval=interval)
            except pyautogui.FailSafeException:
                _nudge_cursor_off_failsafe_corner()
                if _is_pyautogui_failsafe_corner(rx, ry):
                    raise
                pyautogui.click(x=rx, y=ry, button=button, clicks=clicks, interval=interval)
        result: dict[str, Any] = {
            "x": rx,
            "y": ry,
            "button": button,
            "clicks": clicks,
            "interval": interval,
            "modifiers": held,
        }
        if click_delivery is not None:
            result["click_delivery"] = click_delivery
        if isinstance(point_window, dict) and point_window:
            result["point_window"] = point_window
        return result
    finally:
        for key in reversed(held):
            pyautogui.keyUp(key)


def _safe_clipboard_text() -> str | None:
    """Best-effort read of the current clipboard as text. Returns None on failure."""
    return read_clipboard_text()


# Text clipboard captured at run start; restored when the run ends.
# None means unread or non-restorable. Cleared after restore.
_clipboard_backup: str | None = None
_clipboard_backup_set: bool = False


def backup_clipboard() -> dict[str, Any]:
    """Capture current clipboard text for restore at run end."""
    global _clipboard_backup, _clipboard_backup_set
    _clipboard_backup = _safe_clipboard_text()
    _clipboard_backup_set = True
    return {"backed_up": _clipboard_backup is not None}


def restore_clipboard() -> dict[str, Any]:
    """Restore clipboard text captured by ``backup_clipboard``, then clear the backup."""
    global _clipboard_backup, _clipboard_backup_set
    restored = False
    if _clipboard_backup_set and _clipboard_backup is not None:
        try:
            pyperclip.copy(_clipboard_backup)
            restored = True
        except Exception:
            pass
    _clipboard_backup = None
    _clipboard_backup_set = False
    return {"restored": restored}


def type_text(
    text: str,
) -> dict[str, Any]:
    """Paste text via clipboard (Ctrl+V) at the current keyboard focus.

    Does not move or click the mouse. Leaves the pasted text on the clipboard;
    the run lifecycle restores a pre-run backup via ``restore_clipboard``.
    """
    text = _normalize_typed_text(text)
    pyperclip.copy(text)
    sleep(0.5)
    pyautogui.hotkey("ctrl", "v")
    sleep(0.05)
    return {
        "text": text,
        "effective_mode": "paste",
    }


def hotkey(keys: list[str] | str) -> dict[str, Any]:
    """Press a key combination."""
    raw_input = keys
    parsed_keys = _parse_hotkey_keys(keys)
    normalized_keys: list[str] = []
    for key in parsed_keys:
        token = _canonicalize_key(key)
        if not token:
            continue
        # Accept "ctrl+a" and similar compact chord syntax.
        if "+" in token:
            parts = [_canonicalize_key(part) for part in token.split("+") if part.strip()]
            normalized_keys.extend(parts)
        else:
            normalized_keys.append(token)
    if not normalized_keys:
        raise ValueError("keys must contain at least one key")
    invalid = [k for k in normalized_keys if k not in pyautogui.KEYBOARD_KEYS]
    if invalid:
        hint = ""
        if isinstance(raw_input, str) and ("[" in raw_input or "," in raw_input or "+" in raw_input):
            hint = (
                ' Use a JSON array like ["win", "e"], '
                'or comma/plus-separated names like "win+e" or "[win,e]".'
            )
        raise ValueError(f"Invalid hotkey keys: {invalid}.{hint}")
    pyautogui.hotkey(*normalized_keys)
    return {"keys": normalized_keys}


def move(x: int, y: int, duration: float = 0.0) -> dict[str, Any]:
    """Move the mouse to a screen coordinate.

    Refuses primary-monitor fail-safe corners. If FAILSAFE trips because the
    cursor was already in a corner, nudge inward and retry once.
    """
    tx, ty = int(x), int(y)
    _notify_click_phase(tx, ty)
    if _is_pyautogui_failsafe_corner(tx, ty):
        raise ValueError(
            f"Refusing to move mouse to PyAutoGUI fail-safe corner ({tx}, {ty})"
        )
    try:
        pyautogui.moveTo(x=tx, y=ty, duration=duration)
    except pyautogui.FailSafeException:
        _nudge_cursor_off_failsafe_corner()
        pyautogui.moveTo(x=tx, y=ty, duration=duration)
    return {"x": tx, "y": ty, "duration": duration}


def wait(seconds: float) -> dict[str, Any]:
    """Pause execution for a number of seconds."""
    sleep(seconds)
    return {"seconds": seconds}


keyboard_keys_map = KEY_ALIASES

def key_press(key: str) -> dict[str, Any]:
    """Press and release a single key."""
    token = _canonicalize_key(key)
    if token not in pyautogui.KEYBOARD_KEYS:
        raise ValueError(f"Invalid key: {token}")
    pyautogui.press(token)
    return {"key": token}


def write_text(
    text: str,
    coordinate: list[int],
    interval: float = 0.0,
) -> dict[str, Any]:
    """Click to focus, then type raw characters with pyautogui.write."""
    if len(coordinate) != 2:
        raise ValueError("coordinate must be [x, y]")
    x, y = coordinate
    _notify_click_phase(int(x), int(y))
    pyautogui.click(x=x, y=y, button="left")
    pyautogui.write(text, interval=interval)
    return {
        "text": text,
        "interval": interval,
        "clicked_coordinate": {"x": x, "y": y, "button": "left"},
        "effective_mode": "write",
    }


def drag(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    duration: float = 0.5,
    button: str = "left",
) -> dict[str, Any]:
    """Drag from (x1,y1) to (x2,y2)."""
    button = _normalize_button(button)
    _notify_click_phase(int(x1), int(y1))
    pyautogui.moveTo(x1, y1)
    _notify_click_phase(int(x2), int(y2))
    pyautogui.dragTo(x2, y2, duration=duration, button=button)
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "duration": duration,
        "button": button,
    }


def _round_scroll_percent(value: float) -> float:
    return round(float(value), 1)


def _primary_scroll_axis(
    live: dict[str, float],
    *,
    prefer_vertical: bool,
) -> tuple[str, float] | None:
    if prefer_vertical and "vertical" in live:
        return "vertical", float(live["vertical"])
    if "horizontal" in live:
        return "horizontal", float(live["horizontal"])
    if "vertical" in live:
        return "vertical", float(live["vertical"])
    return None


def drag_scrollbar_to_scroll_percent(
    x1: int,
    y1: int,
    *,
    track_bbox: tuple[int, int, int, int],
    start_percent: float,
    end_percent: float,
    pin_xy: tuple[int, int],
    duration: float = 0.5,
    button: str = "left",
    max_steps: int = 24,
    absolute_range_value: bool = False,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Closed-loop thumb drag until live UIA scroll hits ``end_percent``.

    Presses at ``(x1, y1)`` (the live thumb; the resolved start point remains
    the press when thumb lookup fails). Direction comes from the live scroll
    value versus ``end_percent``. When that read is empty, direction falls
    back to the recorded ``start_percent``. Samples the pinned scrollable each
    step, stops on hit/cross, then settles with SetScrollPercent or absolute
    RangeValue.SetValue.

    ``scroll_host`` (the recorded host element, when the caller has it) is
    preferred for the settle set and the final read; the pin is the fallback.
    The live drag loop keeps sampling the pin.
    """
    from cua_mcp.scrollbar_arrows import (
        scrollbar_orientation,
        scrollbar_track_end_point,
    )
    from src.recorder.verify_signals import (
        read_scroll_percents,
        remember_scroll_pin,
        set_scroll_percents,
    )

    button = _normalize_button(button)
    _notify_click_phase(int(x1), int(y1))
    remember_scroll_pin(pin_xy)
    target = _round_scroll_percent(end_percent)
    start_goal = _round_scroll_percent(start_percent)
    prefer_vertical = scrollbar_orientation(track_bbox) == "vertical"
    # One sample before mouseDown chooses direction and is the first loop sample.
    live0 = read_scroll_percents(cursor_xy=pin_xy)
    axis_live = _primary_scroll_axis(live0, prefer_vertical=prefer_vertical)
    live_value = _round_scroll_percent(axis_live[1]) if axis_live else None
    if live_value is None:
        toward_lower = target < start_goal or (
            target == start_goal and target <= 50.0
        )
        direction_source = "recorded_start"
    else:
        toward_lower = target < live_value
        direction_source = "live"
    end_xy = scrollbar_track_end_point(
        track_bbox,
        toward_lower_percent=toward_lower,
    )

    pyautogui.moveTo(int(x1), int(y1))
    _notify_click_phase(int(end_xy[0]), int(end_xy[1]))
    pyautogui.mouseDown(button=button)
    samples: list[float] = []
    stopped_x, stopped_y = int(x1), int(y1)
    crossed = False
    try:
        prev = live_value
        if prev is not None:
            samples.append(prev)
            if prev == target:
                crossed = True
        steps = max(1, int(max_steps))
        step_duration = max(0.0, float(duration)) / float(steps)
        for step_i in range(1, steps + 1):
            if crossed:
                break
            t = step_i / float(steps)
            nx = int(round(x1 + (end_xy[0] - x1) * t))
            ny = int(round(y1 + (end_xy[1] - y1) * t))
            pyautogui.moveTo(nx, ny, duration=step_duration)
            stopped_x, stopped_y = nx, ny
            live = read_scroll_percents(cursor_xy=pin_xy)
            axis_live = _primary_scroll_axis(live, prefer_vertical=prefer_vertical)
            if axis_live is None:
                continue
            cur = _round_scroll_percent(axis_live[1])
            samples.append(cur)
            if cur == target:
                crossed = True
                break
            if prev is not None:
                # Crossed the target between samples.
                if (prev < target <= cur) or (prev > target >= cur):
                    crossed = True
                    break
            prev = cur
    finally:
        pyautogui.mouseUp(button=button)

    # Only passed when given, so callers without a host behave exactly as before.
    host_kwargs: dict[str, Any] = (
        {"scroll_host": scroll_host} if isinstance(scroll_host, dict) and scroll_host else {}
    )
    settle_ok = bool(
        set_scroll_percents(
            cursor_xy=pin_xy,
            vertical=target if prefer_vertical else None,
            horizontal=None if prefer_vertical else target,
            absolute_range_value=absolute_range_value,
            **host_kwargs,
        )
    )
    live_after = read_scroll_percents(cursor_xy=pin_xy, **host_kwargs)
    out: dict[str, Any] = {
        "x1": int(x1),
        "y1": int(y1),
        "x2": stopped_x,
        "y2": stopped_y,
        "duration": float(duration),
        "button": button,
        "scroll_percent_drag": True,
        "scroll_value_drag": bool(absolute_range_value),
        "start_percent": start_goal,
        "end_percent": target,
        "direction_source": direction_source,
        "samples": samples,
        "crossed": crossed,
        "settle_ok": settle_ok,
        "live_after": live_after,
        "pin_xy": {"x": int(pin_xy[0]), "y": int(pin_xy[1])},
    }
    if absolute_range_value:
        from src.recorder.verify_signals import last_scroll_thumb_refresh_xy

        refresh_xy = last_scroll_thumb_refresh_xy()
        if refresh_xy is not None:
            out["thumb_refresh_clicked"] = True
            out["thumb_refresh_xy"] = {
                "x": int(refresh_xy[0]),
                "y": int(refresh_xy[1]),
            }
        else:
            out["thumb_refresh_clicked"] = False
    return out


def screenshot_to_file(path: str | None = None) -> dict[str, Any]:
    """Capture the active Eye monitor; saves PNG to path or a temp file."""
    if not path:
        dest = Path(mkdtemp()) / "screenshot.png"
    else:
        dest = Path(path)
        if not dest.suffix:
            dest = dest.with_suffix(".png")
    capture_active_monitor_to_file(dest)
    return {"path": str(dest)}


def cursor_position() -> dict[str, Any]:
    pos = pyautogui.position()
    return {"x": int(pos.x), "y": int(pos.y)}


def mouse_down(x: int | None = None, y: int | None = None, button: str = "left") -> dict[str, Any]:
    button = _normalize_button(button)
    if x is not None and y is not None:
        _notify_click_phase(int(x), int(y))
        pyautogui.moveTo(x, y)
    else:
        _notify_click_phase()
    pyautogui.mouseDown(button=button)
    out: dict[str, Any] = {"button": button}
    if x is not None:
        out["x"] = x
    if y is not None:
        out["y"] = y
    return out


def mouse_up(x: int | None = None, y: int | None = None, button: str = "left") -> dict[str, Any]:
    button = _normalize_button(button)
    if x is not None and y is not None:
        _notify_click_phase(int(x), int(y))
        pyautogui.moveTo(x, y)
    else:
        _notify_click_phase()
    pyautogui.mouseUp(button=button)
    out: dict[str, Any] = {"button": button}
    if x is not None:
        out["x"] = x
    if y is not None:
        out["y"] = y
    return out


def _pyautogui_vertical_scroll_amount(clicks: int) -> int:
    """Convert logical wheel detents to the value PyAutoGUI passes to the OS.

    On Windows, vertical wheel ``dwData`` is in multiples of WHEEL_DELTA (120).
    PyAutoGUI forwards the integer unchanged, so small values like 4 are a tiny
    fraction of one notch and look like a no-op.
    """
    n = int(clicks)
    if sys.platform == "win32":
        return n * 120
    return n


def scroll_at(clicks: int, x: int | None = None, y: int | None = None) -> dict[str, Any]:
    if x is not None and y is not None:
        _notify_click_phase(int(x), int(y))
        pyautogui.moveTo(x, y)
    else:
        _notify_click_phase()
    # Positive MCP `clicks` = scroll document/view downward (往下滑); PyAutoGUI uses
    # the opposite sign on Windows and X11.
    pyautogui.scroll(-_pyautogui_vertical_scroll_amount(clicks))
    out: dict[str, Any] = {"clicks": clicks}
    if x is not None:
        out["x"] = x
    if y is not None:
        out["y"] = y
    return out


def scroll_host_to_position(
    *,
    scroll_host: dict[str, Any],
    vertical: float | None = None,
    horizontal: float | None = None,
    scroll_source: str | None = None,
    max_wheel_steps: int = 20,
) -> dict[str, Any]:
    """Move mouse into ``scroll_host`` and scroll directly to target percent/value.

    Tries UIA ``set_scroll_percents(..., host_only=True)`` first. If UIA set is
    rejected or unsupported, falls back to closed-loop wheel scrolling at the
    host's bounding-box center until ``read_scroll_percents`` reaches/crosses
    the target vertical percent.
    """
    from src.recorder.verify_signals import (
        read_scroll_percents,
        remember_scroll_pin,
        resolve_scroll_host_bbox,
        scroll_source_uses_absolute_value,
        set_scroll_percents,
    )

    absolute = scroll_source_uses_absolute_value(
        str(scroll_source) if isinstance(scroll_source, str) else None
    )
    bbox = resolve_scroll_host_bbox(scroll_host)
    cx: int | None = None
    cy: int | None = None
    if bbox is not None and bbox[2] > 0 and bbox[3] > 0:
        cx = int(bbox[0]) + int(bbox[2]) // 2
        cy = int(bbox[1]) + int(bbox[3]) // 2
        _notify_click_phase(cx, cy)
        pyautogui.moveTo(cx, cy)
        remember_scroll_pin((cx, cy))

    pin_xy = (cx, cy) if cx is not None and cy is not None else None
    set_ok = bool(
        set_scroll_percents(
            vertical=vertical,
            horizontal=horizontal,
            absolute_range_value=absolute,
            scroll_host=scroll_host,
            host_only=True,
        )
    )
    if set_ok:
        live_after = read_scroll_percents(cursor_xy=pin_xy, scroll_host=scroll_host)
        return {
            "ok": True,
            "action": "scroll",
            "scroll_host_direct": True,
            "uia_set": True,
            "x": cx,
            "y": cy,
            "vertical": vertical,
            "horizontal": horizontal,
            "live_after": live_after,
        }

    # Fallback: closed-loop mouse wheel scrolling inside the host bbox.
    if pin_xy is None or vertical is None:
        return {
            "ok": False,
            "action": "scroll",
            "scroll_host_direct": True,
            "uia_set": False,
            "message": "Could not resolve or set target scroll_host.",
        }

    target = _round_scroll_percent(float(vertical))
    live0 = read_scroll_percents(cursor_xy=pin_xy, scroll_host=scroll_host)
    axis0 = _primary_scroll_axis(live0, prefer_vertical=True)
    prev = _round_scroll_percent(axis0[1]) if axis0 is not None else None
    reached = prev is not None and abs(prev - target) <= 1.0
    steps_taken = 0
    for _ in range(max(1, int(max_wheel_steps))):
        if reached:
            break
        if prev is not None:
            clicks = 3 if target > prev else -3
        else:
            clicks = 3 if target >= 50.0 else -3
        # Positive clicks = scroll downward; PyAutoGUI uses opposite sign.
        pyautogui.scroll(-_pyautogui_vertical_scroll_amount(clicks))
        steps_taken += 1
        live = read_scroll_percents(cursor_xy=pin_xy, scroll_host=scroll_host)
        axis_live = _primary_scroll_axis(live, prefer_vertical=True)
        if axis_live is None:
            continue
        cur = _round_scroll_percent(axis_live[1])
        if abs(cur - target) <= 1.0:
            reached = True
            prev = cur
            break
        if prev is not None and (
            (prev < target <= cur) or (prev > target >= cur)
        ):
            reached = True
            prev = cur
            break
        prev = cur

    live_after = read_scroll_percents(cursor_xy=pin_xy, scroll_host=scroll_host)
    return {
        "ok": reached,
        "action": "scroll",
        "scroll_host_direct": True,
        "uia_set": False,
        "wheel_fallback": True,
        "wheel_steps": steps_taken,
        "x": cx,
        "y": cy,
        "vertical": vertical,
        "horizontal": horizontal,
        "live_after": live_after,
    }


def hold_key_down(key: str, seconds: float) -> dict[str, Any]:
    token = _normalize_hotkey_token(key)
    pyautogui.keyDown(token)
    sleep(seconds)
    pyautogui.keyUp(token)
    return {"key": token, "seconds": seconds}


def hold_mouse(
    seconds: float,
    button: str = "left",
    modifiers: list[str] | None = None,
) -> dict[str, Any]:
    button = _normalize_button(button)
    held = [_canonicalize_key(m) for m in (modifiers or []) if str(m).strip()]
    _notify_click_phase()
    for key in held:
        pyautogui.keyDown(key)
    try:
        pyautogui.mouseDown(button=button)
        sleep(seconds)
        pyautogui.mouseUp(button=button)
        return {"button": button, "seconds": seconds, "modifiers": held}
    finally:
        for key in reversed(held):
            pyautogui.keyUp(key)


# (window_obj, title, process_name)
WindowCandidate = tuple[Any, str, str | None]


def _hwnd_for_window(w: Any) -> int | None:
    for attr in ("_hWnd", "hWnd", "hwnd"):
        val = getattr(w, attr, None)
        if val is None:
            continue
        try:
            hwnd = int(val)
        except (TypeError, ValueError):
            continue
        if hwnd:
            return hwnd
    return None


def _process_name_for_window(w: Any) -> str | None:
    from src.recorder.window_snapshot.win32 import _pid_for_hwnd, _process_name_for_pid

    hwnd = _hwnd_for_window(w)
    if hwnd is None:
        return None
    name = _process_name_for_pid(_pid_for_hwnd(hwnd))
    cleaned = (name or "").strip()
    return cleaned or None


def _process_matches(process_name: str | None, needle: str) -> bool:
    if not needle:
        return True
    if not process_name:
        return False
    return process_name.strip().lower() == needle.strip().lower()


def _filter_by_process(
    candidates: list[WindowCandidate], process_needle: str
) -> list[WindowCandidate]:
    return [row for row in candidates if _process_matches(row[2], process_needle)]


def _as_title_pairs(candidates: list[WindowCandidate]) -> list[tuple[Any, str]]:
    return [(w, title) for w, title, _proc in candidates]


def _list_window_candidates() -> list[WindowCandidate]:
    out: list[WindowCandidate] = []
    for w in gw.getAllWindows():
        title = (w.title or "").strip()
        if not title:
            continue
        out.append((w, title, _process_name_for_window(w)))
    return out


def _candidate_label(title: str, process_name: str | None) -> str:
    if process_name:
        return f"{title} [{process_name}]"
    return title


def _parse_json_object_from_llm(content: str) -> dict[str, Any]:
    return parse_json_object(
        content,
        empty_error="window picker returned empty content",
        decode_error_prefix="window picker JSON decode failed",
    )


async def _llm_pick_window_indices(
    user_query: str,
    candidates: list[WindowCandidate],
    instruction: str,
    action: str = "maximize",
) -> list[int]:
    if not candidates:
        raise ValueError("no candidate windows to choose from")
    lines = [
        f"{i}: {_candidate_label(title, process_name)}"
        for i, (_w, title, process_name) in enumerate(candidates)
    ]
    prompt = get_prompt("window_select").format(
        action=action,
        user_query=repr(user_query),
        instruction=instruction,
        windows_list="\n".join(lines),
    )
    msg = await get_llm_client().chat_messages(
        model=load_settings().brain_lm,
        messages=[{"role": "user", "content": prompt}],
        tools=[],
    )
    content = (msg.content or "").strip()
    out = _parse_json_object_from_llm(content)
    raw = out.get("indices")
    if not isinstance(raw, list):
        raise ValueError('ollama JSON must contain a list field "indices"')
    indices: list[int] = []
    seen: set[int] = set()
    for item in raw:
        idx = int(item)
        if idx < 0 or idx >= len(candidates):
            raise ValueError(
                f"ollama returned index {idx} but valid range is 0..{len(candidates) - 1}"
            )
        if idx not in seen:
            seen.add(idx)
            indices.append(idx)
    return indices


def _targets_or_no_match(
    needle: str,
    candidates: list[WindowCandidate],
    idxs: list[int],
    selection_mode: str,
) -> tuple[list[tuple[Any, str]], str]:
    if not idxs:
        raise ValueError(f"no window matched {needle!r}")
    return _as_title_pairs([candidates[i] for i in sorted(idxs)]), selection_mode


async def _select_by_process_fallback(
    needle: str,
    process_needle: str,
    instruction: str,
    action: str,
) -> tuple[list[tuple[Any, str]], str]:
    process_matches = _filter_by_process(_list_window_candidates(), process_needle)
    if len(process_matches) == 1:
        return _as_title_pairs(process_matches), "process_unique"
    if len(process_matches) == 0:
        raise ValueError(f"no window matched {needle!r}")
    idxs = await _llm_pick_window_indices(
        needle,
        process_matches,
        instruction=instruction,
        action=action,
    )
    return _targets_or_no_match(
        needle, process_matches, idxs, "ollama_process_disambiguate"
    )


async def _select_target_windows(
    window_title_contains: str,
    instruction: str,
    action: str,
    process_name: str = "",
) -> tuple[list[tuple[Any, str]], str]:
    """
    Return windows to act on and how they were chosen.

    Title substring first. Optional process_name narrows many title matches or
    falls back when title matches none. Unique match skips the LLM; empty LLM
    pick fails instead of acting on a guessed window.
    """
    needle = (window_title_contains or "").strip()
    if not needle:
        raise ValueError("window_title_contains must be a non-empty string")
    process_needle = (process_name or "").strip()

    nlow = needle.lower()
    substring_matches: list[WindowCandidate] = []
    for w in gw.getAllWindows():
        title = (w.title or "").strip()
        if (not title or nlow not in title.lower()) and nlow != "all":
            continue
        substring_matches.append((w, title, _process_name_for_window(w)))

    if len(substring_matches) == 1:
        return _as_title_pairs(substring_matches), "substring_unique"

    if len(substring_matches) > 1:
        if process_needle:
            narrowed = _filter_by_process(substring_matches, process_needle)
            if len(narrowed) == 1:
                return _as_title_pairs(narrowed), "substring_process_unique"
            if len(narrowed) > 1:
                idxs = await _llm_pick_window_indices(
                    needle,
                    narrowed,
                    instruction=instruction,
                    action=action,
                )
                return _targets_or_no_match(
                    needle, narrowed, idxs, "ollama_disambiguate"
                )
            # Title matches existed but none shared process_name → process-only.
            return await _select_by_process_fallback(
                needle, process_needle, instruction, action
            )
        idxs = await _llm_pick_window_indices(
            needle,
            substring_matches,
            instruction=instruction,
            action=action,
        )
        return _targets_or_no_match(
            needle, substring_matches, idxs, "ollama_disambiguate"
        )

    # Zero title matches.
    if process_needle:
        return await _select_by_process_fallback(
            needle, process_needle, instruction, action
        )
    candidates = _list_window_candidates()
    if not candidates:
        raise ValueError("no windows with non-empty titles found")
    idxs = await _llm_pick_window_indices(
        needle,
        candidates,
        instruction=instruction,
        action=action,
    )
    return _targets_or_no_match(
        needle, candidates, idxs, "ollama_no_substring_match"
    )


def _window_tool_result_base(
    *,
    needle: str,
    selection_mode: str,
    targets: list[tuple[Any, str]],
    target_rows: list[dict[str, Any]],
    succeeded: int,
    failed: int,
    instruction: str,
    process_name: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "window_title_contains": needle,
        "selection_mode": selection_mode,
        "matched_count": len(targets),
        "succeeded_count": succeeded,
        "failed_count": failed,
        "targets": target_rows,
        "status": "success" if failed == 0 else "partial_success",
    }
    if extra:
        out.update(extra)
    proc = (process_name or "").strip()
    if proc:
        out["process_name"] = proc
    if (instruction or "").strip():
        out["instruction"] = instruction.strip()
    return out


def _try_activate_window(window: Any) -> None:
    try:
        window.activate()
    except Exception:
        pass


def _window_error_row(title: str, exc: BaseException) -> dict[str, Any]:
    return {
        "matched_title": title,
        "status": "error",
        "error": f"{type(exc).__name__}: {exc}",
    }


async def _mutate_selected_windows(
    window_title_contains: str,
    instruction: str,
    process_name: str,
    *,
    action: str,
    visit,
    count_already_minimized: bool = False,
    max_windows: int = 0,
) -> dict[str, Any]:
    """Select windows, run ``visit`` on each, and build the tool result.

    ``visit(window)`` returns a status string. ``already_minimized`` is counted
    separately and is not a success or a failure. ``max_windows > 0`` keeps only
    the first (topmost in z-order) selected windows.
    """
    needle = (window_title_contains or "").strip()
    if not needle:
        raise ValueError("window_title_contains must be a non-empty string")

    targets, selection_mode = await _select_target_windows(
        window_title_contains,
        instruction,
        action=action,
        process_name=process_name,
    )
    if max_windows > 0:
        targets = targets[:max_windows]
    target_rows: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    already_minimized = 0
    for window, title in targets:
        try:
            status = visit(window)
        except Exception as exc:
            failed += 1
            target_rows.append(_window_error_row(title, exc))
            continue
        target_rows.append({"matched_title": title, "status": status})
        if status == "already_minimized":
            already_minimized += 1
        else:
            succeeded += 1
    extra = (
        {"already_minimized_count": already_minimized}
        if count_already_minimized
        else None
    )
    return _window_tool_result_base(
        needle=needle,
        selection_mode=selection_mode,
        targets=targets,
        target_rows=target_rows,
        succeeded=succeeded,
        failed=failed,
        instruction=instruction,
        process_name=process_name,
        extra=extra,
    )


def _maximize_one(window: Any) -> str:
    _try_activate_window(window)
    if window.isMinimized:
        window.restore()
    window.maximize()
    return "maximized"


def _close_one(window: Any) -> str:
    _try_activate_window(window)
    if window.isMinimized:
        window.restore()
    window.close()
    return "closed"


def _minimize_one(window: Any) -> str:
    if window.isMinimized:
        return "already_minimized"
    _try_activate_window(window)
    window.minimize()
    return "minimized"


async def maximize_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
) -> dict[str, Any]:
    """Bring matching top-level windows to the foreground and maximize them."""
    return await _mutate_selected_windows(
        window_title_contains,
        instruction,
        process_name,
        action="maximize",
        visit=_maximize_one,
    )


async def close_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
    max_windows: int = 0,
) -> dict[str, Any]:
    """Close matching top-level windows. An empty selection raises."""
    return await _mutate_selected_windows(
        window_title_contains,
        instruction,
        process_name,
        action="close",
        visit=_close_one,
        max_windows=max_windows,
    )


def close_hwnd(hwnd: int) -> dict[str, Any]:
    """Close one top-level window already identified by hwnd.

    Same activate / restore / close sequence as ``close_windows``, without a
    title search or model disambiguation. Raises ``ValueError`` when that hwnd
    is not in the current top-level list.
    """
    needle = int(hwnd)
    if needle <= 0:
        raise ValueError(f"no window with hwnd {hwnd}")
    target: Any = None
    title = ""
    for window in gw.getAllWindows():
        if _hwnd_for_window(window) != needle:
            continue
        target = window
        title = (window.title or "").strip()
        break
    if target is None:
        raise ValueError(f"no window with hwnd {hwnd}")
    try:
        target.activate()
    except Exception:
        pass
    if target.isMinimized:
        target.restore()
    target.close()
    return {"hwnd": needle, "matched_title": title, "status": "closed"}


async def minimize_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
) -> dict[str, Any]:
    """Minimize matching top-level windows. Already-minimized windows are skipped."""
    return await _mutate_selected_windows(
        window_title_contains,
        instruction,
        process_name,
        action="minimize",
        visit=_minimize_one,
        count_already_minimized=True,
    )


def zoom_scroll(scroll_clicks: int, x: int | None = None, y: int | None = None) -> dict[str, Any]:
    if x is not None and y is not None:
        _notify_click_phase(int(x), int(y))
        pyautogui.moveTo(x, y)
    else:
        _notify_click_phase()
    pyautogui.keyDown("ctrl")
    try:
        pyautogui.scroll(_pyautogui_vertical_scroll_amount(scroll_clicks))
    finally:
        pyautogui.keyUp("ctrl")
    out: dict[str, Any] = {"scroll_clicks": scroll_clicks, "modifier": "ctrl"}
    if x is not None:
        out["x"] = x
    if y is not None:
        out["y"] = y
    return out


def detect_objects(image_path: str) -> dict[str, Any]:
    """
    Lightweight object-detection placeholder with image metadata.

    This validates the image path and returns dimensions so callers have
    actionable context even when a trained detector is not configured yet.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")

    image = imread_bgr(path)
    if image is None:
        raise ValueError(f"unable to decode image: {image_path}")

    height, width = image.shape[:2]
    return {
        "status": "success",
        "image_path": image_path,
        "image_size": {"width": int(width), "height": int(height)},
        "detected": [],
    }
