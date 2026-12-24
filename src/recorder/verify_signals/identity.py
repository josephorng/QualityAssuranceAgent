"""Window identity: build/compare identities, foreground and point windows."""

from __future__ import annotations

import ctypes
import os
from typing import Any

from src.recorder.window_snapshot import ClickWindowInfo, WindowInfo, window_at_point
from src.recorder.window_snapshot.snapshot import _window_info_from_hwnd
from src.recorder.window_snapshot.types import _normalize_class_name
from src.recorder.window_snapshot.win32 import _process_name_for_pid
from src.recorder.verify_signals._constants import (
    _AGENT_APP_WINDOW_TITLE,
    _GA_ROOT,
)


def _normalize_title(title: str) -> str:
    return " ".join(str(title or "").strip().lower().split())


def make_identity(
    class_name: str | None,
    title: str | None,
    process_name: str | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "class_name": str(class_name or "").strip(),
        "title": str(title or "").strip(),
    }
    process = str(process_name or "").strip()
    if process:
        entry["process_name"] = process
    return entry


def identity_from_window(win: WindowInfo | None) -> dict[str, Any] | None:
    if win is None:
        return None
    process = win.process_name or _process_name_for_pid(win.pid)
    return make_identity(win.class_name, win.title, process)


def identity_from_click_window(info: ClickWindowInfo | None) -> dict[str, Any] | None:
    if info is None:
        return None
    return make_identity(info.class_name, info.title, info.process_name)


def _is_agent_identity(identity: dict[str, Any] | None) -> bool:
    if not isinstance(identity, dict):
        return False
    return str(identity.get("title") or "").strip() == _AGENT_APP_WINDOW_TITLE


def identities_equal(left: Any, right: Any) -> bool:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return left is None and right is None
    return (
        _normalize_class_name(str(left.get("class_name") or ""))
        == _normalize_class_name(str(right.get("class_name") or ""))
        and _normalize_title(str(left.get("title") or ""))
        == _normalize_title(str(right.get("title") or ""))
        and str(left.get("process_name") or "").strip()
        == str(right.get("process_name") or "").strip()
    )


def identity_matches_recorded(recorded: Any, live: Any) -> bool:
    """Replay match is class and process. Title is not compared.

    A blank recorded class or process matches any live value. An entry with
    neither does not match.
    """
    if not isinstance(recorded, dict) or not isinstance(live, dict):
        return False
    recorded_class = _normalize_class_name(str(recorded.get("class_name") or ""))
    live_class = _normalize_class_name(str(live.get("class_name") or ""))
    recorded_process = str(recorded.get("process_name") or "").strip()
    live_process = str(live.get("process_name") or "").strip()
    if not recorded_class and not recorded_process:
        return False
    if recorded_class and recorded_class != live_class:
        return False
    if recorded_process and recorded_process != live_process:
        return False
    return True


def _foreground_identity() -> dict[str, Any] | None:
    if os.name != "nt":
        return None
    try:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return None
    if hwnd == 0:
        return None
    return identity_from_window(_window_info_from_hwnd(hwnd))


def _foreground_window_rect() -> list[int] | None:
    """Screen LTRB of the foreground window. Display-only; not a verify field."""
    if os.name != "nt":
        return None
    try:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return None
    if hwnd == 0:
        return None
    win = _window_info_from_hwnd(hwnd)
    if win is None or win.width <= 0 or win.height <= 0:
        return None
    return [
        int(win.left),
        int(win.top),
        int(win.left + win.width),
        int(win.top + win.height),
    ]


def sample_debug_foreground_rect() -> list[int] | None:
    """Screen LTRB of the foreground window for report screenshot overlays only."""
    return _foreground_window_rect()


def _point_identity(cursor_xy: tuple[int, int] | None) -> dict[str, Any] | None:
    if cursor_xy is None:
        return None
    try:
        win = window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
    except Exception:
        return None
    return identity_from_window(win)


def _positive_hwnd(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        hwnd = int(value)
    except (TypeError, ValueError):
        return 0
    return hwnd if hwnd > 0 else 0


def _root_hwnd(hwnd: Any) -> int:
    """Top-level owner of a native handle. 0 when the handle is missing."""
    native = _positive_hwnd(hwnd)
    if not native or os.name != "nt":
        return native
    try:
        root = int(ctypes.windll.user32.GetAncestor(native, _GA_ROOT))
    except Exception:
        return native
    return root if root else native


def _point_window_hwnd(cursor_xy: tuple[int, int] | None) -> int:
    """Root hwnd of the window under the cursor. 0 when it cannot be read."""
    if cursor_xy is None:
        return 0
    try:
        win = window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
    except Exception:
        return 0
    if win is None:
        return 0
    return _positive_hwnd(getattr(win, "hwnd", 0))


def _store_point_window_hwnd(
    sample: dict[str, Any],
    cursor_xy: tuple[int, int] | None,
) -> None:
    hwnd = _point_window_hwnd(cursor_xy)
    if hwnd:
        sample["point_window_hwnd"] = hwnd
