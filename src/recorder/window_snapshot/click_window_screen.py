"""Bring the recorded click window on screen and maximize it."""

from __future__ import annotations

import time
from typing import Any
from src.recorder.window_snapshot._constants import (
    _MINIMIZED_COORD_THRESHOLD,
    WINDOW_SETTLE_DELAY_S,
    _SW_RESTORE,
    _SW_MAXIMIZE,
    _INPUT_PANE_CLASS_NAMES,
)
from src.recorder.window_snapshot.types import (
    ClickWindowInfo,
    _normalize_title,
)
from src.recorder.window_snapshot.win32 import (
    _is_zoomed,
    _is_iconic,
    _show_window,
    _is_taskbar_class,
    _is_flyout_window,
    _is_desktop_shell_class,
    _hwnd_still_valid,
)
from src.recorder.window_snapshot.click_window import (
    find_matching_click_window,
    _bring_hwnd_foreground_best_effort,
)


def ensure_recorded_click_window_on_screen(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Restore a minimized live match so replay can locate inside it.

    Skips desktop shell, taskbar, flyout, ComboLBox dropdowns, and weak
    identity. Does not maximize or move windows across monitors. Best-effort
    foreground only.

    Returns ``None`` when there is nothing to do (missing payload). Otherwise a
    status dict with ``status`` one of ``already_on_screen``, ``restored``,
    ``foregrounded``, ``skipped_no_match``, ``skipped_taskbar``,
    ``skipped_flyout``, ``skipped_desktop``, ``skipped_input_pane``,
    ``skipped_combolbox``.
    """
    info = (
        click_window
        if isinstance(click_window, ClickWindowInfo)
        else ClickWindowInfo.from_dict(click_window) if isinstance(click_window, dict) else None
    )
    if info is None:
        return None
    if info.is_taskbar or _is_taskbar_class(info.class_name):
        return {"status": "skipped_taskbar", "hwnd": int(info.hwnd)}
    if info.is_flyout or _is_flyout_window(
        class_name=str(info.class_name or ""), title=str(info.title or "")
    ):
        return {"status": "skipped_flyout", "hwnd": int(info.hwnd)}
    if _is_desktop_shell_class(info.class_name):
        return {"status": "skipped_desktop", "hwnd": int(info.hwnd)}
    if str(info.class_name or "").strip() in _INPUT_PANE_CLASS_NAMES:
        return {"status": "skipped_input_pane", "hwnd": int(info.hwnd)}
    # ComboLBox is ephemeral: SetForegroundWindow (or a stale HWND match to the
    # owner) dismisses the open dropdown before locate can run.
    if str(info.class_name or "").strip() == "ComboLBox":
        return {"status": "skipped_combolbox", "hwnd": int(info.hwnd)}

    hwnd_ok = bool(info.hwnd) and _hwnd_still_valid(int(info.hwnd))
    if not hwnd_ok and not _normalize_title(info.title) and not (info.class_name or "").strip():
        return {"status": "skipped_no_match"}

    live = find_matching_click_window(info)
    if live is None or not live.hwnd:
        return {"status": "skipped_no_match"}
    if live.is_taskbar or _is_taskbar_class(live.class_name):
        return {"status": "skipped_taskbar", "hwnd": int(live.hwnd)}
    if live.is_flyout or _is_flyout_window(
        class_name=str(live.class_name or ""), title=str(live.title or "")
    ):
        return {"status": "skipped_flyout", "hwnd": int(live.hwnd)}
    if _is_desktop_shell_class(live.class_name):
        return {"status": "skipped_desktop", "hwnd": int(live.hwnd)}
    if str(live.class_name or "").strip() == "ComboLBox":
        return {"status": "skipped_combolbox", "hwnd": int(live.hwnd)}

    hwnd = int(live.hwnd)
    restored = False
    if (
        _is_iconic(hwnd)
        or int(live.left) <= _MINIMIZED_COORD_THRESHOLD
        or int(live.top) <= _MINIMIZED_COORD_THRESHOLD
    ):
        _show_window(hwnd, _SW_RESTORE)
        restored = True
        time.sleep(WINDOW_SETTLE_DELAY_S)

    foregrounded = _bring_hwnd_foreground_best_effort(hwnd)
    if foregrounded and not restored:
        time.sleep(WINDOW_SETTLE_DELAY_S)

    if restored:
        return {"status": "restored", "hwnd": hwnd}
    if foregrounded:
        return {"status": "foregrounded", "hwnd": hwnd}
    return {"status": "already_on_screen", "hwnd": hwnd}


def ensure_recorded_click_window_maximized(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Maximize the live match when recording had ``is_maximized``.

    Replay precondition only: does nothing when the recorded window was not
    maximized. Uses hwnd matching (not title+LLM ``maximize_windows``).

    Returns ``None`` when there is no maximize precondition. Otherwise returns a
    status dict with ``status`` one of ``already_maximized``, ``maximized``,
    ``skipped_no_match``, ``skipped_taskbar``, ``skipped_flyout``.
    """
    info = (
        click_window
        if isinstance(click_window, ClickWindowInfo)
        else ClickWindowInfo.from_dict(click_window) if isinstance(click_window, dict) else None
    )
    if info is None or not info.is_maximized:
        return None
    if info.is_taskbar:
        return {"status": "skipped_taskbar", "hwnd": int(info.hwnd)}
    if info.is_flyout:
        return {"status": "skipped_flyout", "hwnd": int(info.hwnd)}
    if _is_desktop_shell_class(info.class_name):
        return {"status": "skipped_desktop", "hwnd": int(info.hwnd)}

    # find_matching_click_window falls back to nearest area when title and class
    # are both blank; refuse that path so we never maximize a random window.
    hwnd_ok = bool(info.hwnd) and _hwnd_still_valid(int(info.hwnd))
    if not hwnd_ok and not _normalize_title(info.title) and not (info.class_name or "").strip():
        return {"status": "skipped_no_match"}

    live = find_matching_click_window(info)
    if live is None or not live.hwnd:
        return {"status": "skipped_no_match"}
    if live.is_taskbar:
        return {"status": "skipped_taskbar", "hwnd": int(live.hwnd)}
    if live.is_flyout:
        return {"status": "skipped_flyout", "hwnd": int(live.hwnd)}
    if _is_desktop_shell_class(live.class_name):
        return {"status": "skipped_desktop", "hwnd": int(live.hwnd)}

    hwnd = int(live.hwnd)
    if _is_zoomed(hwnd):
        return {"status": "already_maximized", "hwnd": hwnd}

    if _is_iconic(hwnd):
        _show_window(hwnd, _SW_RESTORE)
    _show_window(hwnd, _SW_MAXIMIZE)
    time.sleep(WINDOW_SETTLE_DELAY_S)
    return {"status": "maximized", "hwnd": hwnd}
