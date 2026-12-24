"""Window-change noise filters and window-verify entry helpers."""

from __future__ import annotations

from typing import Any
from src.recorder.window_snapshot._constants import (
    _TASKBAR_CLASS_NAMES,
    _INPUT_PANE_CLASS_NAMES,
    _TOOLTIP_TOAST_CLASS_NAMES,
    _QT_TOOLTIP_CLASS_SUFFIXES,
)
from src.recorder.window_snapshot.types import (
    WindowInfo,
    WindowStateChange,
    _normalize_class_name,
    _normalize_title,
)
from src.recorder.window_snapshot.win32 import (
    _is_flyout_window,
)


# Hub app title; trailing restores are dropped during analysis (stop-recording
# artifact). Hub minimizes are ignored when building instructions / compiling
# window chrome tools (start-recording side effect).
_AGENT_APP_WINDOW_TITLE = "電腦使用代理"


def _window_change_data(
    change: WindowStateChange | dict[str, Any],
) -> dict[str, Any]:
    if isinstance(change, WindowStateChange):
        return change.to_dict()
    return change


def should_ignore_window_change(data: dict[str, Any]) -> bool:
    """True for shell flyouts: not a script close/minimize/maximize action.

    ``快顯主機`` / PopupWindowSiteBridge dismissals stay in ``window_verify``
    as ``disappeared`` / ``appeared``, but must not become ``close_windows``
    or 「關閉…視窗」 instructions.
    """
    title = str(data.get("title", "")).strip()
    class_name = str(data.get("class_name", "") or "").strip()
    return _is_flyout_window(class_name=class_name, title=title)


def _should_ignore_window_change(data: dict[str, Any]) -> bool:
    return should_ignore_window_change(data)


def is_agent_app_restore(change: WindowStateChange | dict[str, Any] | None) -> bool:
    """True when the change restores the Computer Use Agent hub window."""
    if change is None:
        return False
    data = _window_change_data(change)
    return (
        str(data.get("action", "")).strip() == "restored"
        and str(data.get("title", "")).strip() == _AGENT_APP_WINDOW_TITLE
    )


def is_agent_app_minimize(change: WindowStateChange | dict[str, Any] | None) -> bool:
    """True when the change minimizes the Computer Use Agent hub window."""
    if change is None:
        return False
    data = _window_change_data(change)
    return (
        str(data.get("action", "")).strip() == "minimize"
        and str(data.get("title", "")).strip() == _AGENT_APP_WINDOW_TITLE
    )


def _verify_identity(win: WindowInfo) -> tuple[str, str, str]:
    process = win.process_name or ""
    return (
        _normalize_class_name(win.class_name or ""),
        _normalize_title(win.title),
        process.strip(),
    )


def _verify_entry(win: WindowInfo, *, change: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "class_name": (win.class_name or "").strip(),
        "title": win.title.strip(),
    }
    if win.process_name:
        entry["process_name"] = win.process_name
    if change:
        entry["change"] = change
    return entry


def _is_agent_hub_window(win: WindowInfo) -> bool:
    return win.title.strip() == _AGENT_APP_WINDOW_TITLE


def _verify_noise_class(class_name: str) -> bool:
    if class_name in _TASKBAR_CLASS_NAMES or class_name in _INPUT_PANE_CLASS_NAMES:
        return True
    if class_name in _TOOLTIP_TOAST_CLASS_NAMES:
        return True
    return any(class_name.endswith(suffix) for suffix in _QT_TOOLTIP_CLASS_SUFFIXES)


# Internal Tkinter overlay windows created by src/recorder/stop_overlay/.
_AGENT_OVERLAY_CLASS_NAME = "TkTopLevel"
_AGENT_OVERLAY_TITLES = frozenset(
    {
        "replay-frame",
        "replay-badge",
        "錄製中",
        "執行中",
        "UIA",
        "UIA cursor",
    }
)


def _is_agent_overlay_window(class_name: str, title: str) -> bool:
    return (
        class_name.strip() == _AGENT_OVERLAY_CLASS_NAME
        and title.strip() in _AGENT_OVERLAY_TITLES
    )


def _is_window_verify_noise(win: WindowInfo | dict[str, Any]) -> bool:
    """Taskbar, input-pane, tooltip, toast, and agent overlay churn is not an assertion."""
    if isinstance(win, WindowInfo):
        class_name = win.class_name or ""
        title = win.title or ""
    else:
        class_name = str(win.get("class_name", "") or "")
        title = str(win.get("title", "") or "")
    return _verify_noise_class(class_name) or _is_agent_overlay_window(
        class_name, title
    )


def _state_change_label(before: WindowInfo, after: WindowInfo) -> str | None:
    if before.is_minimized != after.is_minimized:
        return "minimized" if after.is_minimized else "restored"
    if before.is_maximized != after.is_maximized:
        return "maximized" if after.is_maximized else "unmaximized"
    return None


def _windows_from_raw(raw_list: list[Any]) -> list[WindowInfo]:
    windows: list[WindowInfo] = []
    for raw in raw_list:
        if not isinstance(raw, dict) or "hwnd" not in raw:
            continue
        try:
            windows.append(WindowInfo.from_dict(raw))
        except (KeyError, TypeError, ValueError):
            continue
    return windows


def _same_class_and_process(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """True when both entries name the same non-empty class and executable."""
    left_class = _normalize_class_name(str(left.get("class_name") or ""))
    right_class = _normalize_class_name(str(right.get("class_name") or ""))
    left_process = str(left.get("process_name") or "").strip()
    right_process = str(right.get("process_name") or "").strip()
    if not left_class or not left_process:
        return False
    return left_class == right_class and left_process == right_process


def _entry_has_title(entry: dict[str, Any]) -> bool:
    return bool(str(entry.get("title") or "").strip())


def _is_titled_replacement(
    disappeared: dict[str, Any],
    appeared: dict[str, Any],
) -> bool:
    """True when a same-app appear can stand in for a close (retitle / swap).

    Both sides must be titled. A blank-titled appear is teardown residue
    (e.g. ``Loading ...`` → untitled WinForms sibling), not a replacement, so
    the titled close stays. An untitled disappear is also residue and must not
    cancel a titled appear (e.g. blank hwnd vanishing when a dialog opens).
    """
    if not _same_class_and_process(disappeared, appeared):
        return False
    if not _entry_has_title(disappeared) or not _entry_has_title(appeared):
        return False
    return True


def _entry_identity(entry: dict[str, Any]) -> tuple[str, str, str]:
    process = entry.get("process_name")
    return (
        _normalize_class_name(str(entry.get("class_name", "") or "")),
        _normalize_title(str(entry.get("title", "") or "")),
        str(process).strip() if process else "",
    )


def _entries_match(
    recorded: dict[str, Any],
    candidate: dict[str, Any],
    *,
    match_change: bool,
    match_title: bool = True,
) -> bool:
    recorded_class, recorded_title, recorded_process = _entry_identity(recorded)
    live_class, live_title, live_process = _entry_identity(candidate)
    if match_title:
        if recorded_title != live_title:
            return False
    elif not recorded_class and not recorded_process:
        # Replay ignores title. Class or process is required to identify a window.
        return False
    # Blank recorded fields come from older snapshots that did not store them.
    if recorded_class and recorded_class != live_class:
        return False
    if recorded_process and recorded_process != live_process:
        return False
    if match_change and str(recorded.get("change", "") or "") != str(
        candidate.get("change", "") or ""
    ):
        return False
    return True
