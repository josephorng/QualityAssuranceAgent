"""Reconcile window changes with signals and describe them for instructions."""

from __future__ import annotations

from typing import Any
from src.recorder.window_snapshot.types import (
    WindowInfo,
    WindowStateChange,
    _normalize_class_name,
    _normalize_title,
)
from src.recorder.window_snapshot.diff import (
    _is_synthetic_window_title,
    diff_snapshots,
)
from src.recorder.window_snapshot.verify_entries import (
    _AGENT_APP_WINDOW_TITLE,
    _window_change_data,
    _should_ignore_window_change,
    is_agent_app_restore,
    is_agent_app_minimize,
)


def _signal_identity_key(identity: dict[str, Any] | None) -> tuple[str, str, str] | None:
    if not isinstance(identity, dict):
        return None
    title = _normalize_title(str(identity.get("title") or ""))
    class_name = str(identity.get("class_name") or "").strip()
    process = str(identity.get("process_name") or "").strip()
    if not title and not class_name and not process:
        return None
    return (class_name, title, process)


def _titles_same_shell_window(before_title: str, opened_title: str) -> bool:
    """True when Explorer-style titles describe the same window as it finishes loading.

    Launch often goes ``檔案總管`` → ``常用 - 檔案總管`` before the hwnd is stable
    in the top-level list.
    """
    before = _normalize_title(before_title)
    opened = _normalize_title(opened_title)
    if not before or not opened:
        return False
    if before == opened:
        return True
    return opened.endswith(before) or before.endswith(opened)


def _signal_matches_window_entry(
    identity: dict[str, Any],
    entry: dict[str, Any],
) -> bool:
    id_class = _normalize_class_name(str(identity.get("class_name") or ""))
    id_process = str(identity.get("process_name") or "").strip()
    id_title = str(identity.get("title") or "")
    entry_class = _normalize_class_name(str(entry.get("class_name") or ""))
    entry_process = str(entry.get("process_name") or "").strip()
    entry_title = str(entry.get("title") or "")
    if id_class and entry_class and id_class != entry_class:
        return False
    if id_process and entry_process and id_process != entry_process:
        return False
    if _normalize_title(id_title) == _normalize_title(entry_title):
        return True
    if id_class and entry_class and id_process and entry_process:
        return _titles_same_shell_window(id_title, entry_title)
    return _titles_same_shell_window(id_title, entry_title)


def _signal_in_window_debug_list(
    identity: dict[str, Any] | None,
    windows: list[Any] | None,
) -> bool:
    if not isinstance(identity, dict) or not isinstance(windows, list):
        return False
    for raw in windows:
        if isinstance(raw, dict) and _signal_matches_window_entry(identity, raw):
            return True
    return False


def reconcile_window_change_with_signals(
    change: dict[str, Any] | None,
    debug: dict[str, Any],
    signals_before: dict[str, Any] | None,
    signals_after: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Align list-diff ``opened`` with foreground signals when EnumWindows lags.

    Search/Start launches often make the new app foreground before its hwnd is
    visible in the top-level list. The next click then looks like ``opened`` even
    though the window was already up. Use foreground to promote the open onto the
    launch click and suppress a false open on the follow-up click.
    """
    before_fg = None
    after_fg = None
    if isinstance(signals_before, dict):
        raw = signals_before.get("foreground")
        if isinstance(raw, dict):
            before_fg = raw
    if isinstance(signals_after, dict):
        raw = signals_after.get("foreground")
        if isinstance(raw, dict):
            after_fg = raw

    out_debug = dict(debug)
    if isinstance(change, dict) and str(change.get("action") or "").strip() == "opened":
        opened_title = str(change.get("title") or "").strip()
        before_title = str((before_fg or {}).get("title") or "")
        # Already foreground before this click (title may still be evolving).
        if before_fg is not None and opened_title and _titles_same_shell_window(
            before_title, opened_title
        ):
            out_debug["detection_path"] = "opened_suppressed_already_foreground"
            out_debug["suppressed_opened"] = dict(change)
            return None, out_debug

    if change is None and after_fg is not None:
        after_title = str(after_fg.get("title") or "").strip()
        if after_title and not _should_ignore_window_change({"title": after_title}):
            before_key = _signal_identity_key(before_fg)
            after_key = _signal_identity_key(after_fg)
            if after_key is not None and after_key != before_key:
                before_windows = out_debug.get("windows_before")
                if not _signal_in_window_debug_list(after_fg, before_windows):
                    out_debug["detection_path"] = "foreground_opened"
                    return (
                        {
                            "action": "opened",
                            "title": after_title,
                            "confidence": "medium",
                        },
                        out_debug,
                    )
    return change, out_debug


def resolve_window_change(
    window_change: dict[str, Any] | None,
    window_snapshot_debug: dict[str, Any] | None,
    click_xy: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Prefer captured window_change; otherwise re-diff snapshot debug lists."""
    if isinstance(window_change, dict):
        return window_change
    if not isinstance(window_snapshot_debug, dict):
        return None
    before_raw = window_snapshot_debug.get("windows_before")
    after_raw = window_snapshot_debug.get("windows_after")
    if not isinstance(before_raw, list) or not isinstance(after_raw, list):
        return None
    before: list[WindowInfo] = []
    after: list[WindowInfo] = []
    for raw in before_raw:
        if isinstance(raw, dict) and "hwnd" in raw:
            before.append(WindowInfo.from_dict(raw))
    for raw in after_raw:
        if isinstance(raw, dict) and "hwnd" in raw:
            after.append(WindowInfo.from_dict(raw))
    change = diff_snapshots(before, after, click_xy=click_xy)
    return change.to_dict() if change is not None else None


def expected_outcome_for_window_change(
    change: WindowStateChange | dict[str, Any] | None,
) -> str | None:
    """Build a checkable success criterion from a confident window state change.

    Used when recording key actions such as Enter that open/restore a window, so
    replay verification has a real expected outcome instead of ``(none)``.
    """
    if change is None:
        return None
    data = _window_change_data(change)
    if _should_ignore_window_change(data):
        return None
    if is_agent_app_restore(data):
        return None
    confidence = data.get("confidence")
    if confidence not in {"high", "medium"}:
        return None
    action = str(data.get("action", "")).strip()
    title = str(data.get("title", "")).strip()
    if not title or title == _AGENT_APP_WINDOW_TITLE or _is_synthetic_window_title(title):
        return None
    if action == "opened":
        return f"「{title}」視窗已開啟"
    if action == "restored":
        return f"「{title}」視窗已顯示"
    if action == "maximize":
        return f"「{title}」視窗已最大化並佔滿螢幕"
    if action == "minimize":
        return f"「{title}」視窗已最小化"
    if action == "close":
        return f"「{title}」視窗已關閉"
    return None


def instruction_for_window_change(change: WindowStateChange | dict[str, Any]) -> str | None:
    """Build a hub-script instruction for a confident window state change."""
    data = _window_change_data(change)
    if _should_ignore_window_change(data):
        return None
    if is_agent_app_minimize(data):
        return None
    confidence = data.get("confidence")
    if confidence not in {"high", "medium"}:
        return None
    action = str(data.get("action", ""))
    title = str(data.get("title", "")).strip()
    if not title:
        return None
    if action == "minimize":
        return f"最小化「{title}」視窗"
    if action == "maximize":
        return f"最大化「{title}」視窗"
    if action == "close":
        # Only the title-bar caption X becomes a close instruction; 儲存/取消 stay clicks.
        if not data.get("from_title_bar_close"):
            return None
        return f"關閉「{title}」視窗"
    if action == "restored":
        return f"還原「{title}」視窗"
    return None


def format_window_change_hint(change: WindowStateChange | dict[str, Any] | None) -> str:
    if change is None:
        return "(none)"
    data = _window_change_data(change)
    if _should_ignore_window_change(data):
        return "(none)"
    action = data.get("action", "unknown")
    title = data.get("title", "")
    confidence = data.get("confidence", "unknown")
    if action == "close" and not data.get("from_title_bar_close"):
        return (
            f"action=close (not title-bar X; prefer click label), "
            f"title={title!r}, confidence={confidence}"
        )
    return f"action={action}, title={title!r}, confidence={confidence}"
