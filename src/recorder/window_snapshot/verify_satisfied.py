"""Check whether live windows satisfy a window-verify predicate."""

from __future__ import annotations

from typing import Any
from src.recorder.window_snapshot.types import (
    WindowInfo,
)
from src.recorder.window_snapshot.verify_entries import (
    _verify_entry,
    _is_agent_hub_window,
    _is_window_verify_noise,
    _entry_identity,
    _entries_match,
)
from src.recorder.window_snapshot.verify_predicate import (
    omit_foreground_when_structural,
)


def _take_matching_entry(
    available: list[dict[str, Any]],
    item: dict[str, Any],
    *,
    match_change: bool,
    match_title: bool = True,
) -> dict[str, Any] | None:
    for index, candidate in enumerate(available):
        if _entries_match(
            item,
            candidate,
            match_change=match_change,
            match_title=match_title,
        ):
            return available.pop(index)
    return None


def _structural_entry_matches_by_title(item: dict[str, Any]) -> bool:
    """True when an appeared/disappeared entry can be identified by its title.

    Title is paired with class or process. A blank title keeps the class-and-process
    check, and a title with neither class nor process is not an identity.
    """
    class_name, title, process = _entry_identity(item)
    if not title:
        return False
    return bool(class_name or process)


def omit_appeared_for_next_skip_on_fail(
    recorded: dict[str, Any],
    next_windows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Drop ``appeared`` entries that match the next ``skip_on_fail`` step's windows.

    When step ``i + 1`` is marked ``skip_on_fail`` (for example confirming an
    overwrite dialog that may not appear on replay), requiring that dialog to
    appear at the end of step ``i`` would fail step ``i`` before step ``i + 1``
    can be skipped.
    """
    if not isinstance(recorded, dict):
        return recorded
    appeared = recorded.get("appeared")
    if not isinstance(appeared, list) or not appeared or not next_windows:
        return recorded
    candidates = [win for win in next_windows if isinstance(win, dict)]
    if not candidates:
        return recorded
    kept: list[Any] = []
    changed = False
    for item in appeared:
        if isinstance(item, dict) and any(
            _entries_match(
                item,
                candidate,
                match_change=False,
                match_title=_structural_entry_matches_by_title(item),
            )
            for candidate in candidates
        ):
            changed = True
            continue
        kept.append(item)
    if not changed:
        return recorded
    updated = dict(recorded)
    if kept:
        updated["appeared"] = kept
    else:
        updated.pop("appeared", None)
    return updated


def disappeared_windows_still_present(
    recorded: dict[str, Any],
    live_windows: list[WindowInfo],
) -> list[WindowInfo]:
    """Live windows that still match a recorded disappeared entry.

    Uses the same identity rules as ``window_verify_satisfied``: exact title when
    the entry has one, otherwise class and process. A splash title that merely
    contains the recorded title is not a match.
    """
    needed = recorded.get("disappeared")
    if not isinstance(needed, list) or not needed:
        return []
    after = [
        win
        for win in live_windows
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    matched: list[WindowInfo] = []
    seen: set[int] = set()
    for item in needed:
        if not isinstance(item, dict) or _is_window_verify_noise(item):
            continue
        match_title = _structural_entry_matches_by_title(item)
        for win in after:
            if win.hwnd in seen:
                continue
            if _entries_match(
                item,
                _verify_entry(win),
                match_change=False,
                match_title=match_title,
            ):
                matched.append(win)
                seen.add(win.hwnd)
    return matched


def _after_state_matches(win: WindowInfo, change: str) -> bool:
    """True when ``win`` already holds the absolute end state for a recorded change."""
    label = str(change or "").strip()
    if label == "maximized":
        return bool(win.is_maximized) and not bool(win.is_minimized)
    if label == "unmaximized":
        return not bool(win.is_maximized)
    if label == "minimized":
        return bool(win.is_minimized)
    if label == "restored":
        return not bool(win.is_minimized)
    return False


def window_verify_satisfied(
    recorded: dict[str, Any],
    live: dict[str, Any],
    live_after: dict[str, Any] | None = None,
    live_windows_after: list[WindowInfo] | None = None,
) -> tuple[bool, str]:
    """True when recorded end-state and signal assertions hold.

    ``appeared`` / ``disappeared`` / ``state`` are checked against the live after
    window list when ``live_windows_after`` is provided: appeared must be present,
    disappeared must be absent, and state labels must match absolute after flags
    (for example ``maximized`` requires ``is_maximized``). An appeared or
    disappeared entry with a title matches that title as well as class and
    process, so a same-app sibling (for example a loader vs a login dialog) does
    not satisfy the wrong entry. A blank title still matches class and process
    only. That tolerates a different starting desk (already maximized, or a
    flyout that was never open). Without ``live_windows_after``,
    appear/disappear/state fall back to the live before→after delta. Extra live
    window changes are ignored. Signal fields
    compare the live after sample to the recorded after value; a missing recorded
    field adds no assertion. When appeared/disappeared/state are present,
    recorded ``foreground`` is ignored (incidental next-focus after the change).
    """
    recorded = omit_foreground_when_structural(recorded)
    after_windows: list[WindowInfo] | None = None
    after_entries: list[dict[str, Any]] | None = None
    if live_windows_after is not None:
        after_windows = [
            win
            for win in live_windows_after
            if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
        ]
        after_entries = [_verify_entry(win) for win in after_windows]

    needed_appeared = recorded.get("appeared")
    if isinstance(needed_appeared, list) and needed_appeared:
        if after_entries is None:
            available = [
                item for item in (live.get("appeared") or []) if isinstance(item, dict)
            ]
            for item in needed_appeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                if _take_matching_entry(
                    available,
                    item,
                    match_change=False,
                    match_title=_structural_entry_matches_by_title(item),
                ) is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed appeared: {title or item}"
        else:
            available = list(after_entries)
            for item in needed_appeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                if _take_matching_entry(
                    available,
                    item,
                    match_change=False,
                    match_title=_structural_entry_matches_by_title(item),
                ) is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed appeared: {title or item}"

    needed_disappeared = recorded.get("disappeared")
    if isinstance(needed_disappeared, list) and needed_disappeared:
        if after_entries is None:
            available = [
                item
                for item in (live.get("disappeared") or [])
                if isinstance(item, dict)
            ]
            for item in needed_disappeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                if _take_matching_entry(
                    available,
                    item,
                    match_change=False,
                    match_title=_structural_entry_matches_by_title(item),
                ) is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed disappeared: {title or item}"
        else:
            for item in needed_disappeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                match_title = _structural_entry_matches_by_title(item)
                still_present = any(
                    _entries_match(
                        item,
                        candidate,
                        match_change=False,
                        match_title=match_title,
                    )
                    for candidate in after_entries
                )
                if still_present:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed disappeared: {title or item}"

    needed_state = recorded.get("state")
    if isinstance(needed_state, list) and needed_state:
        if after_windows is not None:
            for item in needed_state:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title", "") or "").strip()
                change = str(item.get("change", "") or "").strip()
                matched = [
                    win
                    for win in after_windows
                    if _entries_match(
                        item,
                        _verify_entry(win),
                        match_change=False,
                        match_title=False,
                    )
                ]
                if not matched or not any(
                    _after_state_matches(win, change) for win in matched
                ):
                    return False, f"window verify missed state: {title or item}"
        else:
            available = [
                item for item in (live.get("state") or []) if isinstance(item, dict)
            ]
            for item in needed_state:
                if not isinstance(item, dict):
                    continue
                found = _take_matching_entry(
                    available, item, match_change=True, match_title=False
                )
                if found is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed state: {title or item}"

    from src.recorder.verify_signals import signal_assertions_satisfied

    return signal_assertions_satisfied(recorded, live_after)
