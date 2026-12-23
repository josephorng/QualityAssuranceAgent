"""Diff two window snapshots around a click into a window state change."""

from __future__ import annotations

from typing import Any, Sequence
from src.recorder.window_snapshot._constants import (
    _MAXIMIZE_AREA_GROWTH_RATIO,
    _MINIMIZE_AREA_SHRINK_RATIO,
    _MINIMIZED_COORD_THRESHOLD,
    _TITLE_BAR_CLICK_Y_MAX,
    WINDOW_SETTLE_DELAY_S,
    WINDOW_SETTLE_TITLE_BAR_DELAY_S,
)
from src.recorder.window_snapshot.types import (
    WindowInfo,
    WindowStateChange,
    _state_change,
    WindowDiffResult,
    _normalize_title,
    _window_identity_key,
)
from src.recorder.window_snapshot.win32 import (
    _is_flyout_window,
)
from src.recorder.window_snapshot.caption_buttons import (
    click_hits_caption_buttons,
    caption_button_role_at_point,
)
from src.recorder.window_snapshot.title_bar_close import (
    _from_title_bar_close,
    _title_bar_height,
)
from src.recorder.window_snapshot.snapshot import (
    window_at_point,
)


def _index_by_hwnd(windows: list[WindowInfo]) -> dict[int, WindowInfo]:
    return {w.hwnd: w for w in windows}


def _find_match(target: WindowInfo, windows: list[WindowInfo]) -> WindowInfo | None:
    by_hwnd = _index_by_hwnd(windows)
    if target.hwnd in by_hwnd:
        return by_hwnd[target.hwnd]
    key = _window_identity_key(target)
    if key[1]:
        pid_title_matches = [win for win in windows if _window_identity_key(win) == key]
        if len(pid_title_matches) == 1:
            return pid_title_matches[0]
    if target.title:
        ntitle = _normalize_title(target.title)
        title_matches = [win for win in windows if _normalize_title(win.title) == ntitle]
        if len(title_matches) == 1:
            return title_matches[0]
    return None


def _find_successor(
    target: WindowInfo,
    before: list[WindowInfo],
    after: list[WindowInfo],
) -> WindowInfo | None:
    """After-state of ``target``.

    A different hwnd counts only when it is new. A window that was already open
    with the same pid and title is a sibling, not this window minimized, restored,
    or replaced.
    """
    match = _find_match(target, after)
    if match is None or match.hwnd == target.hwnd:
        return match
    if any(win.hwnd == match.hwnd for win in before):
        return None
    return match


def _is_title_bar_click(
    click_xy: tuple[int, int] | None,
    windows: Sequence[WindowInfo] | None = None,
) -> bool:
    """True when the click is in a window title-bar / caption strip."""
    if click_xy is None:
        return False
    x, y = int(click_xy[0]), int(click_xy[1])
    if windows:
        containing = [w for w in windows if w.contains_point(x, y)]
        if containing:
            win = min(containing, key=lambda w: w.area())
            if click_hits_caption_buttons(click_xy, win):
                return True
            # Untitled chrome (taskbar, shell strips) must not count as title-bar.
            if win.title and win.top <= y < win.top + _title_bar_height(win):
                return True
    # Absolute screen fallback (primary-monitor title strip / legacy settle heuristic).
    return y <= _TITLE_BAR_CLICK_Y_MAX


def settle_delay_for_click(
    click_xy: tuple[int, int] | None,
    windows: Sequence[WindowInfo] | None = None,
) -> float:
    """Use a longer settle delay for title-bar clicks where animations are slower."""
    if _is_title_bar_click(click_xy, windows):
        return WINDOW_SETTLE_TITLE_BAR_DELAY_S
    return WINDOW_SETTLE_DELAY_S


def _has_minimized_rect(win: WindowInfo) -> bool:
    if win.is_minimized:
        return True
    if win.left <= _MINIMIZED_COORD_THRESHOLD or win.top <= _MINIMIZED_COORD_THRESHOLD:
        return True
    return False


def _pick_target_from_click(
    before: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowInfo | None:
    if click_xy is None:
        return None
    x, y = int(click_xy[0]), int(click_xy[1])

    candidates = [w for w in before if w.contains_point(x, y)]

    if _is_title_bar_click(click_xy, before):
        live = window_at_point(x, y)
        if live is not None:
            matched = _find_match(live, before)
            if matched is not None:
                return matched
            if candidates:
                matched = _find_match(live, candidates)
                if matched is not None:
                    return matched
            elif live.title:
                # Only invent a live hwnd when the snapshot has no containing window.
                return live

    if not candidates:
        live = window_at_point(x, y)
        if live is not None:
            return _find_match(live, before)
        return None

    if len(candidates) == 1:
        return candidates[0]

    live = window_at_point(x, y)
    if live is not None:
        matched = _find_match(live, candidates)
        if matched is not None:
            titled = [w for w in candidates if w.title]
            # Taskbar/search clicks often hit an untitled shell strip via
            # WindowFromPoint; prefer a real titled window when one also
            # contains the click so transient strips are not treated as the target.
            if matched.title or not titled:
                return matched

    titled = [w for w in candidates if w.title]
    pool = titled or candidates
    return min(pool, key=lambda w: w.area())


def _looks_maximized(before: WindowInfo, after: WindowInfo) -> bool:
    if after.is_maximized and not before.is_maximized:
        return True
    before_area = before.area()
    after_area = after.area()
    if before_area <= 0 or after_area <= 0:
        return False
    if after_area < before_area * _MAXIMIZE_AREA_GROWTH_RATIO:
        return False
    grew_width = after.width >= int(before.width * 1.2)
    grew_height = after.height >= int(before.height * 1.2)
    return grew_width and grew_height


def _minimize_change(before_win: WindowInfo, after_win: WindowInfo) -> WindowStateChange | None:
    if not before_win.is_minimized and after_win.is_minimized:
        return _state_change("minimize", before_win, confidence="high")
    if not _has_minimized_rect(before_win) and _has_minimized_rect(after_win):
        return _state_change("minimize", before_win, confidence="medium")
    before_area = before_win.area()
    after_area = after_win.area()
    if (
        before_area > 10_000
        and after_area > 0
        and after_area < before_area * _MINIMIZE_AREA_SHRINK_RATIO
    ):
        return _state_change("minimize", before_win, confidence="medium")
    return None


def _restore_change(before_win: WindowInfo, after_win: WindowInfo) -> WindowStateChange | None:
    """Detect unminimize (including taskbar restore) or restore-from-maximize."""
    if after_win.is_minimized or _has_minimized_rect(after_win):
        return None

    was_minimized = before_win.is_minimized or _has_minimized_rect(before_win)
    if was_minimized and before_win.area() < after_win.area():
        confidence = "high" if before_win.is_minimized else "medium"
        return _state_change("restored", before_win, confidence=confidence)

    # Maximized → normal (same growth check as the previous target-path logic).
    if (
        before_win.is_maximized
        and not after_win.is_maximized
        and before_win.area() < after_win.area()
    ):
        return _state_change("restored", before_win, confidence="medium")

    return None


def _is_synthetic_window_title(title: str) -> bool:
    """True for fallback titles like hwnd:65934 (not checkable at replay)."""
    return title.startswith("hwnd:")


def _classify_target_change(
    before_win: WindowInfo,
    after_win: WindowInfo | None,
    click_xy: tuple[int, int] | None = None,
) -> WindowStateChange | None:
    title = before_win.title or f"hwnd:{before_win.hwnd}"
    if after_win is None:
        # Untitled shell windows (taskbar strips, etc.) often vanish as a side
        # effect of Start/Search clicks; never treat that as a user close.
        if not before_win.title.strip():
            return None
        # Flyout dismiss (menu item / click-away) is not a close action; replay
        # still asserts disappearance via window_verify when the snapshot diffs.
        if _is_flyout_window(
            class_name=before_win.class_name or "",
            title=before_win.title or "",
        ):
            return None
        return _state_change(
            "close",
            before_win,
            confidence="high",
            title=title,
            from_title_bar_close=_from_title_bar_close(click_xy, before_win),
        )

    minimize = _minimize_change(before_win, after_win)
    if minimize is not None:
        return minimize

    if _looks_maximized(before_win, after_win):
        return _state_change("maximize", before_win, confidence="high", title=title)

    restore = _restore_change(before_win, after_win)
    if restore is not None:
        return restore

    return None


def _titled_windows_without_successor(
    before: list[WindowInfo],
    after: list[WindowInfo],
) -> list[WindowInfo]:
    """Before windows whose hwnd is gone and were not replaced by a new hwnd."""
    gone: list[WindowInfo] = []
    for win in before:
        if not win.title.strip():
            continue
        if _is_flyout_window(class_name=win.class_name or "", title=win.title or ""):
            continue
        if _find_successor(win, before, after) is None:
            gone.append(win)
    return gone


def _pick_vanished_at_click(
    before: list[WindowInfo],
    after: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowInfo | None:
    """The single titled window under the click that left the after list."""
    if click_xy is None:
        return None
    x, y = int(click_xy[0]), int(click_xy[1])
    vanished = [
        win
        for win in _titled_windows_without_successor(before, after)
        if win.contains_point(x, y)
    ]
    if len(vanished) != 1:
        return None
    return vanished[0]


def _pick_sibling_close(
    before: list[WindowInfo],
    after: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowStateChange | None:
    """Close when one hwnd vanishes but another window keeps its pid and title.

    Identity diff sees no removal in that case, and pairing the vanished hwnd
    with the sibling looks like a minimize.
    """
    gone = _titled_windows_without_successor(before, after)
    if len(gone) != 1:
        return None
    win = gone[0]
    after_keys = {_window_identity_key(item) for item in after if item.title}
    if _window_identity_key(win) not in after_keys:
        return None
    before_hwnds = {item.hwnd for item in before}
    if any(item.title.strip() and item.hwnd not in before_hwnds for item in after):
        return None
    return _state_change(
        "close",
        win,
        confidence="medium",
        from_title_bar_close=_from_title_bar_close(click_xy, win),
    )


def _pick_global_minimize(before: list[WindowInfo], after: list[WindowInfo]) -> WindowStateChange | None:
    transitions: list[WindowInfo] = []
    for before_win in before:
        if not before_win.title:
            continue
        after_win = _find_successor(before_win, before, after)
        if after_win is None:
            continue
        if _minimize_change(before_win, after_win) is not None:
            transitions.append(before_win)
    if len(transitions) == 1:
        win = transitions[0]
        return _state_change("minimize", win, confidence="medium")
    return None


def _pick_global_restore(before: list[WindowInfo], after: list[WindowInfo]) -> WindowStateChange | None:
    """Detect a single off-target restore (e.g. taskbar click unminimizes an app)."""
    transitions: list[WindowInfo] = []
    for before_win in before:
        if not before_win.title:
            continue
        after_win = _find_successor(before_win, before, after)
        if after_win is None:
            continue
        if _restore_change(before_win, after_win) is not None:
            transitions.append(after_win)
    if len(transitions) == 1:
        win = transitions[0]
        return _state_change("restored", win, confidence="medium")
    return None


def _pick_opened_at_click(
    before: list[WindowInfo],
    after: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowStateChange | None:
    if click_xy is None:
        return None
    x, y = int(click_xy[0]), int(click_xy[1])
    after_candidates = [w for w in after if w.contains_point(x, y) and w.title]
    for win in after_candidates:
        if _find_match(win, before) is None:
            return _state_change("opened", win, confidence="medium")
    return None


def _window_debug_entry(win: WindowInfo) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "hwnd": win.hwnd,
        "title": win.title,
        "pid": win.pid,
        "left": win.left,
        "top": win.top,
        "width": win.width,
        "height": win.height,
        "is_minimized": win.is_minimized,
        "is_maximized": win.is_maximized,
    }
    if win.caption_button_bounds is not None:
        entry["caption_button_bounds"] = list(win.caption_button_bounds)
    if win.class_name:
        entry["class_name"] = win.class_name
    if win.process_name:
        entry["process_name"] = win.process_name
    return entry


def _windows_debug_list(windows: list[WindowInfo]) -> list[dict[str, Any]]:
    """Compact before/after program list for event debug (titled windows first)."""
    titled = [w for w in windows if w.title]
    untitled = [w for w in windows if not w.title]
    return [_window_debug_entry(w) for w in (*titled, *untitled)]


def diff_snapshots(
    before: list[WindowInfo],
    after: list[WindowInfo],
    *,
    click_xy: tuple[int, int] | None = None,
) -> WindowStateChange | None:
    """Compare window lists and return the most likely state change at click_xy."""
    return diff_snapshots_with_debug(before, after, click_xy=click_xy).change


def diff_snapshots_with_debug(
    before: list[WindowInfo],
    after: list[WindowInfo],
    *,
    click_xy: tuple[int, int] | None = None,
) -> WindowDiffResult:
    """Compare window lists and return the detected change plus debug metadata."""
    debug: dict[str, Any] = {
        "windows_before_count": len(before),
        "windows_after_count": len(after),
        "windows_before": _windows_debug_list(before),
        "windows_after": _windows_debug_list(after),
        "target_hwnd": None,
        "title_bar_click": _is_title_bar_click(click_xy, before),
        "settle_delay_s": settle_delay_for_click(click_xy, before),
        "detection_path": None,
    }
    if not before and not after:
        return WindowDiffResult(change=None, debug=debug)

    target = _pick_target_from_click(before, click_xy)
    if target is not None:
        debug["target_hwnd"] = target.hwnd
        caption_role = caption_button_role_at_point(click_xy, target)
        if caption_role is not None:
            debug["caption_button_role"] = caption_role
        after_match = _find_successor(target, before, after)
        change = _classify_target_change(target, after_match, click_xy)
        if change is not None:
            debug["detection_path"] = "target"
            return WindowDiffResult(change=change, debug=debug)

    # WindowFromPoint is sampled after the click. Once the clicked window is
    # gone it returns whatever was behind it, so a title-bar close looks like
    # a click on an unchanged window.
    vanished = _pick_vanished_at_click(before, after, click_xy)
    if vanished is not None and (target is None or target.hwnd != vanished.hwnd):
        change = _classify_target_change(vanished, None, click_xy)
        if change is not None:
            debug["target_hwnd"] = vanished.hwnd
            if "caption_button_role" not in debug:
                caption_role = caption_button_role_at_point(click_xy, vanished)
                if caption_role is not None:
                    debug["caption_button_role"] = caption_role
            debug["detection_path"] = "closed_at_click"
            return WindowDiffResult(change=change, debug=debug)

    opened = _pick_opened_at_click(before, after, click_xy)
    if opened is not None:
        debug["detection_path"] = "opened_at_click"
        return WindowDiffResult(change=opened, debug=debug)

    global_minimize = _pick_global_minimize(before, after)
    if global_minimize is not None:
        debug["detection_path"] = "global_minimize"
        return WindowDiffResult(change=global_minimize, debug=debug)

    global_restore = _pick_global_restore(before, after)
    if global_restore is not None:
        debug["detection_path"] = "global_restore"
        return WindowDiffResult(change=global_restore, debug=debug)

    sibling_close = _pick_sibling_close(before, after, click_xy)
    if sibling_close is not None:
        debug["detection_path"] = "hwnd_close"
        return WindowDiffResult(change=sibling_close, debug=debug)

    before_set = {_window_identity_key(w) for w in before if w.title}
    after_set = {_window_identity_key(w) for w in after if w.title}
    removed = before_set - after_set
    added = after_set - before_set
    # Title/pid identity can flicker (e.g. Explorer navigates and the title
    # briefly clears) while the hwnd is still alive. Only treat as close/open
    # when the window handle itself is gone / new.
    if len(removed) == 1 and not added:
        key = next(iter(removed))
        for win in before:
            if _window_identity_key(win) == key:
                if _find_match(win, after) is None:
                    # Flyout gone ≠ title-bar close; keep disappeared in verify only.
                    if _is_flyout_window(
                        class_name=win.class_name or "",
                        title=win.title or "",
                    ):
                        break
                    debug["detection_path"] = "identity_close"
                    return WindowDiffResult(
                        change=_state_change(
                            "close",
                            win,
                            confidence="medium",
                            from_title_bar_close=_from_title_bar_close(click_xy, win),
                        ),
                        debug=debug,
                    )
                break
    if len(added) == 1 and not removed:
        key = next(iter(added))
        for win in after:
            if _window_identity_key(win) == key:
                if _find_match(win, before) is None:
                    debug["detection_path"] = "identity_opened"
                    return WindowDiffResult(
                        change=_state_change("opened", win, confidence="medium"),
                        debug=debug,
                    )
                break

    return WindowDiffResult(change=None, debug=debug)
