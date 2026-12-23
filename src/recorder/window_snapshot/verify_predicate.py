"""Build and narrow the window-verify predicate from diff debug data."""

from __future__ import annotations

from typing import Any
from src.recorder.window_snapshot.types import (
    WindowInfo,
)
from src.recorder.window_snapshot.verify_entries import (
    _verify_identity,
    _verify_entry,
    _is_agent_hub_window,
    _is_window_verify_noise,
    _state_change_label,
    _windows_from_raw,
    _same_class_and_process,
    _entry_has_title,
    _is_titled_replacement,
    _entries_match,
)


def build_window_verify_predicate(
    before: list[WindowInfo],
    after: list[WindowInfo],
) -> dict[str, Any]:
    """Stable appear/disappear/state delta for replay. Match key is not hwnd.

    Drops the agent hub window, the taskbar, input-pane strips, tooltip/toast
    windows, and a title change on an hwnd that is still present. Flyouts such
    as 「快顯主機」 are included here; script instructions still ignore them.
    An appeared window
    and a disappeared window that share class and process cancel one-to-one
    only when both entries have titles (retitle / swap). A blank-titled appear
    does not cancel a titled close, and an untitled disappear does not cancel
    a titled appear. Untitled disappeared entries are dropped (same as ignoring
    untitled closes for ``window_change``), and a blank appear beside a titled
    same-class/process sibling is dropped as residue.
    """
    before_wins = [
        win
        for win in before
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    after_wins = [
        win
        for win in after
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    before_by_hwnd = {win.hwnd: win for win in before_wins if win.hwnd}
    after_by_hwnd = {win.hwnd: win for win in after_wins if win.hwnd}
    after_entries = [_verify_entry(win) for win in after_wins]

    disappeared: list[dict[str, Any]] = []
    appeared: list[dict[str, Any]] = []
    state: list[dict[str, Any]] = []

    for win in before_wins:
        match = after_by_hwnd.get(win.hwnd) if win.hwnd else None
        if match is not None:
            if _verify_identity(win) == _verify_identity(match):
                label = _state_change_label(win, match)
                if label is not None:
                    state.append(_verify_entry(match, change=label))
            continue
        disappeared.append(_verify_entry(win))

    for win in after_wins:
        if win.hwnd and win.hwnd in before_by_hwnd:
            continue
        appeared.append(_verify_entry(win))

    # One new titled window of the same class and process replaces one that closed.
    remaining_appeared = list(appeared)
    kept_disappeared: list[dict[str, Any]] = []
    for item in disappeared:
        match_index = next(
            (
                index
                for index, candidate in enumerate(remaining_appeared)
                if _is_titled_replacement(item, candidate)
            ),
            None,
        )
        if match_index is None:
            kept_disappeared.append(item)
        else:
            remaining_appeared.pop(match_index)
    # Untitled closes are not user actions (same as window_change). A blank
    # appear beside a titled same-class/process sibling is teardown residue.
    disappeared = [item for item in kept_disappeared if _entry_has_title(item)]
    appeared = [
        item
        for item in remaining_appeared
        if _entry_has_title(item)
        or not any(
            _same_class_and_process(item, sibling) and _entry_has_title(sibling)
            for sibling in after_entries
        )
    ]

    predicate: dict[str, Any] = {}
    if appeared:
        predicate["appeared"] = appeared
    if disappeared:
        predicate["disappeared"] = disappeared
    if state:
        predicate["state"] = state
    return predicate


def predicate_has_structural_window_assertions(predicate: dict[str, Any] | None) -> bool:
    """True when appeared, disappeared, or state carries at least one window entry."""
    if not isinstance(predicate, dict):
        return False
    for key in ("appeared", "disappeared", "state"):
        items = predicate.get(key)
        if isinstance(items, list) and any(isinstance(item, dict) for item in items):
            return True
    return False


_CHROME_WINDOW_TOOLS = frozenset(
    {"maximize_windows", "minimize_windows", "close_windows"}
)


def analysis_uses_chrome_window_tool(analysis: dict[str, Any] | None) -> bool:
    """True when the step replays via maximize/minimize/close_windows."""
    if not isinstance(analysis, dict):
        return False
    calls = analysis.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if isinstance(call, dict) and call.get("name") in _CHROME_WINDOW_TOOLS:
                return True
    change = analysis.get("window_change")
    if not isinstance(change, dict):
        return False
    action = str(change.get("action") or "").strip()
    if action in {"maximize", "minimize"}:
        return True
    # Title-bar close compiles to close_windows; other closes stay click paths.
    return action == "close" and bool(change.get("from_title_bar_close"))


def omit_click_window_for_chrome_tools(predicate: dict[str, Any]) -> dict[str, Any]:
    """Drop ``click_window`` — chrome tools have no press-point to compare."""
    if not isinstance(predicate, dict) or "click_window" not in predicate:
        return predicate
    trimmed = dict(predicate)
    trimmed.pop("click_window", None)
    return trimmed


def omit_foreground_when_structural(predicate: dict[str, Any]) -> dict[str, Any]:
    """Drop incidental signals when appear/disappear/state assert the UI change.

    Next-focus after close/open/maximize is session noise. A ``click_window`` that
    identity-matches a ``disappeared`` or chrome ``state`` entry is also
    redundant: the structural change is the success signal, and chrome tools
    (``close_windows`` / ``maximize_windows`` / ``minimize_windows``) never
    produce a press-point window for replay. Older recordings may still store
    both; replay strips them the same way. ``focused`` after a close is the
    same incidental next-focus: the operated window is gone, so the control
    that happens to be focused is not part of the close result.
    """
    if not isinstance(predicate, dict):
        return predicate
    trimmed = dict(predicate)
    changed = False
    if predicate_has_structural_window_assertions(trimmed) and "foreground" in trimmed:
        trimmed.pop("foreground", None)
        changed = True
    disappeared = trimmed.get("disappeared")
    if (
        isinstance(disappeared, list)
        and any(isinstance(item, dict) for item in disappeared)
        and "focused" in trimmed
    ):
        trimmed.pop("focused", None)
        changed = True
    click = trimmed.get("click_window")
    if isinstance(click, dict) and click:
        for key in ("disappeared", "state"):
            rows = trimmed.get(key)
            if not isinstance(rows, list):
                continue
            for item in rows:
                # Match with structural entry as recorded so blank class/process
                # still pairs with a fuller click_window identity.
                if isinstance(item, dict) and _entries_match(
                    item, click, match_change=False
                ):
                    trimmed.pop("click_window", None)
                    changed = True
                    break
            if "click_window" not in trimmed:
                break
    return trimmed if changed else predicate


def window_verify_from_debug(
    debug: dict[str, Any] | None,
    *,
    typed_text: str | None = None,
    omit_structural_foreground: bool = True,
) -> dict[str, Any]:
    """Build a replay predicate from stored window lists and changed signals.

    When ``omit_structural_foreground`` is False, keep a changed foreground even
    if appeared/disappeared/state is present. Analysis should filter appeared
    first (``limit_appeared_to_later_foreground``), then call
    ``omit_foreground_when_structural`` so a dropped appear cannot wipe the only
    remaining assertion.
    """
    if not isinstance(debug, dict):
        return {}
    before_windows: list[WindowInfo] = []
    after_windows: list[WindowInfo] = []
    predicate: dict[str, Any] = {}
    before_raw = debug.get("windows_before")
    after_raw = debug.get("windows_after")
    if isinstance(before_raw, list) and isinstance(after_raw, list):
        before_windows = _windows_from_raw(before_raw)
        after_windows = _windows_from_raw(after_raw)
        predicate = build_window_verify_predicate(before_windows, after_windows)
    from src.recorder.verify_signals import (
        omit_focused_value_unrelated_to_typed_text,
        signal_verify_fields,
        text_input_ready_fields,
    )

    before_signals = debug.get("signals_before")
    after_signals = debug.get("signals_after")
    kind = str(debug.get("signal_kind") or "") or None
    predicate.update(
        signal_verify_fields(
            before_signals if isinstance(before_signals, dict) else None,
            after_signals if isinstance(after_signals, dict) else None,
            kind=kind,
            scroll_gesture=bool(debug.get("scroll_gesture")),
            scroll_gesture_axes=(
                debug.get("scroll_gesture_axes")
                if isinstance(debug.get("scroll_gesture_axes"), list)
                else None
            ),
        )
    )
    if kind == "text_input":
        ready = text_input_ready_fields(
            before_signals if isinstance(before_signals, dict) else None
        )
        if ready:
            predicate["ready"] = ready
    predicate = limit_state_to_step_windows(
        predicate, _step_window_identities_from_debug(debug)
    )
    if omit_structural_foreground:
        predicate = omit_foreground_when_structural(predicate)
    return omit_focused_value_unrelated_to_typed_text(predicate, typed_text)


def foreground_identities_from_debug(
    debug: dict[str, Any] | None,
    *,
    include_before: bool = True,
) -> list[dict[str, Any]]:
    """Foreground samples stored on one step's window debug."""
    if not isinstance(debug, dict):
        return []
    keys = ("signals_before", "signals_after") if include_before else ("signals_after",)
    found: list[dict[str, Any]] = []
    for key in keys:
        signals = debug.get(key)
        if not isinstance(signals, dict):
            continue
        foreground = signals.get("foreground")
        if isinstance(foreground, dict) and foreground:
            found.append(foreground)
    return found


def limit_appeared_to_later_foreground(
    predicate: dict[str, Any],
    foregrounds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Drop appeared windows that never become the foreground.

    A window stays when this step's after-foreground, or any later step's
    foreground, has the same class name and executable name. Title is ignored.
    When several appeared entries share that class and process and match the
    same foreground identity, keep only the first — sibling Office chrome
    (dropdown + one-line helper) must not require two live matches.
    """
    appeared = predicate.get("appeared")
    if not isinstance(appeared, list) or not appeared:
        return predicate
    from src.recorder.verify_signals import identity_matches_recorded

    kept: list[dict[str, Any]] = []
    seen_class_process: set[tuple[str, str]] = set()
    for item in appeared:
        if not isinstance(item, dict):
            continue
        if not any(
            isinstance(foreground, dict) and identity_matches_recorded(item, foreground)
            for foreground in foregrounds
        ):
            continue
        class_name = str(item.get("class_name") or "").strip()
        process_name = str(item.get("process_name") or "").strip()
        key = (class_name, process_name)
        if key in seen_class_process:
            continue
        seen_class_process.add(key)
        kept.append(item)
    if kept == appeared:
        return predicate
    trimmed = dict(predicate)
    if kept:
        trimmed["appeared"] = kept
    else:
        trimmed.pop("appeared", None)
    return trimmed


def limit_disappeared_absent_from_next_before(
    predicate: dict[str, Any],
    next_windows_before: list[Any] | None,
) -> dict[str, Any]:
    """Drop a disappeared window that is open again at the next step's start.

    A disappearance is a verification point only when that class, title, and
    process are also absent from the next step's ``windows_before`` list.
    ``None`` means there is no next step, and the entries stay.
    """
    if next_windows_before is None:
        return predicate
    disappeared = predicate.get("disappeared")
    if not isinstance(disappeared, list) or not disappeared:
        return predicate
    if not isinstance(next_windows_before, list):
        return predicate
    next_entries = [
        _verify_entry(win)
        for win in _windows_from_raw(next_windows_before)
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    kept: list[Any] = []
    changed = False
    for item in disappeared:
        if isinstance(item, dict) and any(
            _entries_match(item, candidate, match_change=False)
            for candidate in next_entries
        ):
            changed = True
            continue
        kept.append(item)
    if not changed:
        return predicate
    trimmed = dict(predicate)
    if kept:
        trimmed["disappeared"] = kept
    else:
        trimmed.pop("disappeared", None)
    return trimmed


def _step_window_identities_from_debug(
    debug: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Foreground / point-window identities sampled around one step."""
    if not isinstance(debug, dict):
        return []
    found: list[dict[str, Any]] = []
    for key in ("signals_before", "signals_after"):
        signals = debug.get(key)
        if not isinstance(signals, dict):
            continue
        for field in ("foreground", "point_window"):
            identity = signals.get(field)
            if isinstance(identity, dict) and identity:
                found.append(identity)
    return found


def limit_state_to_step_windows(
    predicate: dict[str, Any],
    identities: list[dict[str, Any]],
) -> dict[str, Any]:
    """Drop minimized/maximized flips of windows unrelated to this step.

    ``build_window_verify_predicate`` records every flag flip in the
    before/after snapshots, including background apps restored or minimized
    by unrelated churn (notifications, taskbar interactions) while the step
    acted on another window. Such flips are not the step's outcome: at replay
    they demand an absolute end state (and an exact volatile title) from a
    window the step never touched. Keep a ``state`` entry only when its
    class/process matches a step window identity (foreground or point window
    at record time; recorded foreground or click window at replay load).
    No identities means no judgement: keep every entry.
    """
    state = predicate.get("state")
    if not isinstance(state, list) or not state or not identities:
        return predicate
    from src.recorder.verify_signals import identity_matches_recorded

    kept: list[Any] = []
    dropped = False
    for item in state:
        if not isinstance(item, dict):
            continue
        if any(
            identity_matches_recorded(item, identity) for identity in identities
        ):
            kept.append(item)
        else:
            dropped = True
    if not dropped:
        return predicate
    trimmed = dict(predicate)
    if kept:
        trimmed["state"] = kept
    else:
        trimmed.pop("state", None)
    return trimmed


def window_verify_has_assertions(predicate: dict[str, Any] | None) -> bool:
    if not isinstance(predicate, dict):
        return False
    if predicate_has_structural_window_assertions(predicate):
        return True
    from src.recorder.verify_signals import (
        predicate_has_ready_assertions,
        predicate_has_signal_assertions,
    )

    if predicate_has_ready_assertions(predicate):
        return True
    return predicate_has_signal_assertions(predicate)
