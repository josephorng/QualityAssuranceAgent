"""Pick which signals to store on a step: focus, caret, expand, combo, scroll."""

from __future__ import annotations

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.recorder.verify_signals._constants import (
    _SCROLL_CHANGE_PERCENT,
    CLICK_KINDS,
    TYPE_KINDS,
    SCROLL_POSITION_KINDS,
    _SCROLL_GESTURE_KINDS,
)
from src.recorder.verify_signals.identity import (
    _normalize_title,
    _is_agent_identity,
    identities_equal,
    _positive_hwnd,
)
from src.recorder.verify_signals.scroll_format import (
    _is_scroll_percent_number,
    _has_scroll_assertion,
    _scroll_signal_source,
    _scroll_signal_host,
    _scroll_percent,
    _scroll_axis_percents,
)
from src.recorder.verify_signals.pins import (
    last_committed_combo_value,
    point_window_is_combolbox,
)


def predicate_has_signal_assertions(predicate: dict[str, Any] | None) -> bool:
    if not isinstance(predicate, dict):
        return False
    if isinstance(predicate.get("foreground"), dict) and predicate["foreground"]:
        return True
    if isinstance(predicate.get("click_window"), dict) and predicate["click_window"]:
        return True
    if "clipboard" in predicate:
        return True
    if _caret_verify_identity(predicate.get("caret")) is not None:
        return True
    if isinstance(predicate.get("focused"), dict) and predicate["focused"]:
        return True
    if _has_scroll_assertion(predicate.get("scroll")):
        return True
    if _has_combo_value_assertion(predicate.get("combo_value")):
        return True
    if _has_expand_state_assertion(predicate.get("expand_state")):
        return True
    return False


def predicate_has_ready_assertions(predicate: dict[str, Any] | None) -> bool:
    """True when ``window_verify.ready`` has caret and/or focused readiness checks."""
    if not isinstance(predicate, dict):
        return False
    ready = predicate.get("ready")
    return predicate_has_signal_assertions(ready if isinstance(ready, dict) else None)


def split_window_verify_ready(
    predicate: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split ``ready`` (pre-act) from the post-act remainder of a verify predicate."""
    if not isinstance(predicate, dict) or not predicate:
        return {}, {}
    ready_raw = predicate.get("ready")
    ready = dict(ready_raw) if isinstance(ready_raw, dict) else {}
    post = {key: value for key, value in predicate.items() if key != "ready"}
    return ready, post


#: Set on ``signals_before`` when no live focused read confirmed the field the
#: step types into; ``text_input_ready_fields`` then omits ``ready.focused``.
READY_FOCUSED_UNVERIFIED_KEY = "ready_focused_unverified"


def text_input_ready_fields(before: dict[str, Any] | None) -> dict[str, Any]:
    """Pre-type readiness from ``signals_before`` only.

    Returns a ``ready`` body with optional ``caret`` (class + process) and
    ``focused`` (name only). Empty when neither qualifies.
    """
    if not isinstance(before, dict):
        return {}
    fields: dict[str, Any] = {}
    caret_id = _caret_verify_identity(before.get("caret"))
    if caret_id is not None:
        fields["caret"] = caret_id
    focused = before.get("focused")
    if isinstance(focused, dict) and not before.get(READY_FOCUSED_UNVERIFIED_KEY):
        name = str(focused.get("name") or "").strip()
        if name:
            foreground = before.get("foreground")
            foreground_title = ""
            if isinstance(foreground, dict):
                foreground_title = _normalize_title(
                    str(foreground.get("title") or "")
                )
            if not foreground_title or _normalize_title(name) != foreground_title:
                fields["focused"] = {"name": name}
    return fields


def _caret_verify_identity(caret: Any) -> dict[str, str] | None:
    """Class name and executable of the caret window. Both are required."""
    if not isinstance(caret, dict):
        return None
    class_name = str(caret.get("class_name") or "").strip()
    process_name = str(caret.get("process_name") or "").strip()
    if not class_name or not process_name:
        return None
    return {"class_name": class_name, "process_name": process_name}


def _caret_hwnd(caret: Any) -> int | None:
    if not isinstance(caret, dict):
        return None
    try:
        hwnd = int(caret.get("hwnd") or 0)
    except (TypeError, ValueError):
        return None
    return hwnd or None


def _caret_moved_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, str] | None:
    """After class and executable when the caret window changed.

    Movement inside the same hwnd is not an assertion. Screen position is not
    stored: replay compares class name and executable file name only.
    """
    after_caret = after.get("caret") if isinstance(after, dict) else None
    after_id = _caret_verify_identity(after_caret)
    if after_id is None:
        return None
    before_caret = before.get("caret") if isinstance(before, dict) else None
    before_hwnd = _caret_hwnd(before_caret)
    after_hwnd = _caret_hwnd(after_caret)
    if before_hwnd and after_hwnd and before_hwnd == after_hwnd:
        return None
    if before_hwnd and after_hwnd and before_hwnd != after_hwnd:
        return after_id
    before_id = _caret_verify_identity(before_caret)
    if before_id is None or before_id != after_id:
        return after_id
    return None


def focused_values_match(recorded: str, live: str) -> bool:
    """True when the strings are equal, or one is a prefix of the other.

    An address bar often exposes only the characters the user typed and paints
    the suggestion tail separately. Record and replay can each include or omit
    that tail, so ``nba l`` and ``nba live`` are the same field.
    """
    if recorded == live:
        return True
    if not recorded or not live:
        return False
    return live.startswith(recorded) or recorded.startswith(live)


def omit_focused_value_unrelated_to_typed_text(
    predicate: dict[str, Any] | None,
    typed_text: str | None,
) -> dict[str, Any]:
    """Drop a focused value that is not the text this step types.

    Chrome's address bar can report a fragment such as ``nba l`` while the step
    types ``nbanba live``. That fragment is not a stable end state, so it must
    not become an exact replay assertion.
    """
    if not isinstance(predicate, dict):
        return {}
    focused = predicate.get("focused")
    if not isinstance(focused, dict) or "value" not in focused:
        return predicate
    typed = typed_text if isinstance(typed_text, str) else ""
    if not typed:
        return predicate
    value = str(focused.get("value") or "")
    if not value or focused_values_match(value, typed):
        return predicate
    trimmed = dict(predicate)
    kept = {key: item for key, item in focused.items() if key != "value"}
    if kept:
        trimmed["focused"] = kept
    else:
        trimmed.pop("focused", None)
    return trimmed


def _focused_changed(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, str] | None:
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    if "focused" not in before or "focused" not in after:
        return None
    before_focused = before.get("focused")
    after_focused = after.get("focused")
    if not isinstance(after_focused, dict):
        return None
    before_name = str((before_focused or {}).get("name") or "")
    after_name = str(after_focused.get("name") or "")
    before_value = str((before_focused or {}).get("value") or "")
    after_value = str(after_focused.get("value") or "")
    foreground = after.get("foreground") if isinstance(after, dict) else None
    foreground_title = ""
    if isinstance(foreground, dict):
        foreground_title = _normalize_title(str(foreground.get("title") or ""))
    name_changed = after_name != before_name
    if name_changed and foreground_title and _normalize_title(after_name) == foreground_title:
        name_changed = False
    value_changed = after_value != before_value
    if not name_changed and not value_changed:
        return None
    stored: dict[str, str] = {}
    if name_changed and after_name.strip():
        stored["name"] = after_name
    if value_changed:
        stored["value"] = after_value
    return stored or None


#: Click focus is asserted only when the after-focus is one of these UIA tokens.
#: Edit maps to ``input`` in ``control_type_token_from_id``.
#: Excel cells are ``data_item``; the focused name is the cell address.
_CLICK_FOCUS_CONTROL_TYPES = frozenset(
    {"input", "combo_box", "document", "data_item"}
)


def _click_focused_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, str] | None:
    """Name and control type when a click moved focus onto an editable control.

    Value is omitted: field contents can differ between recording and replay
    for reasons unrelated to the click.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    if "focused" not in before or "focused" not in after:
        return None
    after_focused = after.get("focused")
    if not isinstance(after_focused, dict):
        return None
    control_type = str(after_focused.get("control_type") or "").strip()
    if control_type not in _CLICK_FOCUS_CONTROL_TYPES:
        return None
    after_name = str(after_focused.get("name") or "").strip()
    if not after_name:
        return None
    before_focused = before.get("focused")
    before_name = ""
    before_type = ""
    if isinstance(before_focused, dict):
        before_name = str(before_focused.get("name") or "").strip()
        before_type = str(before_focused.get("control_type") or "").strip()
    if after_name == before_name and control_type == before_type:
        return None
    # The operated window is the press-time root under the cursor, not the
    # window that happens to be foreground after the click settles.
    press_hwnd = _positive_hwnd(before.get("point_window_hwnd"))
    focus_hwnd = _positive_hwnd(after.get("focused_window_hwnd"))
    if not press_hwnd or not focus_hwnd or press_hwnd != focus_hwnd:
        return None
    return {"name": after_name, "control_type": control_type}


def _click_focus_moved(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> bool:
    """True when the focused element differs (name or control type) after a click.

    Unlike :func:`_click_focused_field` this is not limited to editable
    controls: any focus move means the click acted on content, not on a bar.
    A missing focus reading on either side is not a move.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    before_focused = before.get("focused")
    after_focused = after.get("focused")
    if not isinstance(before_focused, dict) or not isinstance(after_focused, dict):
        return False

    def _identity(value: dict[str, Any]) -> tuple[str, str]:
        return (
            str(value.get("name") or "").strip(),
            str(value.get("control_type") or "").strip(),
        )

    return _identity(before_focused) != _identity(after_focused)


def _log_focus_unreadable() -> None:
    try:
        from cua_mcp.select_mouse_target import _log_info

        _log_info("focus unreadable")
    except Exception:
        pass


def _has_expand_state_assertion(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in ("expanded", "collapsed")


def _expand_verify_field(after: dict[str, Any]) -> str | None:
    """Return post-step ``expand_state`` ('expanded'/'collapsed') when present."""
    raw = after.get("expand_state")
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    if normalized in ("expanded", "collapsed"):
        return normalized
    return None


def _has_combo_value_assertion(value: Any) -> bool:
    return isinstance(value, str)


def _combo_verify_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> str | None:
    """After combo value when a ComboLBox list pick changed the committed host.

    Only combo-owned list picks (before ``point_window`` is ComboLBox) promote.
    When settle omitted before ``combo_value`` (stripped under the open list),
    use :func:`last_committed_combo_value` as the effective before.
    """
    if not isinstance(after, dict) or not isinstance(before, dict):
        return None
    after_value = after.get("combo_value")
    if not isinstance(after_value, str):
        return None
    if not point_window_is_combolbox(before):
        return None
    before_value = before.get("combo_value")
    if not isinstance(before_value, str):
        committed = last_committed_combo_value()
        before_value = committed if isinstance(committed, str) else None
    if isinstance(before_value, str) and before_value == after_value:
        return None
    return after_value


def _scroll_gesture_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    gesture_axes: Sequence[str] | None,
) -> Any | None:
    """After value(s) for a scrollbar click/hold whatever the size of the move.

    Used only when the press hit a scrollbar part. The after value is a direct
    read of that bar, so it is asserted even when it equals the before value.
    No after reading means no assertion: a failed read is not "unchanged".
    """
    after_axes = _scroll_axis_percents(after)
    if not after_axes:
        return None
    known = [axis for axis in (gesture_axes or ()) if axis in ("vertical", "horizontal")]
    if known:
        chosen = [axis for axis in known if axis in after_axes]
    else:
        before_axes = _scroll_axis_percents(before)
        moved = [
            axis
            for axis in ("vertical", "horizontal")
            if axis in before_axes
            and axis in after_axes
            and before_axes[axis] != after_axes[axis]
        ]
        if moved:
            chosen = moved
        elif len(after_axes) == 1:
            chosen = list(after_axes)
        else:
            chosen = []
    if not chosen:
        return None
    out = {axis: round(after_axes[axis], 1) for axis in chosen}
    after_raw = after.get("scroll") if isinstance(after, dict) else None
    if list(out) == ["vertical"] and _is_scroll_percent_number(after_raw):
        return out["vertical"]
    return out


def _scroll_verify_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    scroll_gesture: bool = False,
    gesture_axes: Sequence[str] | None = None,
) -> Any | None:
    """After scroll value(s) that changed enough to assert on replay.

    ``scroll_gesture`` marks a click/hold whose press hit a scrollbar part. It
    asserts the after value even for a sub-threshold or zero change.
    """
    field = _scroll_changed_field(before, after)
    if field is None and scroll_gesture:
        return _scroll_gesture_field(before, after, gesture_axes)
    return field


def _scroll_changed_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> Any | None:
    """After scroll value(s) that moved more than ``_SCROLL_CHANGE_PERCENT``."""
    before_axes = _scroll_axis_percents(before)
    after_axes = _scroll_axis_percents(after)
    if before_axes and after_axes:
        changed: dict[str, float] = {}
        for axis in ("vertical", "horizontal"):
            if axis not in before_axes or axis not in after_axes:
                continue
            if abs(before_axes[axis] - after_axes[axis]) > _SCROLL_CHANGE_PERCENT:
                changed[axis] = round(after_axes[axis], 1)
        if not changed:
            return None
        # Keep a plain float when only the legacy vertical mapping changed and
        # the after sample itself was a float (RangeValue path).
        after_raw = after.get("scroll") if isinstance(after, dict) else None
        if (
            list(changed.keys()) == ["vertical"]
            and _is_scroll_percent_number(after_raw)
        ):
            return changed["vertical"]
        return changed

    before_scroll = _scroll_percent(before)
    after_scroll = _scroll_percent(after)
    if (
        before_scroll is not None
        and after_scroll is not None
        and abs(before_scroll - after_scroll) > _SCROLL_CHANGE_PERCENT
    ):
        return round(after_scroll, 1)
    return None


def signal_verify_fields(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    kind: str | None,
    scroll_gesture: bool = False,
    scroll_gesture_axes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Predicate fields for signals that changed. Omitted fields assert nothing.

    ``scroll_gesture`` (set at capture for a click/hold on a scrollbar part)
    makes the scroll block assert the after value even when it did not change.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return {}
    fields: dict[str, Any] = {}

    before_fg = before.get("foreground") if isinstance(before.get("foreground"), dict) else None
    after_fg = after.get("foreground") if isinstance(after.get("foreground"), dict) else None
    if (
        isinstance(after_fg, dict)
        and after_fg
        and not _is_agent_identity(after_fg)
        and not identities_equal(before_fg, after_fg)
    ):
        fields["foreground"] = after_fg

    if kind in CLICK_KINDS:
        before_point = before.get("point_window")
        after_point = after.get("point_window")
        # The press-time window is the one that received the click. The window
        # under the same point after settle is whatever was revealed when a
        # flyout closed, so it is not the click target.
        if isinstance(before_point, dict) and before_point and not identities_equal(
            before_point, after_point
        ):
            fields["click_window"] = before_point

    if "clipboard" in before and "clipboard" in after:
        before_text = str(before.get("clipboard") or "")
        after_text = str(after.get("clipboard") or "")
        if before_text != after_text:
            fields["clipboard"] = after_text

    if kind in TYPE_KINDS:
        # Caret end-state is not asserted after typing (Excel edit-host churn).
        # Pre-type readiness uses text_input_ready_fields(signals_before) instead.
        focused = _focused_changed(before, after)
        if focused is not None:
            fields["focused"] = focused
    elif kind in CLICK_KINDS:
        focused = _click_focused_field(before, after)
        if focused is not None:
            fields["focused"] = focused

    # control_state is captured for debug in signals_before/after but is not a
    # replay assertion: after a flyout closes, ElementFromPoint often hits a
    # different window under the same cursor and the state is noise.

    if kind in CLICK_KINDS:
        combo_value = _combo_verify_field(before, after)
        if combo_value is not None:
            fields["combo_value"] = combo_value

    if (kind in CLICK_KINDS or kind == "hold") and "click_window" not in fields:
        expand_state = _expand_verify_field(after)
        if expand_state is not None:
            fields["expand_state"] = expand_state

    # A click's scroll is read after every press, so a move can come from the
    # click's own side effects (navigation, a focused item scrolled into view)
    # rather than a scrollbar. Without an EFP-confirmed scrollbar press, only
    # assert it when the click left the window and focus where they were.
    # A before sample taken while the recorder's own window was foreground says
    # nothing about the target app: its foreground and focus differ from the
    # after sample only because the press activated the target window.
    before_is_agent = _is_agent_identity(before_fg)
    scroll_side_effect = (
        kind in CLICK_KINDS
        and not scroll_gesture
        and (
            ("foreground" in fields and not before_is_agent)
            or "click_window" in fields
            or (not before_is_agent and _click_focus_moved(before, after))
        )
    )
    if not scroll_side_effect and (
        kind in SCROLL_POSITION_KINDS or kind in CLICK_KINDS or kind == "hold"
    ):
        scroll_field = _scroll_verify_field(
            before,
            after,
            scroll_gesture=bool(scroll_gesture) and kind in _SCROLL_GESTURE_KINDS,
            gesture_axes=scroll_gesture_axes,
        )
        if scroll_field is not None:
            fields["scroll"] = scroll_field
            source = _scroll_signal_source(after, before)
            if source:
                fields["scroll_source"] = source
            host = _scroll_signal_host(scroll_field, after, before)
            if host is not None:
                fields["scroll_host"] = host

    return fields
