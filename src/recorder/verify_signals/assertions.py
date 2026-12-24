"""Check recorded signal assertions against live signals on replay."""

from __future__ import annotations

from typing import Any

from src.recorder.verify_signals._constants import (
    _SCROLL_TOLERANCE_PERCENT,
)
from src.recorder.window_snapshot.types import _normalize_class_name
from src.recorder.verify_signals.identity import (
    _is_agent_identity,
    identity_matches_recorded,
)
from src.recorder.verify_signals.verify_fields import (
    predicate_has_signal_assertions,
    _caret_verify_identity,
    focused_values_match,
    _log_focus_unreadable,
    _has_expand_state_assertion,
    _has_combo_value_assertion,
)
from src.recorder.verify_signals.scroll_format import (
    _is_scroll_percent_number,
    _has_scroll_assertion,
    scroll_source_uses_absolute_value,
    _scroll_percent,
    _scroll_axis_percents,
    _scroll_expected_axes,
)
from src.recorder.verify_signals.pins import (
    last_scroll_pin_xy,
)
from src.recorder.verify_signals.scroll_set import (
    set_scroll_percents,
)
from src.recorder.verify_signals.samples import (
    scroll_target_xy,
    read_scroll_percents,
)


def signal_assertions_satisfied(
    recorded: dict[str, Any],
    live_after: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Compare recorded after-values to the live after sample.

    A missing field on the recorded predicate adds no assertion. Rebuilding a
    live delta would drop a foreground that was already correct before the step.
    """
    if not predicate_has_signal_assertions(recorded):
        return True, ""
    if not isinstance(live_after, dict):
        return False, "signal snapshot after the step failed"

    if isinstance(recorded.get("foreground"), dict):
        live_fg = live_after.get("foreground")
        if _is_agent_identity(live_fg if isinstance(live_fg, dict) else None):
            return False, "window verify missed foreground"
        if not identity_matches_recorded(recorded["foreground"], live_fg):
            title = str(recorded["foreground"].get("title") or "").strip()
            return False, f"window verify missed foreground: {title or recorded['foreground']}"

    if isinstance(recorded.get("click_window"), dict):
        if not identity_matches_recorded(recorded["click_window"], live_after.get("point_window")):
            title = str(recorded["click_window"].get("title") or "").strip()
            return False, f"window verify missed click_window: {title or recorded['click_window']}"

    if "clipboard" in recorded:
        if str(live_after.get("clipboard") or "") != str(recorded.get("clipboard") or ""):
            return False, "window verify missed clipboard"

    recorded_caret = _caret_verify_identity(recorded.get("caret"))
    if recorded_caret is not None:
        live_caret = _caret_verify_identity(
            live_after.get("caret") if isinstance(live_after, dict) else None
        )
        caret_match = (
            live_caret is not None
            and _normalize_class_name(live_caret["class_name"])
            == _normalize_class_name(recorded_caret["class_name"])
            and live_caret["process_name"] == recorded_caret["process_name"]
        )
        if not caret_match:
            return False, (
                "window verify missed caret: "
                f"{recorded_caret['class_name']} / {recorded_caret['process_name']}"
            )

    focused = recorded.get("focused")
    if isinstance(focused, dict) and focused:
        live_focused = live_after.get("focused")
        recorded_type = str(focused.get("control_type") or "").strip()
        recorded_name = str(focused.get("name") or "").strip()
        miss = "window verify missed focused"
        if recorded_name:
            miss = f"{miss}: {recorded_name}"
        live_fg_after = live_after.get("foreground")
        live_fg_title = (
            str(live_fg_after.get("title") or "").strip()
            if isinstance(live_fg_after, dict)
            else ""
        )
        if (
            recorded_type == "document"
            and recorded_name
            and "value" not in focused
            and (
                live_fg_title == recorded_name
                or live_fg_title.startswith(f"{recorded_name} - ")
            )
        ):
            # A browser may keep focus on the clicking link after an in-page
            # navigation; the window title still proves the document loaded.
            pass
        elif not isinstance(live_focused, dict):
            # Click assertions carry control_type. A temporary UIA read failure
            # is not a wrong click; typing assertions still fail closed.
            if recorded_type:
                _log_focus_unreadable()
            else:
                return False, miss
        else:
            if "name" in focused and str(live_focused.get("name") or "") != str(
                focused.get("name") or ""
            ):
                return False, miss
            if recorded_type:
                live_type = str(live_focused.get("control_type") or "").strip()
                if live_type and live_type != recorded_type:
                    return False, miss
            if "value" in focused and not focused_values_match(
                str(focused.get("value") or ""),
                str(live_focused.get("value") or ""),
            ):
                return False, miss

    recorded_scroll = recorded.get("scroll")
    if _has_scroll_assertion(recorded_scroll):
        source = recorded.get("scroll_source")
        recorded_host = recorded.get("scroll_host")
        if not _scroll_assertion_satisfied(
            recorded_scroll,
            live_after,
            scroll_source=str(source) if isinstance(source, str) else None,
            scroll_host=recorded_host if isinstance(recorded_host, dict) else None,
        ):
            return False, "window verify missed scroll"

    if _has_combo_value_assertion(recorded.get("combo_value")):
        live_combo = live_after.get("combo_value")
        if not isinstance(live_combo, str) or not focused_values_match(
            str(recorded.get("combo_value") or ""),
            live_combo,
        ):
            return False, "window verify missed combo_value"

    if _has_expand_state_assertion(recorded.get("expand_state")):
        live_expand = live_after.get("expand_state")
        if (
            not isinstance(live_expand, str)
            or live_expand.strip().lower()
            != str(recorded.get("expand_state") or "").strip().lower()
        ):
            return False, "window verify missed expand_state"

    return True, ""


def _scroll_axes_match(
    expected: dict[str, float],
    live_axes: dict[str, float],
) -> bool:
    if not expected:
        return False
    for axis, want in expected.items():
        live_value = live_axes.get(axis)
        if live_value is None:
            return False
        if abs(float(live_value) - float(want)) > _SCROLL_TOLERANCE_PERCENT:
            return False
    return True


def _scroll_assertion_satisfied(
    recorded_scroll: Any,
    live_after: dict[str, Any] | None,
    *,
    scroll_source: str | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> bool:
    """True when live scroll matches recorded, or the discrete snap of recorded.

    Explorer/Win32 often cannot rest on the exact SetScrollPercent request
    (e.g. ask 16.8 → readback 16.0). Tol stays 0 against the resting value:
    if live already equals what Set(recorded) lands on, the assertion holds.
    Absolute Value sources (RangeValue / ValuePattern) use SetValue, not %.

    ``scroll_host`` is the recorded host element: the snap probe reads and sets
    it directly before falling back to the pinned point.
    """
    expected = _scroll_expected_axes(recorded_scroll)
    if not expected:
        return False
    live_axes = _scroll_axis_percents(live_after)
    if _is_scroll_percent_number(recorded_scroll) and "vertical" not in live_axes:
        # Legacy float live sample.
        legacy = _scroll_percent(live_after)
        if legacy is not None:
            live_axes = {**live_axes, "vertical": float(legacy)}
    if _scroll_axes_match(expected, live_axes):
        return True

    pin = scroll_target_xy()
    host_kwargs: dict[str, Any] = (
        {"scroll_host": scroll_host} if isinstance(scroll_host, dict) and scroll_host else {}
    )
    if pin is None and not host_kwargs:
        return False
    absolute = scroll_source_uses_absolute_value(scroll_source)
    if not set_scroll_percents(
        cursor_xy=pin,
        vertical=expected.get("vertical"),
        horizontal=expected.get("horizontal"),
        absolute_range_value=absolute,
        **host_kwargs,
    ):
        return False
    snapped = read_scroll_percents(cursor_xy=pin, **host_kwargs)
    # Pass when live already sits on the discrete resting point of recorded.
    if isinstance(snapped, dict) and _scroll_axes_match(
        {axis: float(live_axes[axis]) for axis in expected if axis in live_axes},
        snapped,
    ):
        return True
    # Restore pre-probe position best-effort so a miss does not leave the pane moved.
    set_scroll_percents(
        cursor_xy=pin,
        vertical=live_axes.get("vertical"),
        horizontal=live_axes.get("horizontal"),
        absolute_range_value=absolute,
        **host_kwargs,
    )
    return False


def canonicalize_scroll_percents(
    *,
    cursor_xy: tuple[int, int] | None,
    scroll: dict[str, Any] | None,
    scroll_source: str | None = None,
) -> dict[str, float]:
    """Set ``scroll`` then return the stable UIA readback (discrete resting %).

    Used while recording after-samples so window_verify stores a percent the
    control can actually hold under SetScrollPercent. Absolute Value sources
    (RangeValue / ValuePattern) are returned unchanged.
    """
    if not isinstance(scroll, dict) or not scroll:
        return {}
    expected = _scroll_expected_axes(scroll)
    if not expected:
        return {}
    if scroll_source_uses_absolute_value(scroll_source):
        return {axis: float(value) for axis, value in expected.items()}
    point = cursor_xy if cursor_xy is not None else last_scroll_pin_xy()
    if point is None:
        return {axis: float(value) for axis, value in expected.items()}
    set_scroll_percents(
        cursor_xy=point,
        vertical=expected.get("vertical"),
        horizontal=expected.get("horizontal"),
    )
    landed = read_scroll_percents(cursor_xy=point)
    if not landed:
        return {axis: float(value) for axis, value in expected.items()}
    # Keep only axes we asked for (read may add the other axis).
    out: dict[str, float] = {}
    for axis in expected:
        if axis in landed:
            out[axis] = float(landed[axis])
        else:
            out[axis] = float(expected[axis])
    return out
