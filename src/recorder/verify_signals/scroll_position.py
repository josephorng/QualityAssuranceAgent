"""Scroll axis detection and reading scroll position from a host element."""

from __future__ import annotations

from __future__ import annotations

import ctypes

from src.recorder.focus_point import (
    _com_release,
    _uia_current_bstr,
)
from src.recorder.verify_signals._constants import (
    _UIA_GET_CURRENT_NAME,
    _UIA_SCROLLBAR_CONTROL_TYPE_ID,
    SCROLL_SOURCE_RANGE_VALUE,
    SCROLL_SOURCE_VALUE_PATTERN,
    SCROLL_SOURCE_SCROLL_PATTERN,
)
from src.recorder.verify_signals.scroll_format import (
    _is_scroll_percent_number,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_value_pattern_current,
    _uia_scroll_pattern_percents,
    _uia_range_value_raw,
    _uia_element_bbox_wh,
    _uia_control_type_id,
    _uia_parent,
)


def _uia_is_scrollbar_control(element: ctypes.c_void_p) -> bool:
    return _uia_control_type_id(element) == _UIA_SCROLLBAR_CONTROL_TYPE_ID


# RangeValue controls that are not a scroll position (Chrome's side-panel
# resize handle is a Slider with RangeValue 0).
_UIA_NON_SCROLL_RANGE_CONTROL_TYPE_IDS = frozenset(
    {
        50012,  # ProgressBar
        50015,  # Slider
        50016,  # Spinner
    }
)


def _uia_is_non_scroll_range_control(element: ctypes.c_void_p) -> bool:
    try:
        return _uia_control_type_id(element) in _UIA_NON_SCROLL_RANGE_CONTROL_TYPE_IDS
    except Exception:
        return False


def _uia_scroll_axis_for_element(element: ctypes.c_void_p) -> str | None:
    """Prefer Name (Vertical/Horizontal), else bbox orientation."""
    try:
        name = str(_uia_current_bstr(element, _UIA_GET_CURRENT_NAME) or "").casefold()
    except Exception:
        name = ""
    if "vertical" in name:
        return "vertical"
    if "horizontal" in name:
        return "horizontal"
    size = _uia_element_bbox_wh(element)
    if size is None:
        return None
    width, height = size
    return "vertical" if height >= width else "horizontal"


def _uia_range_value_axis_value(
    element: ctypes.c_void_p,
) -> tuple[str, float] | None:
    """Map a RangeValue control to ``(vertical|horizontal, raw Value)``."""
    value = _uia_range_value_raw(element)
    if value is None:
        return None
    axis = _uia_scroll_axis_for_element(element)
    if axis is None:
        return None
    return axis, value


def _uia_range_value_axis_percent(
    element: ctypes.c_void_p,
) -> tuple[str, float] | None:
    """Compatibility alias for :func:`_uia_range_value_axis_value`."""
    return _uia_range_value_axis_value(element)


def _parse_value_pattern_number(raw: str | None) -> float | None:
    """Parse a ValuePattern CurrentValue string as a scroll position number."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not _is_scroll_percent_number(value):
        return None
    return float(value)


def _uia_value_pattern_axis_value(
    element: ctypes.c_void_p,
) -> tuple[str, float] | None:
    """Map ScrollBar ValuePattern CurrentValue to ``(axis, number)``."""
    if not _uia_is_scrollbar_control(element):
        return None
    parsed = _parse_value_pattern_number(_uia_value_pattern_current(element))
    if parsed is None:
        return None
    axis = _uia_scroll_axis_for_element(element)
    if axis is None:
        return None
    return axis, parsed


def _collect_scroll_position(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    limit: int,
) -> tuple[dict[str, float] | float | None, str | None]:
    """Walk parents for absolute Value, else ScrollPattern percents.

    Prefers RangeValue on a ScrollBar host, then ValuePattern CurrentValue on
    that host (old WinForms bars), then RangeValue on a thumb leaf. Returns
    ``(axes_or_legacy_float, source)`` where source is
    ``range_value`` / ``value_pattern`` / ``scroll_pattern`` / ``None``.
    """
    chosen, source, _depth, _axes = _collect_scroll_position_host(
        element, walker, limit
    )
    return chosen, source


def _collect_scroll_position_host(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    limit: int,
) -> tuple[
    dict[str, float] | float | None,
    str | None,
    int | None,
    list[str],
]:
    """Like :func:`_collect_scroll_position`, plus which element supplied it.

    Returns ``(value, source, host_depth, host_axes)``. ``host_depth`` counts
    parents above ``element`` (0 is ``element`` itself); with several axes from
    different elements it is the nearest one. ``host_axes`` are the axes that
    element supplied.
    """
    current: ctypes.c_void_p | None = element
    owned = False
    scrollbar_axes: dict[str, float] = {}
    scrollbar_value_axes: dict[str, float] = {}
    leaf_axes: dict[str, float] = {}
    # axis -> walk depth of the element that supplied it, per bucket.
    scrollbar_depth: dict[str, int] = {}
    scrollbar_value_depth: dict[str, int] = {}
    leaf_depth: dict[str, int] = {}
    legacy: float | None = None
    legacy_depth: int | None = None
    pattern_axes: dict[str, float] | None = None
    pattern_depth: int | None = None
    try:
        for index in range(max(1, limit)):
            if current is None:
                break
            range_ok = not _uia_is_non_scroll_range_control(current)
            oriented = _uia_range_value_axis_value(current) if range_ok else None
            if oriented is not None:
                axis, value = oriented
                if _uia_is_scrollbar_control(current):
                    if axis not in scrollbar_axes:
                        scrollbar_depth[axis] = index
                    scrollbar_axes.setdefault(axis, float(value))
                else:
                    if axis not in leaf_axes:
                        leaf_depth[axis] = index
                    leaf_axes.setdefault(axis, float(value))
            elif range_ok:
                raw = _uia_range_value_raw(current)
                if raw is not None and legacy is None:
                    legacy = float(raw)
                    legacy_depth = index
            value_oriented = _uia_value_pattern_axis_value(current)
            if value_oriented is not None:
                axis, value = value_oriented
                if axis not in scrollbar_value_axes:
                    scrollbar_value_depth[axis] = index
                scrollbar_value_axes.setdefault(axis, float(value))
            if pattern_axes is None:
                found = _uia_scroll_pattern_percents(current)
                if isinstance(found, dict) and found:
                    pattern_axes = {
                        axis: float(value)
                        for axis, value in found.items()
                        if axis in {"vertical", "horizontal"}
                    }
                    pattern_depth = index
            if walker is None:
                break
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = parent is not None
        host_depth: int | None = None
        host_axes: list[str] = []
        depth_map: dict[str, int] = {}
        if scrollbar_axes:
            chosen, source = scrollbar_axes, SCROLL_SOURCE_RANGE_VALUE
            depth_map = scrollbar_depth
        elif scrollbar_value_axes:
            chosen, source = scrollbar_value_axes, SCROLL_SOURCE_VALUE_PATTERN
            depth_map = scrollbar_value_depth
        elif leaf_axes:
            chosen, source = leaf_axes, SCROLL_SOURCE_RANGE_VALUE
            depth_map = leaf_depth
        elif legacy is not None:
            chosen, source = legacy, SCROLL_SOURCE_RANGE_VALUE
            host_depth, host_axes = legacy_depth, ["vertical"]
        elif pattern_axes:
            chosen, source = pattern_axes, SCROLL_SOURCE_SCROLL_PATTERN
            host_depth = pattern_depth
            host_axes = [a for a in ("vertical", "horizontal") if a in pattern_axes]
        else:
            chosen, source = None, None
        if depth_map:
            host_depth = min(depth_map.values())
            host_axes = [
                a
                for a in ("vertical", "horizontal")
                if depth_map.get(a) == host_depth
            ]
        return chosen, source, host_depth, host_axes
    finally:
        if owned and current is not None:
            _com_release(current)
