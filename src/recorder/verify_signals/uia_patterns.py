"""UIA element primitives: patterns, toggle/expand/value/range reads, parents."""

from __future__ import annotations

from __future__ import annotations

import ctypes
from ctypes import wintypes
from typing import Any, Callable

from src.recorder.focus_point import (
    _S_OK,
    _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX,
    _bstr_to_str,
    _com_release,
    _com_vtable,
    _uia_current_bstr,
)
from src.recorder.verify_signals._constants import (
    _UIA_PARENT_WALK_COMBO,
    _UIA_GET_CURRENT_PATTERN,
    _UIA_GET_CURRENT_NAME,
    _UIA_WALKER_GET_PARENT,
    _UIA_PARENT_WALK_FOCUS_WINDOW,
    _UIA_TOGGLE_PATTERN,
    _UIA_SELECTION_ITEM_PATTERN,
    _UIA_EXPAND_COLLAPSE_PATTERN,
    _UIA_VALUE_PATTERN,
    _UIA_RANGE_VALUE_PATTERN,
    _UIA_SCROLL_PATTERN,
    _UIA_COMBOBOX_CONTROL_TYPE_ID,
    _UIA_GET_CURRENT_CONTROL_TYPE,
    _UIA_TOGGLE_GET_STATE,
    _UIA_SELECTION_SELECT,
    _UIA_SELECTION_GET_IS_SELECTED,
    _UIA_EXPAND_GET_STATE,
    _UIA_LEGACY_IACCESSIBLE_PATTERN,
    _UIA_LEGACY_GET_STATE,
    _STATE_SYSTEM_EXPANDED,
    _STATE_SYSTEM_COLLAPSED,
    _UIA_VALUE_SET_VALUE,
    _UIA_VALUE_GET_CURRENT,
    _UIA_RANGE_SET_VALUE,
    _UIA_RANGE_GET_VALUE,
    _UIA_RANGE_GET_MAX,
    _UIA_RANGE_GET_MIN,
    _UIA_SCROLL_SET_SCROLL_PERCENT,
    _UIA_SCROLL_GET_HORIZONTAL_PERCENT,
    _UIA_SCROLL_GET_VERTICAL_PERCENT,
    _UIA_SCROLL_NO_SCROLL,
    _TOGGLE_LABELS,
    _EXPAND_LABELS,
    _EXPAND_LEAF,
)
from src.recorder.verify_signals.identity import (
    _root_hwnd,
)
from src.recorder.verify_signals.scroll_format import (
    _range_value_absolute_from_percent,
)


def _uia_get_pattern(element: ctypes.c_void_p, pattern_id: int) -> ctypes.c_void_p | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[_UIA_GET_CURRENT_PATTERN])
    pattern = ctypes.c_void_p()
    hr = getter(element, int(pattern_id), ctypes.byref(pattern))
    if hr != _S_OK or not pattern:
        return None
    return pattern


def _legacy_expand_state_from_bits(state_value: int) -> str | None:
    expanded = bool(state_value & _STATE_SYSTEM_EXPANDED)
    collapsed = bool(state_value & _STATE_SYSTEM_COLLAPSED)
    if expanded and not collapsed:
        return "expanded"
    if collapsed and not expanded:
        return "collapsed"
    return None


def _uia_legacy_expand_state(element: ctypes.c_void_p) -> str | None:
    try:
        legacy = _uia_get_pattern(element, _UIA_LEGACY_IACCESSIBLE_PATTERN)
    except Exception:
        return None
    if legacy:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(_com_vtable(legacy, _UIA_LEGACY_GET_STATE + 1)[_UIA_LEGACY_GET_STATE])
            state = ctypes.c_int(0)
            if getter(legacy, ctypes.byref(state)) == _S_OK:
                return _legacy_expand_state_from_bits(int(state.value))
        finally:
            _com_release(legacy)
    return None


def _uia_expand_state(element: ctypes.c_void_p) -> str | None:
    try:
        expand = _uia_get_pattern(element, _UIA_EXPAND_COLLAPSE_PATTERN)
    except Exception:
        expand = None
    if expand:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(_com_vtable(expand, _UIA_EXPAND_GET_STATE + 1)[_UIA_EXPAND_GET_STATE])
            state = ctypes.c_int()
            if getter(expand, ctypes.byref(state)) == _S_OK:
                if int(state.value) != _EXPAND_LEAF:
                    result = _EXPAND_LABELS.get(int(state.value))
                    if result is not None:
                        return result
        finally:
            _com_release(expand)
    return _uia_legacy_expand_state(element)


def _uia_control_state(element: ctypes.c_void_p) -> str | None:
    selection = _uia_get_pattern(element, _UIA_SELECTION_ITEM_PATTERN)
    if selection:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(wintypes.BOOL),
            )(_com_vtable(selection, _UIA_SELECTION_GET_IS_SELECTED + 1)[_UIA_SELECTION_GET_IS_SELECTED])
            selected = wintypes.BOOL()
            if getter(selection, ctypes.byref(selected)) == _S_OK:
                return "selected" if bool(selected.value) else "unselected"
        finally:
            _com_release(selection)
    toggle = _uia_get_pattern(element, _UIA_TOGGLE_PATTERN)
    if toggle:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(_com_vtable(toggle, _UIA_TOGGLE_GET_STATE + 1)[_UIA_TOGGLE_GET_STATE])
            state = ctypes.c_int()
            if getter(toggle, ctypes.byref(state)) == _S_OK:
                return _TOGGLE_LABELS.get(int(state.value))
        finally:
            _com_release(toggle)
    return _uia_expand_state(element)


def _uia_value_pattern_current(element: ctypes.c_void_p) -> str | None:
    """Read ValuePattern CurrentValue, or ``None`` when the pattern is absent."""
    pattern = _uia_get_pattern(element, _UIA_VALUE_PATTERN)
    if not pattern:
        return None
    try:
        getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(pattern, _UIA_VALUE_GET_CURRENT + 1)[_UIA_VALUE_GET_CURRENT])
        bstr = ctypes.c_void_p()
        if getter(pattern, ctypes.byref(bstr)) != _S_OK:
            return ""
        return _bstr_to_str(bstr)
    finally:
        _com_release(pattern)


def _uia_value_pattern_set(element: ctypes.c_void_p, value: str) -> bool:
    """Call ValuePattern.SetValue with a BSTR."""
    pattern = _uia_get_pattern(element, _UIA_VALUE_PATTERN)
    if not pattern:
        return False
    oleaut32 = ctypes.windll.oleaut32
    oleaut32.SysAllocString.argtypes = [wintypes.LPCWSTR]
    oleaut32.SysAllocString.restype = ctypes.c_void_p
    bstr = oleaut32.SysAllocString(wintypes.LPCWSTR(str(value)))
    if not bstr:
        _com_release(pattern)
        return False
    try:
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(_com_vtable(pattern, _UIA_VALUE_SET_VALUE + 1)[_UIA_VALUE_SET_VALUE])
        return setter(pattern, bstr) == _S_OK
    finally:
        try:
            oleaut32.SysFreeString(ctypes.c_void_p(int(bstr)))
        except Exception:
            pass
        _com_release(pattern)


def _uia_selection_item_select(element: ctypes.c_void_p) -> bool:
    """Call SelectionItem.Select on ``element``."""
    pattern = _uia_get_pattern(element, _UIA_SELECTION_ITEM_PATTERN)
    if not pattern:
        return False
    try:
        select = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(_com_vtable(pattern, _UIA_SELECTION_SELECT + 1)[_UIA_SELECTION_SELECT])
        return select(pattern) == _S_OK
    finally:
        _com_release(pattern)


def _uia_focused_control_type(element: ctypes.c_void_p) -> str:
    """UIA control-type token (for example ``document``) for ``element``, or ``""``."""
    try:
        from src.recorder.uia_probe import control_type_token_from_id

        return control_type_token_from_id(_uia_control_type_id(element))
    except Exception:
        return ""


def _uia_focused_value(element: ctypes.c_void_p) -> dict[str, str] | None:
    try:
        name = _uia_current_bstr(element, _UIA_GET_CURRENT_NAME)
    except Exception:
        name = ""
    value = _uia_value_pattern_current(element)
    if value is None:
        value = ""
    if not name and not value:
        return None
    focused: dict[str, str] = {"name": name, "value": value}
    control_type = _uia_focused_control_type(element)
    if control_type:
        focused["control_type"] = control_type
    return focused


def _combo_fields_from_element(element: ctypes.c_void_p) -> dict[str, str]:
    """Read ``combo_value`` / ``combo_name`` from a ComboBox element."""
    if _uia_control_type_id(element) != _UIA_COMBOBOX_CONTROL_TYPE_ID:
        return {}
    value = _uia_value_pattern_current(element)
    if value is None:
        return {}
    out: dict[str, str] = {"combo_value": value}
    try:
        name = _uia_current_bstr(element, _UIA_GET_CURRENT_NAME)
    except Exception:
        name = ""
    if name:
        out["combo_name"] = name
    return out


def _collect_combo_fields(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    focused: ctypes.c_void_p | None,
) -> dict[str, str]:
    """Find owning ComboBox ValuePattern fields from point walk and/or focus.

    Nested ComboBox under the point wins. Win32 ``ComboLBox`` popups and
    post-close settle fall back to a focused ComboBox. ``signal_verify_fields``
    still gates promotion on before-context so unrelated focused combos do not
    become assertions.
    """
    if point_element is not None:
        current: ctypes.c_void_p | None = point_element
        owned = False
        try:
            for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
                if current is None:
                    break
                fields = _combo_fields_from_element(current)
                if fields:
                    return fields
                parent = _uia_parent(walker, current) if walker is not None else None
                if owned:
                    _com_release(current)
                current = parent
                owned = True
        finally:
            if owned and current is not None:
                _com_release(current)

    if focused is not None:
        return _combo_fields_from_element(focused)
    return {}


def _uia_pattern_double(
    pattern: ctypes.c_void_p,
    index: int,
) -> float | None:
    """Read a double property getter at vtable ``index`` on a UIA pattern."""
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
    )(_com_vtable(pattern, index + 1)[index])
    number = ctypes.c_double()
    if getter(pattern, ctypes.byref(number)) != _S_OK:
        return None
    return float(number.value)


def _uia_scroll_pattern_percents(element: ctypes.c_void_p) -> dict[str, float] | None:
    """Return ScrollPattern vertical/horizontal percents (omit non-scrollable axes)."""
    pattern = _uia_get_pattern(element, _UIA_SCROLL_PATTERN)
    if not pattern:
        return None
    try:
        horizontal = _uia_pattern_double(pattern, _UIA_SCROLL_GET_HORIZONTAL_PERCENT)
        vertical = _uia_pattern_double(pattern, _UIA_SCROLL_GET_VERTICAL_PERCENT)
        out: dict[str, float] = {}
        if vertical is not None and vertical != _UIA_SCROLL_NO_SCROLL and vertical >= 0.0:
            out["vertical"] = vertical
        if (
            horizontal is not None
            and horizontal != _UIA_SCROLL_NO_SCROLL
            and horizontal >= 0.0
        ):
            out["horizontal"] = horizontal
        return out or None
    finally:
        _com_release(pattern)


def _uia_scroll_pattern_set_percents(
    element: ctypes.c_void_p,
    *,
    horizontal: float | None,
    vertical: float | None,
) -> bool:
    """Call ScrollPattern.SetScrollPercent; ``None`` axes use NoScroll (-1)."""
    pattern = _uia_get_pattern(element, _UIA_SCROLL_PATTERN)
    if not pattern:
        return False
    try:
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
        )(
            _com_vtable(pattern, _UIA_SCROLL_SET_SCROLL_PERCENT + 1)[
                _UIA_SCROLL_SET_SCROLL_PERCENT
            ]
        )
        h_arg = (
            float(horizontal)
            if horizontal is not None
            else float(_UIA_SCROLL_NO_SCROLL)
        )
        v_arg = (
            float(vertical)
            if vertical is not None
            else float(_UIA_SCROLL_NO_SCROLL)
        )
        return setter(pattern, h_arg, v_arg) == _S_OK
    finally:
        _com_release(pattern)


def _uia_range_value_raw(element: ctypes.c_void_p) -> float | None:
    """Read RangeValue.Value only (ignore Minimum / Maximum)."""
    pattern = _uia_get_pattern(element, _UIA_RANGE_VALUE_PATTERN)
    if not pattern:
        return None
    try:
        value = _uia_pattern_double(pattern, _UIA_RANGE_GET_VALUE)
        if value is None:
            return None
        return float(value)
    finally:
        _com_release(pattern)


def _uia_scroll_percent(element: ctypes.c_void_p) -> float | None:
    """Compatibility alias: raw RangeValue.Value (no Min/Max normalize)."""
    return _uia_range_value_raw(element)


def _uia_range_value_set_absolute(element: ctypes.c_void_p, value: float) -> bool:
    """Set RangeValue to an absolute ``Value`` (not a 0–100 percent)."""
    pattern = _uia_get_pattern(element, _UIA_RANGE_VALUE_PATTERN)
    if not pattern:
        return False
    try:
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_double,
        )(_com_vtable(pattern, _UIA_RANGE_SET_VALUE + 1)[_UIA_RANGE_SET_VALUE])
        return setter(pattern, float(value)) == _S_OK
    finally:
        _com_release(pattern)


def _uia_range_value_set_percent(element: ctypes.c_void_p, percent: float) -> bool:
    """Set a RangeValue control from a 0–100 percent of its min/max span.

    Kept for ScrollPattern-era callers that still map percent onto Min/Max.
    RangeValue-sourced verify uses :func:`_uia_range_value_set_absolute`.
    """
    pattern = _uia_get_pattern(element, _UIA_RANGE_VALUE_PATTERN)
    if not pattern:
        return False
    try:
        maximum = _uia_pattern_double(pattern, _UIA_RANGE_GET_MAX)
        minimum = _uia_pattern_double(pattern, _UIA_RANGE_GET_MIN)
        if maximum is None or minimum is None:
            return False
        absolute = _range_value_absolute_from_percent(percent, minimum, maximum)
        if absolute is None:
            return False
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_double,
        )(_com_vtable(pattern, _UIA_RANGE_SET_VALUE + 1)[_UIA_RANGE_SET_VALUE])
        return setter(pattern, float(absolute)) == _S_OK
    finally:
        _com_release(pattern)


def _uia_element_bbox_wh(
    element: ctypes.c_void_p,
) -> tuple[int, int] | None:
    """Return ``(width, height)`` from CurrentBoundingRectangle, if valid."""
    xywh = _uia_element_xywh(element)
    if xywh is None:
        return None
    return xywh[2], xywh[3]


def _uia_element_xywh(
    element: ctypes.c_void_p,
) -> tuple[int, int, int, int] | None:
    """Return ``(x, y, w, h)`` from CurrentBoundingRectangle, if valid."""
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.RECT),
    )(
        _com_vtable(element, _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX + 1)[
            _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX
        ]
    )
    rect = wintypes.RECT()
    if getter(element, ctypes.byref(rect)) != _S_OK:
        return None
    left = int(rect.left)
    top = int(rect.top)
    width = int(rect.right) - left
    height = int(rect.bottom) - top
    if width <= 0 or height <= 0:
        return None
    return left, top, width, height


def _uia_control_type_id(element: ctypes.c_void_p) -> int | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    )(
        _com_vtable(element, _UIA_GET_CURRENT_CONTROL_TYPE + 1)[
            _UIA_GET_CURRENT_CONTROL_TYPE
        ]
    )
    value = ctypes.c_int()
    if getter(element, ctypes.byref(value)) != _S_OK:
        return None
    return int(value.value)


def _uia_parent(walker: ctypes.c_void_p, element: ctypes.c_void_p) -> ctypes.c_void_p | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(walker, _UIA_WALKER_GET_PARENT + 1)[_UIA_WALKER_GET_PARENT])
    parent = ctypes.c_void_p()
    hr = getter(walker, element, ctypes.byref(parent))
    if hr != _S_OK or not parent:
        return None
    return parent


def _uia_focused_root_hwnd(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
) -> int:
    """Root hwnd of the focused control. Child elements often have no handle."""
    from src.recorder.uia_probe import _element_native_hwnd

    current: ctypes.c_void_p | None = element
    owned = False
    try:
        for _index in range(_UIA_PARENT_WALK_FOCUS_WINDOW):
            if current is None:
                return 0
            try:
                native = _element_native_hwnd(current)
            except Exception:
                native = 0
            root = _root_hwnd(native)
            if root:
                return root
            if walker is None:
                return 0
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = True
        return 0
    finally:
        if owned and current is not None:
            _com_release(current)


def _walk_for(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    limit: int,
    reader: Callable[[ctypes.c_void_p], Any],
) -> Any:
    current: ctypes.c_void_p | None = element
    owned = False
    for _index in range(max(1, limit)):
        if current is None:
            return None
        try:
            found = reader(current)
        except Exception:
            found = None
        if found is not None:
            if owned:
                _com_release(current)
            return found
        if walker is None:
            break
        parent = _uia_parent(walker, current)
        if owned:
            _com_release(current)
        current = parent
        owned = True
    if owned and current is not None:
        _com_release(current)
    return None
