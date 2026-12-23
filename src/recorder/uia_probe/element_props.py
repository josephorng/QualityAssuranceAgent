"""Read UIA element properties: bounds, control type, name, value, toggle/expand state."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

from src.recorder.focus_point import (
    _S_OK,
    _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX,
    _bstr_to_str,
    _com_release,
    _com_vtable,
    _uia_current_bstr,
)
from src.recorder.uia_probe._constants import (
    _UIA_GET_CURRENT_PATTERN,
    _UIA_GET_CURRENT_CONTROL_TYPE,
    _UIA_GET_CURRENT_NAME,
    _UIA_GET_CURRENT_AUTOMATION_ID,
    _UIA_GET_CURRENT_NATIVE_WINDOW_HANDLE,
    _UIA_GET_CACHED_CONTROL_TYPE,
    _UIA_GET_CACHED_NAME,
    _UIA_GET_CACHED_AUTOMATION_ID,
    _UIA_GET_CACHED_BOUNDING_RECTANGLE,
    _UIA_VALUE_PATTERN,
    _UIA_VALUE_GET_CURRENT,
    _UIA_TOGGLE_PATTERN,
    _UIA_TOGGLE_GET_CURRENT_STATE,
    _TOGGLE_STATE_NAMES,
    _UIA_EXPAND_COLLAPSE_PATTERN,
    _UIA_EXPAND_GET_CURRENT_STATE,
    _EXPAND_STATE_NAMES,
    _UIA_LEGACY_IACCESSIBLE_PATTERN,
    _UIA_LEGACY_GET_CURRENT_STATE,
    _STATE_SYSTEM_EXPANDED,
    _STATE_SYSTEM_COLLAPSED,
    ScreenXyxy,
)
from src.recorder.uia_probe.labels import (
    uia_label_combine_name_value,
)


def _element_bounding_xyxy(
    element: ctypes.c_void_p,
    *,
    cached: bool = False,
) -> ScreenXyxy | None:
    slot = (
        _UIA_GET_CACHED_BOUNDING_RECTANGLE
        if cached
        else _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX
    )
    get_bounds = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.RECT),
    )(_com_vtable(element, slot + 1)[slot])
    rect = wintypes.RECT()
    hr = get_bounds(element, ctypes.byref(rect))
    if hr != _S_OK:
        return None
    if int(rect.right) <= int(rect.left) or int(rect.bottom) <= int(rect.top):
        return None
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def _element_control_type(
    element: ctypes.c_void_p,
    *,
    cached: bool = False,
) -> int | None:
    slot = (
        _UIA_GET_CACHED_CONTROL_TYPE if cached else _UIA_GET_CURRENT_CONTROL_TYPE
    )
    get_ct = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    )(_com_vtable(element, slot + 1)[slot])
    control_type = ctypes.c_int(0)
    hr = get_ct(element, ctypes.byref(control_type))
    if hr != _S_OK:
        return None
    return int(control_type.value)


def _element_automation_id(
    element: ctypes.c_void_p,
    *,
    cached: bool = False,
) -> str:
    try:
        slot = (
            _UIA_GET_CACHED_AUTOMATION_ID
            if cached
            else _UIA_GET_CURRENT_AUTOMATION_ID
        )
        return _uia_current_bstr(element, slot).strip()
    except Exception:
        return ""


def _element_current_name(
    element: ctypes.c_void_p,
    *,
    cached: bool = False,
) -> str:
    try:
        slot = _UIA_GET_CACHED_NAME if cached else _UIA_GET_CURRENT_NAME
        return _uia_current_bstr(element, slot)
    except Exception:
        return ""


def _element_native_hwnd(element: ctypes.c_void_p) -> int:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(element, _UIA_GET_CURRENT_NATIVE_WINDOW_HANDLE + 1)[
            _UIA_GET_CURRENT_NATIVE_WINDOW_HANDLE
        ]
    )
    handle = ctypes.c_void_p()
    hr = getter(element, ctypes.byref(handle))
    if hr != _S_OK or not handle:
        return 0
    try:
        return int(handle.value or 0)
    except (TypeError, ValueError):
        return 0


def _element_value_pattern_current(element: ctypes.c_void_p) -> str:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[_UIA_GET_CURRENT_PATTERN])
    pattern = ctypes.c_void_p()
    hr = getter(element, int(_UIA_VALUE_PATTERN), ctypes.byref(pattern))
    if hr != _S_OK or not pattern:
        return ""
    try:
        value_getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(pattern, _UIA_VALUE_GET_CURRENT + 1)[_UIA_VALUE_GET_CURRENT]
        )
        bstr = ctypes.c_void_p()
        if value_getter(pattern, ctypes.byref(bstr)) == _S_OK:
            return _bstr_to_str(bstr)
    except Exception:
        return ""
    finally:
        _com_release(pattern)
    return ""


def _element_toggle_state(element: ctypes.c_void_p) -> str | None:
    """Return TogglePattern CurrentToggleState ('off'/'on'/'indeterminate') or None."""
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[_UIA_GET_CURRENT_PATTERN])
    pattern = ctypes.c_void_p()
    hr = getter(element, int(_UIA_TOGGLE_PATTERN), ctypes.byref(pattern))
    if hr != _S_OK or not pattern:
        return None
    try:
        state_getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(
            _com_vtable(pattern, _UIA_TOGGLE_GET_CURRENT_STATE + 1)[
                _UIA_TOGGLE_GET_CURRENT_STATE
            ]
        )
        state = ctypes.c_int(-1)
        if state_getter(pattern, ctypes.byref(state)) == _S_OK:
            return _TOGGLE_STATE_NAMES.get(int(state.value))
    except Exception:
        return None
    finally:
        _com_release(pattern)
    return None


def _legacy_expand_state_from_bits(state_value: int) -> str | None:
    expanded = bool(state_value & _STATE_SYSTEM_EXPANDED)
    collapsed = bool(state_value & _STATE_SYSTEM_COLLAPSED)
    if expanded and not collapsed:
        return "expanded"
    if collapsed and not expanded:
        return "collapsed"
    return None


def _element_legacy_expand_state(element: ctypes.c_void_p) -> str | None:
    """Return LegacyIAccessiblePattern expand state ('collapsed'/'expanded') or None."""
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[_UIA_GET_CURRENT_PATTERN])
    pattern = ctypes.c_void_p()
    try:
        hr = getter(element, int(_UIA_LEGACY_IACCESSIBLE_PATTERN), ctypes.byref(pattern))
    except Exception:
        return None
    if hr != _S_OK or not pattern:
        return None
    try:
        state_getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(
            _com_vtable(pattern, _UIA_LEGACY_GET_CURRENT_STATE + 1)[
                _UIA_LEGACY_GET_CURRENT_STATE
            ]
        )
        state = ctypes.c_int(0)
        if state_getter(pattern, ctypes.byref(state)) == _S_OK:
            return _legacy_expand_state_from_bits(int(state.value))
    except Exception:
        return None
    finally:
        _com_release(pattern)
    return None


def _element_expand_state(element: ctypes.c_void_p) -> str | None:
    """Return ExpandCollapsePattern state, falling back to LegacyIAccessiblePattern."""
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[_UIA_GET_CURRENT_PATTERN])
    pattern = ctypes.c_void_p()
    try:
        hr = getter(element, int(_UIA_EXPAND_COLLAPSE_PATTERN), ctypes.byref(pattern))
    except Exception:
        hr = -1
    if hr == _S_OK and pattern:
        try:
            state_getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(
                _com_vtable(pattern, _UIA_EXPAND_GET_CURRENT_STATE + 1)[
                    _UIA_EXPAND_GET_CURRENT_STATE
                ]
            )
            state = ctypes.c_int(-1)
            if state_getter(pattern, ctypes.byref(state)) == _S_OK:
                result = _EXPAND_STATE_NAMES.get(int(state.value))
                if result is not None:
                    return result
        except Exception:
            pass
        finally:
            _com_release(pattern)
    return _element_legacy_expand_state(element)


def _element_label_parts(
    element: ctypes.c_void_p,
    *,
    cached_name: bool = False,
) -> tuple[str, str, str]:
    """Combined Name|Value label, raw Name, and ValuePattern CurrentValue."""
    name = _element_current_name(element, cached=cached_name)
    value = _element_value_pattern_current(element)
    return uia_label_combine_name_value(name, value), name, value


def _element_label(element: ctypes.c_void_p, *, cached_name: bool = False) -> str:
    return _element_label_parts(element, cached_name=cached_name)[0]
