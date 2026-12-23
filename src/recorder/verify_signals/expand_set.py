"""Set expand/collapse state through UIA."""

from __future__ import annotations

from __future__ import annotations

import ctypes
import os

from src.recorder.focus_point import (
    _CLSID_CUIAutomation,
    _CLSCTX_INPROC_SERVER,
    _COINIT_MULTITHREADED,
    _IID_IUIAutomation,
    _S_FALSE,
    _S_OK,
    _com_release,
    _com_vtable,
    _guid_from_string,
)
from src.recorder.verify_signals._constants import (
    _UIA_PARENT_WALK_CONTROL,
    _UIA_GET_RAW_VIEW_WALKER,
    _UIA_EXPAND_COLLAPSE_PATTERN,
    _UIA_EXPAND_DO_EXPAND,
    _UIA_EXPAND_DO_COLLAPSE,
    _UIA_EXPAND_GET_STATE,
    _UIA_LEGACY_IACCESSIBLE_PATTERN,
    _UIA_LEGACY_DO_DEFAULT_ACTION,
    _UIA_LEGACY_GET_STATE,
    _EXPAND_LABELS,
    _EXPAND_LEAF,
)
from src.recorder.verify_signals.capture_signals import (
    _cursor_xy,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_get_pattern,
    _legacy_expand_state_from_bits,
    _walk_for,
)


def _apply_legacy_expand_state_set(
    element: ctypes.c_void_p,
    target_state: str,
) -> bool:
    """Invoke LegacyIAccessiblePattern.DoDefaultAction() when state differs."""
    try:
        legacy = _uia_get_pattern(element, _UIA_LEGACY_IACCESSIBLE_PATTERN)
    except Exception:
        return False
    if not legacy:
        return False
    try:
        state_getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(legacy, _UIA_LEGACY_GET_STATE + 1)[_UIA_LEGACY_GET_STATE])
        state = ctypes.c_int(0)
        if state_getter(legacy, ctypes.byref(state)) != _S_OK:
            return False
        current = _legacy_expand_state_from_bits(int(state.value))
        if current is None:
            return False
        if current == target_state:
            return True
        action = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(
            _com_vtable(legacy, _UIA_LEGACY_DO_DEFAULT_ACTION + 1)[
                _UIA_LEGACY_DO_DEFAULT_ACTION
            ]
        )
        if action(legacy) != _S_OK:
            return False
        after_state = ctypes.c_int(0)
        if state_getter(legacy, ctypes.byref(after_state)) == _S_OK:
            return _legacy_expand_state_from_bits(int(after_state.value)) == target_state
        return True
    except Exception:
        return False
    finally:
        _com_release(legacy)


def _apply_expand_state_set(
    element: ctypes.c_void_p,
    target_state: str,
) -> bool:
    """Invoke ExpandCollapsePattern.Expand()/.Collapse(), LegacyIAccessible fallback."""
    try:
        expand = _uia_get_pattern(element, _UIA_EXPAND_COLLAPSE_PATTERN)
    except Exception:
        expand = None
    if not expand:
        return _apply_legacy_expand_state_set(element, target_state)
    try:
        state_getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(expand, _UIA_EXPAND_GET_STATE + 1)[_UIA_EXPAND_GET_STATE])
        state = ctypes.c_int(-1)
        if state_getter(expand, ctypes.byref(state)) == _S_OK:
            if int(state.value) == _EXPAND_LEAF:
                return _apply_legacy_expand_state_set(element, target_state)
            if _EXPAND_LABELS.get(int(state.value)) == target_state:
                return True
        slot = (
            _UIA_EXPAND_DO_EXPAND
            if target_state == "expanded"
            else _UIA_EXPAND_DO_COLLAPSE
        )
        action = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(_com_vtable(expand, slot + 1)[slot])
        if action(expand) != _S_OK:
            return False
        after_state = ctypes.c_int(-1)
        if state_getter(expand, ctypes.byref(after_state)) == _S_OK:
            return _EXPAND_LABELS.get(int(after_state.value)) == target_state
        return True
    except Exception:
        return False
    finally:
        _com_release(expand)


def _set_expand_state_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    target_state: str,
) -> bool:
    """Set UIA expand state (ExpandCollapsePattern, LegacyIAccessible fallback)."""
    if os.name != "nt" or cursor_xy is None:
        return False
    normalized = str(target_state or "").strip().lower()
    if normalized not in ("expanded", "collapsed"):
        return False
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return False

    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    point_element: ctypes.c_void_p | None = None
    try:
        clsid = _guid_from_string(_CLSID_CUIAutomation)
        iid = _guid_from_string(_IID_IUIAutomation)
        automation_ptr = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(iid),
            ctypes.byref(automation_ptr),
        )
        if hr != _S_OK or not automation_ptr:
            return False
        automation = automation_ptr
        from src.recorder.uia_probe import _element_from_point

        point_element = _element_from_point(
            automation, int(cursor_xy[0]), int(cursor_xy[1])
        )
        if not point_element:
            return False
        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[
                _UIA_GET_RAW_VIEW_WALKER
            ]
        )
        walker_ptr = ctypes.c_void_p()
        if get_walker(automation, ctypes.byref(walker_ptr)) == _S_OK and walker_ptr:
            walker = walker_ptr
        res = _walk_for(
            point_element,
            walker,
            _UIA_PARENT_WALK_CONTROL,
            lambda el: True if _apply_expand_state_set(el, normalized) else None,
        )
        return bool(res)
    except Exception:
        return False
    finally:
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def set_expand_state(
    *,
    cursor_xy: tuple[int, int] | None = None,
    target_state: str | None = None,
) -> bool:
    """Set UIA ExpandCollapsePattern to ``'expanded'`` or ``'collapsed'``."""
    normalized = str(target_state or "").strip().lower()
    if normalized not in ("expanded", "collapsed"):
        return False
    point = cursor_xy if cursor_xy is not None else _cursor_xy()
    if point is None:
        return False
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _set_expand_state_impl,
            cursor_xy=point,
            target_state=normalized,
            timeout_s=2.5,
        )
    except Exception:
        return False
    return bool(result)
