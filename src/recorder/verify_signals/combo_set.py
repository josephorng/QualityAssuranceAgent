"""Set a combo box value through UIA."""

from __future__ import annotations

import ctypes
import os
import time

from src.recorder.focus_point import (
    _CLSID_CUIAutomation,
    _CLSCTX_INPROC_SERVER,
    _COINIT_MULTITHREADED,
    _IID_IUIAutomation,
    _S_FALSE,
    _S_OK,
    _UIA_GET_FOCUSED_ELEMENT_INDEX,
    _com_release,
    _com_vtable,
    _guid_from_string,
    _uia_current_bstr,
)
from src.recorder.verify_signals._constants import (
    _UIA_PARENT_WALK_COMBO,
    _UIA_GET_RAW_VIEW_WALKER,
    _UIA_GET_CURRENT_NAME,
    _UIA_COMBOBOX_CONTROL_TYPE_ID,
    _UIA_LISTITEM_CONTROL_TYPE_ID,
)
from src.recorder.verify_signals.capture_signals import (
    _cursor_xy,
)
from src.recorder.verify_signals.verify_fields import (
    focused_values_match,
)
from src.recorder.verify_signals.pins import (
    last_combo_pin_xy,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_value_pattern_set,
    _uia_selection_item_select,
    _uia_control_type_id,
    _uia_parent,
)
from src.recorder.verify_signals.expand_set import (
    _apply_expand_state_set,
)


def _apply_combo_value_set(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    focused: ctypes.c_void_p | None,
    value: str,
    focus: bool = False,
) -> bool:
    """Walk point/focus for a ComboBox and call ValuePattern.SetValue."""
    if point_element is not None:
        current: ctypes.c_void_p | None = point_element
        owned = False
        try:
            for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
                if current is None:
                    break
                if _uia_control_type_id(current) == _UIA_COMBOBOX_CONTROL_TYPE_ID:
                    if focus:
                        from src.recorder.uia_probe.bring_into_view import (
                            _element_set_focus,
                        )

                        _element_set_focus(current)
                    if _uia_value_pattern_set(current, value):
                        return True
                parent = _uia_parent(walker, current) if walker is not None else None
                if owned:
                    _com_release(current)
                current = parent
                owned = True
        finally:
            if owned and current is not None:
                _com_release(current)
    if focused is not None and (
        _uia_control_type_id(focused) == _UIA_COMBOBOX_CONTROL_TYPE_ID
    ):
        return _uia_value_pattern_set(focused, value)
    return False


def _select_list_item_by_name(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    list_item_name: str,
) -> bool:
    """SelectionItem.Select on a list_item under the point whose Name matches."""
    target = str(list_item_name or "").strip()
    if not target or point_element is None:
        return False
    current: ctypes.c_void_p | None = point_element
    owned = False
    try:
        for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
            if current is None:
                break
            if _uia_control_type_id(current) == _UIA_LISTITEM_CONTROL_TYPE_ID:
                try:
                    name = str(
                        _uia_current_bstr(current, _UIA_GET_CURRENT_NAME) or ""
                    ).strip()
                except Exception:
                    name = ""
                if name == target or focused_values_match(target, name):
                    return _uia_selection_item_select(current)
            parent = _uia_parent(walker, current) if walker is not None else None
            if owned:
                _com_release(current)
            current = parent
            owned = True
    finally:
        if owned and current is not None:
            _com_release(current)
    return False


def _walk_combo_list_item(
    walker: ctypes.c_void_p,
    node: ctypes.c_void_p,
    target: str,
    depth: int = 0,
) -> bool:
    """Find a descendant ``list_item`` matching ``target`` and call Select."""
    if depth > 4:
        return False
    first_child = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(walker, 7)[4])
    next_sib = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(walker, 7)[6])
    child = ctypes.c_void_p()
    if first_child(walker, node, ctypes.byref(child)) != _S_OK or not child:
        return False
    while child:
        matched = False
        try:
            ct = _uia_control_type_id(child)
            if ct == _UIA_LISTITEM_CONTROL_TYPE_ID:
                try:
                    name = str(
                        _uia_current_bstr(child, _UIA_GET_CURRENT_NAME) or ""
                    ).strip()
                except Exception:
                    name = ""
                if name == target or focused_values_match(target, name):
                    matched = _uia_selection_item_select(child)
            else:
                matched = _walk_combo_list_item(walker, child, target, depth + 1)
        except Exception:
            matched = False
        if matched:
            _com_release(child)
            return True
        nxt = ctypes.c_void_p()
        has_next = next_sib(walker, child, ctypes.byref(nxt)) == _S_OK and bool(nxt)
        _com_release(child)
        child = nxt if has_next else None
    return False


def _select_combo_descendant_by_name(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    list_item_name: str,
    *,
    focus: bool = False,
) -> bool:
    """Find the owning ComboBox, expand if needed, and Select its matching option."""
    target = str(list_item_name or "").strip()
    if not target or point_element is None or walker is None:
        return False
    current: ctypes.c_void_p | None = point_element
    owned = False
    try:
        for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
            if current is None:
                break
            if _uia_control_type_id(current) == _UIA_COMBOBOX_CONTROL_TYPE_ID:
                if focus:
                    from src.recorder.uia_probe.bring_into_view import (
                        _element_set_focus,
                    )

                    _element_set_focus(current)
                if _walk_combo_list_item(walker, current, target):
                    return True
                # Chrome <select> materializes <option> children asynchronously on Expand().
                _apply_expand_state_set(current, "expanded")
                selected = False
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline:
                    if _walk_combo_list_item(walker, current, target):
                        selected = True
                        break
                    time.sleep(0.05)
                _apply_expand_state_set(current, "collapsed")
                return selected
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = True
    finally:
        if owned and current is not None:
            _com_release(current)
    return False


def _set_combo_value_impl(
    *,
    cursor_xy: tuple[int, int],
    value: str,
    list_item_name: str | None = None,
    select_only: bool = False,
    focus: bool = False,
) -> bool:
    """ElementFromPoint + parent/focus walk, then ValuePattern.SetValue / Select."""
    if os.name != "nt":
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
    focused: ctypes.c_void_p | None = None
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

        from src.recorder.uia_probe.com_core import _element_from_point

        point_element = _element_from_point(
            automation, int(cursor_xy[0]), int(cursor_xy[1])
        )

        get_focused = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(automation, _UIA_GET_FOCUSED_ELEMENT_INDEX + 1)[
                _UIA_GET_FOCUSED_ELEMENT_INDEX
            ]
        )
        focused_ptr = ctypes.c_void_p()
        hr = get_focused(automation, ctypes.byref(focused_ptr))
        if hr == _S_OK and focused_ptr:
            focused = focused_ptr

        if point_element is not None:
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
            hr = get_walker(automation, ctypes.byref(walker_ptr))
            if hr == _S_OK and walker_ptr:
                walker = walker_ptr

        if select_only:
            return bool(
                list_item_name
                and (
                    _select_list_item_by_name(point_element, walker, str(list_item_name))
                    or _select_combo_descendant_by_name(
                        point_element, walker, str(list_item_name), focus=focus
                    )
                )
            )
        if _apply_combo_value_set(point_element, walker, focused, value, focus=focus):
            return True
        if list_item_name:
            return _select_list_item_by_name(
                point_element, walker, str(list_item_name)
            )
        return False
    except Exception:
        return False
    finally:
        _com_release(focused)
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def set_combo_value(
    *,
    cursor_xy: tuple[int, int] | None = None,
    value: str | None = None,
    list_item_name: str | None = None,
    select_only: bool = False,
    focus: bool = False,
) -> bool:
    """Set the owning ComboBox ValuePattern value (Select fallback).

    ``cursor_xy`` defaults to the last combo pin, then the current pointer.
    Prefers ValuePattern.SetValue on the ComboBox host; on failure tries
    SelectionItem.Select on a matching list_item under the pin when
    ``list_item_name`` is provided. ``focus`` focuses the ComboBox first.
    """
    if value is None:
        return False
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_combo_pin_xy() or _cursor_xy())
    )
    if point is None:
        return False
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _set_combo_value_impl,
            cursor_xy=point,
            value=str(value),
            list_item_name=list_item_name,
            select_only=select_only,
            focus=focus,
            timeout_s=2.5,
        )
    except Exception:
        return False
    return bool(result)
