"""UIA property conditions and the FindAll cache request."""

from __future__ import annotations

import ctypes

from src.recorder.focus_point import (
    _S_OK,
    _com_release,
    _com_vtable,
)
from src.recorder.uia_probe._constants import (
    _UIA_CREATE_CACHE_REQUEST,
    _UIA_CREATE_PROPERTY_CONDITION,
    _UIA_CREATE_AND_CONDITION,
    _UIA_CREATE_OR_CONDITION,
    _UIA_CACHE_REQUEST_ADD_PROPERTY,
    _UIA_CACHE_REQUEST_PUT_TREE_SCOPE,
    _UIA_BOUNDING_RECTANGLE_PROPERTY_ID,
    _UIA_CONTROL_TYPE_PROPERTY_ID,
    _UIA_NAME_PROPERTY_ID,
    _UIA_AUTOMATION_ID_PROPERTY_ID,
    _TREE_SCOPE_ELEMENT,
)
from src.recorder.uia_probe.com_variant import (
    VARIANT,
    _variant_i4,
    _variant_bstr,
    _sys_free_string,
)


def _create_control_type_condition(
    automation: ctypes.c_void_p, control_type_id: int
) -> ctypes.c_void_p | None:
    create_prop = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        VARIANT,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_CREATE_PROPERTY_CONDITION + 1)[
            _UIA_CREATE_PROPERTY_CONDITION
        ]
    )
    cond_ptr = ctypes.c_void_p()
    hr = create_prop(
        automation,
        _UIA_CONTROL_TYPE_PROPERTY_ID,
        _variant_i4(control_type_id),
        ctypes.byref(cond_ptr),
    )
    if hr != _S_OK or not cond_ptr:
        return None
    return cond_ptr


def _create_name_condition(
    automation: ctypes.c_void_p, name: str
) -> ctypes.c_void_p | None:
    """PropertyCondition on ``Name``; frees the temporary BSTR after create."""
    create_prop = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        VARIANT,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_CREATE_PROPERTY_CONDITION + 1)[
            _UIA_CREATE_PROPERTY_CONDITION
        ]
    )
    var, bstr = _variant_bstr(str(name))
    cond_ptr = ctypes.c_void_p()
    try:
        hr = create_prop(
            automation,
            _UIA_NAME_PROPERTY_ID,
            var,
            ctypes.byref(cond_ptr),
        )
    finally:
        _sys_free_string(bstr)
    if hr != _S_OK or not cond_ptr:
        return None
    return cond_ptr


def _create_automation_id_condition(
    automation: ctypes.c_void_p, automation_id: str
) -> ctypes.c_void_p | None:
    """PropertyCondition on ``AutomationId``; frees the temporary BSTR."""
    create_prop = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        VARIANT,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_CREATE_PROPERTY_CONDITION + 1)[
            _UIA_CREATE_PROPERTY_CONDITION
        ]
    )
    var, bstr = _variant_bstr(str(automation_id))
    cond_ptr = ctypes.c_void_p()
    try:
        hr = create_prop(
            automation,
            _UIA_AUTOMATION_ID_PROPERTY_ID,
            var,
            ctypes.byref(cond_ptr),
        )
    finally:
        _sys_free_string(bstr)
    if hr != _S_OK or not cond_ptr:
        return None
    return cond_ptr


def _create_and_condition(
    automation: ctypes.c_void_p,
    left: ctypes.c_void_p,
    right: ctypes.c_void_p,
) -> ctypes.c_void_p | None:
    create_and = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_CREATE_AND_CONDITION + 1)[
            _UIA_CREATE_AND_CONDITION
        ]
    )
    and_ptr = ctypes.c_void_p()
    hr = create_and(automation, left, right, ctypes.byref(and_ptr))
    if hr != _S_OK or not and_ptr:
        return None
    return and_ptr


def _create_or_condition(
    automation: ctypes.c_void_p,
    left: ctypes.c_void_p,
    right: ctypes.c_void_p,
) -> ctypes.c_void_p | None:
    create_or = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(automation, _UIA_CREATE_OR_CONDITION + 1)[_UIA_CREATE_OR_CONDITION])
    or_ptr = ctypes.c_void_p()
    hr = create_or(automation, left, right, ctypes.byref(or_ptr))
    if hr != _S_OK or not or_ptr:
        return None
    return or_ptr


def _fold_or_conditions(
    automation: ctypes.c_void_p, conditions: list[ctypes.c_void_p]
) -> tuple[ctypes.c_void_p | None, list[ctypes.c_void_p]]:
    """OR-fold conditions; returns ``(root, created_or_nodes_to_release)``."""
    if not conditions:
        return None, []
    created: list[ctypes.c_void_p] = []
    current = conditions[0]
    for nxt in conditions[1:]:
        folded = _create_or_condition(automation, current, nxt)
        if folded is None:
            return None, created
        created.append(folded)
        current = folded
    return current, created


def _create_findall_cache_request(
    automation: ctypes.c_void_p,
) -> ctypes.c_void_p | None:
    """Cache BoundingRectangle / ControlType / Name / AutomationId on matches."""
    create = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_CREATE_CACHE_REQUEST + 1)[
            _UIA_CREATE_CACHE_REQUEST
        ]
    )
    request_ptr = ctypes.c_void_p()
    hr = create(automation, ctypes.byref(request_ptr))
    if hr != _S_OK or not request_ptr:
        return None
    request = request_ptr
    add_prop = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
    )(
        _com_vtable(request, _UIA_CACHE_REQUEST_ADD_PROPERTY + 1)[
            _UIA_CACHE_REQUEST_ADD_PROPERTY
        ]
    )
    put_scope = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
    )(
        _com_vtable(request, _UIA_CACHE_REQUEST_PUT_TREE_SCOPE + 1)[
            _UIA_CACHE_REQUEST_PUT_TREE_SCOPE
        ]
    )
    for prop_id in (
        _UIA_BOUNDING_RECTANGLE_PROPERTY_ID,
        _UIA_CONTROL_TYPE_PROPERTY_ID,
        _UIA_NAME_PROPERTY_ID,
        _UIA_AUTOMATION_ID_PROPERTY_ID,
    ):
        if add_prop(request, int(prop_id)) != _S_OK:
            _com_release(request)
            return None
    if put_scope(request, _TREE_SCOPE_ELEMENT) != _S_OK:
        _com_release(request)
        return None
    return request
