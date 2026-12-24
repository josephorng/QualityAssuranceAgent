"""Read and set edit/spinner segment values at a point."""

from __future__ import annotations

import ctypes
import os
from typing import Any

from src.recorder.focus_point import (
    _COINIT_MULTITHREADED,
    _S_FALSE,
    _S_OK,
    _com_release,
    _com_vtable,
    _uia_current_bstr,
)
from src.recorder.verify_signals._constants import (
    _UIA_PARENT_WALK_COMBO,
    _UIA_GET_RAW_VIEW_WALKER,
    _UIA_GET_CURRENT_NAME,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_value_pattern_current,
    _uia_value_pattern_set,
    _uia_control_type_id,
    _uia_parent,
)


_UIA_EDIT_CONTROL_TYPE_ID = 50004
_UIA_SPINNER_CONTROL_TYPE_ID = 50016
_SPIN_SEGMENT_MAX_DEPTH = 3
_SPIN_SEGMENT_MAX = 16


def _spin_segments(walker: ctypes.c_void_p, root: ctypes.c_void_p) -> list[dict[str, Any]]:
    """Spinner descendants of ``root`` in tree order: ``{name, value, bbox}``."""
    from src.recorder.uia_probe.element_props import _element_bounding_xyxy

    vtable = _com_vtable(walker, 7)
    first_child = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )(vtable[4])
    next_sib = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )(vtable[6])
    out: list[dict[str, Any]] = []

    def _walk(node: ctypes.c_void_p, depth: int) -> None:
        child = ctypes.c_void_p()
        if depth > _SPIN_SEGMENT_MAX_DEPTH:
            return
        if first_child(walker, node, ctypes.byref(child)) != _S_OK or not child:
            return
        while child and len(out) < _SPIN_SEGMENT_MAX:
            try:
                if _uia_control_type_id(child) == _UIA_SPINNER_CONTROL_TYPE_ID:
                    bounds = _element_bounding_xyxy(child)
                    if bounds is not None:
                        out.append(
                            {
                                "name": str(_uia_current_bstr(child, _UIA_GET_CURRENT_NAME) or "").strip(),
                                "value": str(_uia_value_pattern_current(child) or "").strip(),
                                "bbox": [int(v) for v in bounds],
                            }
                        )
                else:
                    _walk(child, depth + 1)
            except Exception:
                pass
            nxt = ctypes.c_void_p()
            has_next = next_sib(walker, child, ctypes.byref(nxt)) == _S_OK and bool(nxt)
            _com_release(child)
            child = nxt if has_next else None
        _com_release(child)

    _walk(root, 1)
    return out


def _edit_value_at_impl(
    *,
    cursor_xy: tuple[int, int],
    value: str | None = None,
    focus: bool = False,
    segments: bool = False,
) -> dict[str, Any]:
    """Nearest Edit at/above ``cursor_xy``: optional focus + SetValue, then its name/value."""
    if os.name != "nt":
        return {}
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return {}
    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    current: ctypes.c_void_p | None = None
    try:
        from src.recorder.uia_probe.bring_into_view import _element_set_focus
        from src.recorder.uia_probe.com_core import (
            _create_uia_automation,
            _element_from_point,
        )

        automation = _create_uia_automation()
        if automation is None:
            return {}
        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
        walker_ptr = ctypes.c_void_p()
        if get_walker(automation, ctypes.byref(walker_ptr)) == _S_OK and walker_ptr:
            walker = walker_ptr
        current = _element_from_point(automation, int(cursor_xy[0]), int(cursor_xy[1]))
        for _ in range(_UIA_PARENT_WALK_COMBO):
            if current is None:
                break
            if _uia_control_type_id(current) == _UIA_EDIT_CONTROL_TYPE_ID:
                break
            parent = _uia_parent(walker, current) if walker is not None else None
            _com_release(current)
            current = parent
        if current is None or _uia_control_type_id(current) != _UIA_EDIT_CONTROL_TYPE_ID:
            return {}
        out: dict[str, Any] = {}
        if value is not None:
            if focus:
                _element_set_focus(current)
            out["set_ok"] = _uia_value_pattern_set(current, str(value))
        out["name"] = str(_uia_current_bstr(current, _UIA_GET_CURRENT_NAME) or "").strip()
        out["value"] = str(_uia_value_pattern_current(current) or "").strip()
        if segments and walker is not None:
            out["segments"] = _spin_segments(walker, current)
        return out
    except Exception:
        return {}
    finally:
        _com_release(current)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def edit_value_at(
    *,
    cursor_xy: tuple[int, int],
    value: str | None = None,
    focus: bool = False,
    segments: bool = False,
) -> dict[str, Any]:
    """``{name, value}`` of the Edit under ``cursor_xy``; sets ``value`` first when given (``set_ok``).

    ``segments`` adds the spinner fields (Chrome date/time parts) under it as
    ``[{name, value, bbox}]`` with screen ``bbox`` ``(x1, y1, x2, y2)``.
    """
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _edit_value_at_impl,
            cursor_xy=(int(cursor_xy[0]), int(cursor_xy[1])),
            value=value,
            focus=focus,
            segments=segments,
            timeout_s=2.5,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}
