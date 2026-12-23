"""Focused element snapshot and focus rect."""

from __future__ import annotations

import ctypes
import os
from typing import Any, Callable

from src.recorder.uia_thread import skip_if_caller_gave_up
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
from src.recorder.uia_probe._constants import (
    ScreenXyxy,
)
from src.recorder.uia_probe.labels import (
    control_type_token_from_id,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
    _element_automation_id,
    _element_label_parts,
)


def _point_inside_screen_xyxy(x: int, y: int, box: ScreenXyxy) -> bool:
    left, top, right, bottom = (int(v) for v in box)
    return left <= int(x) <= right and top <= int(y) <= bottom


def _foreground_hwnd() -> int | None:
    if os.name != "nt":
        return None
    hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    return hwnd or None


def _with_uia_focused_element(
    consume: Callable[[ctypes.c_void_p], Any],
) -> Any | None:
    """Run ``consume(focused_element)`` under a live GetFocusedElement COM session."""
    if os.name != "nt":
        return None

    from src.recorder.focus_point import _UIA_GET_FOCUSED_ELEMENT_INDEX

    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return None

    automation: ctypes.c_void_p | None = None
    element: ctypes.c_void_p | None = None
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
            return None
        automation = automation_ptr

        get_focused = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(automation, _UIA_GET_FOCUSED_ELEMENT_INDEX + 1)[
                _UIA_GET_FOCUSED_ELEMENT_INDEX
            ]
        )
        element_ptr = ctypes.c_void_p()
        hr = get_focused(automation, ctypes.byref(element_ptr))
        if hr != _S_OK or not element_ptr:
            return None
        element = element_ptr
        return consume(element)
    except Exception:
        return None
    finally:
        _com_release(element)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


@skip_if_caller_gave_up
def _uia_focused_element_snapshot_impl() -> dict[str, Any] | None:
    """Worker-thread GetFocusedElement payload (see ``uia_focused_element_snapshot``)."""

    def _read(element: ctypes.c_void_p) -> dict[str, Any] | None:
        bounds = _element_bounding_xyxy(element)
        if bounds is None:
            return None
        left, top, right, bottom = bounds
        width = int(right) - int(left)
        height = int(bottom) - int(top)
        if width <= 0 or height <= 0:
            return None
        out: dict[str, Any] = {
            "bbox": [int(left), int(top), width, height],
        }
        _label, name, value = _element_label_parts(element)
        name = str(name or "").strip()
        value = str(value or "").strip()
        if name:
            out["name"] = name
        if value:
            out["value"] = value
        control_type = control_type_token_from_id(_element_control_type(element))
        if control_type:
            out["control_type"] = control_type
        automation_id = str(_element_automation_id(element) or "").strip()
        if automation_id:
            out["automation_id"] = automation_id
        return out

    result = _with_uia_focused_element(_read)
    return result if isinstance(result, dict) else None


def uia_focused_element_snapshot() -> dict[str, Any] | None:
    """Post-settle GetFocusedElement payload for recording.

    Returns ``{"name", "value", "bbox", "control_type", "automation_id"}`` when
    the focused leaf has a usable screen box. ``bbox`` is screen xywh (same as
    press-time ``element_from_point``). Empty name/value/type/id fields are
    omitted. Returns ``None`` when UIA focus is unavailable. Marshals onto the
    UIA worker thread.
    """
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(_uia_focused_element_snapshot_impl, timeout_s=2.5)
    except Exception:
        return None
    return result if isinstance(result, dict) else None


def focused_element_focus_rect(
    payload: dict[str, Any] | None,
) -> tuple[int, int, int, int] | None:
    """Convert a focused-element ``bbox`` xywh into overlay ``focus_rect`` xyxy."""
    if not isinstance(payload, dict):
        return None
    raw = payload.get("bbox")
    if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
        return None
    try:
        x, y, w, h = (int(v) for v in raw[:4])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return (x, y, x + w, y + h)
