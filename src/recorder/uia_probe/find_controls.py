"""Find scrollbar thumbs, combo boxes, and edits."""

from __future__ import annotations

import ctypes
import os

from src.recorder.focus_point import (
    _S_OK,
    _com_release,
    _com_vtable,
)
from src.recorder.uia_probe._constants import (
    _UIA_FIND_ALL,
    _UIA_ARRAY_GET_LENGTH,
    _UIA_ARRAY_GET_ELEMENT,
    _UIA_COMBOBOX_CONTROL_TYPE_ID,
    _UIA_EDIT_CONTROL_TYPE_ID,
    _UIA_THUMB_CONTROL_TYPE_ID,
    _TREE_SCOPE_DESCENDANTS,
    RectXywh,
    ScreenXyxy,
)
from src.recorder.uia_probe.labels import (
    _THUMB_FINDALL_MAX_HITS,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_label_parts,
)
from src.recorder.uia_probe.com_core import (
    _coinitialize_uia,
    _create_uia_automation,
    _element_from_handle,
)
from src.recorder.uia_probe.conditions import (
    _create_control_type_condition,
)
from src.recorder.uia_probe.scrollbar_rects import (
    match_scrollbar_thumb_center,
)


def _find_uia_scrollbar_thumb_rects_impl(hwnd: int) -> list[ScreenXyxy]:
    """Worker-thread FindAll: ControlType=Thumb under ``hwnd``."""
    if not int(hwnd or 0):
        return []

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return []

    automation: ctypes.c_void_p | None = None
    root: ctypes.c_void_p | None = None
    type_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    out: list[ScreenXyxy] = []
    try:
        automation = _create_uia_automation()
        if automation is None:
            return []
        root = _element_from_handle(automation, int(hwnd))
        if root is None:
            return []
        type_cond = _create_control_type_condition(
            automation, _UIA_THUMB_CONTROL_TYPE_ID
        )
        if type_cond is None:
            return []

        find_all = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(root, _UIA_FIND_ALL + 1)[_UIA_FIND_ALL])
        found_ptr = ctypes.c_void_p()
        hr = find_all(
            root,
            _TREE_SCOPE_DESCENDANTS,
            type_cond,
            ctypes.byref(found_ptr),
        )
        if hr != _S_OK or not found_ptr:
            return []
        found = found_ptr
        get_length = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(found, _UIA_ARRAY_GET_LENGTH + 1)[_UIA_ARRAY_GET_LENGTH])
        get_element = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(found, _UIA_ARRAY_GET_ELEMENT + 1)[_UIA_ARRAY_GET_ELEMENT])
        length = ctypes.c_int(0)
        if get_length(found, ctypes.byref(length)) != _S_OK:
            return []
        hit_count = min(int(length.value), _THUMB_FINDALL_MAX_HITS)
        for index in range(hit_count):
            elem_ptr = ctypes.c_void_p()
            if get_element(found, index, ctypes.byref(elem_ptr)) != _S_OK or not elem_ptr:
                continue
            element = elem_ptr
            try:
                bounds = _element_bounding_xyxy(element)
                if bounds is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in bounds)
                if x2 <= x1 or y2 <= y1:
                    continue
                out.append((x1, y1, x2, y2))
            finally:
                _com_release(element)
        return out
    except Exception:
        return []
    finally:
        _com_release(found)
        _com_release(type_cond)
        _com_release(root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def find_uia_scrollbar_thumb_center(
    hwnd: int,
    scrollbar_xywh: RectXywh,
    *,
    timeout_s: float = 2.5,
) -> tuple[int, int] | None:
    """Return the live Thumb center for ``scrollbar_xywh`` under ``hwnd``.

    Finds ControlType=Thumb descendants and picks the one aligned with the
    scrollbar track (any Thumb inside a known bar — no name/AutomationId gate).
    Marshals onto the UIA worker thread. Returns ``None`` when no thumb matches.
    """
    sx, sy, sw, sh = (int(v) for v in scrollbar_xywh[:4])
    if os.name != "nt" or not int(hwnd or 0) or sw <= 0 or sh <= 0:
        return None
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _find_uia_scrollbar_thumb_rects_impl,
            int(hwnd),
            timeout_s=float(timeout_s),
        )
    except Exception:
        return None
    if not isinstance(result, list):
        return None
    thumbs: list[ScreenXyxy] = []
    for item in result:
        if (
            isinstance(item, tuple)
            and len(item) == 4
            and all(isinstance(v, (int, float)) for v in item)
        ):
            thumbs.append((int(item[0]), int(item[1]), int(item[2]), int(item[3])))
    return match_scrollbar_thumb_center((sx, sy, sw, sh), thumbs)


_COMBO_FINDALL_MAX_HITS = 64


def _find_uia_combo_boxes_impl(
    hwnd: int,
    control_type_id: int = _UIA_COMBOBOX_CONTROL_TYPE_ID,
) -> list[tuple[RectXywh, str, str]]:
    """Worker-thread FindAll: ControlType=``control_type_id`` (ComboBox) under ``hwnd``."""
    if not int(hwnd or 0):
        return []

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return []

    automation: ctypes.c_void_p | None = None
    root: ctypes.c_void_p | None = None
    type_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    out: list[tuple[RectXywh, str, str]] = []
    try:
        automation = _create_uia_automation()
        if automation is None:
            return []
        root = _element_from_handle(automation, int(hwnd))
        if root is None:
            return []
        type_cond = _create_control_type_condition(automation, int(control_type_id))
        if type_cond is None:
            return []
        find_all = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(root, _UIA_FIND_ALL + 1)[_UIA_FIND_ALL])
        found_ptr = ctypes.c_void_p()
        hr = find_all(root, _TREE_SCOPE_DESCENDANTS, type_cond, ctypes.byref(found_ptr))
        if hr != _S_OK or not found_ptr:
            return []
        found = found_ptr
        get_length = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(found, _UIA_ARRAY_GET_LENGTH + 1)[_UIA_ARRAY_GET_LENGTH])
        get_element = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(found, _UIA_ARRAY_GET_ELEMENT + 1)[_UIA_ARRAY_GET_ELEMENT])
        length = ctypes.c_int(0)
        if get_length(found, ctypes.byref(length)) != _S_OK:
            return []
        for index in range(min(int(length.value), _COMBO_FINDALL_MAX_HITS)):
            elem_ptr = ctypes.c_void_p()
            if get_element(found, index, ctypes.byref(elem_ptr)) != _S_OK or not elem_ptr:
                continue
            element = elem_ptr
            try:
                bounds = _element_bounding_xyxy(element)
                if bounds is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in bounds)
                if x2 <= x1 or y2 <= y1:
                    continue
                _label, live_name, live_value = _element_label_parts(element)
                out.append(
                    ((x1, y1, x2 - x1, y2 - y1), str(live_name or ""), str(live_value or ""))
                )
            finally:
                _com_release(element)
        return out
    except Exception:
        return []
    finally:
        _com_release(found)
        _com_release(type_cond)
        _com_release(root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def find_uia_combo_boxes(
    hwnd: int,
    *,
    timeout_s: float = 2.5,
) -> list[tuple[RectXywh, str, str]]:
    """``[(screen_xywh, live_name, live_value), ...]`` for ComboBoxes under ``hwnd``."""
    if os.name != "nt" or not int(hwnd or 0):
        return []
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(_find_uia_combo_boxes_impl, int(hwnd), timeout_s=float(timeout_s))
    except Exception:
        return []
    return result if isinstance(result, list) else []


def find_uia_edits(
    hwnd: int,
    *,
    timeout_s: float = 2.5,
) -> list[tuple[RectXywh, str, str]]:
    """``[(screen_xywh, live_name, live_value), ...]`` for Edits under ``hwnd``."""
    if os.name != "nt" or not int(hwnd or 0):
        return []
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _find_uia_combo_boxes_impl,
            int(hwnd),
            _UIA_EDIT_CONTROL_TYPE_ID,
            timeout_s=float(timeout_s),
        )
    except Exception:
        return []
    return result if isinstance(result, list) else []
