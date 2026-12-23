"""Focus, realize, and scroll a named UIA element into view."""

from __future__ import annotations

import ctypes
import os

from src.recorder.focus_point import (
    _S_OK,
    _com_release,
    _com_vtable,
)
from src.recorder.uia_probe._constants import (
    _UIA_SET_FOCUS,
    _UIA_FIND_ALL,
    _UIA_GET_CURRENT_PATTERN,
    _UIA_ARRAY_GET_LENGTH,
    _UIA_ARRAY_GET_ELEMENT,
    _UIA_NAME_PROPERTY_ID,
    _UIA_SCROLL_ITEM_PATTERN,
    _UIA_ITEM_CONTAINER_PATTERN,
    _UIA_VIRTUALIZED_ITEM_PATTERN,
    _UIA_SCROLL_ITEM_SCROLL_INTO_VIEW,
    _TREE_SCOPE_DESCENDANTS,
    RectXywh,
    _NAME_FINDALL_MAX_HITS,
)
from src.recorder.uia_probe.com_variant import (
    VARIANT,
    _variant_bstr,
    _sys_free_string,
)
from src.recorder.uia_probe.labels import (
    is_oversized_uia_rect,
    control_type_token_from_id,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
    _element_label_parts,
)
from src.recorder.uia_probe.com_core import (
    _coinitialize_uia,
    _create_uia_automation,
    _element_from_handle,
)
from src.recorder.uia_probe.conditions import (
    _create_control_type_condition,
    _create_name_condition,
    _create_and_condition,
)
from src.recorder.uia_probe.find_by_name import (
    uia_value_matches,
)


def _element_set_focus(element: ctypes.c_void_p) -> bool:
    """IUIAutomationElement::SetFocus. Returns True on S_OK."""
    try:
        set_focus = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(_com_vtable(element, _UIA_SET_FOCUS + 1)[_UIA_SET_FOCUS])
        return set_focus(element) == _S_OK
    except Exception:
        return False


def _element_realize(element: ctypes.c_void_p) -> bool:
    """VirtualizedItemPattern.Realize when available. Returns True on S_OK."""
    pattern: ctypes.c_void_p | None = None
    try:
        getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[
                _UIA_GET_CURRENT_PATTERN
            ]
        )
        pattern_ptr = ctypes.c_void_p()
        hr = getter(
            element, int(_UIA_VIRTUALIZED_ITEM_PATTERN), ctypes.byref(pattern_ptr)
        )
        if hr != _S_OK or not pattern_ptr:
            return False
        pattern = pattern_ptr
        realize = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(_com_vtable(pattern, 4)[3])
        return realize(pattern) == _S_OK
    except Exception:
        return False
    finally:
        _com_release(pattern)


def _item_container_find_by_name(
    container: ctypes.c_void_p, name: str
) -> ctypes.c_void_p | None:
    """ItemContainerPattern.FindItemByProperty(NULL, Name, name)."""
    target = str(name or "").strip()
    if not target:
        return None
    pattern: ctypes.c_void_p | None = None
    try:
        getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(container, _UIA_GET_CURRENT_PATTERN + 1)[
                _UIA_GET_CURRENT_PATTERN
            ]
        )
        pattern_ptr = ctypes.c_void_p()
        hr = getter(
            container, int(_UIA_ITEM_CONTAINER_PATTERN), ctypes.byref(pattern_ptr)
        )
        if hr != _S_OK or not pattern_ptr:
            return None
        pattern = pattern_ptr
        find_item = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            VARIANT,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(pattern, 4)[3])
        var, bstr = _variant_bstr(target)
        found_ptr = ctypes.c_void_p()
        try:
            hr = find_item(
                pattern,
                None,
                _UIA_NAME_PROPERTY_ID,
                var,
                ctypes.byref(found_ptr),
            )
        finally:
            _sys_free_string(bstr)
        if hr != _S_OK or not found_ptr:
            return None
        return found_ptr
    except Exception:
        return None
    finally:
        _com_release(pattern)


def _element_scroll_into_view(element: ctypes.c_void_p) -> bool:
    """ScrollItemPattern.ScrollIntoView when available. Returns True on S_OK."""
    pattern: ctypes.c_void_p | None = None
    try:
        getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[
                _UIA_GET_CURRENT_PATTERN
            ]
        )
        pattern_ptr = ctypes.c_void_p()
        hr = getter(
            element, int(_UIA_SCROLL_ITEM_PATTERN), ctypes.byref(pattern_ptr)
        )
        if hr != _S_OK or not pattern_ptr:
            return False
        pattern = pattern_ptr
        scroll_into_view = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(
            _com_vtable(pattern, _UIA_SCROLL_ITEM_SCROLL_INTO_VIEW + 1)[
                _UIA_SCROLL_ITEM_SCROLL_INTO_VIEW
            ]
        )
        return scroll_into_view(pattern) == _S_OK
    except Exception:
        return False
    finally:
        _com_release(pattern)


def _positive_xywh_from_element(
    element: ctypes.c_void_p,
    window_xywh: RectXywh | None,
) -> RectXywh | None:
    """Return usable screen xywh, or None when missing/zero/oversized."""
    bounds = _element_bounding_xyxy(element)
    if bounds is None:
        return None
    x1, y1, x2, y2 = (int(v) for v in bounds)
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    xywh = (x1, y1, w, h)
    if window_xywh is not None and is_oversized_uia_rect(xywh, window_xywh):
        return None
    return xywh


def _bring_uia_named_element_into_view_impl(
    hwnd: int,
    name: str,
    value: str,
    control_type_id: int | None,
) -> tuple[RectXywh, str, str, str] | None:
    """Worker-thread: Name FindAll (keep zero-size), scroll/focus, refreshed bbox."""
    target = str(name or "").strip()
    if not int(hwnd or 0) or not target:
        return None

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return None

    automation: ctypes.c_void_p | None = None
    root: ctypes.c_void_p | None = None
    type_cond: ctypes.c_void_p | None = None
    name_cond: ctypes.c_void_p | None = None
    and_cond: ctypes.c_void_p | None = None
    query_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    held: list[ctypes.c_void_p] = []
    chosen: ctypes.c_void_p | None = None
    try:
        automation = _create_uia_automation()
        if automation is None:
            return None
        root = _element_from_handle(automation, int(hwnd))
        if root is None:
            return None
        name_cond = _create_name_condition(automation, target)
        if name_cond is None:
            return None
        query_cond = name_cond
        if control_type_id is not None and int(control_type_id) > 0:
            type_cond = _create_control_type_condition(
                automation, int(control_type_id)
            )
            if type_cond is None:
                return None
            and_cond = _create_and_condition(automation, type_cond, name_cond)
            if and_cond is None:
                return None
            query_cond = and_cond

        root_bounds = _element_bounding_xyxy(root)
        window_xywh: RectXywh | None = None
        if root_bounds is not None:
            rx1, ry1, rx2, ry2 = (int(v) for v in root_bounds)
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw > 0 and rh > 0:
                window_xywh = (rx1, ry1, rw, rh)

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
            query_cond,
            ctypes.byref(found_ptr),
        )
        if hr != _S_OK or not found_ptr:
            return None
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
            return None

        # (element, live_name, live_value, ct_token) — zero-size / missing
        # bounds stay eligible; only positive oversized rects are skipped.
        candidates: list[tuple[ctypes.c_void_p, str, str, str]] = []
        hit_count = min(int(length.value), _NAME_FINDALL_MAX_HITS)
        for index in range(hit_count):
            elem_ptr = ctypes.c_void_p()
            if get_element(found, index, ctypes.byref(elem_ptr)) != _S_OK or not elem_ptr:
                continue
            element = elem_ptr
            held.append(element)
            # Keep missing/zero-size bounds for ScrollIntoView. Drop only when
            # UIA reports a positive rect that is oversized vs the window.
            positive = _positive_xywh_from_element(element, window_xywh)
            if positive is None and _element_bounding_xyxy(element) is not None:
                continue
            _label, live_name, live_value = _element_label_parts(element)
            ct = control_type_token_from_id(
                _element_control_type(element, cached=False)
            )
            candidates.append(
                (
                    element,
                    str(live_name or ""),
                    str(live_value or ""),
                    str(ct or ""),
                )
            )

        target_value = str(value or "").strip()
        if target_value:
            matched = [
                item
                for item in candidates
                if uia_value_matches(target_value, item[2])
            ]
        else:
            matched = list(candidates)
        if len(matched) != 1:
            return None

        chosen_elem, _n0, _v0, _ct0 = matched[0]
        chosen = chosen_elem
        # Drop ownership of chosen from held so finally does not double-release
        # before we finish scroll/focus; remaining held are released in finally.
        held = [el for el in held if el is not chosen_elem]

        if not _element_scroll_into_view(chosen):
            _element_set_focus(chosen)

        refreshed = _positive_xywh_from_element(chosen, window_xywh)
        if refreshed is None:
            return None
        _label, live_name, live_value = _element_label_parts(chosen)
        ct = control_type_token_from_id(
            _element_control_type(chosen, cached=False)
        )
        return (
            refreshed,
            str(live_name or ""),
            str(live_value or ""),
            str(ct or ""),
        )
    except Exception:
        return None
    finally:
        for el in held:
            if el is not chosen:
                _com_release(el)
        _com_release(chosen)
        _com_release(found)
        _com_release(and_cond)
        _com_release(name_cond)
        _com_release(type_cond)
        _com_release(root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def bring_uia_named_element_into_view(
    hwnd: int,
    name: str,
    *,
    value: str = "",
    control_type_id: int | None = None,
    timeout_s: float = 2.5,
) -> tuple[RectXywh, str, str, str] | None:
    """FindAll by Name, keep zero-size hits, ScrollIntoView/SetFocus, refresh bbox.

    Recovery-only path for off-scroll-view leaves. COM FindAll is Name (+ optional
    ControlType); Value is a post-filter requiring a unique strip match when set.
    Zero-size / missing bounds are kept until after scroll/focus; the return
    requires a refreshed positive, non-oversized ``xywh``.

    Returns ``(screen_xywh, live_name, live_value, control_type_token)`` or ``None``.
    """
    if os.name != "nt" or not int(hwnd or 0) or not str(name or "").strip():
        return None
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _bring_uia_named_element_into_view_impl,
            int(hwnd),
            str(name),
            str(value or ""),
            int(control_type_id) if control_type_id is not None else None,
            timeout_s=float(timeout_s),
        )
    except Exception:
        return None
    if (
        isinstance(result, tuple)
        and len(result) == 4
        and isinstance(result[0], tuple)
        and len(result[0]) == 4
    ):
        return result  # type: ignore[return-value]
    return None
