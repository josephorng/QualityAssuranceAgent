"""OCR clip field rects and image-local input/scrollbar boxes."""

from __future__ import annotations

import ctypes
import os
from typing import Callable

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
    DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    _UIA_ELEMENT_FROM_HANDLE,
    _UIA_FIND_ALL,
    _UIA_ARRAY_GET_LENGTH,
    _UIA_ARRAY_GET_ELEMENT,
    _OCR_CLIP_FIELD_CONTROL_TYPE_IDS,
    _TREE_SCOPE_DESCENDANTS,
    RectXywh,
    ScreenXyxy,
    LabeledRectXywh,
    UiaScreenEnumerator,
    UiaCombinedScreenEnumerator,
)
from src.recorder.uia_probe.labels import (
    is_oversized_uia_rect,
)
from src.recorder.uia_probe.rect_filters import (
    filter_uia_input_rects,
    filter_uia_scrollbar_rects,
    filter_uia_labeled_text_rects,
    _window_screen_xywh,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
)
from src.recorder.uia_probe.conditions import (
    _create_control_type_condition,
    _fold_or_conditions,
)
from src.recorder.uia_probe.scrollbar_rects import (
    _xyxy_area,
)
from src.recorder.uia_probe.enumeration import (
    enumerate_edit_document_scrollbar_screen,
)
from src.recorder.uia_probe.focused import (
    _point_inside_screen_xyxy,
    _foreground_hwnd,
    _with_uia_focused_element,
)


@skip_if_caller_gave_up
def _focused_ocr_clip_field_screen_xyxy_impl() -> ScreenXyxy | None:
    """Worker-thread focused Edit/Document/ComboBox/Pane bounds."""

    def _read(element: ctypes.c_void_p) -> ScreenXyxy | None:
        control_type = _element_control_type(element)
        if control_type not in _OCR_CLIP_FIELD_CONTROL_TYPE_IDS:
            return None
        return _element_bounding_xyxy(element)

    result = _with_uia_focused_element(_read)
    if (
        isinstance(result, tuple)
        and len(result) == 4
        and all(isinstance(v, int) for v in result)
    ):
        return result  # type: ignore[return-value]
    return None


def _focused_ocr_clip_field_screen_xyxy() -> ScreenXyxy | None:
    """Focused UIA Edit/Document/ComboBox/Pane bounds when control type matches."""
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(_focused_ocr_clip_field_screen_xyxy_impl, timeout_s=2.5)
    except Exception:
        return None
    if (
        isinstance(result, tuple)
        and len(result) == 4
        and all(isinstance(v, int) for v in result)
    ):
        return result  # type: ignore[return-value]
    return None


@skip_if_caller_gave_up
def _enumerate_ocr_clip_field_screen_xyxy_impl(hwnd: int) -> list[ScreenXyxy]:
    """Worker-thread FindAll Edit|Document|ComboBox|Pane under ``hwnd``."""
    if os.name != "nt" or not hwnd:
        return []
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return []

    automation: ctypes.c_void_p | None = None
    root: ctypes.c_void_p | None = None
    leaf_conds: list[ctypes.c_void_p] = []
    or_nodes: list[ctypes.c_void_p] = []
    found: ctypes.c_void_p | None = None
    boxes: list[ScreenXyxy] = []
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
            return []
        automation = automation_ptr

        element_from_handle = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(automation, _UIA_ELEMENT_FROM_HANDLE + 1)[_UIA_ELEMENT_FROM_HANDLE])
        root_ptr = ctypes.c_void_p()
        hr = element_from_handle(
            automation,
            ctypes.c_void_p(int(hwnd)),
            ctypes.byref(root_ptr),
        )
        if hr != _S_OK or not root_ptr:
            return []
        root = root_ptr

        for type_id in _OCR_CLIP_FIELD_CONTROL_TYPE_IDS:
            cond = _create_control_type_condition(automation, type_id)
            if cond is None:
                return []
            leaf_conds.append(cond)

        or_cond, or_nodes = _fold_or_conditions(automation, leaf_conds)
        if or_cond is None:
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
            or_cond,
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
        for index in range(int(length.value)):
            child = ctypes.c_void_p()
            if get_element(found, index, ctypes.byref(child)) != _S_OK or not child:
                continue
            try:
                box = _element_bounding_xyxy(child)
                if box is not None:
                    boxes.append(box)
            finally:
                _com_release(child)
        return boxes
    except Exception:
        return []
    finally:
        _com_release(found)
        for node in reversed(or_nodes):
            _com_release(node)
        for cond in leaf_conds:
            _com_release(cond)
        _com_release(root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def enumerate_ocr_clip_field_screen_xyxy(hwnd: int) -> list[ScreenXyxy]:
    """FindAll Edit|Document|ComboBox|Pane under ``hwnd`` (screen xyxy).

    Marshals onto the UIA worker thread.
    """
    if os.name != "nt" or not hwnd:
        return []
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _enumerate_ocr_clip_field_screen_xyxy_impl,
            int(hwnd),
            timeout_s=2.5,
        )
    except Exception:
        return []
    if isinstance(result, list):
        return result
    return []


def select_uia_field_clip_containing_point(
    caret_xy: tuple[int, int],
    *,
    root_hwnd: int | None = None,
    max_area_frac: float = DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    enumerate_fn: Callable[[int], list[ScreenXyxy]] | None = None,
    focused_rect_fn: Callable[[], ScreenXyxy | None] | None = None,
    window_screen_xywh: RectXywh | None = None,
    allow_enumerate: bool = True,
) -> ScreenXyxy | None:
    """Smallest Edit/Document/ComboBox/Pane containing ``caret_xy``; skip window-sized.

    ``allow_enumerate=False`` never walks the window: live recording must not
    hold the shared UIA worker for seconds on a slow provider.

    Used to expand a caret-thin ``focus_rect`` into an OCR clip without replacing
    the caret for typing-point / debug overlays. Huge Documents (e.g. an Excel
    sheet) are rejected via ``max_area_frac`` against the root window.
    """
    if os.name != "nt":
        return None
    x, y = int(caret_xy[0]), int(caret_xy[1])
    hwnd = int(root_hwnd) if root_hwnd else (_foreground_hwnd() or 0)
    if not hwnd:
        return None
    window = window_screen_xywh or _window_screen_xywh(hwnd)
    if window is None:
        return None

    _wx, _wy, ww, wh = (int(v) for v in window)
    window_xywh = (0, 0, ww, wh)  # area compare is size-only via is_oversized

    def _containing(boxes: list[ScreenXyxy]) -> list[ScreenXyxy]:
        found: list[ScreenXyxy] = []
        seen: set[ScreenXyxy] = set()
        for box in boxes:
            left, top, right, bottom = (int(v) for v in box)
            if right <= left or bottom <= top:
                continue
            key = (left, top, right, bottom)
            if key in seen:
                continue
            seen.add(key)
            if not _point_inside_screen_xyxy(x, y, key):
                continue
            # Compare field area to window area (position ignored).
            field_xywh = (0, 0, right - left, bottom - top)
            if is_oversized_uia_rect(
                field_xywh, window_xywh, max_area_frac=max_area_frac
            ):
                continue
            found.append(key)
        return found

    # The focused field is one cheap UIA read. Walking the whole window with
    # FindAll held the shared UIA worker for 6-37 s on a WinForms form (it is
    # one blocking COM call), so it only runs when the focused field does not
    # contain the caret.
    focused_fn = focused_rect_fn or _focused_ocr_clip_field_screen_xyxy
    try:
        focused = focused_fn()
    except Exception:
        focused = None
    focused_boxes: list[ScreenXyxy] = [focused] if focused is not None else []
    containing = _containing(focused_boxes)
    if containing:
        return min(containing, key=_xyxy_area)
    if not allow_enumerate:
        return None

    enumerator = enumerate_fn or enumerate_ocr_clip_field_screen_xyxy
    try:
        candidates = list(enumerator(hwnd) or [])
    except Exception:
        candidates = []
    containing = _containing(candidates + focused_boxes)
    if not containing:
        return None
    return min(containing, key=_xyxy_area)


def sample_uia_ocr_clip_rect(
    *,
    caret_xy: tuple[int, int] | None,
    focus_rect: tuple[int, int, int, int] | None,
    caret_thin_max_px: int = 8,
    select_fn: Callable[..., ScreenXyxy | None] | None = None,
    allow_enumerate: bool = True,
) -> tuple[int, int, int, int] | None:
    """When ``focus_rect`` is caret-thin, return a UIA field clip in screen LTRB.

    Wide focus rects already work as OCR clips; sampling is skipped for those.
    ``allow_enumerate=False`` limits the lookup to the focused field.
    """
    if caret_xy is None or focus_rect is None:
        return None
    left, top, right, bottom = (int(v) for v in focus_rect)
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    if min(right - left, bottom - top) > int(caret_thin_max_px):
        return None
    selector = select_fn or select_uia_field_clip_containing_point
    extra = {} if allow_enumerate else {"allow_enumerate": False}
    try:
        return selector((int(caret_xy[0]), int(caret_xy[1])), **extra)
    except Exception:
        return None


def list_uia_input_and_scrollbar_boxes_image_local(
    hwnd: int,
    *,
    monitor_offset: tuple[int, int],
    image_w: int,
    image_h: int,
    ocr_roi: RectXywh | None = None,
    ocr_roi_pad: int = 0,
    max_area_frac: float = DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    enumerate_fn: UiaCombinedScreenEnumerator | None = None,
    window_screen_xywh: RectXywh | None = None,
) -> tuple[list[RectXywh], list[RectXywh], list[LabeledRectXywh]]:
    """Live input + scrollbar + labeled text boxes in image-local xywh (one FindAll)."""
    window = window_screen_xywh or _window_screen_xywh(int(hwnd))
    if window is None:
        return [], [], []
    enumerator = enumerate_fn or enumerate_edit_document_scrollbar_screen
    try:
        enumerated = enumerator(int(hwnd))
    except Exception:
        return [], [], []
    if len(enumerated) >= 4:
        input_screen, scrollbar_screen, labeled_screen, input_labels = enumerated[:4]
    else:
        input_screen, scrollbar_screen, labeled_screen = enumerated[:3]
        input_labels = []
    del input_labels  # prefer-replace path keeps bare boxes; labels via snapshot
    filter_kwargs = dict(
        window_screen_xywh=window,
        monitor_offset=monitor_offset,
        image_w=image_w,
        image_h=image_h,
        ocr_roi=ocr_roi,
        ocr_roi_pad=ocr_roi_pad,
        max_area_frac=max_area_frac,
    )
    return (
        filter_uia_input_rects(
            input_screen or [],
            drop_container_inputs=True,
            **filter_kwargs,
        ),
        filter_uia_scrollbar_rects(scrollbar_screen or [], **filter_kwargs),
        filter_uia_labeled_text_rects(labeled_screen or [], **filter_kwargs),
    )


def list_uia_input_boxes_image_local(
    hwnd: int,
    *,
    monitor_offset: tuple[int, int],
    image_w: int,
    image_h: int,
    ocr_roi: RectXywh | None = None,
    ocr_roi_pad: int = 0,
    max_area_frac: float = DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    enumerate_fn: UiaScreenEnumerator | None = None,
    window_screen_xywh: RectXywh | None = None,
) -> list[RectXywh]:
    """Live Edit/Document/ComboBox/Pane boxes in image-local xywh for one monitor capture."""
    window = window_screen_xywh or _window_screen_xywh(int(hwnd))
    if window is None:
        return []
    if enumerate_fn is not None:
        try:
            screen_boxes = enumerate_fn(int(hwnd))
        except Exception:
            return []
        if not screen_boxes:
            return []
        return filter_uia_input_rects(
            screen_boxes,
            window_screen_xywh=window,
            monitor_offset=monitor_offset,
            image_w=image_w,
            image_h=image_h,
            ocr_roi=ocr_roi,
            ocr_roi_pad=ocr_roi_pad,
            max_area_frac=max_area_frac,
            drop_container_inputs=True,
        )
    inputs, _scrollbars, _labeled = list_uia_input_and_scrollbar_boxes_image_local(
        int(hwnd),
        monitor_offset=monitor_offset,
        image_w=image_w,
        image_h=image_h,
        ocr_roi=ocr_roi,
        ocr_roi_pad=ocr_roi_pad,
        max_area_frac=max_area_frac,
        window_screen_xywh=window,
    )
    return inputs
