"""Enumerate UIA elements under a root (budgeted walk or legacy FindAll)."""

from __future__ import annotations

import ctypes
import os
import time

from src.recorder.focus_point import (
    _S_OK,
    _com_release,
    _com_vtable,
)
from src.recorder.uia_probe._constants import (
    _UIA_GET_CONTROL_VIEW_WALKER,
    _UIA_GET_RAW_VIEW_WALKER,
    _UIA_FIND_ALL_BUILD_CACHE,
    _UIA_TREE_WALKER_GET_FIRST_CHILD_ELEMENT,
    _UIA_TREE_WALKER_GET_NEXT_SIBLING_ELEMENT,
    _UIA_ARRAY_GET_LENGTH,
    _UIA_ARRAY_GET_ELEMENT,
    _UIA_BUTTON_CONTROL_TYPE_ID,
    _UIA_THUMB_CONTROL_TYPE_ID,
    _UIA_SCROLLBAR_CONTROL_TYPE_ID,
    _UIA_INPUT_CONTROL_TYPE_IDS,
    _TREE_SCOPE_DESCENDANTS,
    _LABELED_TEXT_CONTROL_TYPES,
    ScreenXyxy,
    LabeledScreenXyxy,
)
from src.recorder.uia_probe._types import (
    WalkBudgets,
)
from src.recorder.uia_probe.efp_payload import (
    is_uia_scrollbar_thumb_part,
    is_uia_scrollbar_line_button_part,
)
from src.recorder.uia_probe.labels import (
    compose_uia_input_landmark_label,
    control_type_token_from_id,
)
from src.recorder.uia_probe.rect_filters import (
    _window_screen_xywh,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
    _element_automation_id,
    _element_current_name,
    _element_label,
)
from src.recorder.uia_probe.timing import (
    _note_findall_timing,
)
from src.recorder.uia_probe.com_core import (
    _coinitialize_uia,
    _create_uia_automation,
    _element_from_handle,
)
from src.recorder.uia_probe.conditions import (
    _create_control_type_condition,
    _fold_or_conditions,
    _create_findall_cache_request,
)
from src.recorder.uia_probe.scrollbar_rects import (
    _xyxy_intersection_area,
    compose_scrollbar_screen_rects,
)
from src.recorder.uia_probe.walk import (
    _use_legacy_findall,
    run_budgeted_priority_walk,
)


def _enumerate_match_type_ids() -> frozenset[int]:
    return frozenset(
        (
            *_UIA_INPUT_CONTROL_TYPE_IDS,
            _UIA_SCROLLBAR_CONTROL_TYPE_ID,
            _UIA_THUMB_CONTROL_TYPE_ID,
            *_LABELED_TEXT_CONTROL_TYPES,
        )
    )


def _get_control_view_walker(
    automation: ctypes.c_void_p,
) -> ctypes.c_void_p | None:
    get_walker = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_GET_CONTROL_VIEW_WALKER + 1)[
            _UIA_GET_CONTROL_VIEW_WALKER
        ]
    )
    walker_ptr = ctypes.c_void_p()
    hr = get_walker(automation, ctypes.byref(walker_ptr))
    if hr != _S_OK or not walker_ptr:
        return None
    return walker_ptr


def _get_raw_view_walker(
    automation: ctypes.c_void_p,
) -> ctypes.c_void_p | None:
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
    if hr != _S_OK or not walker_ptr:
        return None
    return walker_ptr


def _walker_first_child(
    walker: ctypes.c_void_p, element: ctypes.c_void_p
) -> ctypes.c_void_p | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(walker, _UIA_TREE_WALKER_GET_FIRST_CHILD_ELEMENT + 1)[
            _UIA_TREE_WALKER_GET_FIRST_CHILD_ELEMENT
        ]
    )
    child = ctypes.c_void_p()
    hr = getter(walker, element, ctypes.byref(child))
    if hr != _S_OK or not child:
        return None
    return child


def _walker_next_sibling(
    walker: ctypes.c_void_p, element: ctypes.c_void_p
) -> ctypes.c_void_p | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(walker, _UIA_TREE_WALKER_GET_NEXT_SIBLING_ELEMENT + 1)[
            _UIA_TREE_WALKER_GET_NEXT_SIBLING_ELEMENT
        ]
    )
    sibling = ctypes.c_void_p()
    hr = getter(walker, element, ctypes.byref(sibling))
    if hr != _S_OK or not sibling:
        return None
    return sibling


def _walker_children(
    walker: ctypes.c_void_p, element: ctypes.c_void_p
) -> list[ctypes.c_void_p]:
    kids: list[ctypes.c_void_p] = []
    child = _walker_first_child(walker, element)
    while child is not None:
        kids.append(child)
        child = _walker_next_sibling(walker, child)
    return kids


def _clip_xyxy_for_root(
    root: ctypes.c_void_p,
    hwnd: int,
) -> ScreenXyxy:
    box = _element_bounding_xyxy(root, cached=False)
    if box is not None:
        return box
    window = _window_screen_xywh(int(hwnd))
    if window is not None:
        left, top, width, height = window
        return (int(left), int(top), int(left + width), int(top + height))
    return (0, 0, 1, 1)


def _classify_enumerated_element(
    element: ctypes.c_void_p,
    box: ScreenXyxy,
    control_type: int | None,
    *,
    cached: bool,
    inputs: list[ScreenXyxy],
    input_labels: list[str],
    scrollbars: list[ScreenXyxy],
    scrollbar_thumbs: list[ScreenXyxy],
    scrollbar_line_buttons: list[tuple[ScreenXyxy, str]],
    labeled: list[LabeledScreenXyxy],
) -> bool:
    """Append element into enumerate buckets. Returns True when it counted as a hit."""
    if control_type is None or box is None:
        return False
    automation_id = ""
    part_name = ""
    if control_type in (
        _UIA_THUMB_CONTROL_TYPE_ID,
        _UIA_BUTTON_CONTROL_TYPE_ID,
    ):
        automation_id = _element_automation_id(element, cached=cached)
        if not automation_id:
            automation_id = _element_automation_id(element, cached=False)
        part_name = _element_current_name(element, cached=cached)
        if not part_name:
            part_name = _element_current_name(element, cached=False)
    if control_type == _UIA_SCROLLBAR_CONTROL_TYPE_ID:
        scrollbars.append(box)
        return True
    if control_type == _UIA_THUMB_CONTROL_TYPE_ID and (
        is_uia_scrollbar_thumb_part(
            automation_id=automation_id,
            name=part_name,
        )
    ):
        scrollbar_thumbs.append(box)
        return True
    if control_type == _UIA_BUTTON_CONTROL_TYPE_ID and (
        is_uia_scrollbar_line_button_part(
            automation_id=automation_id,
            name=part_name,
        )
    ):
        scrollbar_line_buttons.append(
            (
                box,
                part_name or _element_label(element, cached_name=cached),
            )
        )
        return True
    if control_type in _UIA_INPUT_CONTROL_TYPE_IDS:
        name = _element_current_name(element, cached=cached)
        if not name:
            name = _element_current_name(element, cached=False)
        auto_id = _element_automation_id(element, cached=cached)
        if not auto_id:
            auto_id = _element_automation_id(element, cached=False)
        inputs.append(box)
        input_labels.append(compose_uia_input_landmark_label(name, auto_id))
        return True
    if control_type in _LABELED_TEXT_CONTROL_TYPES:
        label = _element_label(element, cached_name=cached)
        if label:
            labeled.append(
                (box, label, control_type_token_from_id(control_type))
            )
            return True
        return False
    return False


def _finalize_enumerate_lists(
    inputs: list[ScreenXyxy],
    input_labels: list[str],
    scrollbars: list[ScreenXyxy],
    scrollbar_thumbs: list[ScreenXyxy],
    scrollbar_line_buttons: list[tuple[ScreenXyxy, str]],
    labeled: list[LabeledScreenXyxy],
) -> tuple[list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]]:
    composed, used_line_buttons = compose_scrollbar_screen_rects(
        scrollbars,
        scrollbar_thumbs,
        [box for box, _label in scrollbar_line_buttons],
    )
    for index, (box, label) in enumerate(scrollbar_line_buttons):
        if index in used_line_buttons or not label:
            continue
        labeled.append((box, label, "button"))
    return inputs, composed, labeled, input_labels


def _enumerate_via_budgeted_walk(
    *,
    hwnd: int,
    root: ctypes.c_void_p,
    automation: ctypes.c_void_p,
    cursor_xy: tuple[int, int] | None,
    budgets: WalkBudgets | None,
    clip_xyxy: ScreenXyxy | None = None,
) -> tuple[list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]]:
    empty: tuple[
        list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]
    ] = ([], [], [], [])
    match_types = _enumerate_match_type_ids()
    walker = _get_control_view_walker(automation)
    if walker is None:
        return empty
    inputs: list[ScreenXyxy] = []
    input_labels: list[str] = []
    scrollbars: list[ScreenXyxy] = []
    scrollbar_thumbs: list[ScreenXyxy] = []
    scrollbar_line_buttons: list[tuple[ScreenXyxy, str]] = []
    labeled: list[LabeledScreenXyxy] = []
    root_clip = _clip_xyxy_for_root(root, int(hwnd))
    if clip_xyxy is None:
        clip = root_clip
    else:
        left = max(int(clip_xyxy[0]), int(root_clip[0]))
        top = max(int(clip_xyxy[1]), int(root_clip[1]))
        right = min(int(clip_xyxy[2]), int(root_clip[2]))
        bottom = min(int(clip_xyxy[3]), int(root_clip[3]))
        if right > left and bottom > top:
            clip = (left, top, right, bottom)
        else:
            clip = root_clip
    try:
        seeds = _walker_children(walker, root)

        def _bbox(node: ctypes.c_void_p) -> ScreenXyxy | None:
            return _element_bounding_xyxy(node, cached=False)

        def _matches(node: ctypes.c_void_p) -> bool:
            control_type = _element_control_type(node, cached=False)
            if control_type is None or int(control_type) not in match_types:
                return False
            box = _element_bounding_xyxy(node, cached=False)
            if box is None:
                return False
            if _xyxy_intersection_area(box, clip) <= 0:
                return False
            # Thumb/line-button filters may reject; probe classify without append.
            if control_type == _UIA_THUMB_CONTROL_TYPE_ID:
                auto = _element_automation_id(node, cached=False)
                name = _element_current_name(node, cached=False)
                return is_uia_scrollbar_thumb_part(automation_id=auto, name=name)
            if control_type == _UIA_BUTTON_CONTROL_TYPE_ID:
                auto = _element_automation_id(node, cached=False)
                name = _element_current_name(node, cached=False)
                if is_uia_scrollbar_line_button_part(
                    automation_id=auto, name=name
                ):
                    return True
                # Ordinary buttons are labeled-text matches.
                return bool(_element_label(node, cached_name=False))
            if control_type in _LABELED_TEXT_CONTROL_TYPES:
                return bool(_element_label(node, cached_name=False))
            return True

        def _on_match(node: ctypes.c_void_p) -> None:
            box = _element_bounding_xyxy(node, cached=False)
            control_type = _element_control_type(node, cached=False)
            if box is None or control_type is None:
                return
            if _xyxy_intersection_area(box, clip) <= 0:
                return
            _classify_enumerated_element(
                node,
                box,
                control_type,
                cached=False,
                inputs=inputs,
                input_labels=input_labels,
                scrollbars=scrollbars,
                scrollbar_thumbs=scrollbar_thumbs,
                scrollbar_line_buttons=scrollbar_line_buttons,
                labeled=labeled,
            )

        result = run_budgeted_priority_walk(
            seeds,
            node_bbox=_bbox,
            node_matches=_matches,
            on_match=_on_match,
            node_children=lambda node: _walker_children(walker, node),
            release_node=_com_release,
            clip=clip,
            cursor_xy=cursor_xy,
            budgets=budgets,
        )
        _note_findall_timing(
            elapsed_s=result.elapsed_s,
            count=result.hits,
            truncated=result.truncated,
            stop_reason=result.stop_reason,
        )
        if result.hits <= 0 and not inputs and not scrollbars and not labeled:
            return empty
        return _finalize_enumerate_lists(
            inputs,
            input_labels,
            scrollbars,
            scrollbar_thumbs,
            scrollbar_line_buttons,
            labeled,
        )
    finally:
        _com_release(walker)


def _enumerate_via_legacy_findall(
    *,
    root: ctypes.c_void_p,
    automation: ctypes.c_void_p,
) -> tuple[list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]]:
    empty: tuple[
        list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]
    ] = ([], [], [], [])
    cache_request: ctypes.c_void_p | None = None
    leaf_conds: list[ctypes.c_void_p] = []
    or_nodes: list[ctypes.c_void_p] = []
    found: ctypes.c_void_p | None = None
    inputs: list[ScreenXyxy] = []
    input_labels: list[str] = []
    scrollbars: list[ScreenXyxy] = []
    scrollbar_thumbs: list[ScreenXyxy] = []
    scrollbar_line_buttons: list[tuple[ScreenXyxy, str]] = []
    labeled: list[LabeledScreenXyxy] = []
    try:
        type_ids = tuple(_enumerate_match_type_ids())
        for type_id in type_ids:
            cond = _create_control_type_condition(automation, type_id)
            if cond is None:
                return empty
            leaf_conds.append(cond)
        or_cond, or_nodes = _fold_or_conditions(automation, leaf_conds)
        if or_cond is None:
            return empty
        cache_request = _create_findall_cache_request(automation)
        if cache_request is None:
            return empty
        find_all = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(root, _UIA_FIND_ALL_BUILD_CACHE + 1)[
                _UIA_FIND_ALL_BUILD_CACHE
            ]
        )
        found_ptr = ctypes.c_void_p()
        started = time.perf_counter()
        hr = find_all(
            root,
            _TREE_SCOPE_DESCENDANTS,
            or_cond,
            cache_request,
            ctypes.byref(found_ptr),
        )
        findall_s = time.perf_counter() - started
        if hr != _S_OK or not found_ptr:
            _note_findall_timing(elapsed_s=findall_s, count=0)
            return empty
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
        hr = get_length(found, ctypes.byref(length))
        hit_count = int(length.value) if hr == _S_OK and length.value > 0 else 0
        _note_findall_timing(elapsed_s=findall_s, count=hit_count)
        if hit_count <= 0:
            return empty
        for index in range(hit_count):
            elem_ptr = ctypes.c_void_p()
            hr = get_element(found, index, ctypes.byref(elem_ptr))
            if hr != _S_OK or not elem_ptr:
                continue
            element = elem_ptr
            try:
                box = _element_bounding_xyxy(element, cached=True)
                if box is None:
                    box = _element_bounding_xyxy(element, cached=False)
                if box is None:
                    continue
                control_type = _element_control_type(element, cached=True)
                if control_type is None:
                    control_type = _element_control_type(element, cached=False)
                _classify_enumerated_element(
                    element,
                    box,
                    control_type,
                    cached=True,
                    inputs=inputs,
                    input_labels=input_labels,
                    scrollbars=scrollbars,
                    scrollbar_thumbs=scrollbar_thumbs,
                    scrollbar_line_buttons=scrollbar_line_buttons,
                    labeled=labeled,
                )
            finally:
                _com_release(element)
        return _finalize_enumerate_lists(
            inputs,
            input_labels,
            scrollbars,
            scrollbar_thumbs,
            scrollbar_line_buttons,
            labeled,
        )
    except Exception:
        return empty
    finally:
        _com_release(found)
        _com_release(cache_request)
        for node in reversed(or_nodes):
            _com_release(node)
        for cond in leaf_conds:
            _com_release(cond)


def enumerate_edit_document_scrollbar_screen(
    hwnd: int,
    *,
    root_element: ctypes.c_void_p | None = None,
    automation: ctypes.c_void_p | None = None,
    cursor_xy: tuple[int, int] | None = None,
    budgets: WalkBudgets | None = None,
    clip_xyxy: ScreenXyxy | None = None,
) -> tuple[list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]]:
    """Budgeted ControlView walk (or legacy FindAll) for inputs/scrollbars/texts.

    Returns ``(inputs, scrollbars, labeled_texts, input_labels)``. ``input_labels``
    is aligned with ``inputs`` (Name/AutomationId landmark text, possibly empty).

    When ``automation`` / ``root_element`` are provided the caller owns them (not
    released here). Otherwise a top-level ``ElementFromHandle(hwnd)`` root is used.
    ``cursor_xy`` biases visit order toward the pointer when set.
    ``clip_xyxy`` (screen xyxy) intersects the walk root clip — used by hover ROI.
    """
    empty: tuple[
        list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]
    ] = ([], [], [], [])
    if os.name != "nt" or not int(hwnd or 0):
        return empty

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return empty

    own_automation = automation is None
    own_root = root_element is None
    automation_ptr: ctypes.c_void_p | None = automation
    root: ctypes.c_void_p | None = root_element
    try:
        if automation_ptr is None:
            automation_ptr = _create_uia_automation()
            if automation_ptr is None:
                return empty
        if root is None:
            root = _element_from_handle(automation_ptr, int(hwnd))
            if root is None:
                return empty
        if _use_legacy_findall():
            return _enumerate_via_legacy_findall(
                root=root, automation=automation_ptr
            )
        return _enumerate_via_budgeted_walk(
            hwnd=int(hwnd),
            root=root,
            automation=automation_ptr,
            cursor_xy=cursor_xy,
            budgets=budgets,
            clip_xyxy=clip_xyxy,
        )
    except Exception:
        return empty
    finally:
        if own_root:
            _com_release(root)
        if own_automation:
            _com_release(automation_ptr)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def enumerate_edit_document_screen_xyxy(hwnd: int) -> list[ScreenXyxy]:
    """FindAll Edit|Document|ComboBox|Pane under ``hwnd`` (via combined walk); screen xyxy boxes."""
    inputs, _scrollbars, _labeled, _input_labels = (
        enumerate_edit_document_scrollbar_screen(int(hwnd))
    )
    return inputs
