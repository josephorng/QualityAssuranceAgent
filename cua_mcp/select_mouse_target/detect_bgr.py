"""Detect mouse targets in a BGR frame (YOLO + OCR)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

import numpy as np

from cua_mcp.geometry import (
    merge_same_line_boxes,
)
from cua_mcp.input_box_rectangles import merge_yolo_inputs_with_line_rectangles
from cua_mcp.scrollbar_arrows import (
    scrollbar_orientation,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from cua_mcp.yolo_onnx import (
    DEFAULT_CONF_YOLOV26_END2END,
    MOUSE_TARGET_CLASS_IDS,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_NAMES,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
    run_yolo_onnx_end2end,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from cua_mcp.select_mouse_target._shared import (
    DEFAULT_OCR_ROI_PAD,
)
from cua_mcp.select_mouse_target.detections import (
    _xyxy_row_to_bbox,
    _detection_from_bbox,
    _prefer_replace_xywh_boxes,
)
from cua_mcp.select_mouse_target.yolo_prefetch import (
    _bbox_center_in_ocr_roi,
    _offset_xyxy_rows,
    _YoloPrefetch,
)
from cua_mcp.select_mouse_target.ocr_cache import (
    _recognize_ocr_boxes,
    _vision_debug_layers,
)
from cua_mcp.select_mouse_target.ocr_pending import (
    _MouseOcrPending,
    _finalize_mouse_candidates,
    _finish_mouse_ocr_pending,
    _write_partial_vision_timing,
)


def _detect_mouse_targets_from_bgr(
    bgr: np.ndarray,
    *,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    original_scrollbar_bboxes_out: list[tuple[int, int, int, int]] | None = None,
    original_input_bboxes_out: list[tuple[int, int, int, int]] | None = None,
    coord_offset: tuple[int, int] = (0, 0),
    timing_out: dict[str, Any] | None = None,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    ocr_roi: tuple[int, int, int, int] | None = None,
    ocr_roi_pad: int = DEFAULT_OCR_ROI_PAD,
    ocr_cache_key: int | None = None,
    yolo_crop_roi: tuple[int, int, int, int] | None = None,
    live_input_hwnd: int | None = None,
    live_input_monitor_offset: tuple[int, int] | None = None,
    live_input_window_screen_xywh: tuple[int, int, int, int] | None = None,
    defer_ocr: bool = False,
    pending_out: list[_MouseOcrPending] | None = None,
    uia_prefetched: tuple[
        list[tuple[int, int, int, int]] | None,
        list[tuple[int, int, int, int]] | None,
        list[tuple[tuple[int, int, int, int], str]],
    ]
    | None = None,
    live_uia_scan: bool = True,
    yolo_prefetch: "_YoloPrefetch | None" = None,
) -> list[UiDetection]:
    """Detect mouse-target UI elements on ``bgr`` via YOLO + OCR.

    ``yolo_prefetch`` is a Stage-1 YOLO result started earlier in a background
    thread; it is used only when its frame and crop match, else YOLO runs inline.

    ``live_uia_scan=False`` skips the live UIA FindAll (inputs / scrollbars) even
    when ``live_input_hwnd`` is set; use it when the target is not an input or
    scrollbar (the scan costs seconds and only refines those two classes).

    Returns local-coordinate ``UiDetection`` candidates (text, icons, inputs,
    scrollbars) for move_mouse / recording vision. Overlapping ``text`` boxes are
    merged within a line before OCR (see
    :func:`cua_mcp.geometry.merge_same_line_boxes`), so stacked list items that
    overlap by a pixel stay separate; ``element`` boxes are not union-merged
    before OCR so side-by-side icons that touch/overlap by a pixel stay separate
    (nested elements are already dropped by :func:`merge_nested_element_boxes`).
    Results are sorted in reading order. PUA-only element OCR with 2+ icons is
    split into one single-icon detection per glyph (via character spans).

    After YOLO, UIA inputs/scrollbars prefer-replace overlapping YOLO boxes of
    the same class. Source order: ``uia_prefetched`` when provided; else one
    live FindAll via ``live_input_hwnd`` + monitor offset + window rect
    (Edit|Document|ScrollBar|… labeled texts stay debug-only on this path).
    Live FindAll runs in parallel with YOLO when armed; prefer-replace waits
    for both. Non-empty UIA inputs skip Hough line-refine (no H-scrollbar
    overlap drop). Non-empty UIA scrollbars set ``used_uia_scrollbar`` so
    finalize skips arrow-pair create/drop. Otherwise horizontal line-pair
    rectangles refine YOLO ``input`` boxes (IoU merge; still drops boxes
    overlapping horizontal scrollbars).

    When ``original_scrollbar_bboxes_out`` is provided, appends each pre-fit
    scrollbar bbox that differs from the post-fit box (for debug overlays).

    When ``original_input_bboxes_out`` is provided, appends each pre-merge
    YOLO ``input`` bbox that is absent from the post-merge input list.

    When ``timing_out`` is provided, writes ``yolo_s`` / ``line_s`` /
    ``uia_input_s`` / ``uia_scrollbar_s`` / ``uia_text_s`` / ``ocr_s`` /
    ``icon_ocr_retry_s`` / ``total_s`` for this image (replacing prior values
    in that dict). When ``ocr_roi`` is set, also records ``ocr_roi``
    (image-local xywh) and ``ocr_roi_pad``.

    ``ocr_class_ids`` limits which YOLO classes are OCR'd (default: text +
    element). ``refine_with_uia=False`` skips the input line-rectangle merge.
    UIA names are a separate vision path and are not mixed into these candidates.

    When ``yolo_crop_roi`` is set, Stage 1–4 YOLO runs on that image crop (no
    pad) and boxes are translated back to full-image coordinates. When unset,
    first YOLO stays full-frame and ``ocr_roi`` is passed as ``enhance_roi`` for
    Stage 3/4 only.

    When ``ocr_roi`` is set, Stage 3/4 enhance (full-frame path), input refine,
    OCR, and candidate admission are limited to boxes whose centers fall in the
    padded ROI.

    ``ocr_cache_key`` opts this capture into the per-monitor OCR frame cache
    (live ``move_mouse`` only). Entries from outside this capture's ROI stay
    cached while their pixels still match. Unset leaves recording, crops, and
    the viewer uncached.

    When ``defer_ocr=True`` and leftover OCR boxes remain, returns finalized
    UIA/class-only candidates without OCR and appends a ``_MouseOcrPending`` to
    ``pending_out`` (when provided) so the caller can soft-select then finish.
    """
    if ocr_class_ids is None:
        ocr_wanted = frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    else:
        ocr_wanted = frozenset(int(c) for c in ocr_class_ids)

    h, w = bgr.shape[:2]
    vision_started = time.perf_counter()
    yolo_crop_origin = (0, 0)
    yolo_input = bgr
    enhance_roi = ocr_roi
    enhance_pad = ocr_roi_pad
    roi_pad = int(ocr_roi_pad)
    if yolo_crop_roi is not None:
        rx, ry, rw, rh = (int(v) for v in yolo_crop_roi)
        rx2 = max(rx, min(w, rx + max(0, rw)))
        ry2 = max(ry, min(h, ry + max(0, rh)))
        rx = max(0, min(rx, w))
        ry = max(0, min(ry, h))
        if rx2 > rx and ry2 > ry:
            yolo_input = bgr[ry:ry2, rx:rx2]
            yolo_crop_origin = (rx, ry)
            # Crop is already the window; Stage 3/4 refine the whole crop.
            enhance_roi = None
            enhance_pad = 0
            _log_info(
                "move_mouse yolo crop "
                f"roi=({rx}, {ry}, {rx2 - rx}, {ry2 - ry}) "
                f"full={w}x{h}"
            )
        else:
            _log_info(
                "move_mouse yolo crop empty; falling back to full-frame "
                f"roi={tuple(int(v) for v in yolo_crop_roi)}"
            )

    line_elapsed = 0.0
    uia_input_elapsed = 0.0
    uia_scrollbar_elapsed = 0.0
    uia_text_elapsed = 0.0
    used_uia_scrollbar = False
    uia_labeled_texts: list[tuple[tuple[int, int, int, int], str]] = []
    debug_uia_inputs: list[tuple[int, int, int, int]] = []
    debug_uia_scrollbars: list[tuple[int, int, int, int]] = []
    uia_inputs: list[tuple[int, int, int, int]] = []
    uia_scrollbars: list[tuple[int, int, int, int]] = []

    # Live FindAll is independent of YOLO boxes — overlap with YOLO when armed.
    live_findall_future = None
    live_findall_executor: ThreadPoolExecutor | None = None
    if uia_prefetched is not None:
        from src.recorder.uia_probe import coerce_uia_input_xywh

        pref_inputs, pref_scrollbars, uia_labeled_texts = uia_prefetched
        uia_inputs = [
            coerce_uia_input_xywh(item)[0] for item in (pref_inputs or [])
        ]
        uia_inputs = [box for box in uia_inputs if box[2] > 0 and box[3] > 0]
        uia_scrollbars = list(pref_scrollbars or [])
    elif (
        live_input_hwnd is not None
        and live_input_monitor_offset is not None
        and live_input_window_screen_xywh is not None
        and not live_uia_scan
    ):
        # Target is not an input/scrollbar: skip the multi-second live FindAll.
        pass
    elif (
        live_input_hwnd is not None
        and live_input_monitor_offset is not None
        and live_input_window_screen_xywh is not None
    ):
        from src.recorder.uia_probe import (
            list_uia_input_and_scrollbar_boxes_image_local,
        )

        def _live_findall() -> tuple[
            list[tuple[int, int, int, int]],
            list[tuple[int, int, int, int]],
            list[tuple[tuple[int, int, int, int], str]],
            float,
        ]:
            findall_started = time.perf_counter()
            try:
                live_inputs, live_scrollbars, live_labeled = (
                    list_uia_input_and_scrollbar_boxes_image_local(
                        int(live_input_hwnd),
                        monitor_offset=(
                            int(live_input_monitor_offset[0]),
                            int(live_input_monitor_offset[1]),
                        ),
                        image_w=w,
                        image_h=h,
                        ocr_roi=ocr_roi,
                        ocr_roi_pad=roi_pad,
                        window_screen_xywh=live_input_window_screen_xywh,
                    )
                )
            except Exception as exc:
                _log_info(
                    "move_mouse uia findall failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                live_inputs, live_scrollbars, live_labeled = [], [], []
            return (
                list(live_inputs or []),
                list(live_scrollbars or []),
                list(live_labeled or []),
                time.perf_counter() - findall_started,
            )

        live_findall_executor = ThreadPoolExecutor(max_workers=1)
        live_findall_future = live_findall_executor.submit(_live_findall)

    yolo_started = time.perf_counter()
    prefetched_yolo: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if yolo_prefetch is not None:
        if (
            yolo_crop_roi is not None
            and enhance_roi is None
            and yolo_input is not bgr
            and yolo_prefetch.matches(bgr, yolo_crop_roi, yolo_conf_threshold)
        ):
            try:
                prefetched_yolo = yolo_prefetch.take()
                _log_info(
                    "move_mouse yolo prefetch hit "
                    f"wait_s={time.perf_counter() - yolo_started:.3f} "
                    f"prefetch_s={yolo_prefetch.prefetch_s:.3f}"
                )
            except Exception as exc:
                _log_info(
                    "move_mouse yolo prefetch failed; running inline "
                    f"{type(exc).__name__}: {exc}"
                )
        else:
            _log_info("move_mouse yolo prefetch miss (frame/crop mismatch)")
    try:
        if prefetched_yolo is not None:
            xyxy, _scores, class_ids = prefetched_yolo
        else:
            xyxy, _scores, class_ids = run_yolo_onnx_end2end(
                yolo_input,
                class_ids=set(MOUSE_TARGET_CLASS_IDS),
                conf_threshold=yolo_conf_threshold,
                enhance_roi=enhance_roi,
                enhance_roi_pad=enhance_pad,
            )
    except Exception as exc:
        if live_findall_future is not None:
            try:
                live_findall_future.cancel()
            except Exception:
                pass
            if live_findall_executor is not None:
                live_findall_executor.shutdown(wait=False, cancel_futures=True)
        _log_info(f"move_mouse YOLO failed: {type(exc).__name__}: {exc}")
        raise RuntimeError(f"move_mouse YOLO predict failed: {exc}") from exc
    if yolo_crop_origin != (0, 0) and xyxy.size != 0:
        xyxy = _offset_xyxy_rows(xyxy, yolo_crop_origin[0], yolo_crop_origin[1])
    yolo_elapsed = time.perf_counter() - yolo_started

    if live_findall_future is not None:
        try:
            uia_inputs, uia_scrollbars, uia_labeled_texts, findall_elapsed = (
                live_findall_future.result()
            )
        finally:
            if live_findall_executor is not None:
                live_findall_executor.shutdown(wait=False)
        # One FindAll covers inputs + scrollbars; attribute time once.
        if uia_inputs:
            uia_input_elapsed = findall_elapsed
        elif uia_scrollbars:
            uia_scrollbar_elapsed = findall_elapsed
        else:
            uia_input_elapsed = findall_elapsed

    # Keep text vs element separate so dual-stream decode modes stay correct
    # after overlap merging.
    text_boxes: list[tuple[int, int, int, int]] = []
    element_boxes: list[tuple[int, int, int, int]] = []
    input_boxes: list[tuple[int, int, int, int]] = []
    other_non_ocr: list[tuple[tuple[int, int, int, int], int]] = []

    if xyxy.size != 0:
        for row, cls_id in zip(xyxy, class_ids, strict=True):
            cls_id = int(cls_id)
            bbox = _xyxy_row_to_bbox(row, w, h)
            if cls_id == YOLO_CLASS_TEXT:
                text_boxes.append(bbox)
            elif cls_id == YOLO_CLASS_ELEMENT:
                element_boxes.append(bbox)
            elif cls_id == YOLO_CLASS_INPUT:
                input_boxes.append(bbox)
            else:
                other_non_ocr.append((bbox, cls_id))

    text_before_roi = len(text_boxes)
    element_before_roi = len(element_boxes)
    input_before_roi = len(input_boxes)
    other_before_roi = len(other_non_ocr)
    if ocr_roi is not None:
        text_boxes = [
            b for b in text_boxes if _bbox_center_in_ocr_roi(b, ocr_roi, pad=roi_pad)
        ]
        element_boxes = [
            b for b in element_boxes if _bbox_center_in_ocr_roi(b, ocr_roi, pad=roi_pad)
        ]
        input_boxes = [
            b for b in input_boxes if _bbox_center_in_ocr_roi(b, ocr_roi, pad=roi_pad)
        ]
        other_non_ocr = [
            (b, c)
            for b, c in other_non_ocr
            if _bbox_center_in_ocr_roi(b, ocr_roi, pad=roi_pad)
        ]
        skipped_boxes = (
            (text_before_roi - len(text_boxes))
            + (element_before_roi - len(element_boxes))
            + (input_before_roi - len(input_boxes))
            + (other_before_roi - len(other_non_ocr))
        )
        _log_info(
            "move_mouse ocr_roi gate "
            f"roi={tuple(int(v) for v in ocr_roi)} pad={roi_pad} "
            f"boxes_dropped={skipped_boxes}"
        )

    from src.recorder.uia_probe import merge_nested_element_boxes

    element_before_nest = len(element_boxes)
    element_boxes = merge_nested_element_boxes(element_boxes)
    if len(element_boxes) < element_before_nest:
        _log_info(
            "move_mouse nested element merge "
            f"before={element_before_nest} after={len(element_boxes)}"
        )

    # Image-local YOLO boxes after ROI gate, before UIA prefer-replace / OCR.
    debug_yolo_boxes: list[dict[str, Any]] = [
        {"bbox": [int(v) for v in bbox], "class_name": "text"} for bbox in text_boxes
    ]
    debug_yolo_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "element"}
        for bbox in element_boxes
    )
    debug_yolo_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "input"} for bbox in input_boxes
    )
    debug_yolo_boxes.extend(
        {
            "bbox": [int(v) for v in bbox],
            "class_name": YOLO_CLASS_NAMES.get(int(cls_id), str(int(cls_id))),
        }
        for bbox, cls_id in other_non_ocr
    )

    if uia_inputs:
        debug_uia_inputs = list(uia_inputs)
    if uia_scrollbars:
        debug_uia_scrollbars = list(uia_scrollbars)

    uia_input_kept: list[tuple[int, int, int, int]] = []
    uia_scrollbar_kept: list[tuple[int, int, int, int]] = []
    if uia_inputs:
        input_boxes, uia_input_kept = _prefer_replace_xywh_boxes(
            input_boxes, uia_inputs
        )
        _log_info(
            "move_mouse uia inputs prefer-replace "
            f"uia={len(uia_input_kept)} total_inputs={len(input_boxes)}"
        )
    if uia_scrollbars:
        yolo_scrollbars = [
            bbox
            for bbox, cls_id in other_non_ocr
            if cls_id == YOLO_CLASS_SCROLLBAR
        ]
        other_non_scroll = [
            (bbox, cls_id)
            for bbox, cls_id in other_non_ocr
            if cls_id != YOLO_CLASS_SCROLLBAR
        ]
        merged_scrollbars, uia_scrollbar_kept = _prefer_replace_xywh_boxes(
            yolo_scrollbars, uia_scrollbars
        )
        other_non_ocr = other_non_scroll + [
            (bbox, YOLO_CLASS_SCROLLBAR) for bbox in merged_scrollbars
        ]
        used_uia_scrollbar = bool(uia_scrollbar_kept)
        _log_info(
            "move_mouse uia scrollbars prefer-replace "
            f"uia={len(uia_scrollbar_kept)} "
            f"total_scrollbars={len(merged_scrollbars)} "
            f"used_uia_scrollbar={used_uia_scrollbar}"
        )
    elif uia_prefetched is not None or (
        live_input_hwnd is not None and live_uia_scan
    ):
        _log_info(
            "move_mouse uia textless controls "
            f"uia_inputs={len(uia_inputs)} uia_scrollbars=0 "
            f"uia_texts={len(uia_labeled_texts)}"
        )

    if refine_with_uia and not uia_input_kept:
        pre_merge_inputs = (
            list(input_boxes) if original_input_bboxes_out is not None else []
        )
        horizontal_scrollbar_boxes = [
            bbox
            for bbox, cls_id in other_non_ocr
            if cls_id == YOLO_CLASS_SCROLLBAR
            and scrollbar_orientation(bbox) == "horizontal"
        ]
        line_started = time.perf_counter()
        try:
            input_boxes = merge_yolo_inputs_with_line_rectangles(
                bgr,
                input_boxes,
                img_w=w,
                img_h=h,
                horizontal_scrollbar_boxes=horizontal_scrollbar_boxes,
            )
        except Exception as exc:
            _log_info(
                f"move_mouse input-box line refine failed: {type(exc).__name__}: {exc}"
            )
        line_elapsed = time.perf_counter() - line_started
        if original_input_bboxes_out is not None:
            merged_inputs = set(input_boxes)
            for bbox in pre_merge_inputs:
                if bbox not in merged_inputs:
                    original_input_bboxes_out.append(bbox)
        # Re-admit only in-ROI merged inputs when gating.
        if ocr_roi is not None:
            input_boxes = [
                b
                for b in input_boxes
                if _bbox_center_in_ocr_roi(b, ocr_roi, pad=roi_pad)
            ]
    elif refine_with_uia and uia_input_kept:
        _log_info(
            "move_mouse input-box line refine skipped; non-empty UIA inputs"
        )
    uia_input_set = set(uia_input_kept)
    uia_scrollbar_set = set(uia_scrollbar_kept)
    non_ocr: list[tuple[tuple[int, int, int, int], int, str]] = [
        (
            bbox,
            YOLO_CLASS_INPUT,
            "uia" if bbox in uia_input_set else "yolo",
        )
        for bbox in input_boxes
    ]
    non_ocr.extend(
        (
            bbox,
            cls_id,
            (
                "uia"
                if cls_id == YOLO_CLASS_SCROLLBAR and bbox in uia_scrollbar_set
                else "yolo"
            ),
        )
        for bbox, cls_id in other_non_ocr
    )

    # YOLO text and element boxes are OCR'd as a set. UIA names are not mixed in.
    merged_text_boxes = (
        merge_same_line_boxes(text_boxes) if text_boxes else []
    )
    uia_text_detections: list[tuple[tuple[int, int, int, int], str]] = []
    yolo_text_for_ocr = list(merged_text_boxes)
    yolo_element_for_ocr = list(element_boxes)
    uia_text_orphans = 0
    uia_text_ocr_skipped = 0

    debug_layers = _vision_debug_layers(
        debug_yolo_boxes,
        uia_labeled_texts,
        debug_uia_inputs,
        debug_uia_scrollbars,
    )
    if (
        not yolo_text_for_ocr
        and not yolo_element_for_ocr
        and not non_ocr
        and not uia_text_detections
    ):
        if ocr_cache_key is not None:
            _recognize_ocr_boxes(bgr, [], [], cache_key=ocr_cache_key)
        total_elapsed = time.perf_counter() - vision_started
        _log_info(
            f"move_mouse vision profile yolo_s={yolo_elapsed:.3f} "
            f"line_s={line_elapsed:.3f} "
            f"uia_input_s={uia_input_elapsed:.3f} "
            f"uia_scrollbar_s={uia_scrollbar_elapsed:.3f} "
            f"uia_text_s={uia_text_elapsed:.3f} ocr_s=0.000 "
            f"icon_ocr_retry_s=0.000 "
            f"ocr_reused=0 ocr_fresh=0 "
            f"total_s={total_elapsed:.3f} detections=0"
        )
        _write_partial_vision_timing(
            timing_out=timing_out,
            yolo_s=yolo_elapsed,
            line_s=line_elapsed,
            uia_input_s=uia_input_elapsed,
            uia_scrollbar_s=uia_scrollbar_elapsed,
            uia_text_s=uia_text_elapsed,
            vision_started=vision_started,
            ocr_roi=ocr_roi,
            ocr_roi_pad=roi_pad,
            uia_text_orphans=uia_text_orphans,
            uia_text_ocr_skipped=uia_text_ocr_skipped,
            debug_layers=debug_layers,
            uia_first_pending=False,
        )
        return []

    ocr_boxes: list[tuple[int, int, int, int]] = []
    ocr_class_id_list: list[int] = []
    if YOLO_CLASS_TEXT in ocr_wanted:
        for bbox in yolo_text_for_ocr:
            ocr_boxes.append(bbox)
            ocr_class_id_list.append(YOLO_CLASS_TEXT)
    if YOLO_CLASS_ELEMENT in ocr_wanted:
        # Keep side-by-side icons separate; nested/duplicate element boxes are
        # already dropped by ``merge_nested_element_boxes`` above.
        for bbox in yolo_element_for_ocr:
            ocr_boxes.append(bbox)
            ocr_class_id_list.append(YOLO_CLASS_ELEMENT)

    partial_candidates: list[UiDetection] = []
    for bbox, cls_id, source in non_ocr:
        partial_candidates.append(
            _detection_from_bbox(bbox, cls_id, source=source)
        )
    for bbox, label in uia_text_detections:
        partial_candidates.append(
            _detection_from_bbox(
                bbox, YOLO_CLASS_TEXT, text=label, source="uia"
            )
        )

    yolo_box_count = 0 if xyxy.size == 0 else len(xyxy)
    pending = _MouseOcrPending(
        bgr=bgr,
        ocr_boxes=list(ocr_boxes),
        ocr_class_id_list=list(ocr_class_id_list),
        partial_candidates=list(partial_candidates),
        used_uia_scrollbar=used_uia_scrollbar,
        coord_offset=coord_offset,
        ocr_cache_key=ocr_cache_key,
        ocr_wanted=ocr_wanted,
        yolo_s=yolo_elapsed,
        line_s=line_elapsed,
        uia_input_s=uia_input_elapsed,
        uia_scrollbar_s=uia_scrollbar_elapsed,
        uia_text_s=uia_text_elapsed,
        vision_started=vision_started,
        uia_text_orphans=uia_text_orphans,
        uia_text_ocr_skipped=uia_text_ocr_skipped,
        ocr_roi=ocr_roi,
        ocr_roi_pad=roi_pad,
        refine_with_uia=refine_with_uia,
        yolo_box_count=yolo_box_count,
        input_box_count=len(input_boxes),
        debug_layers=debug_layers,
        original_scrollbar_bboxes_out=original_scrollbar_bboxes_out,
    )

    # Defer only when the caller can store finish state. Without ``pending_out``,
    # returning early would drop leftover OCR entirely (no text candidates).
    if defer_ocr and ocr_boxes and pending_out is not None:
        pending_out.append(pending)
        candidates = _finalize_mouse_candidates(
            list(partial_candidates),
            used_uia_scrollbar=used_uia_scrollbar,
            coord_offset=coord_offset,
            # Scrollbar originals are recorded on finish / non-deferred path.
            original_scrollbar_bboxes_out=None,
        )
        total_elapsed = time.perf_counter() - vision_started
        _log_info(
            "move_mouse vision profile (ocr deferred) "
            f"yolo_s={yolo_elapsed:.3f} line_s={line_elapsed:.3f} "
            f"uia_input_s={uia_input_elapsed:.3f} "
            f"uia_scrollbar_s={uia_scrollbar_elapsed:.3f} "
            f"uia_text_s={uia_text_elapsed:.3f} "
            f"ocr_s=0.000 icon_ocr_retry_s=0.000 "
            f"ocr_reused=0 ocr_fresh=0 "
            f"total_s={total_elapsed:.3f} "
            f"yolo_boxes={yolo_box_count} "
            f"input_boxes={len(input_boxes)} ocr_boxes={len(ocr_boxes)} "
            f"candidates={len(candidates)} refine_with_uia={refine_with_uia}"
            + (
                f" ocr_roi={tuple(int(v) for v in ocr_roi)}"
                if ocr_roi is not None
                else ""
            )
        )
        _write_partial_vision_timing(
            timing_out=timing_out,
            yolo_s=yolo_elapsed,
            line_s=line_elapsed,
            uia_input_s=uia_input_elapsed,
            uia_scrollbar_s=uia_scrollbar_elapsed,
            uia_text_s=uia_text_elapsed,
            vision_started=vision_started,
            ocr_roi=ocr_roi,
            ocr_roi_pad=roi_pad,
            uia_text_orphans=uia_text_orphans,
            uia_text_ocr_skipped=uia_text_ocr_skipped,
            debug_layers=debug_layers,
            uia_first_pending=True,
        )
        return candidates

    return _finish_mouse_ocr_pending(pending, timing_out=timing_out)
