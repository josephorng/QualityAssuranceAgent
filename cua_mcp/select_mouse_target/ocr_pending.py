"""Deferred OCR results: pending lists, candidate finalization, and partial timing."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from cua_mcp.read_screen_text.ocr_image import (
    ocr_mode_for_yolo_class,
)
from cua_mcp.caption_buttons import (
    relabel_caption_button_detections,
)
from cua_mcp.scrollbar_arrows import (
    create_scrollbars_from_arrow_pairs,
    drop_scrollbars_without_arrow_ends,
    fit_scrollbar_bboxes_to_arrow_controls,
    merge_overlapping_scrollbars,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _sort_detections_reading_order,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from cua_mcp.select_mouse_target.detections import (
    _resolve_ocr_class_id,
    _detection_from_bbox,
    _split_multi_icon_element_detection,
    _retry_empty_unknown_icon_ocr,
)
from cua_mcp.select_mouse_target.timing import (
    _timing_payload_with_roi,
)
from cua_mcp.select_mouse_target.ocr_cache import (
    _recognize_ocr_boxes,
)


class _OcrPendingList(list):
    """Out-list that collects deferred ``_MouseOcrPending`` objects.

    Use this instead of a bare ``[]``: in the Nuitka-compiled exe a plain empty
    list passed as ``pending_out`` looked empty again to the caller
    (``if defer_ocr and pending_acc`` was False) even though the callee had
    appended to it, which silently dropped the deferred OCR and forced a second
    full YOLO pass. A list subclass is not constant-folded, so the append
    stays visible.
    """


@dataclass
class _MouseOcrPending:
    """Leftover OCR work after UIA associate, for soft UIA-first select."""

    bgr: np.ndarray
    ocr_boxes: list[tuple[int, int, int, int]]
    ocr_class_id_list: list[int]
    partial_candidates: list[UiDetection]
    used_uia_scrollbar: bool
    coord_offset: tuple[int, int]
    ocr_cache_key: int | None
    ocr_wanted: frozenset[int]
    yolo_s: float
    line_s: float
    uia_input_s: float
    uia_scrollbar_s: float
    uia_text_s: float
    vision_started: float
    uia_text_orphans: int
    uia_text_ocr_skipped: int
    ocr_roi: tuple[int, int, int, int] | None
    ocr_roi_pad: int
    refine_with_uia: bool
    yolo_box_count: int
    input_box_count: int
    debug_layers: dict[str, Any]
    original_scrollbar_bboxes_out: list[tuple[int, int, int, int]] | None = None


def _finalize_mouse_candidates(
    candidates: list[UiDetection],
    *,
    used_uia_scrollbar: bool,
    coord_offset: tuple[int, int],
    original_scrollbar_bboxes_out: list[tuple[int, int, int, int]] | None = None,
) -> list[UiDetection]:
    """Reading-order sort, scrollbar fit/create/drop, caption-button relabel."""
    candidates = _sort_detections_reading_order(candidates)
    pre_fit_scrollbars: list[tuple[int, tuple[int, int, int, int]]] = []
    if original_scrollbar_bboxes_out is not None:
        pre_fit_scrollbars = [
            (i, det.bbox)
            for i, det in enumerate(candidates)
            if det.class_id == YOLO_CLASS_SCROLLBAR or det.class_name == "scrollbar"
        ]
    candidates = fit_scrollbar_bboxes_to_arrow_controls(
        candidates, log_info=_log_info
    )
    if used_uia_scrollbar:
        # UIA tracks are authoritative; do not invent or drop for missing OCR arrows.
        candidates = merge_overlapping_scrollbars(
            candidates, log_info=_log_info
        )
    else:
        candidates = create_scrollbars_from_arrow_pairs(
            candidates, log_info=_log_info
        )
        candidates = drop_scrollbars_without_arrow_ends(
            candidates, log_info=_log_info
        )
        candidates = merge_overlapping_scrollbars(
            candidates, log_info=_log_info
        )
    candidates = relabel_caption_button_detections(
        candidates,
        coord_offset=coord_offset,
        log_info=_log_info,
    )
    if original_scrollbar_bboxes_out is not None:
        original_scrollbar_bboxes_out.extend(
            old_bbox for _i, old_bbox in pre_fit_scrollbars
        )
    return candidates


def _append_ocr_detections(
    bgr: np.ndarray,
    candidates: list[UiDetection],
    ocr_boxes: list[tuple[int, int, int, int]],
    ocr_class_id_list: list[int],
    ocr_preds: list[Any],
) -> None:
    """Append OCR (and multi-icon splits) onto ``candidates`` in place."""
    for bbox, cls_id, preds in zip(
        ocr_boxes, ocr_class_id_list, ocr_preds, strict=True
    ):
        text_value = "".join(preds).strip()
        if cls_id == YOLO_CLASS_TEXT and not text_value:
            continue
        if cls_id == YOLO_CLASS_ELEMENT:
            split = _split_multi_icon_element_detection(bgr, bbox, text_value)
            if split is not None:
                for det in split:
                    candidates.append(
                        _detection_from_bbox(
                            det.bbox,
                            det.class_id,
                            text=det.text,
                            icons=det.icons,
                            source="ocr",
                        )
                    )
                continue
        resolved_cls = _resolve_ocr_class_id(cls_id, text_value)
        candidates.append(
            _detection_from_bbox(
                bbox,
                resolved_cls,
                text=text_value or None,
                source="ocr",
            )
        )


def _finish_mouse_ocr_pending(
    pending: _MouseOcrPending,
    *,
    timing_out: dict[str, Any] | None = None,
) -> list[UiDetection]:
    """Run leftover OCR + icon retry, merge with partial candidates, finalize."""
    ocr_started = time.perf_counter()
    ocr_modes = [
        ocr_mode_for_yolo_class(cls_id) for cls_id in pending.ocr_class_id_list
    ]
    ocr_preds, ocr_reused, ocr_fresh = _recognize_ocr_boxes(
        pending.bgr,
        pending.ocr_boxes,
        ocr_modes,
        cache_key=pending.ocr_cache_key,
    )
    ocr_elapsed = time.perf_counter() - ocr_started

    candidates = list(pending.partial_candidates)
    _append_ocr_detections(
        pending.bgr,
        candidates,
        pending.ocr_boxes,
        pending.ocr_class_id_list,
        ocr_preds,
    )

    icon_ocr_retry_elapsed = 0.0
    if YOLO_CLASS_ELEMENT in pending.ocr_wanted:
        icon_retry_started = time.perf_counter()
        candidates = _retry_empty_unknown_icon_ocr(pending.bgr, candidates)
        icon_ocr_retry_elapsed = time.perf_counter() - icon_retry_started

    candidates = _finalize_mouse_candidates(
        candidates,
        used_uia_scrollbar=pending.used_uia_scrollbar,
        coord_offset=pending.coord_offset,
        original_scrollbar_bboxes_out=pending.original_scrollbar_bboxes_out,
    )
    total_elapsed = time.perf_counter() - pending.vision_started
    _log_info(
        "move_mouse vision profile "
        f"yolo_s={pending.yolo_s:.3f} line_s={pending.line_s:.3f} "
        f"uia_input_s={pending.uia_input_s:.3f} "
        f"uia_scrollbar_s={pending.uia_scrollbar_s:.3f} "
        f"uia_text_s={pending.uia_text_s:.3f} "
        f"ocr_s={ocr_elapsed:.3f} "
        f"icon_ocr_retry_s={icon_ocr_retry_elapsed:.3f} "
        f"ocr_reused={ocr_reused} ocr_fresh={ocr_fresh} "
        f"total_s={total_elapsed:.3f} "
        f"yolo_boxes={pending.yolo_box_count} "
        f"input_boxes={pending.input_box_count} "
        f"ocr_boxes={len(pending.ocr_boxes)} "
        f"candidates={len(candidates)} refine_with_uia={pending.refine_with_uia}"
        + (
            f" ocr_roi={tuple(int(v) for v in pending.ocr_roi)}"
            if pending.ocr_roi is not None
            else ""
        )
    )
    if timing_out is not None:
        timing_out.clear()
        timing_out.update(
            _timing_payload_with_roi(
                yolo_s=pending.yolo_s,
                line_s=pending.line_s,
                ocr_s=ocr_elapsed,
                total_s=total_elapsed,
                ocr_roi=pending.ocr_roi,
                ocr_roi_pad=pending.ocr_roi_pad,
                ocr_reused=ocr_reused,
                ocr_fresh=ocr_fresh,
                uia_text_orphans=pending.uia_text_orphans,
                uia_text_ocr_skipped=pending.uia_text_ocr_skipped,
                icon_ocr_retry_s=icon_ocr_retry_elapsed,
                uia_input_s=pending.uia_input_s,
                uia_scrollbar_s=pending.uia_scrollbar_s,
                uia_text_s=pending.uia_text_s,
            )
        )
        timing_out["debug_layers"] = pending.debug_layers
        timing_out["uia_first_hit"] = False
    return candidates


def _write_partial_vision_timing(
    *,
    timing_out: dict[str, Any] | None,
    yolo_s: float,
    line_s: float,
    uia_input_s: float,
    uia_scrollbar_s: float,
    uia_text_s: float,
    vision_started: float,
    ocr_roi: tuple[int, int, int, int] | None,
    ocr_roi_pad: int,
    uia_text_orphans: int,
    uia_text_ocr_skipped: int,
    debug_layers: dict[str, Any],
    uia_first_pending: bool,
) -> None:
    """Record pre-OCR vision timing (ocr_s / icon retry stay 0 until finish)."""
    if timing_out is None:
        return
    total_elapsed = time.perf_counter() - vision_started
    timing_out.clear()
    timing_out.update(
        _timing_payload_with_roi(
            yolo_s=yolo_s,
            line_s=line_s,
            ocr_s=0.0,
            total_s=total_elapsed,
            ocr_roi=ocr_roi,
            ocr_roi_pad=ocr_roi_pad,
            ocr_reused=0,
            ocr_fresh=0,
            uia_text_orphans=uia_text_orphans,
            uia_text_ocr_skipped=uia_text_ocr_skipped,
            icon_ocr_retry_s=0.0,
            uia_input_s=uia_input_s,
            uia_scrollbar_s=uia_scrollbar_s,
            uia_text_s=uia_text_s,
        )
    )
    timing_out["debug_layers"] = debug_layers
    if uia_first_pending:
        timing_out["uia_first_pending"] = True
