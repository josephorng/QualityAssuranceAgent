"""Run recording mouse-target detection and extract the nearest text."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import numpy as np

from cua_mcp.read_screen_text.ocr_image import _ocr_boxes_on_bgr
from cua_mcp.select_mouse_target.detect_bgr import _detect_mouse_targets_from_bgr
from cua_mcp.select_ui_element import UiDetection
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_INPUT,
    YOLO_CLASS_TEXT,
)
from src.recorder.vision_context.detections import (
    _bbox_center_inside,
)
from src.recorder.vision_context.nearest import (
    _nearest_candidates,
)
from src.recorder.vision_context.uia_ranking import (
    VISION_PATH_EFP_MISS_REASON,
    VISION_PATH_SCROLLBAR_EFP_NO_TRACK_REASON,
    _press_efp_opens_uia_hub,
)
from src.recorder.vision_context.recording_uia import (
    _attach_unused_uia_debug,
)
from src.recorder.vision_context.efp_peer import (
    _efp_peer_detection_from_payload,
)


def _detect_recording_mouse_targets(
    bgr: np.ndarray,
    *,
    coord_offset: tuple[int, int] = (0, 0),
    ocr_roi: tuple[int, int, int, int] | None = None,
    live_input_hwnd: int | None = None,
    live_input_monitor_offset: tuple[int, int] | None = None,
    live_input_window_screen_xywh: tuple[int, int, int, int] | None = None,
    timing_out: dict[str, Any] | None = None,
    local_x: int | None = None,
    local_y: int | None = None,
    uia_prefetched: tuple[
        list[tuple[int, int, int, int]] | None,
        list[tuple[int, int, int, int]] | None,
        list[tuple[tuple[int, int, int, int], str]],
    ]
    | None = None,
    forced_scrollbar_bbox: tuple[int, int, int, int] | None = None,
    element_from_point: dict[str, Any] | None = None,
    efp_monitor_offset: tuple[int, int] | None = None,
    focused_element: dict[str, Any] | None = None,
) -> tuple[list[UiDetection], dict[str, Any]]:
    """EFP hub + YOLO nearby when press EFP is usable; otherwise YOLO+OCR.

    YOLO+OCR always runs. Nearby landmarks / landmark geometry come only from
    YOLO(+OCR) peers — never FindAll snapshot texts. When press EFP is a usable
    labeled leaf / ``data_item`` / scrollbar thumb, the primary is an injected
    ``uia_efp`` peer and ``vision_path`` is ``uia`` (even without a FindAll
    snapshot). Otherwise ``vision_path=yolo_ocr`` with an EFP-miss reason.
    ``uia_prefetched`` is still passed into the YOLO detector so inputs and
    scrollbars can prefer-replace overlapping YOLO boxes on the YOLO path.
    Post-settle ``focused_element`` may repair the peer bbox when press EFP
    geometry misses the click.
    """
    _ = (
        live_input_hwnd,
        live_input_monitor_offset,
        live_input_window_screen_xywh,
    )
    vision_timing: dict[str, Any] = timing_out if timing_out is not None else {}
    ocr_timing: dict[str, Any] = {}
    detections = _detect_mouse_targets_from_bgr(
        bgr,
        coord_offset=coord_offset,
        ocr_roi=ocr_roi,
        timing_out=ocr_timing,
        defer_ocr=False,
        refine_with_uia=True,
        # Prefer-replace UIA inputs/scrollbars into YOLO+OCR candidates; texts stay debug-only.
        uia_prefetched=uia_prefetched,
    )
    # Detector already writes UIA input/scrollbar/text into debug_layers when prefetched.
    if uia_prefetched is not None and "debug_layers" not in ocr_timing:
        _attach_unused_uia_debug(ocr_timing, uia_prefetched)
    # Copy detector timing/debug onto the shared timing dict (except path fields).
    for key, value in ocr_timing.items():
        if key in ("vision_path", "vision_path_reason"):
            continue
        vision_timing[key] = value
    vision_timing["recording_ocr_deferred"] = False

    efp_peer: UiDetection | None = None
    opens_uia = _press_efp_opens_uia_hub(element_from_point)
    if (
        opens_uia
        and element_from_point is not None
        and local_x is not None
        and local_y is not None
    ):
        ox, oy = (
            (int(efp_monitor_offset[0]), int(efp_monitor_offset[1]))
            if efp_monitor_offset is not None
            else (int(coord_offset[0]), int(coord_offset[1]))
        )
        # Labeled leaves keep empty ``existing`` so FindAll cannot suppress the
        # EFP hub. Scrollbar thumbs pass YOLO/UIA detections so a covering track
        # can be promoted when parent bbox is missing (parent bbox preferred).
        from src.recorder.uia_probe import (
            efp_payload_is_scrollbar_part,
            is_winforms_scrollbar_thumb_efp_name,
        )

        efp_name = str(element_from_point.get("name") or "").strip()
        scrollbar_leaf = efp_payload_is_scrollbar_part(
            element_from_point
        ) or is_winforms_scrollbar_thumb_efp_name(efp_name)
        efp_peer = _efp_peer_detection_from_payload(
            element_from_point,
            monitor_offset=(ox, oy),
            local_x=int(local_x),
            local_y=int(local_y),
            existing=list(detections) if scrollbar_leaf else [],
            focused_element=focused_element,
            timing_out=vision_timing,
            # Drag-release analysis passes the press bar so slight off-track
            # drops stay UIA (click/start leaves this None → strict inside).
            forced_scrollbar_bbox=forced_scrollbar_bbox,
            icon_detections=detections,
        )

    if efp_peer is not None:
        vision_timing["vision_path"] = "uia"
        vision_timing.pop("vision_path_reason", None)
        vision_timing["recording_uia_sufficient"] = True
        vision_timing["efp_peer_injected"] = True
        vision_timing["yolo_ocr_fallback_detections"] = detections
        # Primary = EFP; nearby peers = YOLO(+OCR) only.
        return [efp_peer, *detections], vision_timing

    vision_timing["vision_path"] = "yolo_ocr"
    if opens_uia and element_from_point is not None:
        from src.recorder.uia_probe import (
            efp_payload_is_scrollbar_part,
            is_winforms_scrollbar_thumb_efp_name,
        )

        efp_name = str(element_from_point.get("name") or "").strip()
        if efp_payload_is_scrollbar_part(
            element_from_point
        ) or is_winforms_scrollbar_thumb_efp_name(efp_name):
            vision_timing["vision_path_reason"] = (
                VISION_PATH_SCROLLBAR_EFP_NO_TRACK_REASON
            )
        else:
            vision_timing["vision_path_reason"] = VISION_PATH_EFP_MISS_REASON
    else:
        vision_timing["vision_path_reason"] = VISION_PATH_EFP_MISS_REASON
    vision_timing["recording_uia_sufficient"] = False
    return detections, vision_timing


def _ocr_input_bbox_text(bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> str:
    """Run OCR on a single input bbox and return the joined text, or empty."""
    preds = _ocr_boxes_on_bgr(bgr, [bbox])
    if not preds:
        return ""
    return "".join(preds[0]).strip()


def extract_nearest_text(
    bgr: np.ndarray,
    detections: list[UiDetection],
    local_x: int,
    local_y: int,
) -> str | None:
    """Return OCR from the nearest input field, then fall back to nearby text."""
    nearest = _nearest_candidates(
        detections,
        local_x,
        local_y,
        min_multi_char_text_neighbors=None,
    )
    if not nearest:
        return None

    nearest_input = next(
        (det for det in nearest if det.class_id == YOLO_CLASS_INPUT),
        None,
    )
    if nearest_input is not None:
        input_texts: list[str] = []
        for det in sorted(detections, key=lambda item: (item.cy, item.cx)):
            text = (det.text or "").strip()
            if (
                det.class_id == YOLO_CLASS_TEXT
                and text
                and _bbox_center_inside(nearest_input.bbox, det.bbox)
                and text not in input_texts
            ):
                input_texts.append(text)
        if input_texts:
            return "".join(input_texts)

        ocr_text = _ocr_input_bbox_text(bgr, nearest_input.bbox)
        if ocr_text:
            return ocr_text

    for det in nearest:
        text = (det.text or "").strip()
        if text:
            return text

    return None
