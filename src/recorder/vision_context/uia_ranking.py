"""UIA parent ranks, detection dicts, and UIA-path demotion."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import point_in_rect_xywh
from cua_mcp.color_spatial_segment import (
    SegmentDetection,
)
from cua_mcp.select_ui_element import UiDetection
from src.recorder.vision_context._constants import (
    _VISION_PATHS,
)
from src.recorder.vision_context.detections import (
    _visible_text,
    _detection_source,
    _is_uia_family_source,
    _parse_screen_bbox_xywh,
)


def _ui_detection_to_segment(det: UiDetection) -> SegmentDetection:
    return SegmentDetection(
        box=tuple(int(v) for v in det.bbox),
        class_id=int(det.class_id),
        class_name=str(det.class_name or ""),
        text=str(det.text or "").strip(),
    )


UNASSIGNED_UIA_PARENT_RANK = 10_000
# A parent covering at least this fraction of the screenshot cannot tell
# landmarks apart (top-level window / monitor shell).
_UIA_PARENT_RANK_MAX_AREA_FRAC = 0.9


def usable_uia_parent_boxes_local(
    parents: Any,
    *,
    click_xy: tuple[int, int],
    monitor_offset: tuple[int, int],
    leaf_screen_bbox: Any = None,
    image_size: tuple[int, int] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Screenshot-local parent bboxes (immediate parent first) usable for ranking.

    ``parents`` is the EFP ``parents[]`` chain whose nodes may carry a screen
    ``bbox`` xywh. A parent is kept only when it has a bbox, contains the click
    point (so covered/overlapping panes never outrank a visible one), is larger
    than the EFP leaf, and is not a top-level ``window`` or a near-full-image
    container. Returns ``[]`` when no parent qualifies.
    """
    if not isinstance(parents, list) or not parents:
        return []
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    cx, cy = int(click_xy[0]), int(click_xy[1])
    leaf = _parse_screen_bbox_xywh(leaf_screen_bbox)
    leaf_area = leaf[2] * leaf[3] if leaf is not None else 0
    image_area = (
        int(image_size[0]) * int(image_size[1])
        if image_size is not None and image_size[0] > 0 and image_size[1] > 0
        else 0
    )
    boxes: list[tuple[int, int, int, int]] = []
    for parent in parents:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "").strip().lower() == "window":
            continue
        raw = _parse_screen_bbox_xywh(parent.get("bbox"))
        if raw is None:
            continue
        local = (raw[0] - ox, raw[1] - oy, raw[2], raw[3])
        area = local[2] * local[3]
        if not point_in_rect_xywh(cx, cy, local):
            continue
        if leaf_area and area <= leaf_area:
            continue
        if image_area and area >= image_area * _UIA_PARENT_RANK_MAX_AREA_FRAC:
            continue
        if local in boxes:
            continue
        boxes.append(local)
    return boxes


def uia_parent_rank_for_detections(
    parent_boxes: list[tuple[int, int, int, int]],
    detections: list[UiDetection],
) -> dict[tuple[int, int, int, int], int]:
    """Map each detection bbox to the ordinal of its innermost containing parent.

    ``parent_boxes`` is immediate-parent first (from
    :func:`usable_uia_parent_boxes_local`). Rank 0 means inside the immediate
    usable parent; a detection inside no parent gets
    ``UNASSIGNED_UIA_PARENT_RANK``. Returns ``{}`` when there are no parents so
    callers can fall back to color-segment ranking.
    """
    if not parent_boxes or not detections:
        return {}
    out: dict[tuple[int, int, int, int], int] = {}
    for det in detections:
        key = tuple(int(v) for v in det.bbox)
        x, y, w, h = key
        det_cx = x + w // 2
        det_cy = y + h // 2
        rank = UNASSIGNED_UIA_PARENT_RANK
        for ordinal, box in enumerate(parent_boxes):
            if point_in_rect_xywh(det_cx, det_cy, box):
                rank = ordinal
                break
        out[key] = rank
    return out


def _uia_parent_ranks_for_event(
    efp_payload: dict[str, Any] | None,
    all_detections: list[UiDetection],
    *,
    click_xy: tuple[int, int],
    monitor_offset: tuple[int, int],
    image_size: tuple[int, int] | None,
) -> dict[tuple[int, int, int, int], int]:
    """Parent-bbox ranks from a press EFP payload, or ``{}`` when unavailable."""
    if not isinstance(efp_payload, dict) or not all_detections:
        return {}
    boxes = usable_uia_parent_boxes_local(
        efp_payload.get("parents"),
        click_xy=click_xy,
        monitor_offset=monitor_offset,
        leaf_screen_bbox=efp_payload.get("bbox"),
        image_size=image_size,
    )
    ranks = uia_parent_rank_for_detections(boxes, all_detections)
    if ranks and all(v == UNASSIGNED_UIA_PARENT_RANK for v in ranks.values()):
        # No landmark falls in any usable parent: let color segmentation decide.
        return {}
    return ranks


VISION_PATH_REPAIR_REASON = "重播修復改為 UIA"
VISION_PATH_UIA_NOT_UNIQUE_REASON = "UIA 地標無法唯一鎖定目標"
VISION_PATH_WEAK_EFP_OCR_DISAGREE_REASON = "弱 EFP 且 OCR 與 UIA 目標不一致"
VISION_PATH_UIA_PRIMARY_NOT_UIA_REASON = "UIA 路徑的點擊目標不是 UIA 來源"
VISION_PATH_EFP_MISS_REASON = "沒有可用的 EFP"
VISION_PATH_SCROLLBAR_EFP_NO_TRACK_REASON = "滾動條 EFP 無可用軌道"


def _press_efp_opens_uia_hub(element_from_point: dict[str, Any] | None) -> bool:
    """True when press EFP alone opens the UIA analysis hub (no FindAll).

    Delegates to :func:`efp_payload_opens_uia_hub` so the recording LED green
    gate and analysis stay aligned (labeled leaf, structural scrollbar part,
    or legacy ``Position`` thumb + bbox).
    """
    from src.recorder.uia_probe import efp_payload_opens_uia_hub

    return efp_payload_opens_uia_hub(element_from_point)


def _press_efp_is_weak_hub(element_from_point: dict[str, Any] | None) -> bool:
    """True when press-time EFP Name/Value is missing or a weak host generic."""
    if not isinstance(element_from_point, dict):
        return False
    from src.recorder.uia_probe import (
        is_weak_efp_hub_label,
        resolve_usable_uia_probe_label,
    )

    name = str(element_from_point.get("name") or "").strip()
    value = str(element_from_point.get("value") or "").strip()
    label = resolve_usable_uia_probe_label(name=name, value=value)
    if not label:
        return True
    return is_weak_efp_hub_label(label)


def _maybe_demote_uia_path_for_weak_efp_ocr_disagree(
    *,
    vision_timing: dict[str, Any],
    element_from_point: dict[str, Any] | None,
    uia_primary_text: str | None,
    yolo_primary_text: str | None,
) -> bool:
    """Demote UIA→YOLO when weak EFP and OCR nearest hub disagrees with UIA.

    Soft OCR↔UIA agreement (e.g. short OCR vs longer FindAll list-item Name)
    keeps the UIA path. Mutates ``vision_timing`` in place. Returns True when
    demoted.
    """
    if vision_timing.get("vision_path") != "uia":
        return False
    if not _press_efp_is_weak_hub(element_from_point):
        return False
    from src.recorder.uia_probe import ocr_uia_labels_soft_agree

    uia_label = _visible_text(uia_primary_text)
    yolo_label = _visible_text(yolo_primary_text)
    if not uia_label or not yolo_label or ocr_uia_labels_soft_agree(
        yolo_label, uia_label
    ):
        return False
    vision_timing["vision_path"] = "yolo_ocr"
    vision_timing["vision_path_reason"] = VISION_PATH_WEAK_EFP_OCR_DISAGREE_REASON
    vision_timing["recording_uia_sufficient"] = False
    return True


def _detection_meaningful_label(det: UiDetection) -> str:
    """Visible OCR text, else the first icon label, else empty."""
    text = _visible_text(det.text)
    if text:
        return text
    for icon in det.icons if isinstance(det.icons, list) else []:
        if not isinstance(icon, dict):
            continue
        label = str(icon.get("chinese_id") or icon.get("id") or "").strip()
        if label:
            return label
    return ""


def _uia_primary_is_not_uia_sourced(
    primary: UiDetection | None,
    detections: list[UiDetection],
) -> bool:
    """True when a UIA-path primary is named by OCR/YOLO rather than UIA.

    A non-UIA primary whose label equals an injected ``uia_efp`` label is a
    YOLO box that borrowed the EFP Name and stays UIA-named. Unlabeled boxes
    (bare inputs, scrollbar tracks) are not OCR/YOLO
    names, so they are left alone.
    """
    if primary is None:
        return False
    if _is_uia_family_source(_detection_source(primary)):
        return False
    label = _detection_meaningful_label(primary)
    if not label:
        return False
    efp_labels = {
        _detection_meaningful_label(det)
        for det in detections
        if _detection_source(det) == "uia_efp"
    }
    return label not in efp_labels


def _maybe_demote_uia_path_for_non_uia_primary(
    *,
    vision_timing: dict[str, Any],
    uia_primary: UiDetection | None,
    detections: list[UiDetection],
) -> bool:
    """Demote UIA→YOLO when the click primary is an OCR/YOLO-named target.

    Keeps ``（UIA）`` instructions from naming a non-UIA target. Mutates
    ``vision_timing`` in place. Returns True when demoted.
    """
    if vision_timing.get("vision_path") != "uia":
        return False
    if not _uia_primary_is_not_uia_sourced(uia_primary, detections):
        return False
    vision_timing["vision_path"] = "yolo_ocr"
    vision_timing["vision_path_reason"] = VISION_PATH_UIA_PRIMARY_NOT_UIA_REASON
    vision_timing["recording_uia_sufficient"] = False
    return True


_VISION_SECONDS_KEYS = (
    "yolo_s",
    "ocr_s",
    "line_s",
    "uia_input_s",
    "uia_scrollbar_s",
    "uia_text_s",
    "icon_ocr_retry_s",
    "total_s",
    "capture_s",
)


def _attach_vision_path_fields(payload: dict[str, Any], vision_timing: dict[str, Any]) -> None:
    """Persist the recording vision decision next to the YOLO/OCR payload."""
    path = vision_timing.get("vision_path")
    if path in _VISION_PATHS:
        payload["vision_path"] = path
    reason = vision_timing.get("vision_path_reason")
    if isinstance(reason, str) and reason.strip():
        payload["vision_path_reason"] = reason.strip()
    else:
        payload.pop("vision_path_reason", None)
    _attach_vision_timing_fields(payload, vision_timing)


def _attach_vision_timing_fields(
    payload: dict[str, Any],
    vision_timing: dict[str, Any],
) -> None:
    """Copy YOLO/OCR/UIA second timings onto the persisted yolo_ocr payload."""
    for key in _VISION_SECONDS_KEYS:
        raw = vision_timing.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        payload[key] = round(float(raw), 3)
    yolo_s = payload.get("yolo_s")
    if isinstance(yolo_s, (int, float)):
        payload["yolo_elapsed_ms"] = round(float(yolo_s) * 1000.0, 3)
    ocr_s = payload.get("ocr_s")
    if isinstance(ocr_s, (int, float)):
        payload["ocr_elapsed_ms"] = round(float(ocr_s) * 1000.0, 3)
