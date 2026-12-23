"""Build, offset, dedupe, and split detections; retry OCR on empty unknown icons."""

from __future__ import annotations

from typing import Any

import numpy as np

from cua_mcp.char_target import screen_bbox_from_span
from cua_mcp.geometry import (
    boxes_overlap,
    clip_box,
    iou_xywh,
)
from cua_mcp.icon_map import (
    describe_text_icons,
    is_pua_char,
    is_unknown_icon_record,
    text_has_pua,
    text_is_pua_only as _text_is_pua_only,
)
from cua_mcp.read_screen_text.ocr_image import (
    _ocr_boxes_on_bgr,
    ocr_box_with_spans,
    ocr_mode_for_yolo_class,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from cua_mcp.yolo_onnx import (
    PICKER_CLASS_UNKNOWN,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_NAMES,
    YOLO_CLASS_TEXT,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)


def _xyxy_row_to_bbox(row: np.ndarray, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
    x1i, y1i = max(0, int(x1)), max(0, int(y1))
    x2i, y2i = min(img_w, int(x2)), min(img_h, int(y2))
    bw, bh = max(1, x2i - x1i), max(1, y2i - y1i)
    return clip_box(x1i, y1i, bw, bh, img_w, img_h)


def _known_icons_for_text(text: str) -> list[dict[str, Any]] | None:
    """Return icon metadata for mapped PUA codepoints only; omit unmapped/unknown icons."""
    icons = describe_text_icons(text)
    known = [icon for icon in icons if not is_unknown_icon_record(icon)]
    return known if known else None


def _resolve_ocr_class_id(class_id: int, text_value: str) -> int:
    """
    Reclassify ambiguous OCR results as ``unknown``.

    - PUA-only OCR with no known ``icon_map`` labels (any YOLO class)
    - YOLO ``element`` with empty OCR (no glyph decoded)
    - YOLO ``element`` whose OCR decode is plain text (no PUA)

    Known-icon PUA keeps the YOLO class.
    """
    if text_value and _text_is_pua_only(text_value) and not _known_icons_for_text(text_value):
        return PICKER_CLASS_UNKNOWN
    if class_id != YOLO_CLASS_ELEMENT:
        return class_id
    if not text_value:
        return PICKER_CLASS_UNKNOWN
    if text_has_pua(text_value):
        return class_id
    return PICKER_CLASS_UNKNOWN


def _detection_from_bbox(
    bbox: tuple[int, int, int, int],
    class_id: int,
    *,
    text: str | None = None,
    icons: list[dict[str, Any]] | None = None,
    source: str | None = None,
    uia_control_type: str | None = None,
) -> UiDetection:
    x, y, w, h = bbox
    cx = x + w // 2
    cy = y + h // 2
    class_name = YOLO_CLASS_NAMES.get(class_id, str(class_id))
    if icons is None and text:
        icons = _known_icons_for_text(text)
    return UiDetection(
        bbox=bbox,
        cx=cx,
        cy=cy,
        class_id=class_id,
        class_name=class_name,
        text=text,
        icons=icons if icons else None,
        source=source,
        uia_control_type=uia_control_type or None,
    )


def _offset_detection(det: UiDetection, left: int, top: int) -> UiDetection:
    x, y, w, h = det.bbox
    return UiDetection(
        bbox=(x + left, y + top, w, h),
        cx=det.cx + left,
        cy=det.cy + top,
        class_id=det.class_id,
        class_name=det.class_name,
        text=det.text,
        icons=det.icons,
        source=det.source,
        uia_control_type=det.uia_control_type,
    )


# Drop near-duplicate YOLO/OCR candidates when boxes heavily overlap and share
# the same OCR text / icon labels (e.g. two 星號、我的最愛 boxes on one star).
DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD: float = 0.5


def _prefer_replace_xywh_boxes(
    yolo_boxes: list[tuple[int, int, int, int]],
    uia_boxes: list[tuple[int, int, int, int]],
    *,
    iou_threshold: float = DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Prefer UIA boxes; drop YOLO boxes that overlap any UIA box by IoU.

    Returns ``(merged_boxes, uia_boxes_kept)`` where ``merged_boxes`` is UIA
    first then remaining YOLO, and ``uia_boxes_kept`` is the UIA list used for
    ``source=\"uia\"`` tagging (empty when UIA was empty).
    """
    if not uia_boxes:
        return list(yolo_boxes), []
    kept_uia = [
        (int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in uia_boxes
    ]
    remaining_yolo: list[tuple[int, int, int, int]] = []
    for box in yolo_boxes:
        yolo_box = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        if any(
            iou_xywh(yolo_box, uia_box) > iou_threshold for uia_box in kept_uia
        ):
            continue
        remaining_yolo.append(yolo_box)
    return kept_uia + remaining_yolo, kept_uia


def _detection_content_key(det: UiDetection) -> tuple[str, str]:
    """Identity used for overlap dedupe: OCR text plus sorted icon chinese_ids."""
    text = (det.text or "").strip()
    icon_ids = ",".join(
        sorted(
            str(ii.get("chinese_id", ""))
            for ii in (det.icons or [])
            if ii.get("chinese_id")
        )
    )
    return text, icon_ids


def _is_unknown_detection(det: UiDetection) -> bool:
    return det.class_id == PICKER_CLASS_UNKNOWN or det.class_name == "unknown"


def _has_actual_icon_labels(det: UiDetection) -> bool:
    return bool(
        det.icons
        and any(str(ii.get("chinese_id", "")).strip() for ii in det.icons)
    )


def _has_actual_visible_text(det: UiDetection) -> bool:
    text = (det.text or "").strip()
    return bool(text and not _text_is_pua_only(text))


def _is_element_with_icon_labels(det: UiDetection) -> bool:
    return (
        det.class_id == YOLO_CLASS_ELEMENT or det.class_name == "element"
    ) and _has_actual_icon_labels(det)


def _is_text_with_ocr_text(det: UiDetection) -> bool:
    return (
        det.class_id == YOLO_CLASS_TEXT or det.class_name == "text"
    ) and _has_actual_visible_text(det)


def _detection_preference_score(det: UiDetection) -> tuple[int, int, int, int, int]:
    """Higher score is kept when two overlapping detections compete.

    Prefer informative boxes over ``unknown``: icons / visible OCR text / ``text``
    class rank above empty unknowns; larger area is the final tie-breaker.
    """
    not_unknown = 0 if _is_unknown_detection(det) else 1
    has_icons = 1 if _has_actual_icon_labels(det) else 0
    has_visible_text = 1 if _has_actual_visible_text(det) else 0
    is_text_class = 1 if det.class_id == YOLO_CLASS_TEXT or det.class_name == "text" else 0
    area = int(det.bbox[2]) * int(det.bbox[3])
    return (not_unknown, has_icons, has_visible_text, is_text_class, area)


def _detections_are_content_duplicates(a: UiDetection, b: UiDetection) -> bool:
    """True when ``a`` and ``b`` share the same text/icon identity (or blank same-class)."""
    key_a = _detection_content_key(a)
    key_b = _detection_content_key(b)
    if key_a != key_b:
        return False
    if key_a != ("", ""):
        return True
    return a.class_id == b.class_id


def _detections_compete_for_overlap_dedupe(a: UiDetection, b: UiDetection) -> bool:
    """True when overlap dedupe should keep only the more informative of ``a``/``b``."""
    # Element icons and OCR text boxes are complementary — keep both.
    if (
        _is_element_with_icon_labels(a) and _is_text_with_ocr_text(b)
    ) or (
        _is_text_with_ocr_text(a) and _is_element_with_icon_labels(b)
    ):
        return False
    if _detections_are_content_duplicates(a, b):
        return True
    # Ambiguous ``unknown`` under a richer OCR/text/element box → drop unknown.
    return _is_unknown_detection(a) != _is_unknown_detection(b)


def _dedupe_overlapping_detections(
    detections: list[UiDetection],
    *,
    iou_threshold: float = DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD,
) -> list[UiDetection]:
    """
    Keep one detection per heavily overlapping competing group.

    Candidates are compared by IoU of ``(x, y, w, h)`` boxes. When IoU exceeds
    ``iou_threshold`` and the pair competes (same OCR/icon content, blank
    same-class, or ``unknown`` vs a more informative class), only the preferred
    detection is kept — icons / visible text / ``text`` over ``unknown``.
    """
    if len(detections) < 2:
        return detections

    order = sorted(
        range(len(detections)),
        key=lambda i: _detection_preference_score(detections[i]),
        reverse=True,
    )
    kept: list[int] = []
    for i in order:
        det = detections[i]
        if any(
            iou_xywh(det.bbox, detections[j].bbox) > iou_threshold
            and _detections_compete_for_overlap_dedupe(det, detections[j])
            for j in kept
        ):
            continue
        kept.append(i)
    kept.sort()
    return [detections[i] for i in kept]


def _pua_char_count(text: str) -> int:
    return sum(1 for ch in text or "" if is_pua_char(ch))


def _split_multi_icon_element_detection(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    text_value: str,
) -> list[UiDetection] | None:
    """Split a PUA-only multi-icon element box into one detection per icon.

    Returns ``None`` when splitting does not apply or span OCR yields no usable
    PUA spans (caller should keep the combined detection).
    """
    if not _text_is_pua_only(text_value) or _pua_char_count(text_value) < 2:
        return None
    mode = ocr_mode_for_yolo_class(YOLO_CLASS_ELEMENT)
    _decoded, spans = ocr_box_with_spans(bgr, bbox, mode=mode)
    if not spans:
        return None
    img_h, img_w = bgr.shape[:2]
    split: list[UiDetection] = []
    for span in spans:
        if not is_pua_char(span.char):
            continue
        child_bbox = screen_bbox_from_span(bbox, span, img_w=img_w, img_h=img_h)
        resolved_cls = _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, span.char)
        split.append(
            _detection_from_bbox(child_bbox, resolved_cls, text=span.char)
        )
    return split if split else None


# Second-pass OCR for empty-OCR ``unknown`` icons: modest expand, stop before text.
_UNKNOWN_ICON_RETRY_EXTRA_MARGIN = 2
# Per-side pads ``(left, top, right, bottom)`` tried in order until one yields a
# single known-icon PUA. First: uniform +2; then +4 on exactly two sides.
_UNKNOWN_ICON_RETRY_SIDE_MARGINS: tuple[tuple[int, int, int, int], ...] = (
    (2, 2, 2, 2),  # +2 all sides
    (4, 0, 4, 0),  # +4 left+right
    (0, 4, 0, 4),  # +4 top+bottom
    (4, 4, 0, 0),  # +4 left+top
    (0, 0, 4, 4),  # +4 right+bottom
)


def _is_empty_unknown_detection(det: UiDetection) -> bool:
    """True for ``unknown`` detections with no OCR text and no icon metadata."""
    if not _is_unknown_detection(det):
        return False
    if (det.text or "").strip():
        return False
    if det.icons:
        return False
    return True


def _expand_bbox_avoiding_text(
    bbox: tuple[int, int, int, int],
    text_boxes: list[tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    *,
    extra_margin: int = _UNKNOWN_ICON_RETRY_EXTRA_MARGIN,
    side_margins: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Expand ``bbox`` by side pads, shrinking sides that would overlap text.

    ``side_margins`` is ``(left, top, right, bottom)``. When omitted, each side
    uses ``extra_margin`` (legacy uniform expand).

    Never shrinks below the original ``bbox``. Result is clipped to the image.
    Only the expanded portion of each side is retracted when that side's pad
    would intersect a text box (same-row text trims left/right only).
    """
    ox, oy, ow, oh = bbox
    ox2, oy2 = ox + ow, oy + oh
    if side_margins is None:
        left = top = right = bottom = int(extra_margin)
    else:
        left, top, right, bottom = (int(v) for v in side_margins)
    x1 = ox - left
    y1 = oy - top
    x2 = ox2 + right
    y2 = oy2 + bottom
    x1, y1, ew, eh = clip_box(x1, y1, x2 - x1, y2 - y1, img_w, img_h)
    x2, y2 = x1 + ew, y1 + eh

    for tx, ty, tw, th in text_boxes:
        if not boxes_overlap((x1, y1, x2 - x1, y2 - y1), (tx, ty, tw, th)):
            continue
        tx2, ty2 = tx + tw, ty + th
        # Retract only the expanded pad on each side when that pad hits text.
        if x2 > ox2 and tx < x2 and tx2 > ox2 and ty < y2 and ty2 > y1:
            x2 = min(x2, max(ox2, tx))
        if x1 < ox and tx2 > x1 and tx < ox and ty < y2 and ty2 > y1:
            x1 = max(x1, min(ox, tx2))
        if y2 > oy2 and ty < y2 and ty2 > oy2 and tx < x2 and tx2 > x1:
            y2 = min(y2, max(oy2, ty))
        if y1 < oy and ty2 > y1 and ty < oy and tx < x2 and tx2 > x1:
            y1 = max(y1, min(oy, ty2))

    x1 = min(x1, ox)
    y1 = min(y1, oy)
    x2 = max(x2, ox2)
    y2 = max(y2, oy2)
    return clip_box(x1, y1, x2 - x1, y2 - y1, img_w, img_h)


def _single_known_icon_pua(text_value: str) -> str | None:
    """Return the sole known-icon PUA in ``text_value``, else ``None``.

    Rejects empty, plain text, multi-PUA, unmapped PUA, and ``unknown_icon``.
    """
    text = (text_value or "").strip()
    if not text or not _text_is_pua_only(text) or _pua_char_count(text) != 1:
        return None
    if _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, text) == PICKER_CLASS_UNKNOWN:
        return None
    if not _known_icons_for_text(text):
        return None
    return text


def _retry_empty_unknown_icon_ocr(
    bgr: np.ndarray,
    candidates: list[UiDetection],
) -> list[UiDetection]:
    """
    Re-OCR empty ``unknown`` detections with several modestly expanded crops.

    Tries :data:`_UNKNOWN_ICON_RETRY_SIDE_MARGINS` in order (uniform +2, then
    four +4-on-two-sides variants). Uses icon decode and ``margin=0`` on
    already-clamped crops so the default OCR pad cannot bleed into neighboring
    text. Stored detection bboxes stay as the original YOLO boxes.

    Upgrades only when a variant yields exactly one known-icon PUA; otherwise
    leaves the empty unknown unchanged.
    """
    retry_indices = [
        i for i, det in enumerate(candidates) if _is_empty_unknown_detection(det)
    ]
    if not retry_indices:
        return candidates

    img_h, img_w = bgr.shape[:2]
    text_boxes = [
        det.bbox
        for det in candidates
        if (
            (det.class_id == YOLO_CLASS_TEXT or det.class_name == "text")
            and _has_actual_visible_text(det)
        )
    ]
    crop_boxes: list[tuple[int, int, int, int]] = []
    crop_owners: list[int] = []
    for idx in retry_indices:
        for side_margins in _UNKNOWN_ICON_RETRY_SIDE_MARGINS:
            crop_boxes.append(
                _expand_bbox_avoiding_text(
                    candidates[idx].bbox,
                    text_boxes,
                    img_w,
                    img_h,
                    side_margins=side_margins,
                )
            )
            crop_owners.append(idx)

    mode = ocr_mode_for_yolo_class(YOLO_CLASS_ELEMENT)
    ocr_preds = _ocr_boxes_on_bgr(bgr, crop_boxes, mode=mode, margin=0)

    preds_by_idx: dict[int, list[str]] = {idx: [] for idx in retry_indices}
    for owner, preds in zip(crop_owners, ocr_preds, strict=True):
        preds_by_idx[owner].append("".join(preds).strip())

    replacements: dict[int, list[UiDetection]] = {}
    for idx in retry_indices:
        chosen: str | None = None
        for text_value in preds_by_idx[idx]:
            chosen = _single_known_icon_pua(text_value)
            if chosen is not None:
                break
        if chosen is None:
            continue
        resolved_cls = _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, chosen)
        replacements[idx] = [
            _detection_from_bbox(candidates[idx].bbox, resolved_cls, text=chosen)
        ]

    _log_info(
        "move_mouse: unknown icon OCR retry "
        f"count={len(retry_indices)} variants={len(_UNKNOWN_ICON_RETRY_SIDE_MARGINS)} "
        f"upgraded={len(replacements)}"
    )
    if not replacements:
        return candidates

    result: list[UiDetection] = []
    for i, det in enumerate(candidates):
        if i in replacements:
            result.extend(replacements[i])
        else:
            result.append(det)
    return result
