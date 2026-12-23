"""
Unified mouse target selection: YOLO (text, element, input, scrollbar) + OCR + LLM filter/pick.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
import math
import os
import re
import threading
import time
import unicodedata
from collections.abc import Iterator
from typing import Any

import cv2
import numpy as np

from cua_mcp.char_target import resolve_char_screen_point, screen_bbox_from_span
from cua_mcp.geometry import (
    boxes_overlap,
    clip_box,
    iou_xywh,
    merge_same_line_boxes,
    point_in_rect_xywh,
)
from cua_mcp.input_box_rectangles import merge_yolo_inputs_with_line_rectangles
from cua_mcp.instruction_offset import (
    hub_phrase_from_match_fields,
    parse_mouse_target_instruction,
    split_vision_mode,
)
from cua_mcp.scrollbar_arrows import point_from_scrollbar_percent
from cua_mcp.icon_map import (
    describe_text_icons,
    is_pua_char,
    is_unknown_icon_record,
    text_has_pua,
    text_is_pua_only as _text_is_pua_only,
)
from cua_mcp.read_screen_text.ocr_image import (
    _expand_box,
    _ocr_boxes_on_bgr,
    ocr_box_with_spans,
    ocr_mode_for_yolo_class,
)
from cua_mcp.caption_buttons import (
    caption_button_cell_screen_rect,
    caption_role_from_instruction,
    relabel_caption_button_detections,
    resolve_caption_button_mouse_point,
)
from cua_mcp.scrollbar_arrows import (
    create_scrollbars_from_arrow_pairs,
    drop_scrollbars_without_arrow_ends,
    fit_scrollbar_bboxes_to_arrow_controls,
    merge_overlapping_scrollbars,
    scrollbar_orientation,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _ANCHOR_SUFFIX_BY_CLASS,
    _assign_exclusive_neighbors_to_anchors,
    _describe_ui_candidate_functions,
    _format_ui_candidates_text,
    _select_center_with_functions,
    _select_center_with_llm,
    _sort_detections_reading_order,
)
from src.common.io_utils import imread_bgr, imwrite_bgr, write_json
from src.common.run_control import (
    notify_step_progress,
    notify_step_targets,
    notify_step_vision_path,
)
from src.common.nearby_side import (
    NearbyHint,
    anchor_satisfies_side,
    extract_nearby_hints_from_instruction,
    merge_nearby_hints,
    nearby_hints_to_labels,
    nearby_hints_to_phrases,
    normalize_nearby_hints,
)
from cua_mcp.yolo_onnx import (
    DEFAULT_CONF_YOLOV26_END2END,
    MOUSE_TARGET_CLASS_IDS,
    PICKER_CLASS_UNKNOWN,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_NAMES,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
    run_yolo_onnx_end2end,
)
from src.common.monitor_prompt import selected_eye_monitor_indices
from src.common.run_state import (
    RunStateManager,
    get_run_state_manager,
    log_info_if_ready as _log_info,
    ts_name,
)
from src.eye.capture import active_monitor_offset, grab_monitor_bgr, monitor_details


DEFAULT_OCR_ROI_PAD = 0
# YOLO boxes must overlap at least this much before identical screen pixels
# can reuse the previous frame's OCR string.
OCR_REUSE_MIN_IOU = 0.85


def _run_manager() -> RunStateManager:
    """Always resolve the current singleton (never cache): ``reset_run_state_manager`` replaces it."""
    return get_run_state_manager()


@dataclass(frozen=True)
class _MouseVisionPlan:
    """Instruction-guided shortcuts for capture-time YOLO/OCR work."""

    ocr_class_ids: frozenset[int]
    refine_with_uia: bool

    def describe(self) -> str:
        if not self.ocr_class_ids:
            ocr = "none"
        else:
            names = []
            for cls_id in sorted(self.ocr_class_ids):
                names.append(YOLO_CLASS_NAMES.get(cls_id, str(cls_id)))
            ocr = ",".join(names)
        return f"ocr_classes={ocr} refine_with_uia={self.refine_with_uia}"


def _mouse_vision_plan(
    instruction: str,
    nearby_objects: list[str] | None = None,
) -> _MouseVisionPlan:
    """Derive OCR plan from raw instruction text (no LLM wait).

    Hub scripts mark targets as ``…文字`` / ``…圖示`` / ``輸入欄`` / ``滾動條``.
    Ambiguous phrases (no class cue) keep both OCR streams. Class-only input /
    scrollbar targets skip OCR. UIA refine (inputs/scrollbars/text assist) is
    always on when a live hwnd is available.

    Directed nearby landmarks force both text and element OCR even when every
    phrase says only ``文字`` or only ``圖示``: the real control may be the
    other class at the same place (e.g. 「此」文字 vs 網格檢視).
    """
    phrases: list[str] = []
    _mode, raw = split_vision_mode((instruction or "").strip())
    raw = raw.strip()
    if raw:
        phrases.append(raw)
    if nearby_objects:
        phrases.extend(
            p.strip() for p in nearby_objects if isinstance(p, str) and p.strip()
        )
    nearby_hints = list(extract_nearby_hints_from_instruction(raw))
    if nearby_objects:
        nearby_hints.extend(normalize_nearby_hints(nearby_objects))
    for hint in nearby_hints:
        label = (hint.label or "").strip()
        if label:
            phrases.append(label)

    need_text = False
    need_icon = False
    ambiguous = False
    for phrase in phrases:
        if "文字" in phrase:
            need_text = True
        elif "圖示" in phrase or "元素" in phrase:
            need_icon = True
        elif "輸入欄" in phrase or "滾動條" in phrase:
            continue
        else:
            # No class cue in this phrase — may need either OCR stream.
            ambiguous = True

    if ambiguous or (need_text and need_icon):
        ocr_ids: frozenset[int] = frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    elif need_text:
        ocr_ids = frozenset({YOLO_CLASS_TEXT})
    elif need_icon:
        ocr_ids = frozenset({YOLO_CLASS_ELEMENT})
    else:
        ocr_ids = frozenset()

    directed_nearby = any(hint.side is not None for hint in nearby_hints)
    if directed_nearby and ocr_ids in (
        frozenset({YOLO_CLASS_TEXT}),
        frozenset({YOLO_CLASS_ELEMENT}),
    ):
        ocr_ids = frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})

    return _MouseVisionPlan(ocr_class_ids=ocr_ids, refine_with_uia=True)


# Control types whose UIA box replaces / refines YOLO ``input`` / ``scrollbar`` boxes.
_LIVE_UIA_SCAN_CONTROL_TYPES: frozenset[str] = frozenset(
    {"input", "combo_box", "scrollbar", "edit", "document", "spinner", "slider"}
)


def _live_uia_scan_needed(
    instruction: str,
    nearby_objects: list[str] | None,
    control_type_token: str | None,
    *,
    track_percent: Any | None = None,
) -> tuple[bool, str]:
    """Whether the live UIA input/scrollbar FindAll can change this move's result.

    The scan (``list_uia_input_and_scrollbar_boxes_image_local``) only prefer-replaces
    YOLO ``input`` / ``scrollbar`` boxes. Text / icon / button targets never read it,
    yet it costs seconds on large WinForms trees. Returns ``(needed, reason)``.
    """
    token = str(control_type_token or "").strip().lower()
    if track_percent is not None:
        return True, "track_percent"
    if token in _LIVE_UIA_SCAN_CONTROL_TYPES:
        return True, f"control_type={token}"
    _mode, raw = split_vision_mode((instruction or "").strip())
    phrases = [raw.strip()] + [
        p.strip() for p in (nearby_objects or []) if isinstance(p, str) and p.strip()
    ]
    for phrase in phrases:
        if "輸入欄" in phrase or "輸入框" in phrase or "滾動條" in phrase:
            return True, "input_or_scrollbar_phrase"
    if token:
        return False, f"control_type={token}"
    # No control type: only skip when the target phrase names a text / icon class.
    if any(cue in raw for cue in ("文字", "圖示", "元素")):
        return False, "text_or_icon_target"
    return True, "ambiguous_target"


def _live_uia_scan_kwargs(needed: bool) -> dict[str, Any]:
    """Only pass ``live_uia_scan`` when skipping (default stays armed)."""
    return {} if needed else {"live_uia_scan": False}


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


def _round_timing_s(value: float) -> float:
    return round(max(0.0, float(value)), 3)


def _normalize_ocr_roi_xywh(raw: Any) -> list[int] | None:
    """Return image-local ``[x, y, w, h]`` when ``raw`` is a 4-number ROI."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        return [int(v) for v in raw]
    except (TypeError, ValueError):
        return None


def _vision_roi_fields(vision: dict[str, Any]) -> dict[str, Any]:
    """Pull ``ocr_roi`` / ``ocr_rois`` from a vision timing dict for tool results."""
    out: dict[str, Any] = {}
    single = _normalize_ocr_roi_xywh(vision.get("ocr_roi"))
    if single is not None:
        out["ocr_roi"] = single
    raw_list = vision.get("ocr_rois")
    if isinstance(raw_list, list):
        rois = [
            roi
            for item in raw_list
            for roi in (_normalize_ocr_roi_xywh(item),)
            if roi is not None
        ]
        if rois:
            out["ocr_rois"] = rois
            if "ocr_roi" not in out and len(rois) == 1:
                out["ocr_roi"] = rois[0]
    pad = vision.get("ocr_roi_pad")
    if isinstance(pad, (int, float)):
        out["ocr_roi_pad"] = int(pad)
    return out


def _ocr_reuse_count_fields(source: dict[str, Any]) -> dict[str, int]:
    """Copy OCR box reuse / UIA text-assist counts when present as integers."""
    out: dict[str, int] = {}
    for key in (
        "ocr_reused",
        "ocr_fresh",
        "uia_text_orphans",
        "uia_text_ocr_skipped",
    ):
        raw = source.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int):
            continue
        out[key] = int(raw)
    return out


def _timing_payload_with_roi(
    *,
    yolo_s: float,
    line_s: float,
    ocr_s: float,
    total_s: float,
    ocr_roi: tuple[int, int, int, int] | None = None,
    ocr_roi_pad: int | None = None,
    ocr_reused: int | None = None,
    ocr_fresh: int | None = None,
    uia_text_orphans: int | None = None,
    uia_text_ocr_skipped: int | None = None,
    icon_ocr_retry_s: float = 0.0,
    uia_input_s: float = 0.0,
    uia_scrollbar_s: float = 0.0,
    uia_text_s: float = 0.0,
) -> dict[str, Any]:
    """Build a per-monitor vision timing dict, optionally including the OCR ROI."""
    payload: dict[str, Any] = {
        "yolo_s": yolo_s,
        "line_s": line_s,
        "uia_input_s": uia_input_s,
        "uia_scrollbar_s": uia_scrollbar_s,
        "uia_text_s": uia_text_s,
        "ocr_s": ocr_s,
        "icon_ocr_retry_s": icon_ocr_retry_s,
        "total_s": total_s,
    }
    roi = _normalize_ocr_roi_xywh(ocr_roi)
    if roi is not None:
        payload["ocr_roi"] = roi
    if ocr_roi_pad is not None:
        payload["ocr_roi_pad"] = int(ocr_roi_pad)
    if ocr_reused is not None:
        payload["ocr_reused"] = int(ocr_reused)
    if ocr_fresh is not None:
        payload["ocr_fresh"] = int(ocr_fresh)
    if uia_text_orphans is not None:
        payload["uia_text_orphans"] = int(uia_text_orphans)
    if uia_text_ocr_skipped is not None:
        payload["uia_text_ocr_skipped"] = int(uia_text_ocr_skipped)
    return payload


def _notify_replay_phase(
    phase: str,
    *,
    vision_path: str | None = None,
) -> None:
    """Publish a coarse live phase for the replay「重播中」badge (best-effort).

    When ``vision_path`` is set, also publish the UIA / YOLO+OCR row so the
    amber badge shows which select path the current action is under.
    """
    if vision_path is not None:
        _notify_replay_vision_path(vision_path)
    try:
        notify_step_progress(phase)
    except Exception:
        pass


def _replay_vision_path_label(vision_path: str | None) -> str:
    """Map ``timing.vision_path`` to the amber-badge label (UIA / YOLO+OCR)."""
    key = str(vision_path or "").strip().lower()
    if key == "yolo_ocr":
        return "YOLO+OCR"
    if key == "uia" or key.startswith("uia_"):
        return "UIA"
    return ""


def _notify_replay_vision_path(vision_path: str | None) -> None:
    """Publish the live resolve path for the replay「重播中」badge (best-effort)."""
    label = _replay_vision_path_label(vision_path)
    if not label:
        return
    try:
        notify_step_vision_path(label)
    except Exception:
        pass


def _truncate_overlay_target(text: str, *, max_len: int = 36) -> str:
    cleaned = " ".join(str(text or "").split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _replay_primary_targets_for_overlay(
    *,
    parsed_anchor: str,
    anchor_text: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    ocr_fallback: Any | None = None,
) -> tuple[str, str]:
    """Return ``(efp_target, yolo_ocr_target)`` labels for the amber replay badge.

    ``parsed_anchor`` is the anchor already produced by the locator's own
    instruction parse, so this does not re-parse the instruction.
    """
    efp_raw = str(recorded_efp_name or "").strip() or str(recorded_efp_value or "").strip()
    efp_target = _truncate_overlay_target(efp_raw)

    yolo_raw = ""
    if ocr_fallback is not None:
        fb_inst = str(getattr(ocr_fallback, "instruction", "") or "").strip()
        if fb_inst:
            try:
                fb_anchor = parse_mouse_target_instruction(fb_inst)[0]
            except Exception:
                fb_anchor = ""
            yolo_raw = str(fb_anchor or "").strip() or fb_inst
    if not yolo_raw:
        yolo_raw = str(anchor_text or "").strip() or str(parsed_anchor or "").strip()
    yolo_target = _truncate_overlay_target(yolo_raw)
    return efp_target, yolo_target


def _notify_replay_primary_targets(
    *,
    parsed_anchor: str,
    anchor_text: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    ocr_fallback: Any | None = None,
) -> None:
    """Publish EFP and YOLO+OCR primary targets for the amber replay badge."""
    efp_target, yolo_target = _replay_primary_targets_for_overlay(
        parsed_anchor=parsed_anchor,
        anchor_text=anchor_text,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        ocr_fallback=ocr_fallback,
    )
    try:
        notify_step_targets(efp_target, yolo_target)
    except Exception:
        pass


def _add_vision_phase_timing(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Accumulate YOLO/line/OCR phase seconds (and ROIs) from one monitor into ``dst``."""
    for key in (
        "yolo_s",
        "line_s",
        "uia_input_s",
        "uia_scrollbar_s",
        "uia_text_s",
        "ocr_s",
        "icon_ocr_retry_s",
        "total_s",
    ):
        raw = src.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            dst[key] = float(dst.get(key, 0.0)) + float(raw)
    for key in (
        "ocr_reused",
        "ocr_fresh",
        "uia_text_orphans",
        "uia_text_ocr_skipped",
    ):
        raw = src.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int):
            continue
        previous = dst.get(key, 0)
        if isinstance(previous, bool) or not isinstance(previous, int):
            previous = 0
        dst[key] = int(previous) + int(raw)
    roi = _normalize_ocr_roi_xywh(src.get("ocr_roi"))
    if roi is not None:
        rois = dst.setdefault("ocr_rois", [])
        if isinstance(rois, list):
            rois.append(roi)
        if "ocr_roi" not in dst:
            dst["ocr_roi"] = roi
    if "ocr_roi_pad" not in dst:
        pad = src.get("ocr_roi_pad")
        if isinstance(pad, (int, float)):
            dst["ocr_roi_pad"] = int(pad)


_FOLDED_PASS_KEYS: tuple[str, ...] = (
    "yolo_s",
    "line_s",
    "uia_input_s",
    "uia_scrollbar_s",
    "uia_text_s",
    "ocr_s",
    "icon_ocr_retry_s",
)


def _vision_pass_wall_s(vision: dict[str, Any]) -> float:
    """Wall seconds of one vision pass: YOLO overlaps the live UIA FindAll."""
    def _f(key: str) -> float:
        raw = vision.get(key, 0.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 0.0
        return float(raw)

    return (
        max(_f("yolo_s"), _f("uia_input_s"), _f("uia_scrollbar_s"))
        + _f("line_s")
        + _f("uia_text_s")
        + _f("ocr_s")
        + _f("icon_ocr_retry_s")
    )


def _fold_prior_vision_pass(
    acc: dict[str, Any],
    vision: dict[str, Any],
    capture_s: float,
    *,
    label: str,
) -> None:
    """Bank a vision pass that is about to be replaced into ``acc``."""
    for key in _FOLDED_PASS_KEYS:
        raw = vision.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            acc[key] = float(acc.get(key, 0.0)) + float(raw)
    wall = _vision_pass_wall_s(vision)
    acc["capture_s"] = float(acc.get("capture_s", 0.0)) + float(capture_s)
    acc["wall_s"] = float(acc.get("wall_s", 0.0)) + wall
    acc["passes"] = int(acc.get("passes", 0)) + 1


def _build_move_mouse_timing(
    *,
    total_s: float,
    capture_s: float,
    vision: dict[str, Any],
    parse_s: float,
    select_s: float,
    select_phase: str = "select",
    prior_passes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Structured timing for move_mouse / check_object_exists tool results.

    ``prior_passes`` holds phase seconds from vision passes that were superseded
    (see :func:`_fold_prior_vision_pass`); they are added to the phase totals so
    the reported phases cover the whole wall-clock. ``other_s`` is the leftover
    (sleeps, window match, JSON/OCR-cache work, etc.) after overlap-aware
    accounting (YOLO runs in parallel with the live UIA FindAll).
    """
    prior = prior_passes or {}

    def _pv(key: str) -> float:
        raw = prior.get(key, 0.0)
        extra = (
            float(raw)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool)
            else 0.0
        )
        return float(vision.get(key, 0.0)) + extra

    yolo_s = _round_timing_s(_pv("yolo_s"))
    line_s = _round_timing_s(_pv("line_s"))
    uia_first_s = _round_timing_s(float(vision.get("uia_first_s", 0.0)))
    uia_input_s = _round_timing_s(_pv("uia_input_s"))
    uia_scrollbar_s = _round_timing_s(_pv("uia_scrollbar_s"))
    uia_text_s = _round_timing_s(_pv("uia_text_s"))
    element_from_point_s = _round_timing_s(
        float(vision.get("element_from_point_s", 0.0))
    )
    ocr_s = _round_timing_s(_pv("ocr_s"))
    icon_ocr_retry_s = _round_timing_s(_pv("icon_ocr_retry_s"))
    vision_passes = 1 + int(prior.get("passes", 0) or 0)
    accounted_s = (
        float(capture_s)
        + float(prior.get("capture_s", 0.0) or 0.0)
        + float(vision.get("uia_first_s", 0.0))
        + _vision_pass_wall_s(vision)
        + float(prior.get("wall_s", 0.0) or 0.0)
        + float(element_from_point_s)
        + float(parse_s)
        + float(select_s)
    )
    capture_s = _round_timing_s(
        float(capture_s) + float(prior.get("capture_s", 0.0) or 0.0)
    )
    other_s = _round_timing_s(max(0.0, float(total_s) - accounted_s))
    parse_s = _round_timing_s(parse_s)
    select_s = _round_timing_s(select_s)
    total_s = _round_timing_s(total_s)
    roi_fields = _vision_roi_fields(vision)
    reuse_fields = _ocr_reuse_count_fields(vision)
    yolo_phase: dict[str, Any] = {"name": "yolo", "seconds": yolo_s, **roi_fields}
    ocr_phase: dict[str, Any] = {"name": "ocr", "seconds": ocr_s, **roi_fields, **reuse_fields}
    efp_phase: dict[str, Any] = {
        "name": "element_from_point",
        "seconds": element_from_point_s,
    }
    efp_n = vision.get("element_from_point_n")
    if isinstance(efp_n, int) and not isinstance(efp_n, bool):
        efp_phase["calls"] = int(efp_n)
    phases: list[dict[str, Any]] = [
        {"name": "capture", "seconds": capture_s},
        {"name": "uia_first", "seconds": uia_first_s},
        yolo_phase,
        {"name": "line_refine", "seconds": line_s, **roi_fields},
        {"name": "uia_input", "seconds": uia_input_s, **roi_fields},
        {"name": "uia_scrollbar", "seconds": uia_scrollbar_s, **roi_fields},
        {"name": "uia_text", "seconds": uia_text_s, **roi_fields},
        ocr_phase,
        {"name": "icon_ocr_retry", "seconds": icon_ocr_retry_s},
        efp_phase,
        {"name": "other_unmeasured", "seconds": other_s},
        {"name": "parse_instruction", "seconds": parse_s, "overlapped": False},
        {"name": select_phase, "seconds": select_s},
    ]
    result: dict[str, Any] = {
        "other_s": other_s,
        "vision_passes": vision_passes,
        "total_s": total_s,
        "capture_s": capture_s,
        "uia_first_s": uia_first_s,
        "yolo_s": yolo_s,
        "line_s": line_s,
        "uia_input_s": uia_input_s,
        "uia_scrollbar_s": uia_scrollbar_s,
        "uia_text_s": uia_text_s,
        "element_from_point_s": element_from_point_s,
        "ocr_s": ocr_s,
        "icon_ocr_retry_s": icon_ocr_retry_s,
        "parse_s": parse_s,
        "select_s": select_s,
        "phases": phases,
    }
    if isinstance(efp_n, int) and not isinstance(efp_n, bool):
        result["element_from_point_n"] = int(efp_n)
    if "uia_first_hit" in vision:
        result["uia_first_hit"] = bool(vision.get("uia_first_hit"))
    if vision.get("vision_path"):
        result["vision_path"] = vision.get("vision_path")
    result.update(roi_fields)
    result.update(reuse_fields)
    return result


def _bbox_center_in_ocr_roi(
    bbox: tuple[int, int, int, int],
    ocr_roi: tuple[int, int, int, int] | None,
    *,
    pad: int = DEFAULT_OCR_ROI_PAD,
) -> bool:
    """True when bbox center is inside padded ``ocr_roi`` (or ROI is unset)."""
    if ocr_roi is None:
        return True
    x, y, w, h = (int(v) for v in bbox)
    return point_in_rect_xywh(x + w * 0.5, y + h * 0.5, ocr_roi, pad=pad)


def _point_outside_roi_xywh(
    x: float,
    y: float,
    roi: tuple[int, int, int, int],
) -> bool:
    """True when ``(x, y)`` is outside ``roi`` xywh (no pad)."""
    return not point_in_rect_xywh(x, y, roi, pad=0)


def _landmarks_clearly_outside_window(
    roi: tuple[int, int, int, int] | None,
    centers: list[tuple[float, float]] | None,
) -> bool:
    """True when any recorded landmark center falls outside the window ROI."""
    if roi is None or not centers:
        return False
    return any(_point_outside_roi_xywh(cx, cy, roi) for cx, cy in centers)


def _offset_xyxy_rows(xyxy: np.ndarray, ox: int, oy: int) -> np.ndarray:
    """Translate ``xyxy`` rows by ``(ox, oy)``."""
    if xyxy.size == 0:
        return xyxy
    out = np.asarray(xyxy, dtype=np.float32).copy()
    out[:, 0] += float(ox)
    out[:, 1] += float(oy)
    out[:, 2] += float(ox)
    out[:, 3] += float(oy)
    return out


def _yolo_prefetch_enabled() -> bool:
    """``CUA_YOLO_PREFETCH=0`` disables the background YOLO prefetch."""
    raw = os.environ.get("CUA_YOLO_PREFETCH", "1")
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


def _live_window_yolo_crop(
    click_window: dict[str, Any] | None,
    monitor_index: int,
    bgr: np.ndarray,
    *,
    log_miss: bool = True,
) -> tuple[int, int, int, int] | None:
    """Live-window crop (image-local xywh) for Stage-1 YOLO, or None for full-frame."""
    if click_window is None:
        return None
    from src.recorder.window_snapshot import resolve_live_ocr_roi_local

    img_h, img_w = bgr.shape[:2]
    live_roi = resolve_live_ocr_roi_local(
        click_window,
        image_w=img_w,
        image_h=img_h,
        monitor_offset=active_monitor_offset(monitor_index),
    )
    if live_roi is None:
        if log_miss:
            _log_click_window_live_miss(
                click_window,
                reason=f"no live click_window match monitor={monitor_index}",
            )
        return None
    return live_roi


def _crop_bgr_for_yolo(
    bgr: np.ndarray,
    crop_roi: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Clamp ``crop_roi`` (xywh) to ``bgr``; ``(view, (x0, y0))`` or None if empty."""
    h, w = bgr.shape[:2]
    rx, ry, rw, rh = (int(v) for v in crop_roi)
    rx2 = max(rx, min(w, rx + max(0, rw)))
    ry2 = max(ry, min(h, ry + max(0, rh)))
    rx = max(0, min(rx, w))
    ry = max(0, min(ry, h))
    if rx2 > rx and ry2 > ry:
        return bgr[ry:ry2, rx:rx2], (rx, ry)
    return None


def _normalize_crop_key(
    crop_roi: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    if crop_roi is None:
        return None
    x, y, cw, ch = (int(v) for v in crop_roi)
    return (x, y, cw, ch)


class _YoloPrefetch:
    """Stage-1 YOLO for one frame, started in a background thread.

    The first YOLO pass depends only on the frame, the live-window crop and the
    confidence threshold, not on the UIA result, so it can overlap the UIA
    lookup. Consumers must call :meth:`matches` first; a mismatching frame or
    crop just runs YOLO inline as before, so a wrong prediction is harmless.
    """

    def __init__(
        self,
        bgr: np.ndarray,
        crop_roi: tuple[int, int, int, int],
        conf_threshold: float,
    ) -> None:
        cropped = _crop_bgr_for_yolo(bgr, crop_roi)
        if cropped is None:
            raise ValueError("empty yolo crop")
        self._bgr = bgr
        self._crop_key = _normalize_crop_key(crop_roi)
        self._conf = float(conf_threshold)
        self._input, self._origin = cropped
        self.prefetch_s = 0.0
        self.wait_s = 0.0
        self.hits = 0
        self.submitted_at = time.perf_counter()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-prefetch")
        self._future = executor.submit(self._run)
        # Queued work still runs; the worker thread exits afterwards.
        executor.shutdown(wait=False)

    def _run(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        started = time.perf_counter()
        try:
            xyxy, scores, class_ids = run_yolo_onnx_end2end(
                self._input,
                class_ids=set(MOUSE_TARGET_CLASS_IDS),
                conf_threshold=self._conf,
                enhance_roi=None,
                enhance_roi_pad=0,
            )
            return (
                np.array(xyxy, copy=True),
                np.array(scores, copy=True),
                np.array(class_ids, copy=True),
            )
        finally:
            self.prefetch_s = time.perf_counter() - started

    def matches(
        self,
        bgr: np.ndarray,
        crop_roi: tuple[int, int, int, int] | None,
        conf_threshold: float,
    ) -> bool:
        return (
            bgr is self._bgr
            and _normalize_crop_key(crop_roi) == self._crop_key
            and float(conf_threshold) == self._conf
        )

    def take(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Block for the result in crop coordinates (raises if the run failed)."""
        started = time.perf_counter()
        try:
            xyxy, scores, class_ids = self._future.result()
        finally:
            self.wait_s += time.perf_counter() - started
        self.hits += 1
        return np.array(xyxy, copy=True), np.array(scores, copy=True), np.array(
            class_ids, copy=True
        )

    def timing_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "yolo_prefetch_used": bool(self.hits),
            "yolo_prefetch_s": _round_timing_s(self.prefetch_s),
        }
        if self.hits:
            fields["yolo_prefetch_wait_s"] = _round_timing_s(self.wait_s)
            fields["yolo_overlap_saved_s"] = _round_timing_s(
                max(0.0, self.prefetch_s - self.wait_s)
            )
        return fields


def _subtarget_skip_flags(
    *,
    offset_dx: int,
    offset_dy: int,
    instruction_text: str,
    recorded_efp_name: str | None,
    recorded_efp_value: str | None,
    hub_source: str | None,
    control_type_token: str | None,
) -> tuple[bool, bool, bool, bool]:
    """``(is_offset_click, skip_empty_offset, require_ocr_input, skip_scrollbar)``.

    Leaf/input/scrollbar hubs may still have an in-hub twin. The subtarget YOLO
    pass is skipped for: an empty-EFP relative-offset click (empty-space click
    committed as anchor+(dx,dy)); and a non-offset click on a scrollbar hub (the
    track itself). A non-offset click on an EFP input / combo box runs the pass
    with ``require_ocr_input``: only an OCR match against the twin text may move
    the click off the hub center, since any glyph inside the field probes back
    to the same Edit leaf. Depends only on instruction/recording fields, so it
    can be evaluated before UIA runs.
    """
    is_offset_click = bool(offset_dx or offset_dy) or _is_relative_offset_position(
        instruction_text
    )
    hub = str(hub_source or "").strip().lower()
    ctype = str(control_type_token or "").strip().lower()
    skip_empty_offset = bool(
        is_offset_click
        and not _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    )
    require_ocr_input = bool(
        not is_offset_click and hub == "uia_efp" and ctype in {"input", "combo_box"}
    )
    skip_scrollbar = bool(
        not is_offset_click and hub == "uia_efp" and ctype == "scrollbar"
    )
    return is_offset_click, skip_empty_offset, require_ocr_input, skip_scrollbar


def _yolo_prefetch_kwargs(prefetch: "_YoloPrefetch | None") -> dict[str, Any]:
    """Kwargs for ``_finish_captured_mouse_candidates`` (empty when unused)."""
    return {} if prefetch is None else {"yolo_prefetch": prefetch}


def _should_prefetch_yolo(
    *,
    enabled: bool,
    has_crop: bool,
    ocr_fallback_present: bool,
    skip_subtarget: bool,
    constellation_joint: bool,
) -> bool:
    """Predict whether this step will run the first YOLO pass after UIA.

    Needs the live-window crop (no crop means ``enhance_roi`` is the hub, which
    is only known after UIA). YOLO is expected for the constellation pass and
    for the in-hub subtarget pass.
    """
    if not enabled or not has_crop:
        return False
    return bool(constellation_joint or (ocr_fallback_present and not skip_subtarget))


@dataclass(frozen=True)
class _OcrFrameEntry:
    """One OCR box kept until its pixels change or a new read replaces it."""

    bbox: tuple[int, int, int, int]
    mode: str
    text: tuple[str, ...]


@dataclass(frozen=True)
class _OcrFrameSlot:
    """Latest screenshot and still-valid OCR results for one monitor.

    Entries survive later captures whose ROI does not include them. A capture
    drops an entry when the expanded box pixels differ, and replaces it when a
    new box of the same mode overlaps it and is read again.
    """

    shape: tuple[int, ...]
    bgr: np.ndarray
    entries: tuple[_OcrFrameEntry, ...]


_OCR_FRAME_CACHE: dict[int, _OcrFrameSlot] = {}
_OCR_FRAME_CACHE_LOCK = threading.Lock()


def clear_ocr_frame_cache() -> None:
    """Drop remembered monitor screenshots. Tests use this for isolation."""
    with _OCR_FRAME_CACHE_LOCK:
        _OCR_FRAME_CACHE.clear()


def _store_ocr_frame_cache(
    cache_key: int,
    bgr: np.ndarray,
    entries: list[_OcrFrameEntry],
) -> None:
    slot = _OcrFrameSlot(
        shape=tuple(int(v) for v in bgr.shape),
        bgr=np.array(bgr, copy=True),
        entries=tuple(entries),
    )
    with _OCR_FRAME_CACHE_LOCK:
        _OCR_FRAME_CACHE[cache_key] = slot


def _take_ocr_frame_cache(cache_key: int, shape: tuple[int, ...]) -> _OcrFrameSlot | None:
    """Return the previous slot when its image shape matches, else drop it."""
    with _OCR_FRAME_CACHE_LOCK:
        slot = _OCR_FRAME_CACHE.get(cache_key)
        if slot is None:
            return None
        if slot.shape != shape:
            _OCR_FRAME_CACHE.pop(cache_key, None)
            return None
        return slot


def _ocr_overlap_pixels_equal(
    prev_bgr: np.ndarray,
    prev_box: tuple[int, int, int, int],
    new_bgr: np.ndarray,
    new_box: tuple[int, int, int, int],
) -> bool:
    """True when the expanded boxes share identical pixels at the same coordinates.

    Expansion matches the margin ``_ocr_boxes_on_bgr`` adds before CRNN. A 1-pixel
    box shift on a still screen still matches; a changed glyph does not.
    """
    img_h, img_w = int(new_bgr.shape[0]), int(new_bgr.shape[1])
    if prev_bgr.shape[:2] != (img_h, img_w):
        return False
    px, py, pw, ph = _expand_box(*prev_box, img_w, img_h)
    nx, ny, nw, nh = _expand_box(*new_box, img_w, img_h)
    ix1, iy1 = max(px, nx), max(py, ny)
    ix2, iy2 = min(px + pw, nx + nw), min(py + ph, ny + nh)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    return bool(
        np.array_equal(
            prev_bgr[iy1:iy2, ix1:ix2],
            new_bgr[iy1:iy2, ix1:ix2],
        )
    )


def _retain_unchanged_ocr_entries(
    prev_bgr: np.ndarray,
    entries: tuple[_OcrFrameEntry, ...] | list[_OcrFrameEntry],
    new_bgr: np.ndarray,
) -> list[_OcrFrameEntry]:
    """Drop cached boxes whose expanded pixels differ on ``new_bgr``.

    Checked for every entry, including ones outside this capture's ROI, so a
    label that changes off-screen is not served later from the old string.
    """
    if prev_bgr.shape[:2] != new_bgr.shape[:2]:
        return []
    return [
        entry
        for entry in entries
        if _ocr_overlap_pixels_equal(prev_bgr, entry.bbox, new_bgr, entry.bbox)
    ]


def _match_reused_ocr_entries(
    prev_bgr: np.ndarray,
    prev_entries: tuple[_OcrFrameEntry, ...] | list[_OcrFrameEntry],
    new_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    modes: list[str],
) -> tuple[list[list[str] | None], set[int]]:
    """Map new boxes to cached strings and to the cache indexes those strings used.

    One previous box is given to at most one new box. Higher IoU wins. The pair
    must share a decode mode, overlap by at least :data:`OCR_REUSE_MIN_IOU`, and
    have identical pixels on the intersection of the expanded rects. The returned
    index set contains only pairs that passed the pixel check.
    """
    reused: list[list[str] | None] = [None] * len(boxes)
    used_old: set[int] = set()
    if prev_bgr.shape[:2] != new_bgr.shape[:2] or not prev_entries or not boxes:
        return reused, used_old

    pairs: list[tuple[float, int, int]] = []
    for new_i, (box, mode) in enumerate(zip(boxes, modes, strict=True)):
        for old_i, entry in enumerate(prev_entries):
            if entry.mode != mode:
                continue
            score = iou_xywh(box, entry.bbox)
            if score >= OCR_REUSE_MIN_IOU:
                pairs.append((score, new_i, old_i))
    pairs.sort(key=lambda item: item[0], reverse=True)

    used_new: set[int] = set()
    assigned: dict[int, int] = {}
    for _score, new_i, old_i in pairs:
        if new_i in used_new or old_i in used_old:
            continue
        used_new.add(new_i)
        used_old.add(old_i)
        assigned[new_i] = old_i

    confirmed: set[int] = set()
    for new_i, old_i in assigned.items():
        entry = prev_entries[old_i]
        if _ocr_overlap_pixels_equal(prev_bgr, entry.bbox, new_bgr, boxes[new_i]):
            reused[new_i] = list(entry.text)
            confirmed.add(old_i)
    return reused, confirmed


def _assign_reused_ocr_texts(
    prev_bgr: np.ndarray,
    prev_entries: tuple[_OcrFrameEntry, ...] | list[_OcrFrameEntry],
    new_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    modes: list[str],
) -> list[list[str] | None]:
    """Map each new box to a previous OCR string, or None when it must be read."""
    reused, _used_old = _match_reused_ocr_entries(
        prev_bgr,
        prev_entries,
        new_bgr,
        boxes,
        modes,
    )
    return reused


def _drop_entries_replaced_by_fresh_ocr(
    entries: list[_OcrFrameEntry],
    fresh_boxes: list[tuple[int, int, int, int]],
    fresh_modes: list[str],
) -> list[_OcrFrameEntry]:
    """Drop a cached box when a newly read box of the same mode overlaps it."""
    if not entries or not fresh_boxes:
        return entries
    kept: list[_OcrFrameEntry] = []
    for entry in entries:
        replaced = False
        for box, mode in zip(fresh_boxes, fresh_modes, strict=True):
            if entry.mode == mode and iou_xywh(entry.bbox, box) >= OCR_REUSE_MIN_IOU:
                replaced = True
                break
        if not replaced:
            kept.append(entry)
    return kept


def _recognize_ocr_boxes(
    bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    modes: list[str],
    *,
    cache_key: int | None,
) -> tuple[list[list[str]], int, int]:
    """OCR ``boxes``, reusing identical regions when ``cache_key`` is set.

    Returns ``(predictions, reused_count, fresh_count)``. A missing key never
    reads or writes the monitor cache. A set key keeps prior entries whose
    pixels still match, including boxes outside this capture, and replaces an
    entry when this capture reads an overlapping box.
    """
    if len(modes) != len(boxes):
        raise ValueError(
            f"mode length {len(modes)} does not match box count {len(boxes)}"
        )
    prev_entries: list[_OcrFrameEntry] = []
    reused: list[list[str] | None] = [None] * len(boxes)
    used_old: set[int] = set()
    if cache_key is not None:
        slot = _take_ocr_frame_cache(cache_key, tuple(int(v) for v in bgr.shape))
        if slot is not None:
            prev_entries = _retain_unchanged_ocr_entries(slot.bgr, slot.entries, bgr)
            reused, used_old = _match_reused_ocr_entries(
                slot.bgr,
                prev_entries,
                bgr,
                boxes,
                modes,
            )

    fresh_indices = [i for i, pred in enumerate(reused) if pred is None]
    fresh_boxes = [boxes[i] for i in fresh_indices]
    fresh_modes = [modes[i] for i in fresh_indices]
    fresh_preds = (
        _ocr_boxes_on_bgr(bgr, fresh_boxes, mode=fresh_modes) if fresh_boxes else []
    )
    if len(fresh_preds) != len(fresh_indices):
        raise RuntimeError(
            f"OCR returned {len(fresh_preds)} results for {len(fresh_indices)} boxes"
        )

    preds: list[list[str]] = []
    frame_entries: list[_OcrFrameEntry] = []
    fresh_cursor = 0
    for i, box in enumerate(boxes):
        cached = reused[i]
        if cached is None:
            pred = list(fresh_preds[fresh_cursor])
            fresh_cursor += 1
        else:
            pred = cached
        preds.append(pred)
        frame_entries.append(
            _OcrFrameEntry(bbox=box, mode=modes[i], text=tuple(pred))
        )

    if cache_key is not None:
        retained = [
            entry for index, entry in enumerate(prev_entries) if index not in used_old
        ]
        retained = _drop_entries_replaced_by_fresh_ocr(
            retained,
            fresh_boxes,
            fresh_modes,
        )
        _store_ocr_frame_cache(cache_key, bgr, retained + frame_entries)
    return preds, len(boxes) - len(fresh_indices), len(fresh_indices)


def _vision_debug_layers(
    yolo_boxes: list[dict[str, Any]],
    uia_labeled_texts: list[tuple[tuple[int, int, int, int], str]],
    uia_inputs: list[tuple[int, int, int, int]],
    uia_scrollbars: list[tuple[int, int, int, int]],
) -> dict[str, Any]:
    """Image-local YOLO + UIA boxes for run/recording overlay debug."""
    from src.recorder.uia_probe import unpack_uia_labeled

    uia_boxes: list[dict[str, Any]] = []
    for item in uia_labeled_texts:
        bbox, label, control_type = unpack_uia_labeled(item)
        row: dict[str, Any] = {
            "bbox": [int(v) for v in bbox],
            "class_name": "uia_text",
            "text": str(label or ""),
        }
        if control_type:
            row["control_type"] = control_type
        uia_boxes.append(row)
    uia_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "uia_input", "text": ""}
        for bbox in uia_inputs
    )
    uia_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "uia_scrollbar", "text": ""}
        for bbox in uia_scrollbars
    )
    return {"yolo": list(yolo_boxes), "uia": uia_boxes}


def _ui_detection_candidate_dict(det: UiDetection) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "bbox": [int(v) for v in det.bbox],
        "center": [int(det.cx), int(det.cy)],
        "class_id": det.class_id,
        "class_name": det.class_name,
        "text": det.text,
        "icons": det.icons,
    }
    if det.source:
        payload["source"] = det.source
    if det.uia_control_type:
        payload["uia_control_type"] = det.uia_control_type
    return payload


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


# Class-only anchors (no OCR/icons) need these labels so similarity prefilter
# can keep them when the instruction is e.g. 輸入欄 or 滾動條.
_CLASS_MATCH_LABELS: frozenset[str] = frozenset({"input", "scrollbar"})


def _detection_match_labels(det: UiDetection) -> set[str]:
    """Labels used to find similar candidates: OCR text, icon ids, and class labels.

    For ``input`` / ``scrollbar``, also includes the Chinese class name (輸入欄 /
    滾動條) so class-only anchors survive the similarity prefilter.
    """
    labels: set[str] = set()
    text = (det.text or "").strip()
    if text:
        labels.add(text)
    for icon in det.icons or []:
        chinese_id = str(icon.get("chinese_id", "")).strip()
        if chinese_id:
            labels.add(chinese_id)
    if det.class_name in _CLASS_MATCH_LABELS:
        class_label = _ANCHOR_SUFFIX_BY_CLASS.get(det.class_name, "").strip()
        if class_label:
            labels.add(class_label)
    return labels


def _expand_keep_indices_with_similar(
    detections: list[UiDetection],
    keep_indices: list[int],
) -> list[int]:
    """
    Expand ``keep_indices`` with every detection that shares a text/icon label.

    If the model keeps one ``圖片`` text row, also keep other ``圖片`` text rows and
    element rows whose icon label is ``圖片``. Blank detections (no text/icons) are
    never used as similarity seeds and never matched by label overlap.
    """
    if not keep_indices:
        return []

    seed_labels: set[str] = set()
    for idx in keep_indices:
        if 0 <= idx < len(detections):
            seed_labels |= _detection_match_labels(detections[idx])

    if not seed_labels:
        return list(keep_indices)

    kept = set(keep_indices)
    expanded: list[int] = []
    for i, det in enumerate(detections):
        if i in kept or (_detection_match_labels(det) & seed_labels):
            expanded.append(i)
    return expanded


# Quote/bracket pairs that may wrap a hub target name (e.g. 「擷取」文字).
# Pair forms use distinct open/close; ASCII ``"…"`` uses the same glyph twice.
_SIMILARITY_WRAP_PAIRS: tuple[tuple[str, str], ...] = (
    ("「", "」"),
    ("『", "』"),
    ("【", "】"),
    ("〔", "〕"),
    ("[", "]"),
    ('"', '"'),
)

# Whitespace variants stripped at edges before unwrap; pipe added after unwrap.
_SIMILARITY_WHITESPACE = " \t\n\r\f\v\u00a0\u3000"
_SIMILARITY_EDGE_CHARS = _SIMILARITY_WHITESPACE + "|"
_SIMILARITY_SPACE_FOLD = str.maketrans({"\u00a0": " ", "\u3000": " "})
_SIMILARITY_DASH_FOLD = str.maketrans(
    {
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\uff0d": "-",  # fullwidth hyphen-minus
        "\u2500": "-",  # box drawings light horizontal
    }
)
_SIMILARITY_CJK_PUNCT_FOLD = str.maketrans({"。": ".", "、": ","})
_SIMILARITY_LOOKALIKE_FOLD = str.maketrans({"I": "l", "1": "l", "O": "0"})


def _strip_similarity_edges(text: str, chars: str = _SIMILARITY_EDGE_CHARS) -> str:
    """Strip leading/trailing ``chars`` until stable."""
    while True:
        stripped = text.strip(chars)
        if stripped == text:
            return stripped
        text = stripped


def _canonicalize_similarity_text(text: str) -> str:
    """OCR/typography folds applied after hub-wrapper unwrap."""
    text = _strip_similarity_edges(text)
    if not text:
        return ""
    # Pre-NFKC: fold leaders that NFKC would otherwise turn into ``..`` / leave odd.
    text = text.replace("⋯", "…").replace("‥", "…")
    text = unicodedata.normalize("NFKC", text)
    # Post-NFKC: HORIZONTAL ELLIPSIS compatibility-decomposes to ASCII ``...``.
    text = text.replace("...", "…")
    text = text.translate(_SIMILARITY_SPACE_FOLD)
    text = _strip_similarity_edges(text)
    text = text.translate(_SIMILARITY_DASH_FOLD)
    text = text.translate(_SIMILARITY_CJK_PUNCT_FOLD)
    return text.translate(_SIMILARITY_LOOKALIKE_FOLD)


# Trailing words that mean the wrap is a hub class wrapper (``「X」文字``),
# not part of the accessible name. Longer tokens first for startswith checks.
_HUB_UNWRAP_TRAILING_SUFFIXES: tuple[str, ...] = (
    "清單項目",
    "功能表項目",
    "樹狀項目",
    "資料項目",
    "超連結",
    "輸入欄",
    "滾動條",
    "圖示",
    "按鈕",
    "文字",
    "未知",
    "元素",
)


def _hub_unwrap_trailing_ok(suffix: str) -> bool:
    """True when text after a wrap is empty or a hub class suffix (plus junk)."""
    trailing = _strip_similarity_edges(suffix or "", _SIMILARITY_WHITESPACE)
    if not trailing:
        return True
    return any(
        trailing == word or trailing.startswith(word)
        for word in _HUB_UNWRAP_TRAILING_SUFFIXES
    )


def _normalize_recorded_anchor_label(label: str) -> str:
    """Canonicalize a recorded/UIA name without hub-wrapper unwrap.

    Structured ``anchor_text`` values such as ``[檔案] 索引標籤`` must compare
    equal to the live Name string; treating ``[]`` as a hub wrapper would drop
    the role suffix and break exact match. Shell status tails (running-window
    counts, pinned) are stripped before lookalike folds so ``1`` stays a digit.
    """
    from src.recorder.uia_probe import canonicalize_uia_shell_status_label

    text = _strip_similarity_edges(label or "", _SIMILARITY_WHITESPACE)
    if not text:
        return ""
    return _canonicalize_similarity_text(canonicalize_uia_shell_status_label(text))


def _normalize_similarity_label(label: str) -> str:
    """Normalize a label for similarity matching against OCR / hub queries.

    Unwrap hub wrappers so ``「擷取」文字`` compares as ``擷取`` against raw OCR
    (leftmost pair among ``""`` / ``「」`` / ``『』`` / ``【】`` / ``〔〕`` / ``[]``).
    Unwrap only when the wrap sits inside a longer phrase (spatial landmarks) or
    the trailing text is a hub class suffix — so Office names like
    ``[檔案] 索引標籤`` keep their brackets instead of collapsing to ``檔案``.
    Then canonicalize: strip edge whitespace/``|``, fold ellipsis leaders, NFKC
    (then re-fold ASCII ``...``), space/dash/CJK punct folds, and lookalikes
    ``I``/``1``→``l``, ``O``→``0``. Class-only anchors such as ``輸入欄`` /
    ``滾動條`` are unchanged aside from those folds.
    """
    text = _strip_similarity_edges(label or "", _SIMILARITY_WHITESPACE)
    if not text:
        return ""

    best_start: int | None = None
    best_end: int | None = None
    for open_ch, close_ch in _SIMILARITY_WRAP_PAIRS:
        start = text.find(open_ch)
        if start < 0:
            continue
        end = text.find(close_ch, start + len(open_ch))
        if end <= start:
            continue
        if best_start is None or start < best_start:
            best_start, best_end = start, end

    if best_start is not None and best_end is not None:
        prefix = text[:best_start]
        suffix = text[best_end + 1 :]
        # Embedded wraps (``在「註解」按鈕的左邊``) always unwrap. Edge-only wraps
        # unwrap only when the trailing text is a hub class suffix — not when it
        # is more of the accessible name (``[檔案] 索引標籤``).
        if prefix.strip() or _hub_unwrap_trailing_ok(suffix):
            inner = _strip_similarity_edges(
                text[best_start + 1 : best_end], _SIMILARITY_WHITESPACE
            )
            if inner:
                text = inner
    from src.recorder.uia_probe import canonicalize_uia_shell_status_label

    # Shell status before lookalike folds (``1``→``l`` would break running counts).
    return _canonicalize_similarity_text(canonicalize_uia_shell_status_label(text))


def _sequence_ratio(left: str, right: str) -> float:
    """Case-insensitive ``SequenceMatcher`` ratio for already-normalized strings."""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left.casefold(), right.casefold()).ratio()


def _pipe_aware_normalized_similarity(left_n: str, right_n: str) -> float:
    """Full-string similarity, plus Name|Value head/tail when either side has ``|``.

    Compound UIA labels such as ``異動認列|TopTab|Allot`` must match short OCR
    ``異動認列`` (Name) and ``電腦名稱|lannie-Ubuntu26`` must match Value-only OCR.
    Uses the same first-``|`` split as :func:`split_uia_name_value_label`.
    """
    score = _sequence_ratio(left_n, right_n)
    if "|" not in left_n and "|" not in right_n:
        return score

    from src.recorder.uia_probe import split_uia_name_value_label

    left_name, left_value = split_uia_name_value_label(left_n)
    right_name, right_value = split_uia_name_value_label(right_n)
    candidates = [score]
    if left_name:
        candidates.append(_sequence_ratio(left_name, right_n))
        if right_name:
            candidates.append(_sequence_ratio(left_name, right_name))
    if left_value:
        candidates.append(_sequence_ratio(left_value, right_n))
        if right_value:
            candidates.append(_sequence_ratio(left_value, right_value))
    if right_name:
        candidates.append(_sequence_ratio(left_n, right_name))
    if right_value:
        candidates.append(_sequence_ratio(left_n, right_value))
    return max(candidates)


def _label_similarity(a: str, b: str) -> float:
    """Case-insensitive string similarity in ``[0, 1]``."""
    left = (a or "").strip()
    right = (b or "").strip()
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_n = _normalize_similarity_label(left)
    right_n = _normalize_similarity_label(right)
    if not left_n or not right_n:
        return 0.0
    if left_n == right_n:
        return 1.0
    return _pipe_aware_normalized_similarity(left_n, right_n)


def _recorded_anchor_label_similarity(query: str, label: str) -> float:
    """Similarity for structured ``anchor_text`` (no hub-wrapper unwrap)."""
    left = (query or "").strip()
    right = (label or "").strip()
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_n = _normalize_recorded_anchor_label(left)
    right_n = _normalize_recorded_anchor_label(right)
    if not left_n or not right_n:
        return 0.0
    if left_n == right_n:
        return 1.0
    return _pipe_aware_normalized_similarity(left_n, right_n)


def _detection_similarity_to_query(
    det: UiDetection,
    query: str,
    *,
    recorded_anchor: bool = False,
) -> float:
    """Best similarity between ``query`` and a detection's OCR text / icon ids."""
    query = (query or "").strip()
    if not query:
        return 0.0
    score_fn = (
        _recorded_anchor_label_similarity
        if recorded_anchor
        else _label_similarity
    )
    return max(
        (
            score_fn(query, label)
            for label in _detection_match_labels(det)
            if label
        ),
        default=0.0,
    )


def _detection_exact_match_to_query(
    det: UiDetection,
    query: str,
    *,
    recorded_anchor: bool = False,
) -> bool:
    """True when a detection label equals ``query`` after similarity normalization.

    Used on the UIA path where Name/Value strings are deterministic. Wrapper
    forms such as ``「空白活頁簿」文字`` still match raw ``空白活頁簿``.
    When ``recorded_anchor`` is set, skip hub-wrapper unwrap so Office names
    like ``[檔案] 索引標籤`` stay intact on both sides.
    """
    normalize = (
        _normalize_recorded_anchor_label
        if recorded_anchor
        else _normalize_similarity_label
    )
    query_n = normalize(query or "")
    if not query_n:
        return False
    return any(
        normalize(label) == query_n
        for label in _detection_match_labels(det)
        if label
    )


def _anchor_indices_by_exact_match(
    detections: list[UiDetection],
    anchor: str,
    *,
    recorded_anchor: bool = False,
) -> list[int]:
    """Indices whose labels exactly match ``anchor`` after normalization."""
    if not detections or not (anchor or "").strip():
        return []
    return [
        i
        for i, det in enumerate(detections)
        if _detection_exact_match_to_query(
            det, anchor, recorded_anchor=recorded_anchor
        )
    ]


def _prefilter_detections_by_exact_match(
    detections: list[UiDetection],
    anchor: str,
    nearby: list[str],
    *,
    recorded_anchor: bool = False,
) -> tuple[list[int], list[int]]:
    """Anchor/nearby index buckets using normalized exact label equality."""
    anchor_indices = _anchor_indices_by_exact_match(
        detections, anchor, recorded_anchor=recorded_anchor
    )
    anchor_set = set(anchor_indices)
    nearby_indices: list[int] = []
    nearby_seen: set[int] = set()
    for query in nearby:
        if not (query or "").strip():
            continue
        for i in _anchor_indices_by_exact_match(detections, query):
            if i in anchor_set or i in nearby_seen:
                continue
            nearby_indices.append(i)
            nearby_seen.add(i)
    return anchor_indices, nearby_indices


def _filter_mouse_candidates_exact(
    detections: list[UiDetection],
    anchor: str,
    nearby: list[str],
    *,
    recorded_anchor: bool = False,
) -> tuple[list[UiDetection], list[UiDetection]]:
    """Split detections into anchor vs nearby via normalized exact match."""
    if not detections:
        return [], []
    anchor_indices, nearby_indices = _prefilter_detections_by_exact_match(
        detections, anchor, nearby, recorded_anchor=recorded_anchor
    )
    _log_info(
        "_filter_mouse_candidates: exact split "
        f"detections={len(detections)} anchor={len(anchor_indices)} "
        f"nearby={len(nearby_indices)}"
    )
    if not anchor_indices and not nearby_indices:
        return [], []
    anchor_expanded = _expand_keep_indices_with_similar(detections, anchor_indices)
    nearby_expanded = _expand_keep_indices_with_similar(detections, nearby_indices)
    anchor_set = set(anchor_expanded)
    nearby_expanded = [i for i in nearby_expanded if i not in anchor_set]
    return (
        [detections[i] for i in anchor_expanded],
        [detections[i] for i in nearby_expanded],
    )


# Minimum SequenceMatcher score to keep a candidate before the LLM filter.
# 0.5 keeps single-char OCR garbles (e.g. 活頁通Txlsx ↔ 活頁簿1.xlsx ≈ 0.71).
_MOUSE_FILTER_SIMILARITY_THRESHOLD = 0.5


def _detections_label_similar(
    left: UiDetection,
    right: UiDetection,
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> bool:
    """True when any OCR/icon/class label pair scores at least ``threshold``."""
    labels_left = _detection_match_labels(left)
    labels_right = _detection_match_labels(right)
    if not labels_left or not labels_right:
        return False
    for a in labels_left:
        for b in labels_right:
            if _label_similarity(a, b) >= threshold:
                return True
    return False


def _detections_similar_to(
    chosen: UiDetection,
    detections: list[UiDetection],
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """
    Return YOLO detections label-similar to ``chosen``, in reading order.

    Peers are sorted top-to-bottom then left-to-right so overlay box numbers and
    LLM candidate ``[index N]`` rows match spatial ordinals (第一 / 第二 / …).
    ``chosen`` is always included when it has match labels. Blank detections
    never match.
    """
    if not _detection_match_labels(chosen):
        return [chosen]

    peers: list[UiDetection] = [chosen]
    seen: set[int] = {id(chosen)}
    for det in detections:
        if id(det) in seen:
            continue
        if not _detections_label_similar(chosen, det, threshold=threshold):
            continue
        peers.append(det)
        seen.add(id(det))
    return _sort_detections_reading_order(peers)


def _monitor_index_from_image_path(path: str) -> int | None:
    """Parse ``_mon{N}`` from a capture filename when present."""
    match = re.search(r"_mon(\d+)\.[^.]+$", path.replace("\\", "/"))
    if not match:
        return None
    return int(match.group(1))


def _monitor_geometry(monitor_index: int) -> tuple[int, int, int, int]:
    """Return ``(left, top, width, height)`` for ``monitor_index``."""
    for entry in monitor_details():
        if int(entry["index"]) == int(monitor_index):
            return (
                int(entry["left"]),
                int(entry["top"]),
                int(entry["width"]),
                int(entry["height"]),
            )
    left, top = active_monitor_offset(monitor_index)
    return left, top, 0, 0


def _local_bbox_on_monitor(
    bbox: tuple[int, int, int, int],
    *,
    left: int,
    top: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    """Map a virtual-desktop ``(x,y,w,h)`` into image-local coords, or None if off-screen."""
    x, y, w, h = bbox
    lx = int(x) - int(left)
    ly = int(y) - int(top)
    rx2 = lx + int(w)
    ry2 = ly + int(h)
    if rx2 <= 0 or ry2 <= 0 or lx >= img_w or ly >= img_h:
        return None
    return clip_box(lx, ly, int(w), int(h), img_w, img_h)


def _draw_indexed_bbox(
    image_bgr: np.ndarray,
    local_bbox: tuple[int, int, int, int],
    index: int,
) -> None:
    """Draw a high-contrast box and index label onto ``image_bgr`` in-place."""
    x, y, w, h = local_bbox
    color = (0, 255, 255)  # yellow in BGR
    thickness = 2
    cv2.rectangle(image_bgr, (x, y), (x + w, y + h), color, thickness)

    label = str(index)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    text_thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
    pad = 3
    label_x = x
    label_y = max(th + pad * 2, y)
    # Prefer above the box when there is room; otherwise inside the top edge.
    if y - th - pad * 2 >= 0:
        bg_y1 = y - th - pad * 2
        bg_y2 = y
        text_org = (label_x + pad, y - pad - baseline)
    else:
        bg_y1 = y
        bg_y2 = min(image_bgr.shape[0], y + th + pad * 2)
        text_org = (label_x + pad, y + th + pad)
    bg_x2 = min(image_bgr.shape[1], label_x + tw + pad * 2)
    cv2.rectangle(image_bgr, (label_x, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
    cv2.putText(
        image_bgr,
        label,
        text_org,
        font,
        font_scale,
        color,
        text_thickness,
        cv2.LINE_AA,
    )


def _write_indexed_bbox_overlay_images(
    candidates: list[UiDetection],
    image_paths: list[str],
    monitor_indices: list[int],
    output_dir: Path,
    *,
    stamp: str,
) -> list[str]:
    """
    Write per-monitor screenshots with candidate index boxes and return those paths.

    Candidate bboxes are virtual-desktop coordinates. Falls back to the original
    ``image_paths`` when no annotated image can be written.
    """
    if not candidates or not image_paths:
        return list(image_paths)

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated: list[str] = []
    drew_any = False

    for i, image_path in enumerate(image_paths):
        monitor_index = (
            monitor_indices[i]
            if i < len(monitor_indices)
            else _monitor_index_from_image_path(image_path)
        )
        if monitor_index is None:
            annotated.append(image_path)
            continue

        bgr = imread_bgr(image_path)
        if bgr is None:
            _log_info(
                "move_mouse indexed overlay could not read "
                f"path={image_path}"
            )
            annotated.append(image_path)
            continue

        left, top, _mw, _mh = _monitor_geometry(int(monitor_index))
        img_h, img_w = bgr.shape[:2]
        canvas = bgr.copy()
        drawn_here = 0
        for idx, det in enumerate(candidates):
            local = _local_bbox_on_monitor(
                det.bbox,
                left=left,
                top=top,
                img_w=img_w,
                img_h=img_h,
            )
            if local is None:
                continue
            _draw_indexed_bbox(canvas, local, idx)
            drawn_here += 1

        out_path = output_dir / f"{stamp}_indexed_mon{monitor_index}.png"
        if not imwrite_bgr(out_path, canvas):
            _log_info(
                "move_mouse indexed overlay write failed "
                f"path={out_path}"
            )
            annotated.append(image_path)
            continue

        annotated.append(str(out_path.resolve()))
        if drawn_here:
            drew_any = True
        _log_info(
            "move_mouse indexed overlay "
            f"monitor={monitor_index} boxes={drawn_here} path={out_path}"
        )

    if not drew_any:
        return list(image_paths)
    return annotated


def _anchor_indices_by_top_similarity(
    detections: list[UiDetection],
    anchor: str,
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
    recorded_anchor: bool = False,
) -> list[int]:
    """Keep detections whose anchor similarity equals the best score (ties only).

    Returns an empty list when the best score is below ``threshold``.
    """
    if not detections or not (anchor or "").strip():
        return []

    scored: list[tuple[int, float]] = [
        (
            i,
            _detection_similarity_to_query(
                det, anchor, recorded_anchor=recorded_anchor
            ),
        )
        for i, det in enumerate(detections)
    ]
    best = max(score for _, score in scored)
    if best < threshold:
        return []
    return [i for i, score in scored if score == best]


def _prefilter_detections_by_similarity(
    detections: list[UiDetection],
    anchor: str,
    nearby: list[str],
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
    recorded_anchor: bool = False,
) -> tuple[list[int], list[int]]:
    """Return anchor/nearby index buckets using string similarity per query.

    Both anchor and each nearby label keep only the highest similarity score
    (ties kept). Lower-scoring partial matches above ``threshold`` are dropped
    so near-miss OCR cousins (e.g. 「新竹總部」 for 「新竹公司」) cannot enter
    the nearby landmark set. Indices that match the anchor are excluded from
    nearby (anchor wins).
    """
    anchor_indices = _anchor_indices_by_top_similarity(
        detections,
        anchor,
        threshold=threshold,
        recorded_anchor=recorded_anchor,
    )
    anchor_set = set(anchor_indices)

    nearby_indices: list[int] = []
    nearby_seen: set[int] = set()
    for query in nearby:
        if not (query or "").strip():
            continue
        # Score against the full list so best is global; then skip anchors/dupes.
        top = _anchor_indices_by_top_similarity(
            detections, query, threshold=threshold
        )
        for i in top:
            if i in anchor_set or i in nearby_seen:
                continue
            nearby_indices.append(i)
            nearby_seen.add(i)

    return anchor_indices, nearby_indices


def _filter_mouse_candidates(
    detections: list[UiDetection],
    anchor: str,
    nearby: list[str],
    *,
    recorded_anchor: bool = False,
) -> tuple[list[UiDetection], list[UiDetection]]:
    """Split detections into anchor vs nearby buckets via string similarity."""
    if not detections:
        return [], []

    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections, anchor, nearby, recorded_anchor=recorded_anchor
    )
    _log_info(
        "_filter_mouse_candidates: similarity split "
        f"threshold={_MOUSE_FILTER_SIMILARITY_THRESHOLD} "
        f"detections={len(detections)} anchor={len(anchor_indices)} "
        f"nearby={len(nearby_indices)}"
    )
    if not anchor_indices and not nearby_indices:
        _log_info(
            "_filter_mouse_candidates: no similarity matches; returning not found"
        )
        return [], []

    anchor_expanded = _expand_keep_indices_with_similar(detections, anchor_indices)
    nearby_expanded = _expand_keep_indices_with_similar(detections, nearby_indices)
    expanded_nearby_count = len(nearby_expanded)
    anchor_set = set(anchor_expanded)
    nearby_expanded = [i for i in nearby_expanded if i not in anchor_set]

    if (
        len(anchor_expanded) != len(anchor_indices)
        or expanded_nearby_count != len(nearby_indices)
    ):
        _log_info(
            "_filter_mouse_candidates: expanded similar "
            f"anchor={len(anchor_indices)} after_expand_anchor={len(anchor_expanded)} "
            f"nearby={len(nearby_indices)} after_expand_nearby={expanded_nearby_count} "
            f"nearby_after_dedupe={len(nearby_expanded)}"
        )

    return (
        [detections[i] for i in anchor_expanded],
        [detections[i] for i in nearby_expanded],
    )


# Blank/unknown peers admitted as icon candidates must be size-compatible with the
# labeled icon seed(s). Ratio is max(seed/cand, cand/seed) on either side.
_ICON_PEER_MAX_SIDE_RATIO = 2.5
# When no labeled icon seed size is available, keep only small glyph-like boxes.
_ICON_PEER_FALLBACK_MAX_SIDE_PX = 64


def _instruction_targets_icon(anchor: str, labeled_anchors: list[UiDetection]) -> bool:
    """True when the mouse target is an icon (instruction or labeled seeds)."""
    if "圖示" in (anchor or ""):
        return True
    return any(_has_actual_icon_labels(det) for det in labeled_anchors)


def _is_blank_unknown_icon_candidate(det: UiDetection) -> bool:
    """True for OCR-failed icon boxes: ``unknown`` with no usable text/icon ids."""
    if not _is_unknown_detection(det):
        return False
    if _has_actual_visible_text(det):
        return False
    if _has_actual_icon_labels(det):
        return False
    return True


def _icon_peer_size_compatible(
    candidate: UiDetection,
    seeds: list[UiDetection],
) -> bool:
    """True when ``candidate`` is roughly the same size as a labeled icon seed."""
    _, _, cw, ch = candidate.bbox
    if cw < 1 or ch < 1:
        return False
    icon_seeds = [s for s in seeds if _has_actual_icon_labels(s)]
    if not icon_seeds:
        return max(cw, ch) <= _ICON_PEER_FALLBACK_MAX_SIDE_PX
    for seed in icon_seeds:
        _, _, sw, sh = seed.bbox
        if sw < 1 or sh < 1:
            continue
        ratio = max(cw / sw, sw / cw, ch / sh, sh / ch)
        if ratio <= _ICON_PEER_MAX_SIDE_RATIO:
            return True
    return False


def _unknown_covers_directed_hints(
    candidate: UiDetection,
    nearby_matches: list[UiDetection],
    hints: list[NearbyHint],
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> bool:
    """True when ``candidate`` satisfies every directed nearby side hint."""
    directed = [hint for hint in hints if hint.side is not None]
    if not directed or not nearby_matches:
        return False
    return all(
        _hint_covered_by_neighbors(
            candidate,
            nearby_matches,
            hint,
            threshold=threshold,
            require_side=True,
        )
        for hint in directed
    )


def _admit_unknown_icon_peers(
    detections: list[UiDetection],
    labeled_anchors: list[UiDetection],
    nearby_matches: list[UiDetection],
    nearby_labels: list[str] | list[NearbyHint] | None,
    *,
    anchor: str,
) -> list[UiDetection]:
    """
    Admit blank ``unknown`` detections that pass directed icon landmarks.

    When the target is an icon and OCR missed a peer glyph (class ``unknown``),
    similarity expansion cannot find it. If directed nearby hints are present,
    re-admit size-compatible unknowns that satisfy those sides so nearby
    prefilter / LLM pick can choose the correct peer.
    """
    hints = normalize_nearby_hints(nearby_labels)
    directed = [hint for hint in hints if hint.side is not None]
    if (
        not labeled_anchors
        or not detections
        or not directed
        or not nearby_matches
        or not _instruction_targets_icon(anchor, labeled_anchors)
    ):
        return []

    labeled_ids = {id(det) for det in labeled_anchors}
    admitted: list[UiDetection] = []
    for det in detections:
        if id(det) in labeled_ids:
            continue
        if not _is_blank_unknown_icon_candidate(det):
            continue
        if not _icon_peer_size_compatible(det, labeled_anchors):
            continue
        if not _unknown_covers_directed_hints(det, nearby_matches, hints):
            continue
        admitted.append(det)
    return admitted


def _merge_anchor_detections(
    labeled: list[UiDetection],
    admitted: list[UiDetection],
) -> list[UiDetection]:
    """Append admitted peers not already present (by object identity / bbox)."""
    if not admitted:
        return list(labeled)
    seen_ids = {id(det) for det in labeled}
    seen_bboxes = {det.bbox for det in labeled}
    merged = list(labeled)
    for det in admitted:
        if id(det) in seen_ids or det.bbox in seen_bboxes:
            continue
        merged.append(det)
        seen_ids.add(id(det))
        seen_bboxes.add(det.bbox)
    return merged


def _detections_for_captured_monitor(
    monitor_index: int,
    bgr: np.ndarray,
    *,
    yolo_conf_threshold: float,
    timing_out: dict[str, Any] | None = None,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    ocr_roi: tuple[int, int, int, int] | None = None,
    ocr_roi_pad: int = DEFAULT_OCR_ROI_PAD,
    yolo_crop_roi: tuple[int, int, int, int] | None = None,
    live_input_hwnd: int | None = None,
    live_input_window_screen_xywh: tuple[int, int, int, int] | None = None,
    defer_ocr: bool = False,
    pending_out: list[_MouseOcrPending] | None = None,
    live_uia_scan: bool = True,
    yolo_prefetch: "_YoloPrefetch | None" = None,
) -> list[UiDetection]:
    """YOLO+OCR on one monitor image, then map boxes into virtual-desktop coords."""
    left, top = active_monitor_offset(monitor_index)
    local_candidates = _detect_mouse_targets_from_bgr(
        bgr,
        yolo_conf_threshold=yolo_conf_threshold,
        coord_offset=(left, top),
        timing_out=timing_out,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=refine_with_uia,
        ocr_roi=ocr_roi,
        ocr_roi_pad=ocr_roi_pad,
        ocr_cache_key=monitor_index,
        yolo_crop_roi=yolo_crop_roi,
        live_input_hwnd=live_input_hwnd,
        live_input_monitor_offset=(left, top),
        live_input_window_screen_xywh=live_input_window_screen_xywh,
        defer_ocr=defer_ocr,
        pending_out=pending_out,
        live_uia_scan=live_uia_scan,
        **_yolo_prefetch_kwargs(yolo_prefetch),
    )
    return [_offset_detection(d, left, top) for d in local_candidates]


def _monitor_capture_for_global_point(
    captured: list[tuple[int, np.ndarray]],
    global_x: int,
    global_y: int,
) -> tuple[int, np.ndarray, int, int] | None:
    """Return ``(monitor_index, bgr, left, top)`` for a virtual-desktop point."""
    for monitor_index, bgr in captured:
        left, top = active_monitor_offset(monitor_index)
        img_h, img_w = bgr.shape[:2]
        if left <= global_x < left + img_w and top <= global_y < top + img_h:
            return monitor_index, bgr, left, top
    if captured:
        monitor_index, bgr = captured[0]
        left, top = active_monitor_offset(monitor_index)
        return monitor_index, bgr, left, top
    return None


def _resolve_char_target_point(
    chosen: UiDetection,
    captured: list[tuple[int, np.ndarray]],
    char_target: str,
    *,
    char_occurrence: int,
) -> tuple[int, int] | None:
    """Resolve a char-target instruction to global virtual-desktop coordinates."""
    monitor_info = _monitor_capture_for_global_point(captured, chosen.cx, chosen.cy)
    if monitor_info is None:
        return None

    _monitor_index, bgr, left, top = monitor_info
    img_h, img_w = bgr.shape[:2]
    bx, by, bw, bh = chosen.bbox
    local_bbox = (bx - left, by - top, bw, bh)
    mode = ocr_mode_for_yolo_class(chosen.class_id)
    _text, spans = ocr_box_with_spans(bgr, local_bbox, mode=mode)
    local_point = resolve_char_screen_point(
        local_bbox,
        spans,
        char_target,
        occurrence=char_occurrence,
        img_w=img_w,
        img_h=img_h,
    )
    if local_point is None:
        return None
    return local_point[0] + left, local_point[1] + top


def _screen_xyxy_to_image_roi(
    screen_xyxy: tuple[int, int, int, int],
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Clip a screen ``(left, top, right, bottom)`` rect to image-local xywh."""
    from src.recorder.window_snapshot import _clip_xywh_to_image

    left, top, right, bottom = (int(v) for v in screen_xyxy)
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    return _clip_xywh_to_image(
        (left - ox, top - oy, right - left, bottom - top),
        image_w=image_w,
        image_h=image_h,
    )


def _click_window_identity_log(
    label: str,
    info: dict[str, Any] | Any | None,
) -> str:
    """Compact title/process/hwnd fragment for move_mouse diagnostics."""
    if info is None:
        return f"{label} title=None process=None hwnd=None"
    if isinstance(info, dict):
        title = info.get("title")
        process = info.get("process_name")
        hwnd = info.get("hwnd")
    else:
        title = getattr(info, "title", None)
        process = getattr(info, "process_name", None)
        hwnd = getattr(info, "hwnd", None)
    return f"{label} title={title!r} process={process!r} hwnd={hwnd!r}"


def _log_click_window_live_miss(
    click_window: dict[str, Any] | None,
    *,
    reason: str,
) -> None:
    """Log recorded vs live-match vs foreground identity on click_window miss."""
    from src.recorder.window_snapshot import (
        find_matching_click_window,
        sample_foreground_click_window,
    )

    try:
        live_match = (
            find_matching_click_window(click_window)
            if isinstance(click_window, dict)
            else None
        )
    except Exception:
        live_match = None
    try:
        foreground = sample_foreground_click_window()
    except Exception:
        foreground = None
    _log_info(
        f"move_mouse {reason}: "
        f"{_click_window_identity_log('recorded', click_window)}; "
        f"{_click_window_identity_log('live_match', live_match)}; "
        f"{_click_window_identity_log('foreground', foreground)}"
    )


def _any_monitor_has_live_click_window(
    captured: list[tuple[int, np.ndarray]],
    click_window: dict[str, Any],
) -> bool:
    """True when a live match of ``click_window`` intersects a captured image."""
    from src.recorder.window_snapshot import resolve_live_ocr_roi_local

    for monitor_index, bgr in captured:
        img_h, img_w = bgr.shape[:2]
        live_roi = resolve_live_ocr_roi_local(
            click_window,
            image_w=img_w,
            image_h=img_h,
            monitor_offset=active_monitor_offset(monitor_index),
        )
        if live_roi is not None:
            return True
    return False


def _collect_monitor_detections(
    captured: list[tuple[int, np.ndarray]],
    *,
    yolo_conf_threshold: float,
    timing_out: dict[str, Any] | None = None,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    click_window: dict[str, Any] | None = None,
    ocr_roi_pad: int = DEFAULT_OCR_ROI_PAD,
    caption_roi_screen: tuple[int, int, int, int] | None = None,
    yolo_roi_screen: tuple[int, int, int, int] | None = None,
    landmark_centers_image: list[tuple[float, float]] | None = None,
    defer_ocr: bool = False,
    live_uia_scan: bool = True,
    yolo_prefetch: "_YoloPrefetch | None" = None,
) -> list[UiDetection]:
    """
    Run YOLO+OCR on captured monitors.

    ``yolo_prefetch`` forwards a background Stage-1 YOLO result for the same
    frame/crop (see :class:`_YoloPrefetch`).

    ``live_uia_scan=False`` skips the live UIA input/scrollbar FindAll.

    Capture stays sequential (caller); inference runs in parallel when there is more
    than one monitor so Triton/ORT work can overlap.

    When ``timing_out`` is set, accumulates per-monitor ``yolo_s`` / ``line_s`` /
    ``ocr_s`` / ``icon_ocr_retry_s`` / ``total_s`` (sums across monitors) and
    records ``ocr_roi`` / ``ocr_rois`` when ROI gating was applied.

    When ``defer_ocr=True``, leftover OCR is skipped and any ``_MouseOcrPending``
    objects are stored on ``timing_out["_ocr_pending"]`` for a later finish pass.

    When ``click_window`` is set, each monitor resolves an OCR/gate ROI via
    :func:`resolve_ocr_roi_local` (live match, else recorded rect). Stage 1 YOLO
    crops only when a **live** match exists
    (:func:`resolve_live_ocr_roi_local`) and recorded landmark centers (if any)
    all lie inside the recorded window. A monitor with no live window is not
    searched. If no captured monitor intersects a live match, this raises
    :exc:`ValueError` (:data:`CLICK_WINDOW_MISS_MESSAGE`) instead of scanning
    other windows. Landmark centers that sit outside the recorded window still
    use a full-frame search, but only after a live window was found.

    ``caption_roi_screen`` replaces that window rect with one caption-button cell
    (screen ``left, top, right, bottom``). Monitors that miss the cell are skipped.
    If the cell misses every image, detection falls back to the window ROI.
    Both Stage-1 YOLO and OCR use that tight cell.

    ``yolo_roi_screen`` is the UIA-hub OCR/admission gate for subtarget twins
    (expand icon, etc.); it wins over ``caption_roi_screen`` when both are set.
    Stage-1 YOLO does **not** tight-crop to this hub — it uses the live window
    crop (same as the default ``click_window`` path) or full-frame when no live
    window crop exists. OCR and candidate admission stay hub-gated.
    If any monitor has an OCR ROI, monitors that do not intersect it are skipped.
    Full-frame detection runs when ``click_window`` is missing, or when a live
    window exists but no monitor ROI intersects the captures.
    """
    if not captured:
        if timing_out is not None:
            timing_out.clear()
            timing_out.update(
                {
                    "yolo_s": 0.0,
                    "line_s": 0.0,
                    "uia_input_s": 0.0,
                    "uia_scrollbar_s": 0.0,
                    "uia_text_s": 0.0,
                    "ocr_s": 0.0,
                    "icon_ocr_retry_s": 0.0,
                    "total_s": 0.0,
                }
            )
        return []

    # Lazy import: avoid cua_mcp ↔ recorder circular import at module load.
    from src.recorder.window_snapshot import (
        find_matching_click_window,
        resolve_live_ocr_roi_local,
        resolve_ocr_roi_local,
        resolve_recorded_ocr_roi_local,
    )

    landmark_centers = list(landmark_centers_image or [])
    live_click_window = (
        find_matching_click_window(click_window) if click_window is not None else None
    )
    live_input_hwnd = (
        int(live_click_window.hwnd) if live_click_window is not None else None
    )
    live_input_window_screen_xywh = (
        live_click_window.screen_rect() if live_click_window is not None else None
    )

    def _gate_roi(
        monitor_index: int,
        bgr: np.ndarray,
    ) -> tuple[int, int, int, int] | None:
        if click_window is None:
            return None
        img_h, img_w = bgr.shape[:2]
        return resolve_ocr_roi_local(
            click_window,
            image_w=img_w,
            image_h=img_h,
            monitor_offset=active_monitor_offset(monitor_index),
        )

    def _yolo_crop_for_window(
        monitor_index: int,
        bgr: np.ndarray,
    ) -> tuple[int, int, int, int] | None:
        """Live-window crop for Stage 1 YOLO, or None for full-frame."""
        return _live_window_yolo_crop(click_window, monitor_index, bgr)

    def _live_hwnd_for_monitor(
        monitor_index: int,
        bgr: np.ndarray,
    ) -> tuple[int | None, tuple[int, int, int, int] | None]:
        """Pass live hwnd only when ``resolve_live_ocr_roi_local`` hits this monitor."""
        if live_input_hwnd is None or click_window is None:
            return None, None
        img_h, img_w = bgr.shape[:2]
        live_roi = resolve_live_ocr_roi_local(
            click_window,
            image_w=img_w,
            image_h=img_h,
            monitor_offset=active_monitor_offset(monitor_index),
        )
        if live_roi is None:
            return None, None
        return live_input_hwnd, live_input_window_screen_xywh

    # (monitor_index, bgr, gate_roi, yolo_crop_roi)
    planned: list[
        tuple[
            int,
            np.ndarray,
            tuple[int, int, int, int] | None,
            tuple[int, int, int, int] | None,
        ]
    ] = []
    if yolo_roi_screen is not None:
        # Hub OCR gate for UIA-hub twins; Stage-1 YOLO stays on window/full-frame.
        # Tight hub crops were unstable for ~10px tree chevrons (展開/收合節點).
        for monitor_index, bgr in captured:
            img_h, img_w = bgr.shape[:2]
            gate = _screen_xyxy_to_image_roi(
                yolo_roi_screen,
                image_w=img_w,
                image_h=img_h,
                monitor_offset=active_monitor_offset(monitor_index),
            )
            crop = (
                _yolo_crop_for_window(monitor_index, bgr)
                if gate is not None and click_window is not None
                else None
            )
            planned.append((monitor_index, bgr, gate, crop))
        if any(gate is not None for _idx, _bgr, gate, _crop in planned):
            _log_info(
                "move_mouse subtarget_hub ocr_roi "
                f"screen={tuple(int(v) for v in yolo_roi_screen)}; "
                "yolo=window_or_full"
            )
        else:
            _log_info(
                "move_mouse subtarget_hub ocr_roi missed every monitor; "
                "using window roi"
            )
            planned = []
    elif caption_roi_screen is not None:
        for monitor_index, bgr in captured:
            img_h, img_w = bgr.shape[:2]
            roi = _screen_xyxy_to_image_roi(
                caption_roi_screen,
                image_w=img_w,
                image_h=img_h,
                monitor_offset=active_monitor_offset(monitor_index),
            )
            # Caption cell — crop Stage-1 YOLO and gate OCR to it.
            planned.append((monitor_index, bgr, roi, roi))
        if any(gate is not None for _idx, _bgr, gate, _crop in planned):
            _log_info(
                "move_mouse caption_button roi "
                f"screen={tuple(int(v) for v in caption_roi_screen)}"
            )
        else:
            _log_info(
                "move_mouse caption_button roi missed every monitor; "
                "using window roi"
            )
            planned = []

    if not planned:
        if click_window is not None and not _any_monitor_has_live_click_window(
            captured, click_window
        ):
            from src.recorder.window_snapshot import is_desktop_shell_click_window

            if is_desktop_shell_click_window(click_window):
                # Progman/WorkerW mismatch or stale shell hwnd: still scan the
                # captured monitor(s) so YOLO+OCR can find desktop icons.
                _log_click_window_live_miss(
                    click_window,
                    reason="desktop click_window live miss; scanning full monitor(s)",
                )
                planned = [
                    (monitor_index, bgr, None, None)
                    for monitor_index, bgr in captured
                ]
            else:
                _log_click_window_live_miss(
                    click_window,
                    reason="fail: no live click_window match",
                )
                raise ValueError(CLICK_WINDOW_MISS_MESSAGE)
        landmarks_outside = False
        if not planned:
            for monitor_index, bgr in captured:
                if click_window is None or not landmark_centers:
                    break
                img_h, img_w = bgr.shape[:2]
                recorded_roi = resolve_recorded_ocr_roi_local(
                    click_window,
                    image_w=img_w,
                    image_h=img_h,
                    monitor_offset=active_monitor_offset(monitor_index),
                )
                if _landmarks_clearly_outside_window(recorded_roi, landmark_centers):
                    landmarks_outside = True
                    _log_info(
                        "move_mouse yolo full-frame: landmarks outside recorded window "
                        f"monitor={monitor_index} roi={recorded_roi} "
                        f"landmarks={len(landmark_centers)}"
                    )
                    break
            if landmarks_outside:
                # Need desktop-wide detections; do not gate OCR to the window.
                planned = [
                    (monitor_index, bgr, None, None) for monitor_index, bgr in captured
                ]
            else:
                for monitor_index, bgr in captured:
                    gate = _gate_roi(monitor_index, bgr)
                    crop = (
                        _yolo_crop_for_window(monitor_index, bgr)
                        if gate is not None
                        else None
                    )
                    # A recorded rect must not pull in a monitor the live window
                    # does not intersect. Those monitors are dropped below.
                    if click_window is not None and crop is None:
                        gate = None
                    planned.append((monitor_index, bgr, gate, crop))

    if any(gate is not None for _idx, _bgr, gate, _crop in planned):
        skipped = [idx for idx, _bgr, gate, _crop in planned if gate is None]
        planned = [item for item in planned if item[2] is not None]
        if skipped:
            _log_info(
                "move_mouse skip monitors without ocr_roi "
                f"skipped={skipped} kept={[idx for idx, _bgr, _gate, _crop in planned]}"
            )

    pending_acc: list[_MouseOcrPending] = _OcrPendingList()

    if len(planned) == 1:
        monitor_index, bgr, gate, crop = planned[0]
        live_hwnd, live_win = _live_hwnd_for_monitor(monitor_index, bgr)
        dets = _detections_for_captured_monitor(
            monitor_index,
            bgr,
            yolo_conf_threshold=yolo_conf_threshold,
            timing_out=timing_out,
            ocr_class_ids=ocr_class_ids,
            refine_with_uia=refine_with_uia,
            ocr_roi=gate,
            ocr_roi_pad=ocr_roi_pad,
            yolo_crop_roi=crop,
            live_input_hwnd=live_hwnd,
            live_input_window_screen_xywh=live_win,
            defer_ocr=defer_ocr,
            pending_out=pending_acc if defer_ocr else None,
            live_uia_scan=live_uia_scan,
            **_yolo_prefetch_kwargs(yolo_prefetch),
        )
        if timing_out is not None:
            layers = timing_out.get("debug_layers")
            if isinstance(layers, dict):
                timing_out["debug_layers_by_monitor"] = {int(monitor_index): layers}
            if defer_ocr and pending_acc:
                # Keep both keys: some packaging paths drop private ``_`` attrs.
                timing_out["_ocr_pending"] = pending_acc
                timing_out["ocr_pending"] = pending_acc
        return dets

    all_detections: list[UiDetection] = []
    per_monitor_timings: list[tuple[int, dict[str, Any]]] = []

    def _detect_one(
        monitor_index: int,
        bgr: np.ndarray,
        ocr_roi: tuple[int, int, int, int] | None,
        yolo_crop_roi: tuple[int, int, int, int] | None,
    ) -> tuple[int, list[UiDetection], dict[str, Any], list[_MouseOcrPending]]:
        local_timing: dict[str, Any] = {}
        local_pending: list[_MouseOcrPending] = _OcrPendingList()
        live_hwnd, live_win = _live_hwnd_for_monitor(monitor_index, bgr)
        dets = _detections_for_captured_monitor(
            monitor_index,
            bgr,
            yolo_conf_threshold=yolo_conf_threshold,
            timing_out=local_timing,
            ocr_class_ids=ocr_class_ids,
            refine_with_uia=refine_with_uia,
            ocr_roi=ocr_roi,
            ocr_roi_pad=ocr_roi_pad,
            yolo_crop_roi=yolo_crop_roi,
            live_input_hwnd=live_hwnd,
            live_input_window_screen_xywh=live_win,
            defer_ocr=defer_ocr,
            pending_out=local_pending if defer_ocr else None,
            live_uia_scan=live_uia_scan,
            **_yolo_prefetch_kwargs(yolo_prefetch),
        )
        return int(monitor_index), dets, local_timing, local_pending

    with ThreadPoolExecutor(max_workers=len(planned)) as pool:
        futures = [
            pool.submit(_detect_one, monitor_index, bgr, gate, crop)
            for monitor_index, bgr, gate, crop in planned
        ]
        for future in futures:
            monitor_index, dets, local_timing, local_pending = future.result()
            all_detections.extend(dets)
            per_monitor_timings.append((monitor_index, local_timing))
            pending_acc.extend(local_pending)

    if timing_out is not None:
        timing_out.clear()
        timing_out.update(
            {
                "yolo_s": 0.0,
                "line_s": 0.0,
                "uia_input_s": 0.0,
                "uia_scrollbar_s": 0.0,
                "uia_text_s": 0.0,
                "ocr_s": 0.0,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.0,
            }
        )
        layers_by_monitor: dict[int, Any] = {}
        any_pending = False
        for monitor_index, local_timing in per_monitor_timings:
            _add_vision_phase_timing(timing_out, local_timing)
            if local_timing.get("uia_first_pending"):
                any_pending = True
            layers = local_timing.get("debug_layers")
            if isinstance(layers, dict):
                layers_by_monitor[int(monitor_index)] = layers
        if layers_by_monitor:
            timing_out["debug_layers_by_monitor"] = layers_by_monitor
            # Keep a representative copy for callers that only read debug_layers.
            timing_out["debug_layers"] = next(iter(layers_by_monitor.values()))
        if defer_ocr and pending_acc:
            timing_out["_ocr_pending"] = pending_acc
            timing_out["ocr_pending"] = pending_acc
            timing_out["uia_first_pending"] = True
        elif any_pending:
            timing_out["uia_first_pending"] = True
    return all_detections


def _normalize_nearby_labels(labels: list[str] | None) -> list[str]:
    """Strip, drop empties, and dedupe nearby labels while preserving order."""
    return nearby_hints_to_labels(normalize_nearby_hints(labels))


def _merge_nearby_labels(*sources: list[str] | None) -> list[str]:
    """Merge nearby label lists; earlier sources win on duplicates."""
    return nearby_hints_to_phrases(merge_nearby_hints(*sources))


def _hint_covered_by_neighbors(
    anchor: UiDetection,
    neighbors: list[UiDetection],
    hint: NearbyHint,
    *,
    threshold: float,
    require_side: bool,
) -> bool:
    """True when some neighbor matches ``hint`` (label, optional side)."""
    for neigh in neighbors:
        if _detection_similarity_to_query(neigh, hint.label) < threshold:
            continue
        if require_side and hint.side is not None:
            if not anchor_satisfies_side(
                anchor.bbox,
                neigh.cx,
                neigh.cy,
                hint.side,
                landmark_bbox=neigh.bbox,
            ):
                continue
        return True
    return False


# Overlay landmark matching is stricter than mouse prefilter so 「100%」does not
# claim a bare 「10」detection (SequenceMatcher ≈ 0.67 at the 0.5 prefilter bar).
_LIVE_OVERLAY_LABEL_SIMILARITY = 0.9


def _overlay_label_similarity(det: UiDetection, query: str) -> float:
    """Similarity for HTML landmark binding; short labels require an exact fold."""
    query = (query or "").strip()
    if not query:
        return 0.0
    sim = _detection_similarity_to_query(det, query)
    if sim <= 0.0:
        return 0.0
    normalized = _normalize_similarity_label(query)
    # "10" must not bind via partial ratio to "100%" / "10o%" noise.
    if len(normalized) <= 3 and sim < 1.0:
        return 0.0
    return sim


def _live_html_overlay_fields(
    chosen: UiDetection,
    detections: list[UiDetection],
    nearby_matches: list[UiDetection],
    nearby_hints: list[NearbyHint] | None,
    *,
    threshold: float = _LIVE_OVERLAY_LABEL_SIMILARITY,
) -> dict[str, Any]:
    """Peer / landmark geometry for session HTML (screen xywh / LTRB).

    Landmarks include every nearby hint that matches a live detection by label.
    Directed ``side`` is stored for the arrow overlay; assignment prefers a
    side-compatible detection but still keeps the hint when only off-side hits
    exist. Detections are claimed exclusively so 「100%」cannot steal 「10」.
    """
    peer_bboxes: list[dict[str, int]] = []
    if chosen.class_name in ("input", "scrollbar"):
        for det in detections:
            if det.class_name != chosen.class_name:
                continue
            if det.bbox == chosen.bbox:
                continue
            x, y, w, h = det.bbox
            peer_bboxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})

    # Prefer filter nearby hits, then fall back to the full detection list so a
    # label OCR'd on screen still overlays even when side prefilter dropped it.
    landmark_pool: list[UiDetection] = []
    seen_ids: set[int] = set()
    for det in [*nearby_matches, *detections]:
        det_id = id(det)
        if det_id in seen_ids:
            continue
        seen_ids.add(det_id)
        landmark_pool.append(det)

    # (hint_index, det, sim, side_miss, short_x, short_y, dist_sq)
    # short_x/y prefer leftmost exact short labels (row-header 「10」over mid-grid OCR).
    candidates: list[
        tuple[int, UiDetection, float, int, int, int, float]
    ] = []
    hints = list(nearby_hints or [])
    for hi, hint in enumerate(hints):
        label = (hint.label or "").strip()
        if not label:
            continue
        normalized = _normalize_similarity_label(label)
        short_exact = len(normalized) <= 3
        for det in landmark_pool:
            sim = _overlay_label_similarity(det, label)
            if sim < threshold:
                continue
            side_miss = 0
            if hint.side is not None and not anchor_satisfies_side(
                chosen.bbox,
                det.cx,
                det.cy,
                hint.side,
                landmark_bbox=det.bbox,
            ):
                side_miss = 1
            dist = float((det.cx - chosen.cx) ** 2 + (det.cy - chosen.cy) ** 2)
            short_x = int(det.cx) if short_exact and sim >= 1.0 else 0
            short_y = int(det.cy) if short_exact and sim >= 1.0 else 0
            candidates.append((hi, det, sim, side_miss, short_x, short_y, dist))

    # Best label match; side-compatible; leftmost short exact; then closer.
    candidates.sort(key=lambda row: (-row[2], row[3], row[4], row[5], row[6], row[0]))
    claimed_dets: set[int] = set()
    chosen_for_hint: dict[int, UiDetection] = {}
    for hi, det, _sim, _side_miss, _sx, _sy, _dist in candidates:
        if hi in chosen_for_hint:
            continue
        det_id = id(det)
        if det_id in claimed_dets:
            continue
        claimed_dets.add(det_id)
        chosen_for_hint[hi] = det

    landmarks: list[dict[str, Any]] = []
    for hi, hint in enumerate(hints):
        label = (hint.label or "").strip()
        det = chosen_for_hint.get(hi)
        if not label or det is None:
            continue
        x, y, w, h = det.bbox
        landmarks.append(
            {
                "label": label,
                "side": hint.side.value if hint.side is not None else None,
                "rect": [int(x), int(y), int(x + w), int(y + h)],
            }
        )
    return {"peer_bboxes": peer_bboxes, "landmarks": landmarks}


def _prefilter_anchors_by_nearby(
    anchors: list[UiDetection],
    nearby_matches: list[UiDetection],
    nearby_labels: list[str] | list[NearbyHint] | None,
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """Narrow anchors using exclusive nearby-landmark assignment.

    Keep only the anchors with **maximal** hint coverage (label and optional
    side); full coverage of every hint is just the best possible case. Ranking by
    coverage matters when a hint is uncoverable — e.g. a landmark the OCR
    mislabelled, leaving a same-named distractor elsewhere on screen: without
    ranking, an anchor matching 1 of 3 hints survives alongside the one matching
    2 of 3.

    Directed sides are checked against **all** ``nearby_matches`` for each anchor
    (so exclusive distance assignment cannot hide the correct side); distance
    never disqualifies a landmark. Undirected labels still use exclusive
    assignment. If directed sides wipe every anchor, retry with label-only
    coverage. If none match, return ``anchors`` unchanged.
    """
    hints = normalize_nearby_hints(nearby_labels)
    if not anchors or not nearby_matches or not hints:
        return anchors

    assigned = _assign_exclusive_neighbors_to_anchors(anchors, nearby_matches)

    def _select(require_side: bool) -> list[UiDetection]:
        coverage: list[set[int]] = []
        for i, neighbors in enumerate(assigned):
            covered: set[int] = set()
            for li, hint in enumerate(hints):
                pool = (
                    nearby_matches
                    if (require_side and hint.side is not None)
                    else neighbors
                )
                if _hint_covered_by_neighbors(
                    anchors[i],
                    pool,
                    hint,
                    threshold=threshold,
                    require_side=require_side,
                ):
                    covered.add(li)
            coverage.append(covered)

        best = max((len(covered) for covered in coverage), default=0)
        if not best:
            return []
        return [
            anchors[i] for i, covered in enumerate(coverage) if len(covered) == best
        ]

    selected = _select(require_side=True)
    if selected:
        return selected

    if any(hint.side is not None for hint in hints):
        selected = _select(require_side=False)
        if selected:
            return selected

    return anchors


# Gaps within this many pixels of the minimum count as the same closest tier.
_LANDMARK_CLOSEST_GAP_TIE_PX = 1.0


def _box_edge_gap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> float:
    """Euclidean gap between the closest edges of two ``(x, y, w, h)`` boxes.

    Overlapping or touching boxes have gap 0.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    if ax2 < bx:
        dx = float(bx - ax2)
    elif bx2 < ax:
        dx = float(ax - bx2)
    else:
        dx = 0.0
    if ay2 < by:
        dy = float(by - ay2)
    elif by2 < ay:
        dy = float(ay - by2)
    else:
        dy = 0.0
    return math.hypot(dx, dy)


def _detections_same_place(a: UiDetection, b: UiDetection) -> bool:
    """True when ``a`` and ``b`` are the same on-screen control.

    Heavy overlap counts, as does either center lying inside the other box.
    """
    if iou_xywh(a.bbox, b.bbox) > DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD:
        return True
    if point_in_rect_xywh(a.cx, a.cy, b.bbox):
        return True
    return point_in_rect_xywh(b.cx, b.cy, a.bbox)


# Class words that exist only as a UIA control suffix after 「…」.
_UIA_ONLY_ANCHOR_SUFFIXES = (
    "清單項目",
    "功能表項目",
    "樹狀項目",
    "資料項目",
    "超連結",
)
# Named UIA controls are on-object labels. 按鈕 is included so 「X」按鈕 is
# text-like for fallback policy, while the older scan still finds bare 按鈕.
_UIA_LABELED_ANCHOR_SUFFIXES = frozenset(
    _UIA_ONLY_ANCHOR_SUFFIXES + ("按鈕",)
)


def _anchor_type_suffix(anchor: str) -> str | None:
    """Return the class suffix in ``anchor`` (圖示, 文字, …), if any.

    UIA-only words are taken from the text after the closing quote so a name
    that contains 清單項目 does not hide a trailing 文字. The older scan still
    prefers 輸入欄 inside 「…」文字所在的輸入欄.
    """
    text = anchor or ""
    close = text.find("」")
    if close >= 0:
        tail = text[close + 1 :]
        for suffix in _UIA_ONLY_ANCHOR_SUFFIXES:
            if tail.startswith(suffix):
                return suffix
    for suffix in ("圖示", "輸入欄", "滾動條", "按鈕", "文字", "未知", "元素"):
        if suffix in text:
            return suffix
    return None


# UIA-first reasons that already matched recorded EFP Name/Value (or data_item
# Name FindFirst). Subtarget soft-miss must not clear these into OCR twin.
_EFP_VERIFIED_UIA_FIRST_REASONS = frozenset(
    {
        "landmark_efp_hit",
        "landmark_efp_synth_hit",
        "landmark_efp_neighbor_hit",
        "uia_data_item_name_hit",
        "efp_path_hit",
    }
)


def _keep_uia_first_on_subtarget_efp_soft_miss(
    uia_first_reason: str,
    hub_source: str | None = None,
) -> bool:
    """True when subtarget EFP soft-miss should keep the UIA-first hub.

    EFP-verified constellation / data_item / ancestor-path hits stay.
    ``hub_source`` is accepted for call-site compatibility but ignored
    (findall hubs are no longer a soft-miss keep path).
    """
    del hub_source
    return str(uia_first_reason or "").strip() in _EFP_VERIFIED_UIA_FIRST_REASONS


def _hub_is_input_or_scrollbar(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
) -> bool:
    """True when the click hub is an 輸入欄 / 滾動條 (including named-input form).

    Used to skip ``uia_yolo_subtarget``: those hubs are the click target itself,
    not a container that needs an in-pane YOLO leaf.
    """
    token = (control_type_token or "").strip().lower()
    if token in ("input", "combo_box", "scrollbar"):
        return True
    for phrase in (anchor, instruction):
        suffix = _anchor_type_suffix(phrase or "")
        if suffix in ("輸入欄", "滾動條"):
            return True
    return False


def _efp_gate_required_for_hub(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
) -> bool:
    """True when recorded EFP must match live EFP before committing.

    Input/scrollbar hubs treat press-time Name/Value as a soft preference only
    (constellation / nearby already disambiguate textless fields). Labeled
    leaves (text, button, list_item, …) keep a hard Name/Value gate.
    """
    if not _recorded_efp_present(recorded_efp_name, recorded_efp_value):
        return False
    if _hub_is_input_or_scrollbar(
        instruction=instruction,
        anchor=anchor,
        control_type_token=control_type_token,
    ):
        return False
    return True


# Syncfusion/WinForms group hosts that steal chrome-icon clicks when used as
# recorded EFP Name (see efp_payload_opens_uia_hub / vision_context comments).
_GENERIC_CONTAINER_EFP_NAMES = frozenset(
    {
        "Scrolling Region",
        "Data Area",
    }
)


def _hub_is_icon_or_element(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
) -> bool:
    """True when the click hub is a painted ``圖示`` / ``元素`` glyph."""
    token = (control_type_token or "").strip().lower()
    if token in ("icon", "element"):
        return True
    for phrase in (anchor, instruction):
        suffix = _anchor_type_suffix(phrase or "")
        if suffix in ("圖示", "元素"):
            return True
    return False


def _soft_efp_miss_for_painted_icon(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
    recorded_efp_name: str | None = None,
    anchor_matches: list[UiDetection],
) -> bool:
    """True when hard EFP should soft-continue for a unique painted icon.

    WinForms/Syncfusion often stamp generic container Names (``Scrolling
    Region`` / ``Data Area``) under chrome icons that have empty live EFP.
    A unique YOLO/OCR icon match must not hard-fail on that stale identity.
    """
    if not _hub_is_icon_or_element(
        instruction=instruction,
        anchor=anchor,
        control_type_token=control_type_token,
    ):
        return False
    if len(anchor_matches) != 1:
        return False
    rn = str(recorded_efp_name or "").strip()
    if rn not in _GENERIC_CONTAINER_EFP_NAMES:
        return False
    det = anchor_matches[0]
    live_name, live_value, _bbox = _probe_efp_leaf_at(int(det.cx), int(det.cy))
    return not str(live_name or "").strip() and not str(live_value or "").strip()


def _anchor_is_text(anchor: str) -> bool:
    """True when the anchor is an on-object named label (``…文字`` or a UIA type)."""
    suffix = _anchor_type_suffix(anchor)
    return suffix == "文字" or suffix in _UIA_LABELED_ANCHOR_SUFFIXES


def _is_relative_offset_position(instruction: str) -> bool:
    """True for empty-space clicks encoded with relative pixel offsets."""
    text = instruction or ""
    return "個像素" in text and "的位置" in text


def _matches_landmark_fallback_type(det: UiDetection, anchor: str) -> bool:
    """True when ``det`` is the kind of control ``anchor`` names.

    ``文字`` / ``圖示`` / ``元素`` accept either text or element boxes so a
    same-place OCR/icon swap (e.g. 「此」文字 vs 網格檢視) still locates. Blank
    unknown icon peers within :data:`_ICON_PEER_FALLBACK_MAX_SIDE_PX` stay
    eligible for icon-style anchors. ``輸入欄`` / ``滾動條`` stay on that class.
    An anchor with no suffix accepts any box.
    """
    suffix = _anchor_type_suffix(anchor)
    if suffix is None:
        return True
    if suffix in ("文字", "圖示", "元素") or suffix in _UIA_LABELED_ANCHOR_SUFFIXES:
        if (
            det.class_name in ("text", "element")
            or det.class_id in (YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT)
        ):
            return True
        if suffix == "按鈕" and det.class_name == "button":
            return True
        if suffix in ("圖示", "元素"):
            if not _is_blank_unknown_icon_candidate(det):
                return False
            return max(det.bbox[2], det.bbox[3]) <= _ICON_PEER_FALLBACK_MAX_SIDE_PX
        return False
    expected = {
        "輸入欄": "input",
        "滾動條": "scrollbar",
        "未知": "unknown",
    }[suffix]
    if det.class_name == expected:
        return True
    class_ids = {
        "input": YOLO_CLASS_INPUT,
        "scrollbar": YOLO_CLASS_SCROLLBAR,
        "unknown": PICKER_CLASS_UNKNOWN,
    }
    expected_id = class_ids.get(expected)
    return expected_id is not None and det.class_id == expected_id


def _directed_landmark_gap(
    candidate: UiDetection,
    landmark: UiDetection,
    hint: NearbyHint,
) -> float | None:
    """Gap when ``candidate`` sits on ``hint.side`` of ``landmark``, else None."""
    if hint.side is None:
        return None
    if not anchor_satisfies_side(
        candidate.bbox,
        landmark.cx,
        landmark.cy,
        hint.side,
        landmark_bbox=landmark.bbox,
    ):
        return None
    return _box_edge_gap(candidate.bbox, landmark.bbox)


def _hint_satisfied_by_nearby_landmark(
    candidate: UiDetection,
    landmarks: list[UiDetection],
    hint: NearbyHint,
    peers: list[UiDetection],
    *,
    threshold: float,
) -> bool:
    """True when ``candidate`` is a closest peer on ``hint``'s side.

    For each landmark whose label matches the hint, peers on the required side
    are ranked by box-edge gap. ``candidate`` matches when it ties the nearest
    peer of any such landmark.
    """
    if hint.side is None:
        return False
    matching = [
        neigh
        for neigh in landmarks
        if id(neigh) != id(candidate)
        and _detection_similarity_to_query(neigh, hint.label) >= threshold
    ]
    if not matching:
        return False

    for neigh in matching:
        candidate_gap: float | None = None
        nearest: float | None = None
        for peer in peers:
            gap = _directed_landmark_gap(peer, neigh, hint)
            if gap is None:
                continue
            if nearest is None or gap < nearest:
                nearest = gap
            if id(peer) == id(candidate):
                candidate_gap = gap
        if (
            candidate_gap is not None
            and nearest is not None
            and candidate_gap <= nearest + _LANDMARK_CLOSEST_GAP_TIE_PX
        ):
            return True
    return False


def _group_same_place(eligible: list[UiDetection]) -> list[UiDetection]:
    """Collapse co-located boxes to one representative per place."""
    count = len(eligible)
    if count <= 1:
        return list(eligible)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i in range(count):
        for j in range(i + 1, count):
            if _detections_same_place(eligible[i], eligible[j]):
                union(i, j)

    groups: dict[int, list[UiDetection]] = {}
    for index, det in enumerate(eligible):
        groups.setdefault(find(index), []).append(det)
    return [
        max(group, key=_detection_preference_score) for group in groups.values()
    ]


def _landmark_fallback_places(
    detections: list[UiDetection],
    nearby_hints: list[str] | list[NearbyHint] | None,
    *,
    anchor: str,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """Places that satisfy every available directed nearby hint.

    Landmarks are detections whose label matches a directed hint. Those boxes,
    and any box that heavily overlaps one, are not selectable. Undirected hints
    are ignored. Directed hints with no matching landmark on screen are skipped
    so a partial landmark set can still uniquely locate the target. With no
    available directed hint, no place qualifies. A hint matches the closest
    selectable box on that side of the landmark, including a gap tie.
    """
    hints = normalize_nearby_hints(nearby_hints)
    directed = [hint for hint in hints if hint.side is not None]
    if not detections or not directed:
        return []

    landmarks: list[UiDetection] = []
    for det in detections:
        if any(
            _detection_similarity_to_query(det, hint.label) >= threshold
            for hint in directed
        ):
            landmarks.append(det)
    if not landmarks:
        return []

    available = [
        hint
        for hint in directed
        if any(
            _detection_similarity_to_query(neigh, hint.label) >= threshold
            for neigh in landmarks
        )
    ]
    if not available:
        return []

    landmark_ids = {id(det) for det in landmarks}
    selectable: list[UiDetection] = []
    for det in detections:
        if id(det) in landmark_ids:
            continue
        if any(
            iou_xywh(det.bbox, landmark.bbox) > DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD
            for landmark in landmarks
        ):
            continue
        if not _matches_landmark_fallback_type(det, anchor):
            continue
        selectable.append(det)
    eligible = [
        det
        for det in selectable
        if all(
            _hint_satisfied_by_nearby_landmark(
                det,
                landmarks,
                hint,
                selectable,
                threshold=threshold,
            )
            for hint in available
        )
    ]
    return _group_same_place(eligible)


def _unique_target_from_landmarks(
    detections: list[UiDetection],
    nearby_hints: list[str] | list[NearbyHint] | None,
    *,
    anchor: str,
) -> UiDetection | None:
    """Return the only place available directed landmarks describe, or None."""
    places = _landmark_fallback_places(detections, nearby_hints, anchor=anchor)
    if len(places) != 1:
        return None
    return places[0]


def _match_geometry_landmark_centers(
    detections: list[UiDetection],
    recorded: dict[str, Any],
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> dict[str, tuple[float, float]]:
    """Greedy label→center map that preserves recorded inter-landmark vectors."""
    # Lazy import: ``src.recorder`` package init pulls tools → this module.
    from src.recorder.landmark_geometry import normalize_vector, vectors_agree

    labels = [
        str(item.get("label") or "").strip()
        for item in recorded.get("landmarks") or []
        if isinstance(item, dict) and str(item.get("label") or "").strip()
    ]
    edge_map: dict[tuple[str, str], tuple[float, float]] = {}
    for item in recorded.get("landmark_to_landmark") or []:
        if not isinstance(item, dict):
            continue
        frm = str(item.get("from") or "").strip()
        to = str(item.get("to") or "").strip()
        if not frm or not to:
            continue
        try:
            edge_map[(frm, to)] = (float(item["dx"]), float(item["dy"]))
        except (KeyError, TypeError, ValueError):
            continue

    matched: dict[str, tuple[float, float]] = {}
    for label in labels:
        candidates = [
            det
            for det in detections
            if _detection_similarity_to_query(det, label) >= threshold
        ]
        if not candidates:
            continue
        # Prefer exact label matches when present so dense lookalike grids
        # (e.g. HH:MM rows) cannot win on box preference / edge geometry alone.
        exact = [
            det
            for det in candidates
            if _detection_similarity_to_query(det, label) >= 0.999
        ]
        pool = exact or candidates
        if len(pool) == 1 or not matched:
            best = max(
                pool,
                key=lambda det: (
                    _detection_similarity_to_query(det, label),
                    _detection_preference_score(det),
                ),
            )
            matched[label] = (float(best.cx), float(best.cy))
            continue

        try:
            recorded_scale = max(float(recorded.get("scale", 1.0)), 1.0)
        except (TypeError, ValueError):
            recorded_scale = 1.0

        def _score(det: UiDetection) -> tuple[float, int, float]:
            agree = 0
            err = 0.0
            center = (float(det.cx), float(det.cy))
            for other, other_xy in matched.items():
                recorded_vec = edge_map.get((label, other))
                if recorded_vec is None:
                    continue
                live_vec = normalize_vector(center, other_xy, recorded_scale)
                if vectors_agree(recorded_vec, live_vec):
                    agree += 1
                err += abs(live_vec[0] - recorded_vec[0]) + abs(
                    live_vec[1] - recorded_vec[1]
                )
            # Highest similarity first, then most agreeing edges, then least err.
            return (
                -_detection_similarity_to_query(det, label),
                -agree,
                err,
            )

        best = min(pool, key=_score)
        matched[label] = (float(best.cx), float(best.cy))
    return matched


def _kept_nearby_hints_for_labels(
    nearby_hints: list[NearbyHint] | list[str] | None,
    kept_labels: set[str],
) -> list[NearbyHint]:
    """Restrict nearby hints to constellation-kept landmark labels."""
    hints = normalize_nearby_hints(nearby_hints)
    return [hint for hint in hints if hint.label in kept_labels]


def _resolve_with_landmark_geometry(
    detections: list[UiDetection],
    landmark_geometry: dict[str, Any] | None,
    *,
    anchor: str,
    nearby_hints: list[NearbyHint] | list[str] | None,
    synth_only: bool = False,
    candidate_pool: list[UiDetection] | None = None,
) -> tuple[UiDetection | None, tuple[int, int], str] | None:
    """Resolve a click via recorded constellation; ``None`` when geometry cannot help.

    Returns ``(detection_or_None, point, selection_method)``.

    When ``synth_only`` is True (empty-space / relative-offset clicks), skip
    detection picking and always return the synthesized point.

    On-object targets never return a bare synth point: if no live detection is
    near the synthesized location, return ``None`` so callers miss/retry
    instead of clicking empty chrome.
    """
    # Lazy import: ``src.recorder`` package init pulls tools → this module.
    from src.recorder.landmark_geometry import (
        filter_landmarks_by_constellation,
        parse_landmark_geometry,
        pick_detection_near_synthesized,
        replay_scale,
        synthesize_target_point,
        target_far_from_synthesized,
    )

    recorded = parse_landmark_geometry(landmark_geometry)
    if recorded is None or not detections:
        return None
    matched = _match_geometry_landmark_centers(detections, recorded)
    if len(matched) < 1:
        return None
    kept_labels = filter_landmarks_by_constellation(recorded, matched)
    kept_centers = {
        label: matched[label] for label in kept_labels if label in matched
    }
    if len(kept_centers) < 1:
        return None

    synth = synthesize_target_point(recorded, kept_centers)
    if synth is None:
        return None
    if synth_only:
        return None, synth, "landmark_geometry_synth"

    scale = replay_scale(recorded, kept_centers)

    if candidate_pool is not None:
        near = pick_detection_near_synthesized(candidate_pool, synth, scale)
        if near is not None:
            return near, (int(near.cx), int(near.cy)), "landmark_geometry_pick"
        return None

    kept_hints = _kept_nearby_hints_for_labels(nearby_hints, set(kept_centers))
    unique = _unique_target_from_landmarks(
        detections,
        kept_hints or nearby_hints,
        anchor=anchor,
    )
    if unique is not None and not target_far_from_synthesized(
        (float(unique.cx), float(unique.cy)),
        synth,
        scale,
    ):
        return unique, (int(unique.cx), int(unique.cy)), "landmark_geometry_pick"

    type_compatible = [
        det
        for det in detections
        if _matches_landmark_fallback_type(det, anchor)
    ]
    near = pick_detection_near_synthesized(type_compatible, synth, scale)
    if near is not None:
        return near, (int(near.cx), int(near.cy)), "landmark_geometry_pick"

    return None


def _resolve_text_anchor_with_landmark_geometry(
    detections: list[UiDetection],
    landmark_geometry: dict[str, Any] | None,
    *,
    match_anchor: str,
    recorded_anchor: bool = True,
) -> tuple[UiDetection, tuple[int, int], str] | None:
    """Pick on-object text via in-radius highest similarity; never synth-clicks.

    Collects live detections inside the constellation near-synth radius, scores
    each against ``match_anchor``, and returns the best score (closest on ties).
    Returns ``None`` when geometry cannot synthesize or no in-radius label clears
    the text similarity floor.
    """
    from src.recorder.landmark_geometry import (
        TEXT_IN_RADIUS_SIMILARITY_FLOOR,
        filter_landmarks_by_constellation,
        parse_landmark_geometry,
        pick_detection_in_radius_by_similarity,
        replay_scale,
        synthesize_target_point,
    )

    recorded = parse_landmark_geometry(landmark_geometry)
    if recorded is None or not detections:
        return None
    matched = _match_geometry_landmark_centers(detections, recorded)
    if len(matched) < 1:
        return None
    kept_labels = filter_landmarks_by_constellation(recorded, matched)
    kept_centers = {
        label: matched[label] for label in kept_labels if label in matched
    }
    if len(kept_centers) < 1:
        return None
    synth = synthesize_target_point(recorded, kept_centers)
    if synth is None:
        return None
    query = (match_anchor or "").strip()
    if not query:
        return None
    scale = replay_scale(recorded, kept_centers)

    def _score(det: UiDetection) -> float:
        return _detection_similarity_to_query(
            det, query, recorded_anchor=recorded_anchor
        )

    picked = pick_detection_in_radius_by_similarity(
        detections,
        synth,
        scale,
        _score,
        min_score=TEXT_IN_RADIUS_SIMILARITY_FLOOR,
    )
    if picked is None:
        return None
    return picked, (int(picked.cx), int(picked.cy)), "landmark_geometry_pick"


def _synth_point_within_bounds(
    point: tuple[int, int],
    *,
    captured: list[tuple[int, np.ndarray]] | None = None,
    click_window: dict[str, Any] | None = None,
) -> bool:
    """True when ``point`` lies inside the click window or a captured monitor.

    Prefers ``click_window["rect"]`` (image-/screen-local xywh) when present and
    valid. Otherwise requires the point to fall inside at least one captured
    monitor frame. With neither context, returns True so unit tests without a
    window/capture are not blocked.
    """
    px, py = int(point[0]), int(point[1])
    if isinstance(click_window, dict):
        rect = click_window.get("rect")
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            try:
                left, top, width, height = (int(v) for v in rect)
            except (TypeError, ValueError):
                left = top = width = height = 0
            if width > 0 and height > 0:
                return (
                    left <= px < left + width
                    and top <= py < top + height
                )
    if captured:
        for monitor_index, bgr in captured:
            left, top = active_monitor_offset(monitor_index)
            img_h, img_w = bgr.shape[:2]
            if left <= px < left + img_w and top <= py < top + img_h:
                return True
        return False
    return True


def _landmark_geometry_synth_meta(
    *,
    point: tuple[int, int],
    offset_dx: int,
    offset_dy: int,
    track_percent: float | None,
    char_target: str | None,
    char_occurrence: int,
    instruction_text: str,
    nearby_phrases: list[str],
    image_paths: list[str],
    selection_method: str,
    timing: dict[str, Any],
) -> tuple[int, int, dict[str, Any]]:
    """Build ``(gx, gy, meta)`` for a constellation-synthesized click."""
    gx = int(point[0]) + int(offset_dx)
    gy = int(point[1]) + int(offset_dy)
    meta: dict[str, Any] = {
        "selected_index": -1,
        "class_name": "",
        "image_center": {"x": int(point[0]), "y": int(point[1])},
        "resolved_center": {"x": gx, "y": gy},
        "relative_offset": {"dx": offset_dx, "dy": offset_dy},
        "track_percent": track_percent,
        "char_target": char_target,
        "char_occurrence": char_occurrence,
        "anchor_instruction": instruction_text,
        "nearby_objects": nearby_phrases,
        "screenshot_path": image_paths[0] if image_paths else "",
        "screenshot_paths": image_paths,
        "target_kind": "landmark_geometry",
        "target_text": "",
        "target_icons": [],
        "target_bbox": None,
        "peer_bboxes": [],
        "landmarks": [],
        "selection_method": selection_method,
        "timing": timing,
    }
    return gx, gy, meta


def _landmark_hints_locate(
    detections: list[UiDetection],
    nearby_hints: list[str] | list[NearbyHint] | None,
    primary: UiDetection,
    *,
    anchor: str,
) -> bool:
    """True when the hints leave exactly one place and it is ``primary``.

    Uses playback's closest-on-side matching (see
    :func:`_landmark_fallback_places`).
    """
    places = _landmark_fallback_places(detections, nearby_hints, anchor=anchor)
    if len(places) != 1:
        return False
    chosen = places[0]
    return chosen is primary or _detections_same_place(chosen, primary)


def _hint_satisfied_by_landmark_side(
    candidate: UiDetection,
    landmarks: list[UiDetection],
    hint: NearbyHint,
    *,
    threshold: float,
) -> bool:
    """True when ``candidate`` sits on ``hint.side`` of any matching landmark.

    Unlike :func:`_hint_satisfied_by_nearby_landmark`, this ignores closest-gap:
    every box on the required side counts. Recording uses this so auto-picked
    landmarks are safe even when a sibling icon also lies on those sides.
    """
    if hint.side is None:
        return False
    matching = [
        neigh
        for neigh in landmarks
        if id(neigh) != id(candidate)
        and _detection_similarity_to_query(neigh, hint.label) >= threshold
    ]
    if not matching:
        return False
    return any(
        anchor_satisfies_side(
            candidate.bbox,
            neigh.cx,
            neigh.cy,
            hint.side,
            landmark_bbox=neigh.bbox,
        )
        for neigh in matching
    )


def _landmark_side_unique_places(
    detections: list[UiDetection],
    nearby_hints: list[str] | list[NearbyHint] | None,
    *,
    anchor: str,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """Places that sit on every directed hint side (no closest-gap filter).

    Same landmark / selectable construction as
    :func:`_landmark_fallback_places`, but a candidate matches a hint whenever
    it lies on that side of any label-matching landmark.
    """
    hints = normalize_nearby_hints(nearby_hints)
    directed = [hint for hint in hints if hint.side is not None]
    if not detections or not directed:
        return []

    landmarks: list[UiDetection] = []
    for det in detections:
        if any(
            _detection_similarity_to_query(det, hint.label) >= threshold
            for hint in directed
        ):
            landmarks.append(det)
    if not landmarks:
        return []

    landmark_ids = {id(det) for det in landmarks}
    selectable: list[UiDetection] = []
    for det in detections:
        if id(det) in landmark_ids:
            continue
        if any(
            iou_xywh(det.bbox, landmark.bbox) > DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD
            for landmark in landmarks
        ):
            continue
        if not _matches_landmark_fallback_type(det, anchor):
            continue
        selectable.append(det)
    eligible = [
        det
        for det in selectable
        if all(
            _hint_satisfied_by_landmark_side(
                det,
                landmarks,
                hint,
                threshold=threshold,
            )
            for hint in directed
        )
    ]
    return _group_same_place(eligible)


def _landmark_hints_locate_sides(
    detections: list[UiDetection],
    nearby_hints: list[str] | list[NearbyHint] | None,
    primary: UiDetection,
    *,
    anchor: str,
) -> bool:
    """True when only ``primary``'s place sits on every directed hint side.

    Recording auto-pick uses this stricter check so a sibling control on the
    same sides (e.g. 「側邊欄」 next to 「此」) blocks an unsafe landmark set.
    """
    places = _landmark_side_unique_places(detections, nearby_hints, anchor=anchor)
    if len(places) != 1:
        return False
    chosen = places[0]
    return chosen is primary or _detections_same_place(chosen, primary)


async def _maybe_disambiguate_similar_selection(
    *,
    chosen: UiDetection,
    initial_idx: int,
    selected_text: str | None,
    detections: list[UiDetection],
    image_paths: list[str],
    monitor_indices: list[int],
    overlay_dir: Path,
    overlay_stamp: str,
    anchor: str,
    nearby_phrases: list[str],
    nearby_matches: list[UiDetection],
) -> tuple[UiDetection, int, str | None, dict[str, Any]]:
    """
    When other YOLO detections share labels with ``chosen``, describe peers and re-pick.

    Returns ``(chosen, selected_index, selected_text, extra_meta)``. ``extra_meta`` is
    empty when disambiguation is skipped.
    """
    similar = _detections_similar_to(chosen, detections)
    if len(similar) <= 1:
        return chosen, initial_idx, selected_text, {}

    peer_centers = ", ".join(f"({d.cx},{d.cy})" for d in similar)
    _log_info(
        "similar_function_describe peers "
        f"count={len(similar)} centers=[{peer_centers}] "
        f"initial_center=({chosen.cx},{chosen.cy})"
    )
    annotated_paths = _write_indexed_bbox_overlay_images(
        similar,
        image_paths,
        monitor_indices,
        overlay_dir,
        stamp=overlay_stamp,
    )
    functions = await _describe_ui_candidate_functions(
        anchor,
        similar,
        annotated_paths,
    )
    pool_idx, new_text = await _select_center_with_functions(
        anchor,
        similar,
        functions,
        annotated_paths,
        neighbor_candidates=nearby_matches,
        nearby_labels=nearby_phrases,
    )
    new_chosen = similar[pool_idx]
    changed = (new_chosen.cx, new_chosen.cy) != (chosen.cx, chosen.cy)
    _log_info(
        "similar_function_describe re-pick "
        f"index={pool_idx} changed={changed} "
        f"center=[{new_chosen.cx},{new_chosen.cy}] "
        f"text={new_text!r}"
    )
    extra: dict[str, Any] = {
        "disambiguation": "similar_function_describe",
        "similar_count": len(similar),
        "function_descriptions": {
            str(i): functions[i] for i in range(len(functions))
        },
        "initial_selected_index": initial_idx,
        "initial_center": {"x": chosen.cx, "y": chosen.cy},
        "indexed_screenshot_paths": annotated_paths,
    }
    return new_chosen, pool_idx, new_text, extra


def _write_yolo_ocr_sidecars(
    captured: list[tuple[int, np.ndarray]],
    image_paths: list[str],
    detections: list[UiDetection],
    vision_timing: dict[str, Any],
) -> None:
    """Persist image-local YOLO/UIA debug layers next to each capture PNG."""
    layers_by_monitor = vision_timing.get("debug_layers_by_monitor")
    if not isinstance(layers_by_monitor, dict):
        layers_by_monitor = {}
        single = vision_timing.get("debug_layers")
        if isinstance(single, dict) and len(captured) == 1:
            layers_by_monitor = {int(captured[0][0]): single}
    for (monitor_index, bgr), image_path in zip(captured, image_paths, strict=False):
        layers = layers_by_monitor.get(int(monitor_index))
        if not isinstance(layers, dict):
            continue
        left, top = active_monitor_offset(monitor_index)
        img_h, img_w = bgr.shape[:2]
        local_dets = [
            _offset_detection(det, -left, -top)
            for det in detections
            if left <= int(det.cx) < left + img_w and top <= int(det.cy) < top + img_h
        ]
        sidecar = {
            "image_path": image_path,
            "monitor_index": int(monitor_index),
            "monitor_offset": [int(left), int(top)],
            "candidates": [_ui_detection_candidate_dict(det) for det in local_dets],
            "detection_count": len(local_dets),
            "debug_layers": layers,
            "source": "move_mouse_capture",
        }
        try:
            write_json(Path(image_path).with_suffix(".json"), sidecar)
        except Exception as exc:
            _log_info(
                f"move_mouse debug_layers write failed path={image_path} "
                f"{type(exc).__name__}: {exc}"
            )


def _finish_deferred_ocr_pendings(
    pendings: list[_MouseOcrPending],
    *,
    timing_base: dict[str, Any],
    vision_path: str | None = None,
) -> tuple[list[UiDetection], dict[str, Any]]:
    """Complete deferred leftover OCR for each monitor and merge timing.

    Finish-pass timings replace the deferred pre-OCR vision phase values
    (they already include YOLO/UIA from the pending snapshot).

    ``vision_path`` keeps the amber badge honest during OCR: pass a ``uia_*``
    / ``uia`` token while OCR only labels landmarks (or subtarget glyphs) for
    UIA-first. Pass ``yolo_ocr`` only when finishing OCR for a committed
    YOLO+OCR click-target fallback (or a pure YOLO+OCR step).
    """
    if pendings:
        _notify_replay_phase("選取 · OCR", vision_path=vision_path)
    all_detections: list[UiDetection] = []
    merged_vision: dict[str, Any] = {
        "yolo_s": 0.0,
        "line_s": 0.0,
        "uia_input_s": 0.0,
        "uia_scrollbar_s": 0.0,
        "uia_text_s": 0.0,
        "ocr_s": 0.0,
        "icon_ocr_retry_s": 0.0,
        "total_s": 0.0,
    }
    layers_by_monitor: dict[int, Any] = {}
    for pending in pendings:
        local_timing: dict[str, Any] = {}
        local = _finish_mouse_ocr_pending(pending, timing_out=local_timing)
        left, top = pending.coord_offset
        all_detections.extend(_offset_detection(d, left, top) for d in local)
        _add_vision_phase_timing(merged_vision, local_timing)
        layers = local_timing.get("debug_layers")
        cache_key = pending.ocr_cache_key
        if isinstance(layers, dict) and cache_key is not None:
            layers_by_monitor[int(cache_key)] = layers
    if layers_by_monitor:
        merged_vision["debug_layers_by_monitor"] = layers_by_monitor
        merged_vision["debug_layers"] = next(iter(layers_by_monitor.values()))
    # Preserve ROI / UIA assist counts from the deferred pass when finish did
    # not re-emit them (finish always does via _timing_payload_with_roi).
    for key in (
        "ocr_roi",
        "ocr_rois",
        "ocr_roi_pad",
        "uia_text_orphans",
        "uia_text_ocr_skipped",
    ):
        if key not in merged_vision and key in timing_base:
            merged_vision[key] = timing_base[key]
    capture_s = float(timing_base.get("capture_s", 0.0))
    timing: dict[str, Any] = {
        "capture_s": capture_s,
        "yolo_s": float(merged_vision.get("yolo_s", 0.0)),
        "line_s": float(merged_vision.get("line_s", 0.0)),
        "uia_input_s": float(merged_vision.get("uia_input_s", 0.0)),
        "uia_scrollbar_s": float(merged_vision.get("uia_scrollbar_s", 0.0)),
        "uia_text_s": float(merged_vision.get("uia_text_s", 0.0)),
        "ocr_s": float(merged_vision.get("ocr_s", 0.0)),
        "icon_ocr_retry_s": float(merged_vision.get("icon_ocr_retry_s", 0.0)),
        "total_s": capture_s + float(merged_vision.get("total_s", 0.0)),
        "uia_first_hit": False,
    }
    timing.update(_vision_roi_fields(merged_vision))
    timing.update(_ocr_reuse_count_fields(merged_vision))
    if "debug_layers_by_monitor" in merged_vision:
        timing["debug_layers_by_monitor"] = merged_vision["debug_layers_by_monitor"]
    if "debug_layers" in merged_vision:
        timing["debug_layers"] = merged_vision["debug_layers"]
    return _sort_detections_reading_order(all_detections), timing


def _phrase_match_pool(
    detections: list[UiDetection],
    phrase: str,
    *,
    control_type_token: str | None = None,
) -> list[UiDetection]:
    """Keep detections of ``phrase``'s UIA type. Empty typed set falls back to all."""
    from src.recorder.uia_probe import (
        UIA_CONTROL_TYPE_SUFFIX,
        control_token_for_suffix,
    )

    token = (control_type_token or "").strip() or None
    # Replay FindAll inputs/scrollbars are class_name boxes (no uia_control_type).
    # Keep them before the UIA-suffix wipe so Name shortlist cannot unique-hit
    # a sibling Text label after a soft constellation EFP miss.
    if token in ("input", "scrollbar"):
        typed = [
            det for det in detections if (det.class_name or "") == token
        ]
        if typed:
            return typed
        _log_info(
            "control_type_fallback "
            f"phrase={phrase!r} token={token} detections={len(detections)}"
        )
        return detections
    if token and token not in UIA_CONTROL_TYPE_SUFFIX:
        # YOLO-only tokens (icon/…) are not UIA control types.
        token = None
    if not token:
        token = control_token_for_suffix(_anchor_type_suffix(phrase))
    if not token:
        return detections
    typed = [det for det in detections if (det.uia_control_type or "") == token]
    if typed:
        return typed
    _log_info(
        "control_type_fallback "
        f"phrase={phrase!r} token={token} detections={len(detections)}"
    )
    return detections


def _matches_for_phrase(
    detections: list[UiDetection],
    phrase: str,
    *,
    control_type_token: str | None = None,
    recorded_anchor: bool = False,
) -> list[UiDetection]:
    """Exact name matches for one phrase, inside its control-type pool when present.

    UIA Name/Value is deterministic, so this path never uses fuzzy similarity.
    """
    pool = _phrase_match_pool(
        detections, phrase, control_type_token=control_type_token
    )
    indices = _anchor_indices_by_exact_match(
        pool, phrase, recorded_anchor=recorded_anchor
    )
    if not indices:
        return []
    expanded = _expand_keep_indices_with_similar(pool, indices)
    return [pool[index] for index in expanded]


def _recorded_efp_present(name: str | None, value: str | None) -> bool:
    return bool(str(name or "").strip() or str(value or "").strip())


def _normalize_hub_source(hub_source: str | None) -> str | None:
    """Return ``uia_efp`` or ``None`` for missing/unknown (findall dropped)."""
    text = str(hub_source or "").strip().lower()
    if text == "uia_efp":
        return text
    return None


def _is_uia_family_source(source: str | None) -> bool:
    """True for FindAll / EFP UIA sources (not YOLO/OCR deferred boxes)."""
    text = str(source or "").strip().lower()
    return text in ("", "uia", "uia_efp")


def _should_run_constellation_efp(
    *,
    hub_source: str | None,
    landmark_geometry: dict[str, Any] | None,
    recorded_efp_name: str | None,
    recorded_efp_value: str | None,
    anchor: str,
) -> bool:
    """True when UIA-first should hard-run constellation-EFP verify.

    New format only: ``hub_source=uia_efp`` with landmark geometry and recorded
    EFP Name/Value. Missing ``hub_source`` does not soft-agree into constellation.
    """
    del anchor  # legacy soft-agree removed; kept for call-site compatibility
    if landmark_geometry is None or not _recorded_efp_present(
        recorded_efp_name, recorded_efp_value
    ):
        return False
    return _normalize_hub_source(hub_source) == "uia_efp"


def _efp_name_value_matches(
    live_name: str,
    live_value: str,
    recorded_name: str,
    recorded_value: str,
) -> bool:
    """True when live EFP matches recorded Name/Value.

    Name agrees after stripping disposable Windows shell-status tails
    (`` - 已釘選``, `` - N 個執行中視窗``, `` (已釘選)``, …). Value is
    strip-equal / URL-session equal, or the same shell-status agree when
    both sides carry those tails.
    """
    from src.recorder.uia_probe import (
        uia_shell_status_names_agree,
        uia_value_matches,
    )

    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    ln = str(live_name or "").strip()
    lv = str(live_value or "").strip()
    if not rn and not rv:
        return True
    if rn and not uia_shell_status_names_agree(ln, rn):
        return False
    if rv and not uia_value_matches(rv, lv):
        if not (lv and uia_shell_status_names_agree(lv, rv)):
            return False
    return True


def _parents_agree_at_point(
    cx: int,
    cy: int,
    recorded_efp_parents: list[dict[str, str]] | None,
    *,
    parents_probe_fn: Any | None = None,
    log_prefix: str = "move_mouse",
) -> bool:
    """True when live parents at ``(cx, cy)`` agree with recorded ancestors.

    Empty recorded chain never vetoes (same as UIA-first). Probe errors veto.
    """
    from src.recorder.uia_probe import (
        _normalize_parents_chain,
        parents_chain_at_point,
        parents_chains_agree,
    )

    parents = _normalize_parents_chain(recorded_efp_parents)
    if not parents:
        return True
    try:
        if parents_probe_fn is not None:
            live = parents_probe_fn(int(cx), int(cy))
        else:
            live = parents_chain_at_point(int(cx), int(cy))
    except Exception as exc:
        _log_info(
            f"{log_prefix} parents_probe error "
            f"center=[{int(cx)},{int(cy)}] err={exc!r}"
        )
        return False
    ok = parents_chains_agree(parents, live)
    if not ok:
        _log_info(
            f"{log_prefix} parents_chain_miss "
            f"center=[{int(cx)},{int(cy)}] "
            f"recorded={parents!r} live={_normalize_parents_chain(live)!r}"
        )
    return ok


def _efp_leaf_meta_agree_at(
    cx: int,
    cy: int,
    *,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    hwnd: int | None = None,
    leaf_meta_probe_fn: Any | None = None,
    tree_match_fn: Any | None = None,
    log_prefix: str = "move_mouse",
) -> bool:
    """Validate live EFP ``control_type`` and TogglePattern presence at ``(cx, cy)``.

    Exact toggle state (``on``/``off``) is advisory/logged so a checkbox starting
    in the opposite state is not rejected before clicking.
    """
    rec_ct = str(recorded_efp_control_type or "").strip().lower()
    rec_toggle = str(recorded_efp_toggle_state or "").strip().lower()
    if not rec_ct and not rec_toggle:
        return True

    def _try_tree_fallback(reason: str) -> bool:
        if not rec_ct:
            return False
        try:
            if tree_match_fn is not None:
                ok = bool(
                    tree_match_fn(
                        int(cx),
                        int(cy),
                        control_type=rec_ct,
                        parents=recorded_efp_parents,
                        toggle_state=rec_toggle,
                    )
                )
            elif hwnd is not None and int(hwnd or 0) > 0:
                from src.recorder.uia_probe import efp_tree_match_at_point

                ok = efp_tree_match_at_point(
                    int(hwnd),
                    int(cx),
                    int(cy),
                    control_type=rec_ct,
                    parents=recorded_efp_parents,
                    toggle_state=rec_toggle,
                )
            else:
                return False
        except Exception as exc:
            _log_info(
                f"{log_prefix} efp_tree_fallback error "
                f"center=[{int(cx)},{int(cy)}] err={exc!r}"
            )
            return False
        if ok:
            _log_info(
                f"{log_prefix} efp_tree_fallback_hit "
                f"center=[{int(cx)},{int(cy)}] "
                f"reason={reason!r} recorded={rec_ct!r}"
            )
        return ok

    try:
        if leaf_meta_probe_fn is not None:
            meta = leaf_meta_probe_fn(int(cx), int(cy))
        else:
            from src.recorder.uia_probe import efp_leaf_meta_at_point

            meta = efp_leaf_meta_at_point(int(cx), int(cy))
    except Exception as exc:
        _log_info(
            f"{log_prefix} leaf_meta_probe error "
            f"center=[{int(cx)},{int(cy)}] err={exc!r}"
        )
        return False
    live_meta = meta if isinstance(meta, dict) else {}
    live_ct = str(live_meta.get("control_type") or "").strip().lower()
    live_toggle = str(live_meta.get("toggle_state") or "").strip().lower()
    if rec_ct and live_ct and live_ct != rec_ct:
        _log_info(
            f"{log_prefix} efp_control_type_miss "
            f"center=[{int(cx)},{int(cy)}] "
            f"recorded={rec_ct!r} live={live_ct!r}"
        )
        if _try_tree_fallback("efp_control_type_miss"):
            return True
        return False
    if rec_toggle:
        if not live_toggle:
            _log_info(
                f"{log_prefix} efp_toggle_pattern_miss "
                f"center=[{int(cx)},{int(cy)}] "
                f"recorded_toggle={rec_toggle!r}"
            )
            if _try_tree_fallback("efp_toggle_pattern_miss"):
                return True
            return False
        if live_toggle != rec_toggle:
            _log_info(
                f"{log_prefix} efp_toggle_state_diff "
                f"center=[{int(cx)},{int(cy)}] "
                f"recorded_toggle={rec_toggle!r} live_toggle={live_toggle!r}"
            )
    return True


def _efp_identity_and_parents_agree_at(
    cx: int,
    cy: int,
    *,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
    hwnd: int | None = None,
    point_probe_fn: Any | None = None,
    parents_probe_fn: Any | None = None,
    leaf_meta_probe_fn: Any | None = None,
    tree_match_fn: Any | None = None,
    require_name_value: bool = True,
    log_prefix: str = "move_mouse",
) -> bool:
    """Validate live EFP Name/Value, parents, control_type, and TogglePattern.

    When ``require_name_value`` is True and recorded Name/Value is present,
    live ElementFromPoint must match. Non-empty recorded parents always veto
    on disagreement (UIA-first contract). Returns True when nothing recorded
    needs checking.
    """
    has_identity = _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    if require_name_value and has_identity:
        live_name, live_value, _leaf = _probe_efp_leaf_at(
            int(cx), int(cy), point_probe_fn=point_probe_fn
        )
        if not _efp_name_value_matches(
            live_name,
            live_value,
            str(recorded_efp_name or ""),
            str(recorded_efp_value or ""),
        ):
            _log_info(
                f"{log_prefix} efp_name_value_miss "
                f"center=[{int(cx)},{int(cy)}] "
                f"recorded_name={str(recorded_efp_name or '')!r} "
                f"recorded_value={str(recorded_efp_value or '')!r} "
                f"live_name={live_name!r} live_value={live_value!r}"
            )
            return False
    if not _parents_agree_at_point(
        int(cx),
        int(cy),
        recorded_efp_parents,
        parents_probe_fn=parents_probe_fn,
        log_prefix=log_prefix,
    ):
        return False
    return _efp_leaf_meta_agree_at(
        int(cx),
        int(cy),
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
        recorded_efp_parents=recorded_efp_parents,
        hwnd=hwnd,
        leaf_meta_probe_fn=leaf_meta_probe_fn,
        tree_match_fn=tree_match_fn,
        log_prefix=log_prefix,
    )


def _recorded_efp_sidecar_present(
    recorded_efp_name: str | None,
    recorded_efp_value: str | None,
    recorded_efp_parents: list[dict[str, str]] | None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
) -> bool:
    """True when cache replay carried EFP Name/Value, parents, control_type, or toggle."""
    if _recorded_efp_present(recorded_efp_name, recorded_efp_value):
        return True
    if str(recorded_efp_control_type or "").strip():
        return True
    if str(recorded_efp_toggle_state or "").strip():
        return True
    from src.recorder.uia_probe import _normalize_parents_chain

    return bool(_normalize_parents_chain(recorded_efp_parents))


def _scrollbar_identity_probe(
    x: int,
    y: int,
    *,
    parents_probe_fn: Any | None = None,
) -> tuple[str, Any, str, str, str] | None:
    """Probe a scrollbar part and report the ScrollBar ancestor's identity.

    A point on the thumb or page area resolves to a child part, not the hub.
    The hub is the ScrollBar ancestor, so this climbs the live parent chain and
    returns the ``uia_text_element_at_point`` 5-tuple shape
    ``(label, bbox, control_type, name, value)`` with the ScrollBar's Name, an
    empty Value, and the ScrollBar track bbox. Returns ``None`` when no
    ScrollBar ancestor (with bbox) is found.
    """
    from src.recorder.uia_probe import (
        _efp_parent_signature_is_scrollbar,
        _normalize_parent_bbox_xywh,
        parents_chain_at_point,
    )

    chain_probe = parents_probe_fn or parents_chain_at_point
    try:
        chain = chain_probe(int(x), int(y)) or []
    except Exception:
        return None
    for sig in chain:
        if not isinstance(sig, dict):
            continue
        if not _efp_parent_signature_is_scrollbar(sig):
            continue
        bbox = _normalize_parent_bbox_xywh(sig.get("bbox"))
        if bbox is None:
            return None
        name = str(sig.get("name") or "").strip()
        return ("", tuple(bbox), "scrollbar", name, "")
    return None


def _probe_efp_name_value_at(
    x: int,
    y: int,
    *,
    point_probe_fn: Any | None = None,
) -> tuple[str, str]:
    """Live ElementFromPoint Name/Value at a screen point."""
    name, value, _bbox = _probe_efp_leaf_at(x, y, point_probe_fn=point_probe_fn)
    return name, value


def _probe_efp_leaf_at(
    x: int,
    y: int,
    *,
    point_probe_fn: Any | None = None,
) -> tuple[str, str, tuple[int, int, int, int] | None]:
    """Live ElementFromPoint Name/Value and optional leaf bbox xywh."""
    probe = point_probe_fn
    if probe is None:
        from src.recorder.uia_probe import uia_text_element_at_point

        probe = uia_text_element_at_point
    try:
        probed = probe(int(x), int(y))
    except Exception:
        return "", "", None
    if not isinstance(probed, tuple) or len(probed) < 5:
        return "", "", None
    name = str(probed[3] or "").strip()
    value = str(probed[4] or "").strip()
    bbox: tuple[int, int, int, int] | None = None
    raw_box = probed[1] if len(probed) > 1 else None
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            bx, by, bw, bh = (int(v) for v in raw_box[:4])
        except (TypeError, ValueError):
            bx = by = bw = bh = 0
        if bw > 0 and bh > 0:
            bbox = (bx, by, bw, bh)
    return name, value, bbox


# Fixed Excel DataItem neighborhood scan step (px); not derived from leaf bbox.
_DATA_ITEM_EFP_STEP_X = 24
_DATA_ITEM_EFP_STEP_Y = 20
_DATA_ITEM_EFP_NEIGHBOR_LIVE_CAP = 16
_DATA_ITEM_EFP_NEIGHBOR_MAX_RING = 4


def _chebyshev_ring_offsets(ring: int) -> list[tuple[int, int]]:
    """Integer offsets with ``max(|ix|, |iy|) == ring`` (8*ring points).

    Axis-aligned (cardinal) offsets are listed before diagonals / edge points.
    """
    r = int(ring)
    if r <= 0:
        return []
    pts: list[tuple[int, int]] = []
    for ix in range(-r, r + 1):
        for iy in range(-r, r + 1):
            if max(abs(ix), abs(iy)) != r:
                continue
            pts.append((ix, iy))
    pts.sort(
        key=lambda p: (
            0 if p[0] == 0 or p[1] == 0 else 1,
            p[1],
            p[0],
        )
    )
    return pts


def _scan_efp_neighbors_for_name(
    synth: tuple[int, int],
    recorded_name: str,
    recorded_value: str,
    *,
    point_probe_fn: Any | None = None,
    step_x: int = _DATA_ITEM_EFP_STEP_X,
    step_y: int = _DATA_ITEM_EFP_STEP_Y,
    live_cap: int = _DATA_ITEM_EFP_NEIGHBOR_LIVE_CAP,
    max_ring: int = _DATA_ITEM_EFP_NEIGHBOR_MAX_RING,
) -> tuple[int, int] | None:
    """Chebyshev-ring EFP walk around ``synth`` for a Name/Value match.

    Seeds occupancy from the synth leaf bbox, then probes ring candidates at
    fixed ``(step_x, step_y)``, skipping points already inside a probed leaf
    bbox. Returns the first matching screen point, or ``None``.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    if not rn and not rv:
        return None

    sx, sy = int(synth[0]), int(synth[1])
    occupied: list[tuple[int, int, int, int]] = []
    logs: list[str] = []

    def _occupy(bbox: tuple[int, int, int, int] | None) -> None:
        if bbox is None:
            return
        occupied.append(bbox)

    def _is_occupied(x: int, y: int) -> bool:
        return any(point_in_rect_xywh(x, y, box) for box in occupied)

    seed_name, seed_value, seed_bbox = _probe_efp_leaf_at(
        sx, sy, point_probe_fn=point_probe_fn
    )
    _occupy(seed_bbox)
    logs.append(
        f"[seed] point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
        f"bbox={seed_bbox!r}"
    )
    if _efp_name_value_matches(seed_name, seed_value, rn, rv):
        _log_info(
            "move_mouse landmark_efp_neighbor_hit "
            f"point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
            f"(seed)\n" + "\n".join(logs)
        )
        return (sx, sy)

    live = 0
    for ring in range(1, max(1, int(max_ring)) + 1):
        if live >= int(live_cap):
            break
        for ix, iy in _chebyshev_ring_offsets(ring):
            if live >= int(live_cap):
                break
            x = sx + int(ix) * int(step_x)
            y = sy + int(iy) * int(step_y)
            if _is_occupied(x, y):
                logs.append(f"[skip] point=[{x},{y}] ring={ring} occupied")
                continue
            live_name, live_value, live_bbox = _probe_efp_leaf_at(
                x, y, point_probe_fn=point_probe_fn
            )
            live += 1
            _occupy(live_bbox)
            logs.append(
                f"[live] point=[{x},{y}] ring={ring} "
                f"name={live_name!r} value={live_value!r} bbox={live_bbox!r}"
            )
            if _efp_name_value_matches(live_name, live_value, rn, rv):
                _log_info(
                    "move_mouse landmark_efp_neighbor_hit "
                    f"point=[{x},{y}] name={live_name!r} value={live_value!r} "
                    f"live={live}\n" + "\n".join(logs)
                )
                return (x, y)

    _log_info(
        "move_mouse landmark_efp_neighbor_miss "
        f"synth=[{sx},{sy}] recorded_name={rn!r} recorded_value={rv!r} "
        f"live={live} occupied={len(occupied)}\n" + "\n".join(logs)
    )
    return None


# Empty-background scan inside a child-hosting container (list/pane/…).
_CONTAINER_EMPTY_EFP_STEP_X = 32
_CONTAINER_EMPTY_EFP_STEP_Y = 28
_CONTAINER_EMPTY_EFP_LIVE_CAP = 24
_CONTAINER_EMPTY_EFP_MAX_RING = 6


def _scan_container_empty_point(
    synth: tuple[int, int],
    container_bbox: tuple[int, int, int, int],
    recorded_name: str,
    recorded_value: str,
    *,
    point_probe_fn: Any | None = None,
    step_x: int = _CONTAINER_EMPTY_EFP_STEP_X,
    step_y: int = _CONTAINER_EMPTY_EFP_STEP_Y,
    live_cap: int = _CONTAINER_EMPTY_EFP_LIVE_CAP,
    max_ring: int = _CONTAINER_EMPTY_EFP_MAX_RING,
) -> tuple[int, int] | None:
    """Find an empty host point near ``synth`` inside ``container_bbox``.

    Occupies foreign child leaf bboxes from each live probe; accepts the first
    point still inside the container where EFP Name/Value matches the recorded
    container hub. Returns ``None`` when no empty host point is found.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    if not rn and not rv:
        return None
    bx, by, bw, bh = (int(v) for v in container_bbox)
    if bw <= 0 or bh <= 0:
        return None
    sx, sy = int(synth[0]), int(synth[1])
    if not point_in_rect_xywh(sx, sy, (bx, by, bw, bh)):
        return None

    occupied: list[tuple[int, int, int, int]] = []
    logs: list[str] = []

    def _occupy(bbox: tuple[int, int, int, int] | None) -> None:
        if bbox is None:
            return
        occupied.append(bbox)

    def _is_occupied(x: int, y: int) -> bool:
        return any(point_in_rect_xywh(x, y, box) for box in occupied)

    def _in_container(x: int, y: int) -> bool:
        return point_in_rect_xywh(x, y, (bx, by, bw, bh))

    seed_name, seed_value, seed_bbox = _probe_efp_leaf_at(
        sx, sy, point_probe_fn=point_probe_fn
    )
    logs.append(
        f"[seed] point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
        f"bbox={seed_bbox!r}"
    )
    if _efp_name_value_matches(seed_name, seed_value, rn, rv):
        _log_info(
            "move_mouse landmark_container_empty_hit "
            f"point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
            f"(seed)\n" + "\n".join(logs)
        )
        return (sx, sy)
    # Seed sits on a child (or other non-hub leaf) — skip its bbox.
    _occupy(seed_bbox)

    live = 0
    for ring in range(1, max(1, int(max_ring)) + 1):
        if live >= int(live_cap):
            break
        for ix, iy in _chebyshev_ring_offsets(ring):
            if live >= int(live_cap):
                break
            x = sx + int(ix) * int(step_x)
            y = sy + int(iy) * int(step_y)
            if not _in_container(x, y):
                logs.append(f"[skip] point=[{x},{y}] ring={ring} outside")
                continue
            if _is_occupied(x, y):
                logs.append(f"[skip] point=[{x},{y}] ring={ring} occupied")
                continue
            live_name, live_value, live_bbox = _probe_efp_leaf_at(
                x, y, point_probe_fn=point_probe_fn
            )
            live += 1
            logs.append(
                f"[live] point=[{x},{y}] ring={ring} "
                f"name={live_name!r} value={live_value!r} bbox={live_bbox!r}"
            )
            if _efp_name_value_matches(live_name, live_value, rn, rv):
                _log_info(
                    "move_mouse landmark_container_empty_hit "
                    f"point=[{x},{y}] name={live_name!r} value={live_value!r} "
                    f"live={live}\n" + "\n".join(logs)
                )
                return (x, y)
            _occupy(live_bbox)

    _log_info(
        "move_mouse landmark_container_empty_miss "
        f"synth=[{sx},{sy}] container={list(container_bbox)!r} "
        f"recorded_name={rn!r} recorded_value={rv!r} "
        f"live={live} occupied={len(occupied)}\n" + "\n".join(logs)
    )
    return None


def _order_geometry_efp_candidates(
    pool: list[UiDetection],
    synth: tuple[int, int],
    preferred: UiDetection | None,
) -> list[UiDetection]:
    """Preferred first, then remaining pool nearest to the synthesized point."""
    sx, sy = int(synth[0]), int(synth[1])

    def _dist2(det: UiDetection) -> int:
        dx = int(det.cx) - sx
        dy = int(det.cy) - sy
        return dx * dx + dy * dy

    ordered: list[UiDetection] = []
    seen: set[int] = set()
    if preferred is not None:
        ordered.append(preferred)
        seen.add(id(preferred))
    rest = [det for det in pool if id(det) not in seen]
    rest.sort(key=_dist2)
    ordered.extend(rest)
    return ordered


def _index_or_append_detection(
    detections: list[UiDetection], det: UiDetection
) -> int:
    """Return ``det``'s index in ``detections``, appending when leaf-snapped."""
    try:
        return detections.index(det)
    except ValueError:
        detections.append(det)
        return len(detections) - 1


def _detection_from_efp_leaf_bbox(
    leaf_bbox: tuple[int, int, int, int],
    *,
    live_name: str,
    live_value: str,
    pool_det: UiDetection | None = None,
) -> UiDetection:
    """Build a click hub from live EFP leaf geometry (not the FindAll pool box)."""
    from src.recorder.uia_probe import uia_label_combine_name_value

    text = uia_label_combine_name_value(
        str(live_name or ""),
        str(live_value or ""),
    ).strip() or None
    if pool_det is not None:
        class_id = int(pool_det.class_id)
        source = str(pool_det.source or "").strip() or "uia"
        uia_ct = pool_det.uia_control_type
    else:
        class_id = YOLO_CLASS_TEXT
        source = "uia"
        uia_ct = None
    return _detection_from_bbox(
        leaf_bbox,
        class_id,
        text=text,
        source=source,
        uia_control_type=uia_ct,
    )


def _leaf_bbox_contains_point(
    leaf_bbox: tuple[int, int, int, int],
    x: int,
    y: int,
) -> bool:
    """True when ``(x, y)`` lies inside leaf ``(x, y, w, h)`` (inclusive edges)."""
    lx, ly, lw, lh = (int(v) for v in leaf_bbox)
    if lw <= 0 or lh <= 0:
        return False
    return lx <= int(x) <= lx + lw and ly <= int(y) <= ly + lh


def _clamp_point_into_bbox_xywh(
    x: int,
    y: int,
    bbox: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Clamp ``(x, y)`` into ``bbox``, keeping the point on a real hub pixel.

    ``(x, y, w, h)`` covers pixels ``x .. x + w - 1``; the far edge
    ``x + w`` already belongs to the neighbouring element, so clamp to
    ``x + w - 1`` / ``y + h - 1``.
    """
    bx, by, bw, bh = (int(v) for v in bbox)
    if bw <= 0 or bh <= 0:
        return int(x), int(y)
    return (
        max(bx, min(int(x), bx + bw - 1)),
        max(by, min(int(y), by + bh - 1)),
    )


# Overshoot beyond the hub (px) that still counts as a near miss worth clamping
# to the edge; anything farther means the twin offset is unrelated to the hub.
_TWIN_CLAMP_MAX_OVERSHOOT_PX = 12


def _contain_twin_point_in_hub(
    x: int,
    y: int,
    bbox: tuple[int, int, int, int],
    *,
    max_overshoot: int = _TWIN_CLAMP_MAX_OVERSHOOT_PX,
) -> tuple[int, int, str]:
    """Pull a twin+offset point back into ``bbox``; returns ``(x, y, mode)``.

    Small overshoot is clamped to the nearest hub pixel (``mode="edge"``). A
    point far outside the hub is not a near miss, so the hub centre is used
    instead of an edge pixel (``mode="center"``).
    """
    bx, by, bw, bh = (int(v) for v in bbox)
    if bw <= 0 or bh <= 0:
        return int(x), int(y), "edge"
    over_x = max(bx - int(x), int(x) - (bx + bw - 1), 0)
    over_y = max(by - int(y), int(y) - (by + bh - 1), 0)
    if max(over_x, over_y) > max(0, int(max_overshoot)):
        return bx + bw // 2, by + bh // 2, "center"
    clamped_x, clamped_y = _clamp_point_into_bbox_xywh(x, y, bbox)
    return clamped_x, clamped_y, "edge"


# Twin methods where the click origin is the in-hub YOLO/OCR glyph (not synth).
_TWIN_GLYPH_SUBTARGET_METHODS = frozenset(
    {
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
        "uia_yolo_subtarget_already_in_state",
    }
)

# Toggle-state icon pairs: always classify in-hub boxes (bypass unique_box_skip_ocr)
# and cancel follow-up actions (e.g. click) when the exact opposite state is shown.
_TOGGLE_SUBTARGET_OPPOSITES: dict[str, str] = {
    "展開節點": "收合節點",
    "收合節點": "展開節點",
    "方框、矩形框線": "已勾選方框",
    "已勾選方框": "方框、矩形框線",
}


def _toggle_subtarget_icon_id(anchor: str) -> str | None:
    """Return the bare icon ID when ``anchor`` names a toggle-state icon."""
    raw = (anchor or "").strip()
    if not raw:
        return None
    m = re.search(r"「([^」]+)」", raw)
    icon_id = (m.group(1) if m else raw).strip()
    return icon_id if icon_id in _TOGGLE_SUBTARGET_OPPOSITES else None


def _toggle_subtarget_opposite_icon_id(anchor: str) -> str | None:
    """Return the exact opposite icon ID when ``anchor`` names a toggle icon."""
    icon_id = _toggle_subtarget_icon_id(anchor)
    return _TOGGLE_SUBTARGET_OPPOSITES.get(icon_id) if icon_id else None


def _in_hub_exact_icon_matches(
    hub: UiDetection,
    detections: list[UiDetection],
    icon_id: str,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
) -> list[UiDetection]:
    """In-hub vision detections whose icon ``chinese_id`` equals ``icon_id`` exactly.

    Exact ``chinese_id`` equality is used on purpose: the fuzzy label matcher
    scores ``收合節點`` vs ``展開節點`` near the 0.5 threshold (shared ``節點``),
    so it cannot tell the two toggle states apart.
    """
    target_id = (icon_id or "").strip()
    if not target_id:
        return []
    hub_box = tuple(int(v) for v in hub.bbox)
    allowed = (
        frozenset(int(v) for v in ocr_class_ids)
        if ocr_class_ids is not None
        else None
    )
    matched: list[UiDetection] = []
    for det in detections:
        if str(det.source or "").strip() == "uia":
            continue
        if allowed is not None and int(det.class_id) not in allowed:
            continue
        if not point_in_rect_xywh(det.cx, det.cy, hub_box):
            continue
        icons = det.icons or []
        if any(
            isinstance(ic, dict)
            and str(ic.get("chinese_id") or "").strip() == target_id
            for ic in icons
        ):
            matched.append(det)
    return matched


def _in_hub_opposite_toggle_icon(
    hub: UiDetection,
    detections: list[UiDetection],
    opposite_icon_id: str,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
) -> UiDetection | None:
    """Unique in-hub exact match for ``opposite_icon_id``, else ``None``."""
    matched = _in_hub_exact_icon_matches(
        hub,
        detections,
        opposite_icon_id,
        ocr_class_ids=ocr_class_ids,
    )
    return matched[0] if len(matched) == 1 else None


def _twin_offsets_from_ocr_fallback(
    ocr_fallback: Any | None,
) -> tuple[int, int]:
    """Parse twin-relative ``offset_dx/dy`` from ``yolo_ocr_fallback.instruction``."""
    if ocr_fallback is None:
        return 0, 0
    instruction = str(getattr(ocr_fallback, "instruction", "") or "").strip()
    if not instruction:
        return 0, 0
    nearby = getattr(ocr_fallback, "nearby_objects", None)
    fields = _mouse_select_fields_from_ocr_fallback_instruction(
        instruction,
        list(nearby) if nearby else None,
    )
    return int(fields["offset_dx"]), int(fields["offset_dy"])


def _adopt_twin_glyph_offsets(
    *,
    method: str,
    ocr_fallback: Any | None,
) -> tuple[int, int, bool] | None:
    """Return ``(dx, dy, from_twin)`` when ``method`` is a glyph twin commit.

    Synth / EFP-pool commits are left unchanged by the caller.
    """
    if str(method or "") not in _TWIN_GLYPH_SUBTARGET_METHODS:
        return None
    dx, dy = _twin_offsets_from_ocr_fallback(ocr_fallback)
    return int(dx), int(dy), True


_EFP_SUBTARGET_GATE_PAD_PX = 12
# YOLO crop around the UIA hub for in-pane twins (expand icon, etc.). Larger
# than the select gate so left/right chrome glyphs still land in-frame without
# running Stage-1 on the whole maximized client area.
_EFP_SUBTARGET_YOLO_CROP_PAD_PX = 48


def _twin_anchor_fits_hub(
    offset_dx: int,
    offset_dy: int,
    hub_bbox: tuple[int, int, int, int] | None,
    *,
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> bool:
    """True when a twin anchor with this offset can lie inside ``hub_bbox``.

    The recorded click was inside the UIA hub, so an anchor that is also inside
    the hub is at most ``hub_w`` / ``hub_h`` away from the click. A larger
    offset means the anchor is a landmark outside the hub (for example
    ``「LINE」文字右方317個像素`` on a 114x111 tile) and the in-hub subtarget
    path must not treat any box in the hub as that anchor.
    """
    if hub_bbox is None:
        return True
    _bx, _by, bw, bh = (int(v) for v in hub_bbox)
    if bw <= 0 or bh <= 0:
        return True
    p = max(0, int(pad))
    return abs(int(offset_dx)) <= bw + p and abs(int(offset_dy)) <= bh + p


def _select_in_hub_twin(
    ocr_fallback: Any | None,
    hub_bbox: tuple[int, int, int, int] | None,
) -> tuple[Any | None, str]:
    """Pick the twin the in-hub subtarget path may use for a matched UIA hub.

    Returns ``(twin_or_None, reason)``. ``None`` means skip the in-hub twin and
    keep the normal UIA hit. Recordings that carry an ``in_hub_twin`` use only
    that twin; recordings made after in-hub twins existed but without one have
    no usable in-hub anchor. Legacy recordings reuse the whole-screen fallback
    but only when its anchor offset can fit inside the hub.
    """
    if ocr_fallback is None:
        return None, "no_fallback"
    in_hub = getattr(ocr_fallback, "in_hub", None)
    if in_hub is not None:
        candidate: Any = in_hub
        source = "in_hub_twin"
    elif bool(getattr(ocr_fallback, "in_hub_checked", False)):
        return None, "recording has no in-hub twin"
    else:
        candidate = ocr_fallback
        source = "legacy_fallback"
    dx, dy = _twin_offsets_from_ocr_fallback(candidate)
    if not _twin_anchor_fits_hub(dx, dy, hub_bbox):
        return None, (
            f"twin anchor outside hub: offset=({dx},{dy}) "
            f"hub={list(hub_bbox) if hub_bbox is not None else None!r}"
        )
    return candidate, source


def _pad_bbox_xywh(
    bbox: tuple[int, int, int, int],
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> tuple[int, int, int, int]:
    """Expand ``(x, y, w, h)`` by ``pad`` on each side (clamped pad >= 0)."""
    x, y, w, h = (int(v) for v in bbox)
    p = max(0, int(pad))
    return (x - p, y - p, w + 2 * p, h + 2 * p)


def _subtarget_yolo_roi_screen_xyxy(
    hub: UiDetection,
    *,
    pad: int = _EFP_SUBTARGET_YOLO_CROP_PAD_PX,
) -> tuple[int, int, int, int] | None:
    """Screen ``(left, top, right, bottom)`` hub OCR gate for subtarget twins.

    Passed as ``yolo_roi_screen`` so OCR/admission stay hub-scoped. Stage-1 YOLO
    uses the live window crop (or full-frame), not this tight rectangle.
    """
    try:
        hx, hy, hw, hh = (int(v) for v in hub.bbox)
    except (TypeError, ValueError):
        return None
    if hw <= 0 or hh <= 0:
        return None
    x, y, w, h = _pad_bbox_xywh((hx, hy, hw, hh), pad)
    return (x, y, x + w, y + h)


def _intersect_bbox_xywh(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """Return ``(x, y, w, h)`` intersection of two boxes, or ``None`` if empty."""
    ax, ay, aw, ah = (int(v) for v in a)
    bx, by, bw, bh = (int(v) for v in b)
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return None
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    return (x1, y1, w, h)


def _subtarget_hub_for_efp_gate(
    *,
    leaf_bbox: tuple[int, int, int, int] | None,
    uia_hub: UiDetection,
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> UiDetection:
    """Synthetic hub bbox: padded live EFP leaf, else padded UIA-first hub."""
    if leaf_bbox is not None:
        lx, ly, lw, lh = (int(v) for v in leaf_bbox)
        if lw > 0 and lh > 0:
            return _detection_from_bbox(
                _pad_bbox_xywh((lx, ly, lw, lh), pad),
                YOLO_CLASS_TEXT,
                source="uia",
            )
    hx, hy, hw, hh = (int(v) for v in uia_hub.bbox)
    return _detection_from_bbox(
        _pad_bbox_xywh((hx, hy, hw, hh), pad),
        YOLO_CLASS_TEXT,
        source="uia",
    )


def _findall_efp_intersect_gate(
    *,
    leaf_bbox: tuple[int, int, int, int] | None,
    uia_hub: UiDetection,
    efp_fallback: UiDetection | None,
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> tuple[UiDetection | None, UiDetection | None]:
    """FindAll∩EFP leaf gate; clear fallback when outside intersection.

    Returns ``(gate_or_None, efp_fallback_or_None)``. Empty intersection means
    no EFP gate and no pane fallback — caller OCRs inside the FindAll hub.
    Optional ``pad`` expands only the intersection result (YOLO margin).
    """
    if leaf_bbox is None:
        return None, None
    inter = _intersect_bbox_xywh(tuple(int(v) for v in uia_hub.bbox), leaf_bbox)
    if inter is None:
        return None, None
    gate = _detection_from_bbox(
        _pad_bbox_xywh(inter, pad),
        YOLO_CLASS_TEXT,
        source="uia",
    )
    kept_fallback = efp_fallback
    if kept_fallback is not None and not _leaf_bbox_contains_point(
        gate.bbox, int(kept_fallback.cx), int(kept_fallback.cy)
    ):
        kept_fallback = None
    return gate, kept_fallback


def _choose_uia_yolo_subtarget_in_hub(
    *,
    hub: UiDetection,
    labeled_detections: list[UiDetection],
    anchor: str,
    preferred_cls: int | None,
    efp_fallback: UiDetection | None,
    unique_unlabeled: UiDetection | None = None,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
) -> tuple[UiDetection | None, str]:
    """Pick twin subtarget inside ``hub``; fall back to EFP pool det when needed.

    Returns ``(detection_or_None, selection_method)``. ``unique_unlabeled`` is the
    sole preferred-class YOLO box inside the hub (OCR still deferred); when set,
    OCR matching is skipped. When OCR/unique is not unique and ``efp_fallback``
    is set, keep today's Name/Value pool pick.
    """
    if unique_unlabeled is not None:
        return unique_unlabeled, "uia_yolo_subtarget"
    if preferred_cls is not None:
        subtarget_classes: frozenset[int] | set[int] | None = frozenset(
            {preferred_cls}
        )
    else:
        subtarget_classes = ocr_class_ids
    subtargets = _yolo_subtargets_inside_uia(
        hub,
        labeled_detections,
        anchor,
        ocr_class_ids=subtarget_classes,
    )
    if len(subtargets) == 1:
        method = (
            "uia_yolo_subtarget_efp_ocr"
            if efp_fallback is not None
            else "uia_yolo_subtarget"
        )
        return subtargets[0], method
    if efp_fallback is not None:
        return efp_fallback, "uia_yolo_subtarget_efp"
    return None, "uia_yolo_subtarget"


def _prefer_pool_over_efp_leaf(
    pool_det: UiDetection | None,
    leaf_bbox: tuple[int, int, int, int] | None,
) -> bool:
    """Keep a visual glyph pool box instead of snapping to the EFP leaf.

    Name/Value EFP on a tree-row chrome icon (``展開節點`` etc.) still reports
    the row leaf; snapping would click the label instead of the glyph. Prefer
    the pool det when it is an ELEMENT/icon whose center sits inside the leaf.
    Coarse TEXT/INPUT/DataItem hubs keep leaf snap.
    """
    if pool_det is None or leaf_bbox is None:
        return False
    is_element = (
        int(pool_det.class_id) == YOLO_CLASS_ELEMENT
        or str(pool_det.class_name or "").strip().lower() == "element"
    )
    has_icons = bool(pool_det.icons)
    if not is_element and not has_icons:
        return False
    return _leaf_bbox_contains_point(leaf_bbox, int(pool_det.cx), int(pool_det.cy))


def _commit_geometry_efp_hit(
    *,
    pool_det: UiDetection | None,
    leaf_bbox: tuple[int, int, int, int] | None,
    live_name: str,
    live_value: str,
    probe_xy: tuple[int, int],
    recorded_name: str,
    recorded_value: str,
    via: str,
    empty_container_xy: tuple[int, int] | None = None,
    container_hub: bool = False,
) -> tuple[UiDetection | None, tuple[int, int] | None, str]:
    """Commit a Name/Value EFP match.

    Prefer live EFP leaf bbox over coarse pool geometry (Excel Value cells /
    wide tree rows). Keep an ELEMENT/icon pool box when its center sits inside
    the leaf — EFP only verified the row; the glyph is the click target.

    Child-hosting container hubs (list/pane/…) keep the empty-space synth /
    probe point instead of snapping to the container BoundingRectangle center.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    if container_hub:
        for candidate in (empty_container_xy, probe_xy):
            if candidate is None:
                continue
            cx, cy = int(candidate[0]), int(candidate[1])
            if leaf_bbox is not None and not _leaf_bbox_contains_point(
                leaf_bbox, cx, cy
            ):
                continue
            _log_info(
                "move_mouse landmark_geometry_efp synth_hit "
                f"point=[{cx},{cy}] name={live_name!r} value={live_value!r} "
                f"recorded_name={rn!r} recorded_value={rv!r} "
                f"leaf_bbox={list(leaf_bbox) if leaf_bbox else None!r} "
                f"via={via}_container_empty"
            )
            return None, (cx, cy), "synth_hit"
        # No in-container empty point — do not fall through to center snap.
        _log_info(
            "move_mouse landmark_geometry_efp container_empty_miss "
            f"name={live_name!r} value={live_value!r} "
            f"probe=[{int(probe_xy[0])},{int(probe_xy[1])}] "
            f"leaf_bbox={list(leaf_bbox) if leaf_bbox else None!r} via={via}"
        )
        return None, None, "miss"
    if leaf_bbox is not None and _prefer_pool_over_efp_leaf(pool_det, leaf_bbox):
        assert pool_det is not None
        keep_via = f"{via}_keep_pool"
        _log_info(
            "move_mouse landmark_geometry_efp hit "
            f"center=[{pool_det.cx},{pool_det.cy}] "
            f"name={live_name!r} value={live_value!r} "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"leaf_bbox={list(leaf_bbox)!r} via={keep_via}"
        )
        return pool_det, (int(pool_det.cx), int(pool_det.cy)), "hit"
    if leaf_bbox is not None:
        snapped = _detection_from_efp_leaf_bbox(
            leaf_bbox,
            live_name=live_name,
            live_value=live_value,
            pool_det=pool_det,
        )
        _log_info(
            "move_mouse landmark_geometry_efp hit "
            f"center=[{snapped.cx},{snapped.cy}] "
            f"name={live_name!r} value={live_value!r} "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"leaf_bbox={list(leaf_bbox)!r} via={via}"
        )
        return snapped, (int(snapped.cx), int(snapped.cy)), "hit"
    if pool_det is not None:
        _log_info(
            "move_mouse landmark_geometry_efp hit "
            f"center=[{pool_det.cx},{pool_det.cy}] "
            f"name={live_name!r} value={live_value!r} "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"via={via}"
        )
        return pool_det, (int(pool_det.cx), int(pool_det.cy)), "hit"
    _log_info(
        "move_mouse landmark_geometry_efp synth_hit "
        f"point=[{int(probe_xy[0])},{int(probe_xy[1])}] "
        f"name={live_name!r} value={live_value!r}"
    )
    return None, (int(probe_xy[0]), int(probe_xy[1])), "synth_hit"


def _offset_synth_lands_on_glyph(
    det: UiDetection | None,
    synth: tuple[int, int],
) -> bool:
    """True when ``synth`` (hub center + offset) falls inside an ELEMENT glyph.

    Recording names a UIA field hub plus an offset when the click was on an
    OCR/YOLO icon nested in it. When the replay pool hit is that icon, the
    offset already points at it, so it must not be added to the icon center.
    Non-glyph hits (TEXT/INPUT leaf snaps) keep the offset.
    """
    if det is None or int(det.class_id) != YOLO_CLASS_ELEMENT:
        return False
    x, y, w, h = det.bbox
    sx, sy = int(synth[0]), int(synth[1])
    return x <= sx < x + w and y <= sy < y + h


def _verify_scrollbar_hub_geometry(
    pool: list[UiDetection],
    *,
    synth: tuple[int, int],
    recorded_name: str,
    recorded_value: str,
    point_probe_fn: Any | None = None,
) -> tuple[UiDetection | None, tuple[int, int] | None, str]:
    """Constellation verify for a ``scrollbar`` hub.

    The hub is the ScrollBar, not the thumb or page part under the synth point.
    EFP at the synth (and then at nearby SCROLLBAR pool boxes) climbs to the
    ScrollBar ancestor via :func:`_scrollbar_identity_probe`, and a hit commits
    a ``YOLO_CLASS_SCROLLBAR`` detection on the track bbox (never a TEXT leaf
    snap). Returns ``(det, point, "hit")`` or ``(None, None, "miss")``.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    probe = point_probe_fn
    if probe is None:

        def probe(px: int, py: int) -> Any:
            return _scrollbar_identity_probe(px, py)

    probed: list[str] = []

    def _try_point(px: int, py: int, kind: str) -> UiDetection | None:
        live_name, live_value, bbox = _probe_efp_leaf_at(
            int(px), int(py), point_probe_fn=probe
        )
        probed.append(
            f"[{kind}] point=[{int(px)},{int(py)}] "
            f"name={live_name!r} value={live_value!r}"
        )
        if bbox is None or not _efp_name_value_matches(
            live_name, live_value, rn, rv
        ):
            return None
        return _detection_from_bbox(
            bbox,
            YOLO_CLASS_SCROLLBAR,
            text=None,
            source="uia_efp",
            uia_control_type="scrollbar",
        )

    det = _try_point(int(synth[0]), int(synth[1]), "synth")
    if det is not None:
        return det, (int(det.cx), int(det.cy)), "hit"

    scrollbar_pool = [
        d
        for d in pool
        if int(d.class_id) == YOLO_CLASS_SCROLLBAR
        or str(d.class_name or "").strip().lower() == "scrollbar"
    ]
    scrollbar_pool.sort(
        key=lambda d: (int(d.cx) - int(synth[0])) ** 2
        + (int(d.cy) - int(synth[1])) ** 2
    )
    for box in scrollbar_pool:
        det = _try_point(int(box.cx), int(box.cy), "pool")
        if det is not None:
            return det, (int(det.cx), int(det.cy)), "hit"

    _log_info(
        "move_mouse uia_first scrollbar_efp_miss "
        f"synth=[{int(synth[0])},{int(synth[1])}] "
        f"pool_scrollbars={len(scrollbar_pool)} probed={probed!r}"
    )
    return None, None, "miss"


def _verify_geometry_candidates_with_efp(
    pool: list[UiDetection],
    *,
    synth: tuple[int, int],
    geom_det: UiDetection | None,
    recorded_name: str,
    recorded_value: str,
    point_probe_fn: Any | None = None,
    prefer_synth_first: bool = False,
    control_type_token: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    parents_probe_fn: Any | None = None,
) -> tuple[UiDetection | None, tuple[int, int] | None, str]:
    """Probe EFP on geometry candidates; return first Name/Value (+ parents) match.

    Returns ``(detection_or_None, point_or_None, reason)`` where reason is
    ``hit``, ``synth_hit``, or ``miss``.

    On a Name/Value match, prefer the live EFP **leaf bbox** (when the probe
    returns one) over the FindAll/YOLO pool box whose center was probed — so a
    tree-row hub snaps to the Value cell under that center. Child-hosting
    container hubs keep the constellation synth / probe point instead.

    When ``recorded_efp_parents`` is non-empty, a Name/Value hit whose live
    parent chain disagrees is skipped so the next pool/synth candidate can
    still win (duplicate OCR text in another row).

    Default (and constellation UIA-first) is **pool-first**, then one synth
    probe last so a FindAll/YOLO box is preferred over a bare synth commit.
    ``prefer_synth_first`` remains for callers that explicitly want synth
    before centers (generally avoided when a FindAll hub label exists).
    """
    from src.recorder.uia_probe import is_child_hosting_container_control_type

    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    container_hub = is_child_hosting_container_control_type(control_type_token)
    empty_xy = (int(synth[0]), int(synth[1]))

    def _parents_ok_for_commit(
        committed: tuple[UiDetection | None, tuple[int, int] | None, str],
    ) -> bool:
        if committed[2] == "miss":
            return False
        det, point, _reason = committed
        if point is not None:
            px, py = int(point[0]), int(point[1])
        elif det is not None:
            px, py = int(det.cx), int(det.cy)
        else:
            return False
        return _parents_agree_at_point(
            px,
            py,
            recorded_efp_parents,
            parents_probe_fn=parents_probe_fn,
            log_prefix="move_mouse landmark_geometry_efp",
        )

    if not rn and not rv:
        if geom_det is not None:
            committed = (geom_det, (int(geom_det.cx), int(geom_det.cy)), "hit")
            if _parents_ok_for_commit(committed):
                return committed
            return None, None, "miss"
        committed = (None, (int(synth[0]), int(synth[1])), "synth_hit")
        if _parents_ok_for_commit(committed):
            return committed
        return None, None, "miss"

    if str(control_type_token or "").strip().lower() == "scrollbar":
        return _verify_scrollbar_hub_geometry(
            pool,
            synth=synth,
            recorded_name=rn,
            recorded_value=rv,
            point_probe_fn=point_probe_fn,
        )

    # Live EFP Name/Value samples for miss diagnostics (hit path still logs itself).
    probed: list[str] = []

    def _record_probe(kind: str, x: int, y: int, name: str, value: str) -> None:
        probed.append(
            f"[{kind}] point=[{int(x)},{int(y)}] name={name!r} value={value!r}"
        )

    # Child-hosting containers: only accept EFP at the constellation synth
    # point (empty background). Pool-center matches must not commit a synth
    # that sits on a child — Case B empty-scan handles that.
    if container_hub:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(synth[0]), int(synth[1]), point_probe_fn=point_probe_fn
        )
        _record_probe("synth", int(synth[0]), int(synth[1]), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            committed = _commit_geometry_efp_hit(
                pool_det=None,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(synth[0]), int(synth[1])),
                recorded_name=rn,
                recorded_value=rv,
                via="synth",
                empty_container_xy=empty_xy,
                container_hub=True,
            )
            if committed[2] != "miss" and _parents_ok_for_commit(committed):
                return committed
        probe_dump = "\n".join(probed) if probed else "(no probes)"
        _log_info(
            "move_mouse landmark_geometry_efp_miss "
            f"pool=0 synth=[{int(synth[0])},{int(synth[1])}] "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"container_hub=1 probes={len(probed)}\n{probe_dump}"
        )
        return None, None, "miss"

    if prefer_synth_first:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(synth[0]), int(synth[1]), point_probe_fn=point_probe_fn
        )
        _record_probe("synth", int(synth[0]), int(synth[1]), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            # Prefer snapping to a pool det that also matches (FindAll channel
            # box) instead of returning a bare synth point — then snap that
            # match to the live EFP leaf bbox when available.
            candidates = _order_geometry_efp_candidates(pool, synth, geom_det)
            for det in candidates:
                det_name, det_value, det_bbox = _probe_efp_leaf_at(
                    int(det.cx), int(det.cy), point_probe_fn=point_probe_fn
                )
                if _efp_name_value_matches(det_name, det_value, rn, rv):
                    committed = _commit_geometry_efp_hit(
                        pool_det=det,
                        leaf_bbox=det_bbox,
                        live_name=det_name,
                        live_value=det_value,
                        probe_xy=(int(det.cx), int(det.cy)),
                        recorded_name=rn,
                        recorded_value=rv,
                        via="pool_after_synth",
                    )
                    if committed[2] != "miss" and _parents_ok_for_commit(
                        committed
                    ):
                        return committed
            committed = _commit_geometry_efp_hit(
                pool_det=None,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(synth[0]), int(synth[1])),
                recorded_name=rn,
                recorded_value=rv,
                via="synth",
            )
            if committed[2] != "miss" and _parents_ok_for_commit(committed):
                return committed

    candidates = _order_geometry_efp_candidates(pool, synth, geom_det)
    for det in candidates:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(det.cx), int(det.cy), point_probe_fn=point_probe_fn
        )
        _record_probe("pool", int(det.cx), int(det.cy), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            committed = _commit_geometry_efp_hit(
                pool_det=det,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(det.cx), int(det.cy)),
                recorded_name=rn,
                recorded_value=rv,
                via="pool",
            )
            if committed[2] != "miss" and _parents_ok_for_commit(committed):
                return committed

    # Synth last: pool-first constellation contract (also when pool was empty).
    if geom_det is None:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(synth[0]), int(synth[1]), point_probe_fn=point_probe_fn
        )
        _record_probe("synth", int(synth[0]), int(synth[1]), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            committed = _commit_geometry_efp_hit(
                pool_det=None,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(synth[0]), int(synth[1])),
                recorded_name=rn,
                recorded_value=rv,
                via="synth",
            )
            if committed[2] != "miss" and _parents_ok_for_commit(committed):
                return committed

    probe_dump = "\n".join(probed) if probed else "(no probes)"
    _log_info(
        "move_mouse landmark_geometry_efp_miss "
        f"pool={len(candidates)} synth=[{int(synth[0])},{int(synth[1])}] "
        f"recorded_name={rn!r} recorded_value={rv!r} "
        f"probes={len(probed)}\n{probe_dump}"
    )
    return None, None, "miss"


_FINDALL_EFP_POOL_K = 20
_FINDALL_EFP_MIN_RADIUS_PX = 200.0


def _recorded_geometry_scale(landmark_geometry: dict[str, Any] | None) -> float | None:
    """Recorded constellation scale for FindAll-near-synth radius, if present."""
    if not isinstance(landmark_geometry, dict):
        return None
    try:
        scale = float(landmark_geometry.get("scale") or 0.0)
    except (TypeError, ValueError):
        return None
    return scale if scale > 0.0 else None


def _distance_synth_to_det_bbox(
    synth: tuple[int, int],
    det: UiDetection,
) -> float:
    """Distance from synth to detection bbox; 0 when synth lies inside the box."""
    sx, sy = int(synth[0]), int(synth[1])
    try:
        x, y, w, h = (int(v) for v in det.bbox)
    except (TypeError, ValueError):
        return math.hypot(float(sx - int(det.cx)), float(sy - int(det.cy)))
    if w > 0 and h > 0 and point_in_rect_xywh(sx, sy, (x, y, w, h)):
        return 0.0
    # Nearest point on the closed rectangle.
    right = x + max(w, 0)
    bottom = y + max(h, 0)
    nx = min(max(sx, x), right)
    ny = min(max(sy, y), bottom)
    return math.hypot(float(sx - nx), float(sy - ny))


def _filter_yolo_for_near_synth_pool(
    detections: list[UiDetection],
    *,
    preferred_yolo_class: int | None,
) -> list[UiDetection]:
    """Keep FindAll/UIA; hard-filter YOLO to ``preferred_yolo_class`` when set.

    When the hub wrapper is ``…文字`` / ``…圖示``, only matching YOLO geometry
    enters the near-synth EFP pool so a nearer sibling icon cannot beat the
    text leaf (same live EFP Name). Ambiguous hubs pass ``None`` and keep both.
    """
    if preferred_yolo_class is None:
        return list(detections)
    wanted = int(preferred_yolo_class)
    out: list[UiDetection] = []
    for det in detections:
        if str(det.source or "").strip() == "yolo" and int(det.class_id) != wanted:
            continue
        out.append(det)
    return out


def _detections_frame_xywh(
    detections: list[UiDetection],
) -> tuple[int, int, int, int] | None:
    """Axis-aligned union of detection bboxes; ``None`` when none are usable."""
    min_x: int | None = None
    min_y: int | None = None
    max_r: int | None = None
    max_b: int | None = None
    for det in detections:
        try:
            x, y, w, h = (int(v) for v in det.bbox)
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        right = x + w
        bottom = y + h
        min_x = x if min_x is None else min(min_x, x)
        min_y = y if min_y is None else min(min_y, y)
        max_r = right if max_r is None else max(max_r, right)
        max_b = bottom if max_b is None else max(max_b, bottom)
    if min_x is None or min_y is None or max_r is None or max_b is None:
        return None
    return (min_x, min_y, max_r - min_x, max_b - min_y)


def _det_swallows_sibling_centers(
    det: UiDetection,
    detections: list[UiDetection],
) -> bool:
    """True when ``det`` contains at least half of the other detection centers.

    Fullscreen overlays (NVIDIA GeForce Overlay) swallow desktop icons; a
    normal left-nav pane usually leaves toolbar siblings outside.
    """
    others = [other for other in detections if other is not det]
    if not others:
        return False
    try:
        bbox = tuple(int(v) for v in det.bbox)
    except (TypeError, ValueError):
        return False
    if len(bbox) != 4:
        return False
    contained = 0
    for other in others:
        try:
            cx, cy = int(other.cx), int(other.cy)
        except (TypeError, ValueError):
            continue
        if point_in_rect_xywh(cx, cy, bbox):
            contained += 1
    return contained * 2 >= len(others)


def _findall_pool_near_synth(
    detections: list[UiDetection],
    synth: tuple[int, int],
    *,
    scale: float | None = None,
    k: int = _FINDALL_EFP_POOL_K,
) -> list[UiDetection]:
    """Nearest UIA+YOLO items to the constellation point (budgeted).

    Ranks by distance from ``synth`` to each detection bbox (0 if contained).
    Keeps both FindAll UIA and YOLO sources. Drops boxes farther than
    ``max(2*scale, 200)`` when scale is known, then keeps the nearest ``k``.
    Full-frame overlays that swallow sibling centers (NVIDIA GeForce Overlay)
    are dropped so they cannot win at ``dist=0``.
    """
    from src.recorder.uia_probe import is_oversized_uia_rect

    radius: float | None = None
    if scale is not None and scale > 0.0:
        radius = max(2.0 * float(scale), _FINDALL_EFP_MIN_RADIUS_PX)

    frame = _detections_frame_xywh(detections)
    scored: list[tuple[float, UiDetection]] = []
    for det in detections:
        if frame is not None:
            try:
                bbox = tuple(int(v) for v in det.bbox)
            except (TypeError, ValueError):
                bbox = ()
            if (
                len(bbox) == 4
                and is_oversized_uia_rect(bbox, frame)
                and _det_swallows_sibling_centers(det, detections)
            ):
                continue
        dist = _distance_synth_to_det_bbox(synth, det)
        if radius is not None and dist > radius:
            continue
        scored.append((dist, det))
    scored.sort(key=lambda item: item[0])
    return [det for _dist, det in scored[: max(0, int(k))]]


def _synth_detection_at_point(
    point: tuple[int, int],
    *,
    text: str | None = None,
) -> UiDetection:
    """Minimal UIA-shaped detection centered on a constellation/EFP synth hit."""
    x, y = int(point[0]), int(point[1])
    return _detection_from_bbox(
        (x - 5, y - 5, 10, 10),
        YOLO_CLASS_TEXT,
        text=text,
        source="uia",
    )


def _filter_uia_anchor_by_name_then_value(
    detections: list[UiDetection],
    anchor: str,
    *,
    recorded_anchor: bool = False,
) -> list[UiDetection]:
    """Match UIA anchors by Name first; use Value only to break ties.

    Recording may store ``Name|Value`` while live FindAll often exposes Name
    alone (transient tree-item Values). Table cells share a column Name and
    need Value to pick the row. A unique Name hit whose live Value disagrees
    with the query Value is rejected (header vs cell guardrail). Unique Name
    with empty live Value still accepts a query that carries a Value.
    """
    from src.recorder.uia_probe import split_uia_name_value_label

    normalize = (
        _normalize_recorded_anchor_label
        if recorded_anchor
        else _normalize_similarity_label
    )
    query_n = normalize(anchor or "")
    if not query_n:
        return []
    name_q, value_q = split_uia_name_value_label(query_n)
    if not name_q:
        return []

    name_matches: list[tuple[UiDetection, str]] = []
    seen: set[int] = set()
    for det in detections:
        det_id = id(det)
        if det_id in seen:
            continue
        for label in _detection_match_labels(det):
            label_n = normalize(label)
            if not label_n:
                continue
            name_d, value_d = split_uia_name_value_label(label_n)
            if name_d == name_q:
                name_matches.append((det, value_d))
                seen.add(det_id)
                break

    if not name_matches:
        _log_info(
            "move_mouse uia name_then_value "
            f"name_matches=0 value_matches=0 name={name_q!r} value_q={value_q!r}"
        )
        return []

    def _values_agree(value_d: str, value_query: str) -> bool:
        """Exact Value match, or trailing AutomationId token agreement.

        Recorded EFP labels may be ``Name|Textbox|txt_Fax`` while FindAll
        composes ``Name|txt_Fax``. Empty live Value still accepts a query Value.
        """
        if not value_query:
            return True
        if not value_d:
            return True
        if value_d == value_query:
            return True
        from src.recorder.uia_probe import uia_value_matches

        if uia_value_matches(value_query, value_d):
            return True
        query_tail = value_query.split("|")[-1].strip()
        det_tail = value_d.split("|")[-1].strip()
        if query_tail and det_tail and query_tail == det_tail:
            return True
        if query_tail and (
            value_d == query_tail or value_d.endswith("|" + query_tail)
        ):
            return True
        return False

    if len(name_matches) == 1:
        det, value_d = name_matches[0]
        if value_q and value_d and not _values_agree(value_d, value_q):
            _log_info(
                "move_mouse uia name_then_value "
                f"name_matches=1 value_disagree name={name_q!r} "
                f"value_q={value_q!r} det_value={value_d!r}"
            )
            return []
        _log_info(
            "move_mouse uia name_then_value "
            f"name_matches=1 value_matches=1 name={name_q!r} "
            f"value_q={value_q!r} det_value={value_d!r}"
        )
        return [det]

    if not value_q:
        _log_info(
            "move_mouse uia name_then_value "
            f"name_matches={len(name_matches)} value_matches=0 "
            f"name={name_q!r} value_q='' (no tiebreak)"
        )
        return [det for det, _value_d in name_matches]

    value_matches = [
        det for det, value_d in name_matches if _values_agree(value_d, value_q)
    ]
    _log_info(
        "move_mouse uia name_then_value "
        f"name_matches={len(name_matches)} value_matches={len(value_matches)} "
        f"name={name_q!r} value_q={value_q!r}"
    )
    return value_matches


def _log_move_mouse_detections(label: str, detections: list[UiDetection]) -> None:
    """Dump candidate geometries for run.log debugging (empty → still note count)."""
    if not detections:
        _log_info(f"move_mouse {label}: (none)")
        return
    _log_info(
        f"move_mouse {label} ({len(detections)}):\n"
        + _format_ui_candidates_text(detections, include_geometry=True)
    )


def _uia_snapshot_class_counts(detections: list[UiDetection]) -> str:
    """Compact ``input=N text=M …`` summary for a UIA FindAll snapshot."""
    counts: dict[str, int] = {}
    for det in detections:
        key = str(det.class_name or "unknown")
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return "empty"
    return " ".join(f"{name}={counts[name]}" for name in sorted(counts))


def _try_uia_first_unique_select(
    detections: list[UiDetection],
    *,
    anchor: str,
    nearby_hints: list[NearbyHint],
    nearby_labels: list[str],
    nearby_phrases: list[str],
    filter_by_control_type: bool = False,
    control_type_token: str | None = None,
    recorded_anchor: bool = False,
    landmark_geometry: dict[str, Any] | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    recorded_efp_control_type: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    point_probe_fn: Any | None = None,
    parents_probe_fn: Any | None = None,
    data_item_lookup_fn: Any | None = None,
    efp_path_lookup_fn: Any | None = None,
) -> tuple[UiDetection | None, str]:
    """UIA-first commit for ``hub_source=uia_efp`` (ancestor-path format).

    Order:
    1. Unique ancestor-scoped Name lookup via ``efp_path_lookup_fn``
       (``find_uia_leaf_by_efp_path``) → ``efp_path_hit`` for non-container
       leaf hubs. Child-hosting containers skip this center-click.
    2. Constellation-EFP (geometry + live EFP verify) when
       :func:`_should_run_constellation_efp`; on hit, require
       ``parents_chains_agree`` with the recorded ancestor chain.
    3. Excel ``data_item`` Name lookup (thin special case).
    4. Soft miss → caller falls through to YOLO+OCR.

    ``nearby_*`` / ``filter_by_control_type`` / ``recorded_anchor`` remain for
    call-site compatibility; Name shortlist / FindAll recovery is gone.
    """
    del nearby_hints, nearby_labels, nearby_phrases
    del filter_by_control_type, recorded_anchor

    from src.recorder.uia_probe import (
        _normalize_parents_chain,
        control_type_id_from_token,
        is_child_hosting_container_control_type,
        split_uia_name_value_label,
        uia_label_combine_name_value,
    )

    token = (control_type_token or "").strip().lower()
    container_hub = is_child_hosting_container_control_type(token)
    parents = _normalize_parents_chain(recorded_efp_parents)
    efp_identity = _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    run_uia_efp = (
        _normalize_hub_source(hub_source) == "uia_efp" or efp_identity
    )

    def _parents_agree_at(cx: int, cy: int) -> bool:
        return _parents_agree_at_point(
            int(cx),
            int(cy),
            parents,
            parents_probe_fn=parents_probe_fn,
            log_prefix="move_mouse uia_first",
        )

    def _commit_with_parents(
        det: UiDetection, reason: str
    ) -> tuple[UiDetection | None, str]:
        if _parents_agree_at(int(det.cx), int(det.cy)):
            return det, reason
        return None, "parents_chain_miss"

    def _data_item_target_name() -> str:
        name = str(recorded_efp_name or "").strip()
        if name:
            return name
        return str(split_uia_name_value_label(anchor)[0] or "").strip()

    def _try_data_item_name_lookup() -> tuple[UiDetection | None, str | None]:
        if token != "data_item" or data_item_lookup_fn is None:
            return None, None
        target_name = _data_item_target_name()
        if not target_name:
            return None, None
        target_value = str(recorded_efp_value or "").strip()
        try:
            hit = data_item_lookup_fn(target_name, target_value)
        except TypeError:
            try:
                hit = data_item_lookup_fn(target_name)
            except Exception as exc:
                _log_info(
                    "move_mouse uia_first data_item_name_lookup error "
                    f"name={target_name!r} value={target_value!r} err={exc!r}"
                )
                return None, None
        except Exception as exc:
            _log_info(
                "move_mouse uia_first data_item_name_lookup error "
                f"name={target_name!r} value={target_value!r} err={exc!r}"
            )
            return None, None
        if hit is None:
            _log_info(
                "move_mouse uia_first data_item_name_miss "
                f"name={target_name!r} value={target_value!r}"
            )
            return None, None
        bbox, live_name, live_value = hit
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            return None, None
        try:
            sx, sy, sw, sh = (int(v) for v in bbox[:4])
        except (TypeError, ValueError):
            return None, None
        if sw <= 0 or sh <= 0:
            return None, None
        live_name_s = str(live_name or "").strip()
        live_value_s = str(live_value or "").strip()
        if not _efp_name_value_matches(
            live_name_s,
            live_value_s,
            target_name,
            target_value,
        ):
            _log_info(
                "move_mouse uia_first data_item_name_value_mismatch "
                f"name={target_name!r} value={target_value!r} "
                f"live_name={live_name_s!r} live_value={live_value_s!r}"
            )
            return None, None
        label = (
            uia_label_combine_name_value(live_name_s, live_value_s)
            or live_name_s
            or target_name
        )
        det = _detection_from_bbox(
            (sx, sy, sw, sh),
            YOLO_CLASS_TEXT,
            text=label,
            source="uia",
            uia_control_type="data_item",
        )
        if not _parents_agree_at(int(det.cx), int(det.cy)):
            return None, None
        _log_info(
            "move_mouse uia_first uia_data_item_name_hit "
            f"center=[{det.cx},{det.cy}] name={live_name_s!r} "
            f"value={live_value_s!r}"
        )
        return det, "uia_data_item_name_hit"

    def _efp_path_raw_hit() -> tuple[Any, str, str] | None:
        """Ancestor-scoped path lookup payload, or ``None``.

        Returns ``(hit_tuple, raw_name, raw_value)`` where ``hit_tuple[0]`` is
        the screen bbox xywh. Shared by center-click ``efp_path_hit`` and
        container empty-background bbox resolve (no center commit).
        """
        if efp_path_lookup_fn is None:
            return None
        raw_name = str(recorded_efp_name or "").strip()
        if not raw_name:
            raw_name = str(split_uia_name_value_label(anchor)[0] or "").strip()
        if not raw_name:
            return None
        raw_value = str(recorded_efp_value or "").strip()
        efp_ct_token = str(recorded_efp_control_type or "").strip().lower()
        type_id = control_type_id_from_token(efp_ct_token or token)
        lookup_parents = parents
        if token == "scrollbar" and parents:
            from src.recorder.uia_probe import _efp_parent_signature_is_scrollbar

            if _efp_parent_signature_is_scrollbar(parents[0]):
                # The recorded chain starts at the ScrollBar itself (the target).
                # As an ancestor scope it would make the descendant FindAll look
                # *inside* the ScrollBar and never find it, so scope by its
                # real ancestors only.
                lookup_parents = list(parents[1:])
        try:
            hit = efp_path_lookup_fn(raw_name, raw_value, type_id, lookup_parents)
        except TypeError:
            try:
                hit = efp_path_lookup_fn(raw_name, raw_value, type_id)
            except Exception as exc:
                _log_info(
                    "move_mouse uia_first efp_path_lookup error "
                    f"name={raw_name!r} value={raw_value!r} err={exc!r}"
                )
                return None
        except Exception as exc:
            _log_info(
                "move_mouse uia_first efp_path_lookup error "
                f"name={raw_name!r} value={raw_value!r} err={exc!r}"
            )
            return None
        if hit is None:
            _log_info(
                "move_mouse uia_first efp_path_miss "
                f"name={raw_name!r} value={raw_value!r} "
                f"parents={len(parents)}"
            )
            return None
        if not (
            isinstance(hit, tuple)
            and len(hit) >= 3
            and isinstance(hit[0], (list, tuple))
            and len(hit[0]) == 4
        ):
            return None
        return hit, raw_name, raw_value

    def _resolve_efp_path_bbox() -> tuple[int, int, int, int] | None:
        """Container bbox via efp_path — geometry only, no center click."""
        packed = _efp_path_raw_hit()
        if packed is None:
            return None
        hit, _raw_name, _raw_value = packed
        try:
            sx, sy, sw, sh = (int(v) for v in hit[0][:4])
        except (TypeError, ValueError):
            return None
        if sw <= 0 or sh <= 0:
            return None
        return (sx, sy, sw, sh)

    def _try_efp_path_lookup() -> tuple[UiDetection | None, str | None]:
        packed = _efp_path_raw_hit()
        if packed is None:
            return None, None
        hit, raw_name, _raw_value = packed
        try:
            sx, sy, sw, sh = (int(v) for v in hit[0][:4])
        except (TypeError, ValueError):
            return None, None
        if sw <= 0 or sh <= 0:
            return None, None
        live_name = str(hit[1] or "").strip()
        live_value = str(hit[2] or "").strip() if len(hit) > 2 else ""
        live_ct = (
            str(hit[3] or "").strip() if len(hit) > 3 else ""
        ) or None
        label = (
            uia_label_combine_name_value(live_name, live_value).strip()
            or live_name
            or raw_name
        )
        det = _detection_from_bbox(
            (sx, sy, sw, sh),
            YOLO_CLASS_SCROLLBAR if token == "scrollbar" else YOLO_CLASS_TEXT,
            text=label,
            source="uia_efp",
            uia_control_type=live_ct or token or None,
        )
        _log_info(
            "move_mouse uia_first efp_path_hit "
            f"center=[{det.cx},{det.cy}] name={live_name!r} "
            f"value={live_value!r} parents={len(parents)}"
        )
        return det, "efp_path_hit"

    if not run_uia_efp:
        if not detections:
            return None, "no_detections"
        return None, "no_efp_identity"

    # Inputs/scrollbars only — full UIA text dumps are too large for every step.
    _log_move_mouse_detections(
        "uia_first inputs",
        [
            det
            for det in detections
            if det.class_id in (YOLO_CLASS_INPUT, YOLO_CLASS_SCROLLBAR)
            or det.class_name in ("input", "scrollbar")
        ],
    )

    # Unique efp_path first for leaf hubs (exactly-one Name match under ancestor
    # scope). Skip center-click for child-hosting containers — those still need
    # constellation empty-background / YOLO twin, not a container center.
    path_attempted = False
    if not container_hub and efp_path_lookup_fn is not None:
        path_attempted = True
        path_det, path_reason = _try_efp_path_lookup()
        if path_det is not None and path_reason is not None:
            return path_det, path_reason

    constellation_ran = False
    if _should_run_constellation_efp(
        hub_source=hub_source,
        landmark_geometry=landmark_geometry,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        anchor=anchor,
    ):
        constellation_ran = True
        geom_hit = _resolve_with_landmark_geometry(
            detections,
            landmark_geometry,
            anchor=anchor,
            nearby_hints=[],
            synth_only=True,
        )
        if geom_hit is None:
            name_det, name_reason = _try_data_item_name_lookup()
            if name_det is not None and name_reason is not None:
                return name_det, name_reason
            _log_info(
                "move_mouse uia_first landmark_geom_unavailable; "
                "continue efp_path"
            )
            constellation_ran = False
        else:
            _geom_det, geom_point, _geom_method = geom_hit
            scale = _recorded_geometry_scale(landmark_geometry)
            preferred_yolo = _preferred_yolo_class_for_near_synth(
                anchor, control_type_token
            )
            pool_detections = _filter_yolo_for_near_synth_pool(
                detections, preferred_yolo_class=preferred_yolo
            )
            pool = _findall_pool_near_synth(
                pool_detections, geom_point, scale=scale, k=_FINDALL_EFP_POOL_K
            )
            yolo_class_note = ""
            if preferred_yolo is not None:
                yolo_class_note = (
                    " yolo_class="
                    f"{YOLO_CLASS_NAMES.get(preferred_yolo, preferred_yolo)!r}"
                )
            _log_info(
                "move_mouse uia_first constellation_near_synth "
                f"pool={len(pool)} k={_FINDALL_EFP_POOL_K} "
                f"synth=[{int(geom_point[0])},{int(geom_point[1])}] "
                f"scale={scale!r}{yolo_class_note}"
            )
            _log_move_mouse_detections("uia_first constellation_near_synth", pool)
            efp_det, efp_point, efp_reason = _verify_geometry_candidates_with_efp(
                pool,
                synth=geom_point,
                geom_det=None,
                recorded_name=str(recorded_efp_name or ""),
                recorded_value=str(recorded_efp_value or ""),
                point_probe_fn=point_probe_fn,
                prefer_synth_first=False,
                control_type_token=control_type_token,
                recorded_efp_parents=recorded_efp_parents,
                parents_probe_fn=parents_probe_fn,
            )
            if efp_reason == "hit" and efp_det is not None:
                committed, commit_reason = _commit_with_parents(
                    efp_det, "landmark_efp_hit"
                )
                if committed is not None:
                    _log_info(
                        "move_mouse uia_first landmark_efp_hit "
                        f"center=[{committed.cx},{committed.cy}] "
                        f"text={committed.text!r}"
                    )
                    return committed, commit_reason
            elif efp_reason == "synth_hit" and efp_point is not None:
                synth_det = _synth_detection_at_point(
                    efp_point, text=str(recorded_efp_name or "").strip() or None
                )
                committed, commit_reason = _commit_with_parents(
                    synth_det, "landmark_efp_synth_hit"
                )
                if committed is not None:
                    _log_info(
                        "move_mouse uia_first landmark_efp_synth_hit "
                        f"point=[{efp_point[0]},{efp_point[1]}]"
                    )
                    return committed, commit_reason
            if container_hub:
                # Synth sits on a child / non-hub: resolve container bbox via
                # efp_path (bbox only), scan for empty host background, then
                # soft-miss to YOLO twin — never center-click the container.
                path_bbox = _resolve_efp_path_bbox()
                empty_pt: tuple[int, int] | None = None
                if path_bbox is not None and point_in_rect_xywh(
                    int(geom_point[0]), int(geom_point[1]), path_bbox
                ):
                    empty_pt = _scan_container_empty_point(
                        geom_point,
                        path_bbox,
                        str(recorded_efp_name or ""),
                        str(recorded_efp_value or ""),
                        point_probe_fn=point_probe_fn,
                    )
                if empty_pt is not None:
                    empty_det = _synth_detection_at_point(
                        empty_pt,
                        text=str(recorded_efp_name or "").strip() or None,
                    )
                    committed, commit_reason = _commit_with_parents(
                        empty_det, "landmark_efp_synth_hit"
                    )
                    if committed is not None:
                        _log_info(
                            "move_mouse uia_first landmark_container_empty_synth "
                            f"point=[{empty_pt[0]},{empty_pt[1]}] "
                            f"container={list(path_bbox)!r}"
                        )
                        return committed, commit_reason
                _log_info(
                    "move_mouse uia_first landmark_efp_miss "
                    f"container_hub pool={len(pool)}; skip efp_path → YOLO twin"
                )
                return None, "landmark_efp_miss"
            if token == "data_item":
                name_det, name_reason = _try_data_item_name_lookup()
                if name_det is not None and name_reason is not None:
                    return name_det, name_reason
                neighbor = _scan_efp_neighbors_for_name(
                    geom_point,
                    str(recorded_efp_name or ""),
                    str(recorded_efp_value or ""),
                    point_probe_fn=point_probe_fn,
                )
                if neighbor is not None:
                    neighbor_det = _synth_detection_at_point(
                        neighbor,
                        text=str(recorded_efp_name or "").strip() or None,
                    )
                    committed, commit_reason = _commit_with_parents(
                        neighbor_det, "landmark_efp_neighbor_hit"
                    )
                    if committed is not None:
                        _log_info(
                            "move_mouse uia_first landmark_efp_neighbor_hit "
                            f"point=[{neighbor[0]},{neighbor[1]}]"
                        )
                        return committed, commit_reason
            hub_note = (
                "soft_input_hub "
                if _hub_is_input_or_scrollbar(
                    anchor=anchor,
                    control_type_token=control_type_token,
                )
                else ""
            )
            if path_attempted:
                _log_info(
                    "move_mouse uia_first landmark_efp_miss "
                    f"{hub_note}pool={len(pool)}; "
                    "efp_path already missed"
                )
            else:
                _log_info(
                    "move_mouse uia_first landmark_efp_miss "
                    f"{hub_note}pool={len(pool)}; continue efp_path"
                )

    if not constellation_ran and token == "data_item":
        name_det, name_reason = _try_data_item_name_lookup()
        if name_det is not None and name_reason is not None:
            return name_det, name_reason

    # Case C / non-container: efp_path center remains available when no
    # landmark geometry ran, or constellation soft-missed a leaf hub.
    # Skip when path-first already attempted (unique miss → constellation).
    if not path_attempted:
        path_det, path_reason = _try_efp_path_lookup()
        if path_det is not None and path_reason is not None:
            return path_det, path_reason

    if token == "data_item":
        name_det, name_reason = _try_data_item_name_lookup()
        if name_det is not None and name_reason is not None:
            return name_det, name_reason

    if constellation_ran:
        return None, "landmark_efp_miss"
    return None, "efp_path_miss"

def _yolo_subtargets_inside_uia(
    uia_det: UiDetection,
    detections: list[UiDetection],
    anchor: str,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """YOLO/OCR dets whose centers lie in ``uia_det`` and match ``anchor``.

    Used after a UIA-first hit on a repaired step: UIA picks the row/item, then
    YOLO picks the expand glyph vs label text inside that box. UIA-sourced dets
    are ignored so the sub-target stays a vision detection.
    """
    query = (anchor or "").strip()
    if not query:
        return []
    uia_box = tuple(int(v) for v in uia_det.bbox)
    allowed = (
        frozenset(int(v) for v in ocr_class_ids)
        if ocr_class_ids is not None
        else None
    )
    matched: list[UiDetection] = []
    for det in detections:
        if str(det.source or "").strip() == "uia":
            continue
        if allowed is not None and int(det.class_id) not in allowed:
            continue
        if not point_in_rect_xywh(det.cx, det.cy, uia_box):
            continue
        if _detection_similarity_to_query(det, query) < threshold:
            continue
        matched.append(det)
    # Prefer exact label matches when present so dense lookalike grids
    # (e.g. HH:MM rows inside a Data Area hub) collapse to a unique twin.
    exact = [
        det
        for det in matched
        if _detection_exact_match_to_query(det, query)
    ]
    return exact or matched


def _pending_yolo_detections(
    pendings: list[_MouseOcrPending],
    *,
    class_ids: frozenset[int] | set[int] | None = None,
) -> list[UiDetection]:
    """Unlabeled YOLO dets from deferred pending ``ocr_boxes`` (no OCR).

    Maps image-local boxes to screen space via ``coord_offset``. Does not mutate
    or finish pendings — OCR remains deferred for soft-miss / subtarget.
    """
    wanted = (
        frozenset(int(v) for v in class_ids)
        if class_ids is not None
        else frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    )
    out: list[UiDetection] = []
    for pending in pendings:
        left, top = pending.coord_offset
        for bbox, cls_id in zip(
            pending.ocr_boxes, pending.ocr_class_id_list, strict=True
        ):
            cid = int(cls_id)
            if cid not in wanted:
                continue
            x, y, w, h = (int(v) for v in bbox)
            screen_bbox = (x + left, y + top, w, h)
            out.append(
                _detection_from_bbox(screen_bbox, cid, source="yolo")
            )
    return out


def _constellation_yolo_dets_from_deferred_timing(
    timing: dict[str, Any] | None,
) -> list[UiDetection]:
    """Hydrate constellation YOLO TEXT/ELEMENT geometry from deferred pending."""
    if not isinstance(timing, dict):
        return []
    raw = timing.get("_ocr_pending")
    if raw is None:
        raw = timing.get("ocr_pending")
    if not isinstance(raw, list) or not raw:
        return []
    pendings = [p for p in raw if isinstance(p, _MouseOcrPending)]
    return _pending_yolo_detections(
        pendings,
        class_ids=frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}),
    )


def _pending_yolo_boxes_inside_uia(
    uia_det: UiDetection,
    pendings: list[_MouseOcrPending],
    class_id: int,
) -> list[UiDetection]:
    """Unlabeled YOLO boxes of ``class_id`` whose centers lie in ``uia_det``.

    Reads deferred ``_MouseOcrPending.ocr_boxes`` (image-local) and maps them to
    screen space via ``coord_offset``, matching ``_finish_deferred_ocr_pendings``.
    """
    uia_box = tuple(int(v) for v in uia_det.bbox)
    wanted = int(class_id)
    matched: list[UiDetection] = []
    for det in _pending_yolo_detections(
        pendings, class_ids=frozenset({wanted})
    ):
        if not point_in_rect_xywh(det.cx, det.cy, uia_box):
            continue
        matched.append(det)
    return matched


def _uia_yolo_subtarget_preferred_class(anchor: str) -> int | None:
    """YOLO class for unique in-box OCR skip, from the fallback hub wrapper.

    Nearby landmarks may force a TEXT+ELEMENT OCR plan, but the click target is
    still ``…文字`` or ``…圖示``. One in-box box of that class can skip OCR;
    multiple need OCR to match the anchor. Ambiguous anchors return ``None``.
    """
    phrase = (anchor or "").strip()
    if not phrase:
        return None
    if "文字" in phrase or "超連結" in phrase:
        return YOLO_CLASS_TEXT
    if "圖示" in phrase or "元素" in phrase:
        return YOLO_CLASS_ELEMENT
    return None


def _preferred_yolo_class_for_near_synth(
    anchor: str,
    control_type_token: str | None = None,
) -> int | None:
    """Preferred YOLO class for near-synth filtering.

    Structured replay passes bare ``match_anchor`` (e.g. ``圖片``) plus
    ``control_type_token`` (``text``). Rebuild the hub wrapper when needed so
    preferred class is TEXT/ELEMENT, not ``None``.
    """
    preferred = _uia_yolo_subtarget_preferred_class(anchor)
    if preferred is not None:
        return preferred
    hub = hub_phrase_from_match_fields(anchor, control_type_token)
    preferred = _uia_yolo_subtarget_preferred_class(hub)
    if preferred is not None:
        return preferred
    token = (control_type_token or "").strip().lower()
    if token in ("text", "hyperlink"):
        return YOLO_CLASS_TEXT
    if token in ("icon", "element"):
        return YOLO_CLASS_ELEMENT
    return None


def _debug_yolo_boxes_inside_uia(
    uia_det: UiDetection,
    vision_timing: dict[str, Any],
    class_id: int,
) -> list[UiDetection]:
    """Unlabeled YOLO boxes from ``debug_layers`` whose centers lie in ``uia_det``.

    Fallback when deferred ``_ocr_pending`` was lost after the YOLO pass but the
    sidecar layers still list text/element boxes (image-local, monitor origin).
    """
    wanted_name = (
        "text"
        if int(class_id) == YOLO_CLASS_TEXT
        else "element"
        if int(class_id) == YOLO_CLASS_ELEMENT
        else None
    )
    if wanted_name is None:
        return []
    uia_box = tuple(int(v) for v in uia_det.bbox)
    layer_groups: list[tuple[tuple[int, int], Any]] = []
    by_monitor = vision_timing.get("debug_layers_by_monitor")
    if isinstance(by_monitor, dict) and by_monitor:
        for monitor_index, layers in by_monitor.items():
            try:
                mon = int(monitor_index)
            except (TypeError, ValueError):
                continue
            left, top = active_monitor_offset(mon)
            layer_groups.append(((left, top), layers))
    else:
        layer_groups.append(((0, 0), vision_timing.get("debug_layers")))
    matched: list[UiDetection] = []
    for (left, top), layers in layer_groups:
        if not isinstance(layers, dict):
            continue
        yolo_boxes = layers.get("yolo")
        if not isinstance(yolo_boxes, list):
            continue
        for item in yolo_boxes:
            if not isinstance(item, dict):
                continue
            if str(item.get("class_name") or "").strip() != wanted_name:
                continue
            raw = item.get("bbox")
            if not (isinstance(raw, (list, tuple)) and len(raw) >= 4):
                continue
            x, y, w, h = (int(v) for v in raw[:4])
            screen_bbox = (x + left, y + top, w, h)
            cx = screen_bbox[0] + screen_bbox[2] // 2
            cy = screen_bbox[1] + screen_bbox[3] // 2
            if not point_in_rect_xywh(cx, cy, uia_box):
                continue
            matched.append(
                _detection_from_bbox(screen_bbox, int(class_id), source="yolo")
            )
    return matched


def _subtarget_yolo_boxes_in_hub(
    hub: UiDetection,
    pendings: list[_MouseOcrPending],
    vision_timing: dict[str, Any],
    class_ids: frozenset[int] | set[int],
) -> list[UiDetection]:
    """Unified in-hub YOLO pool: pending-first, then ``debug_layers`` fallback.

    Callers (unique-box skip, EFP pool, multi-box OCR) must use this so counting
    and finish decisions see the same set. Pending is OCR-capable; debug is
    geometry-only — force a real OCR finish when multi-box and pending is empty.
    """
    matched: list[UiDetection] = []
    seen: set[tuple[int, int, int, int]] = set()
    for class_id in class_ids:
        in_box = _pending_yolo_boxes_inside_uia(hub, pendings, int(class_id))
        if not in_box:
            in_box = _debug_yolo_boxes_inside_uia(
                hub, vision_timing, int(class_id)
            )
        for det in in_box:
            key = (
                int(det.bbox[0]),
                int(det.bbox[1]),
                int(det.bbox[2]),
                int(det.bbox[3]),
            )
            if key in seen:
                continue
            seen.add(key)
            matched.append(det)
    return matched


def _subtarget_should_force_ocr_finish(
    *,
    pending_count: int,
    in_hub_count: int,
    require_ocr_single_box: bool = False,
) -> bool:
    """True when in-hub boxes need OCR but deferred pending is missing."""
    min_boxes = 1 if require_ocr_single_box else 2
    return int(in_hub_count) >= min_boxes and int(pending_count) == 0


def _subtarget_must_ocr_before_efp_fallback(
    *,
    preferred_cls: int | None,
    unique_box: UiDetection | None,
    efp_fallback: UiDetection | None,
    pending_count: int,
    in_hub_count: int,
    ocr_already_finished: bool,
) -> bool:
    """True when twin OCR must run before committing an EFP ocr_miss fallback."""
    if ocr_already_finished:
        return False
    if unique_box is not None:
        return False
    if preferred_cls is None:
        return False
    if efp_fallback is None and int(in_hub_count) < 1:
        return False
    # Need labels whenever unique-box is impossible and we still have geometry
    # (or an EFP fallback that would otherwise win unlabeled).
    if int(pending_count) > 0:
        return False  # caller finishes deferred pendings instead
    return int(in_hub_count) >= 1 or efp_fallback is not None


def _unique_yolo_box_inside_uia(
    uia_det: UiDetection,
    pendings: list[_MouseOcrPending],
    vision_timing: dict[str, Any],
    class_id: int,
) -> UiDetection | None:
    """Return the sole in-box YOLO box of ``class_id``, or ``None``.

    Uses the unified in-hub pool (pending-first, ``debug_layers`` fallback).
    """
    in_box = _subtarget_yolo_boxes_in_hub(
        uia_det, pendings, vision_timing, frozenset({int(class_id)})
    )
    if len(in_box) == 1:
        return in_box[0]
    return None


def _yolo_boxes_inside_uia_for_classes(
    uia_det: UiDetection,
    pendings: list[_MouseOcrPending],
    vision_timing: dict[str, Any],
    class_ids: frozenset[int] | set[int],
) -> list[UiDetection]:
    """All unlabeled in-pane YOLO boxes for ``class_ids`` (unified pool)."""
    return _subtarget_yolo_boxes_in_hub(
        uia_det, pendings, vision_timing, class_ids
    )


def _extract_deferred_ocr_pendings(
    vision_timing: dict[str, Any],
) -> list[_MouseOcrPending]:
    """Pop deferred OCR pending list from a subtarget vision timing dict."""
    pending_raw = vision_timing.pop("_ocr_pending", None)
    if not (isinstance(pending_raw, list) and pending_raw):
        pending_raw = vision_timing.pop("ocr_pending", None)
    if isinstance(pending_raw, list) and pending_raw:
        return list(pending_raw)
    return []


async def _recapture_deferred_subtarget_yolo(
    *,
    click_window: dict[str, Any] | None,
    caption_roi_screen: tuple[int, int, int, int] | None,
    landmark_geometry: dict[str, Any] | None,
    yolo_conf_threshold: float,
    ocr_class_ids: frozenset[int] | set[int] | list[int] | None,
    note_capture: Any | None = None,
    yolo_roi_screen: tuple[int, int, int, int] | None = None,
    live_uia_scan: bool = True,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    list[UiDetection],
    dict[str, Any],
    list[_MouseOcrPending],
    float,
]:
    """Sleep, re-grab, and run deferred YOLO for empty in-hub paint lag."""
    await asyncio.sleep(float(EMPTY_IN_HUB_YOLO_SLEEP_S))
    monitor_indices, image_paths, captured, capture_s = await asyncio.to_thread(
        _grab_selected_monitors, click_window
    )
    if callable(note_capture):
        note_capture(captured)
    vision = await asyncio.to_thread(
        _finish_captured_mouse_candidates,
        monitor_indices,
        image_paths,
        captured,
        capture_s,
        yolo_conf_threshold,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=False,
        click_window=click_window,
        caption_roi_screen=caption_roi_screen,
        yolo_roi_screen=yolo_roi_screen,
        landmark_geometry=landmark_geometry,
        defer_ocr=True,
        **_live_uia_scan_kwargs(live_uia_scan),
    )
    (
        monitor_indices,
        image_paths,
        captured,
        yolo_detections,
        vision_timing,
    ) = vision
    if callable(note_capture):
        note_capture(captured)
    vision_timing["vision_path"] = "uia_yolo_subtarget"
    _notify_replay_vision_path("uia_yolo_subtarget")
    vision_timing["uia_first_hit"] = True
    deferred_pendings = _extract_deferred_ocr_pendings(vision_timing)
    return (
        monitor_indices,
        image_paths,
        captured,
        yolo_detections,
        vision_timing,
        deferred_pendings,
        float(capture_s),
    )


def _detections_from_uia_prefetched(
    uia_prefetched: tuple[
        list[tuple[int, int, int, int]] | None,
        list[tuple[int, int, int, int]] | None,
        list[tuple[tuple[int, int, int, int], str]],
    ]
    | None,
) -> list[UiDetection]:
    """Text, input, and scrollbar candidates from a snapshot. URL names are omitted."""
    if uia_prefetched is None:
        return []
    from src.recorder.uia_probe import (
        coerce_uia_input_xywh,
        is_usable_uia_landmark_label,
        unpack_uia_labeled,
    )

    inputs, scrollbars, labeled = uia_prefetched
    detections: list[UiDetection] = []
    for item in labeled or []:
        box, label, control_type = unpack_uia_labeled(item)
        text = str(label or "").strip()
        if not is_usable_uia_landmark_label(text):
            continue
        detections.append(
            _detection_from_bbox(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                YOLO_CLASS_TEXT,
                text=text,
                source="uia",
                uia_control_type=control_type or None,
            )
        )
    for item in inputs or []:
        box, label = coerce_uia_input_xywh(item)
        if box[2] <= 0 or box[3] <= 0:
            continue
        text = str(label or "").strip() or None
        if text is not None and not is_usable_uia_landmark_label(text):
            text = None
        detections.append(
            _detection_from_bbox(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                YOLO_CLASS_INPUT,
                text=text,
                source="uia",
            )
        )
    for box in scrollbars or []:
        detections.append(
            _detection_from_bbox(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                YOLO_CLASS_SCROLLBAR,
                source="uia",
            )
        )
    return detections


def _labeled_text_boxes(
    detections: list[UiDetection],
    *,
    source: str,
) -> list[tuple[tuple[int, int, int, int], str] | tuple[tuple[int, int, int, int], str, str]]:
    """Screen xywh and text for OCR or UIA text detections.

    UIA rows also carry ``uia_control_type`` when present so replay repair can
    rebuild hub suffixes (``按鈕``, ``清單項目``, …).
    """
    boxes: list[
        tuple[tuple[int, int, int, int], str]
        | tuple[tuple[int, int, int, int], str, str]
    ] = []
    for det in detections:
        text = str(det.text or "").strip()
        if not text or det.class_name != "text":
            continue
        det_source = str(det.source or "")
        if source == "uia" and det_source != "uia":
            continue
        if source == "ocr" and det_source == "uia":
            continue
        control_type = str(det.uia_control_type or "").strip()
        if source == "uia" and control_type:
            boxes.append((det.bbox, text, control_type))
        else:
            boxes.append((det.bbox, text))
    return boxes


def _labeled_ocr_confirm_boxes(
    detections: list[UiDetection],
) -> list[tuple[tuple[int, int, int, int], str]]:
    """Labels for UIA replay repair presence checks (text, icons, input/scrollbar)."""
    boxes: list[tuple[tuple[int, int, int, int], str]] = []
    for det in detections:
        class_name = str(det.class_name or "").strip()
        if class_name in _CLASS_MATCH_LABELS:
            class_label = _ANCHOR_SUFFIX_BY_CLASS.get(class_name, "").strip()
            if class_label:
                boxes.append((det.bbox, class_label))
        if str(det.source or "") == "uia":
            continue
        text = str(det.text or "").strip()
        if class_name == "text" and text and not _text_is_pua_only(text):
            boxes.append((det.bbox, text))
        for icon in det.icons or []:
            chinese_id = str(icon.get("chinese_id") or "").strip()
            if chinese_id:
                boxes.append((det.bbox, chinese_id))
    return boxes


def _uia_scrollbar_boxes(
    detections: list[UiDetection],
) -> list[tuple[int, int, int, int]]:
    """Screen xywh for live UIA scrollbar detections used by replay repair."""
    boxes: list[tuple[int, int, int, int]] = []
    for det in detections:
        if str(det.class_name or "").strip() != "scrollbar":
            continue
        if str(det.source or "") != "uia":
            continue
        x, y, w, h = (int(v) for v in det.bbox[:4])
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes


def _uia_input_boxes(
    detections: list[UiDetection],
) -> list[tuple[int, int, int, int]]:
    """Screen xywh for live UIA input detections used by replay repair."""
    boxes: list[tuple[int, int, int, int]] = []
    for det in detections:
        if str(det.class_name or "").strip() != "input":
            continue
        if str(det.source or "") != "uia":
            continue
        x, y, w, h = (int(v) for v in det.bbox[:4])
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes


def _live_uia_snapshot_for_click_window(
    click_window: dict[str, Any] | None,
) -> tuple[Any, dict[str, Any]] | None:
    """FindAll for a repair walk. Does not grab the desktop, so it can overlap OCR.

    The recorded hwnd is often stale on a later replay. ``find_matching_click_window``
    keeps it when it still belongs to that window, and otherwise matches process and title.
    """
    if not isinstance(click_window, dict):
        return None
    from src.recorder.uia_probe import snapshot_uia_screen
    from src.recorder.window_snapshot import find_matching_click_window

    live = find_matching_click_window(click_window)
    if live is None or not int(live.hwnd or 0):
        return None
    snapshot = snapshot_uia_screen(int(live.hwnd))
    if not isinstance(snapshot, dict):
        return None
    return live, snapshot


def _extra_monitor_index_for_click_window(
    click_window: dict[str, Any] | None,
    selected: list[int],
) -> int | None:
    """Return the live click_window home monitor when it is not already selected.

    Home monitor = contains window center, else largest overlap among physical
    monitors (``monitor_details`` indices ``>= 1``). Returns ``None`` when there
    is nothing to add (no payload, all-screens selected, no live match, or home
    already selected). Short-circuits before any ``mss`` call when possible.
    """
    if not isinstance(click_window, dict):
        return None
    selected_list = [int(i) for i in selected]
    if 0 in selected_list:
        return None
    from src.recorder.window_snapshot import find_matching_click_window

    live = find_matching_click_window(click_window)
    if live is None:
        return None
    left, top, w, h = live.screen_rect()
    if w <= 0 or h <= 0:
        return None
    cx, cy = left + w // 2, top + h // 2

    physical = [m for m in monitor_details() if int(m["index"]) >= 1]
    if not physical:
        return None
    home: int | None = None
    best_area = 0
    for m in physical:
        ml, mt, mw, mh = (
            int(m["left"]),
            int(m["top"]),
            int(m["width"]),
            int(m["height"]),
        )
        if ml <= cx < ml + mw and mt <= cy < mt + mh:
            home = int(m["index"])
            break
        area = max(0, min(left + w, ml + mw) - max(left, ml)) * max(
            0, min(top + h, mt + mh) - max(top, mt)
        )
        if area > best_area:
            home = int(m["index"])
            best_area = area
    if home is None:
        return None
    max_idx = len(physical)
    resolved_selected = {min(max(int(i), 0), max_idx) for i in selected_list}
    if home in resolved_selected:
        return None
    return home


def _pick_captured_monitor_for_window(
    captured: list[tuple[int, np.ndarray]],
    live: Any,
) -> tuple[int, np.ndarray, tuple[int, int]] | None:
    """Choose the capture whose monitor best covers ``live``.

    Prefer the monitor that contains the window center. If none does, pick the
    monitor with the largest intersection area with the window. Returns ``None``
    when nothing overlaps (no phantom mapping onto an unrelated capture).
    """
    if not captured:
        return None
    left = int(getattr(live, "left", 0) or 0)
    top = int(getattr(live, "top", 0) or 0)
    width = max(0, int(getattr(live, "width", 0) or 0))
    height = max(0, int(getattr(live, "height", 0) or 0))
    cx = left + width // 2
    cy = top + height // 2

    best_area = 0
    best: tuple[int, np.ndarray, tuple[int, int]] | None = None
    for monitor_index, bgr in captured:
        offset = active_monitor_offset(monitor_index)
        mon_h, mon_w = bgr.shape[:2]
        ox, oy = int(offset[0]), int(offset[1])
        if ox <= cx < ox + mon_w and oy <= cy < oy + mon_h:
            return (monitor_index, bgr, offset)
        ix0 = max(left, ox)
        iy0 = max(top, oy)
        ix1 = min(left + width, ox + mon_w)
        iy1 = min(top + height, oy + mon_h)
        area = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        if area > best_area:
            best_area = area
            best = (monitor_index, bgr, offset)
    if best is not None and best_area > 0:
        return best
    return None


def _detections_from_live_uia_snapshot(
    captured: list[tuple[int, np.ndarray]],
    live: Any,
    snapshot: dict[str, Any],
) -> list[UiDetection]:
    """Map a finished FindAll onto the captured monitor. Screen-space boxes."""
    if not captured:
        return []
    from src.recorder.uia_probe import uia_snapshot_image_local

    picked = _pick_captured_monitor_for_window(captured, live)
    if picked is None:
        return []
    _monitor_index, bgr, offset = picked
    height, width = bgr.shape[:2]
    prefetched = uia_snapshot_image_local(
        snapshot,
        monitor_offset=offset,
        image_w=width,
        image_h=height,
        ocr_roi=None,
        window_screen_xywh=None,
    )
    local = _detections_from_uia_prefetched(prefetched)
    return [_offset_detection(det, int(offset[0]), int(offset[1])) for det in local]


def _uia_only_detections_for_click_window(
    captured: list[tuple[int, np.ndarray]],
    click_window: dict[str, Any] | None,
) -> list[UiDetection]:
    """FindAll under the live click hwnd and return screen-space UIA candidates."""
    if not captured:
        return []
    found = _live_uia_snapshot_for_click_window(click_window)
    if found is None:
        return []
    live, snapshot = found
    return _detections_from_live_uia_snapshot(captured, live, snapshot)


def _grab_selected_monitors(
    click_window: dict[str, Any] | None = None,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    float,
]:
    """Grab selected monitors once. Desktop grabbers stay on this thread.

    When ``click_window``'s live home monitor is not already selected, append it
    so YOLO/UIA see the window without requiring the user to pick every display.
    """
    paths = _run_manager().require_paths()
    monitor_indices = list(selected_eye_monitor_indices())
    extra = _extra_monitor_index_for_click_window(click_window, monitor_indices)
    if extra is not None:
        _log_info(
            f"move_mouse click_window on unselected monitor={extra}; "
            "adding to capture"
        )
        monitor_indices.append(extra)
    stamp = ts_name()
    image_paths: list[str] = []
    captured: list[tuple[int, np.ndarray]] = []

    _log_info(f"move_mouse resolve monitors={monitor_indices}")
    capture_started = time.perf_counter()
    for monitor_index in monitor_indices:
        name = f"{stamp}_mon{monitor_index}.png"
        out = paths.yolo_ocr_dir / name
        try:
            _resolved_idx, bgr = grab_monitor_bgr(monitor_index)
        except Exception as exc:
            _log_info(
                f"move_mouse grab failed monitor={monitor_index} "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        image_path = str(out.resolve())
        if not imwrite_bgr(out, bgr):
            _log_info(f"move_mouse could not write captured image path={image_path}")
        image_paths.append(image_path)
        captured.append((monitor_index, bgr))
    return monitor_indices, image_paths, captured, time.perf_counter() - capture_started


def _finish_captured_mouse_candidates(
    monitor_indices: list[int],
    image_paths: list[str],
    captured: list[tuple[int, np.ndarray]],
    capture_s: float,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    click_window: dict[str, Any] | None = None,
    caption_roi_screen: tuple[int, int, int, int] | None = None,
    yolo_roi_screen: tuple[int, int, int, int] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    defer_ocr: bool = False,
    live_uia_scan: bool = True,
    yolo_prefetch: "_YoloPrefetch | None" = None,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    list[UiDetection],
    dict[str, Any],
]:
    """YOLO+OCR on frames already grabbed.

    ``yolo_prefetch`` is a background Stage-1 YOLO result for ``captured``
    (same frame object); ignored when the frame or crop does not match.

    ``live_uia_scan=False`` skips the live UIA input/scrollbar FindAll.

    When ``click_window`` resolves to a live hwnd, UIA inputs/scrollbars
    prefer-replace overlapping YOLO boxes inside ``_detect_mouse_targets_from_bgr``.
    UIA labeled text is not mixed into OCR candidates.
    ``yolo_roi_screen`` (screen xyxy) is the hub OCR/admission gate for twins;
    Stage-1 YOLO uses the live window crop (or full-frame), not that hub rect.
    """
    from src.recorder.landmark_geometry import landmark_geometry_centers

    vision_timing: dict[str, Any] = {}
    all_detections = _collect_monitor_detections(
        captured,
        yolo_conf_threshold=yolo_conf_threshold,
        timing_out=vision_timing,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=refine_with_uia,
        click_window=click_window,
        caption_roi_screen=caption_roi_screen,
        yolo_roi_screen=yolo_roi_screen,
        landmark_centers_image=landmark_geometry_centers(landmark_geometry),
        defer_ocr=defer_ocr,
        live_uia_scan=live_uia_scan,
        **_yolo_prefetch_kwargs(yolo_prefetch),
    )
    detections = _sort_detections_reading_order(all_detections)
    _log_info(
        f"move_mouse yolo_candidates={len(detections)}"
        + (" (ocr deferred)" if vision_timing.get("uia_first_pending") else "")
    )
    if detections:
        _log_info(
            "move_mouse all_ocr_candidates:\n"
            + _format_ui_candidates_text(detections, include_geometry=True)
        )
    _write_yolo_ocr_sidecars(captured, image_paths, detections, vision_timing)
    timing: dict[str, Any] = {
        "capture_s": capture_s,
        "yolo_s": float(vision_timing.get("yolo_s", 0.0)),
        "line_s": float(vision_timing.get("line_s", 0.0)),
        "uia_input_s": float(vision_timing.get("uia_input_s", 0.0)),
        "uia_scrollbar_s": float(vision_timing.get("uia_scrollbar_s", 0.0)),
        "uia_text_s": float(vision_timing.get("uia_text_s", 0.0)),
        "ocr_s": float(vision_timing.get("ocr_s", 0.0)),
        "icon_ocr_retry_s": float(vision_timing.get("icon_ocr_retry_s", 0.0)),
        "total_s": capture_s + float(vision_timing.get("total_s", 0.0)),
    }
    timing.update(_vision_roi_fields(vision_timing))
    timing.update(_ocr_reuse_count_fields(vision_timing))
    pending = vision_timing.get("_ocr_pending")
    if not (isinstance(pending, list) and pending):
        pending = vision_timing.get("ocr_pending")
    if isinstance(pending, list) and pending:
        timing["_ocr_pending"] = pending
        timing["ocr_pending"] = pending
        timing["uia_first_pending"] = True
    if "debug_layers_by_monitor" in vision_timing:
        timing["debug_layers_by_monitor"] = vision_timing["debug_layers_by_monitor"]
    if "debug_layers" in vision_timing:
        timing["debug_layers"] = vision_timing["debug_layers"]
    return monitor_indices, image_paths, captured, detections, timing


def _capture_and_detect_mouse_candidates(
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    click_window: dict[str, Any] | None = None,
    caption_roi_screen: tuple[int, int, int, int] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    defer_ocr: bool = False,
    live_uia_scan: bool = True,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    list[UiDetection],
    dict[str, Any],
]:
    """
    Capture selected monitor(s) and build YOLO+OCR candidates.

    Sync helper so it can overlap with instruction parsing via ``asyncio.to_thread``.
    Capture stays sequential — desktop grabbers are often not concurrent-safe.

    Screenshots are grabbed to BGR in memory for inference, then written once for
    meta / multimodal paths (no PNG decode round-trip).

    Returns ``(monitor_indices, image_paths, captured, detections, timing)`` where
    ``timing`` includes ``capture_s`` plus summed vision phases.

    When ``defer_ocr=True``, leftover OCR is skipped when class candidates
    exist; ``timing["_ocr_pending"]`` holds finish state for a later pass.
    """
    monitor_indices, image_paths, captured, capture_s = _grab_selected_monitors(
        click_window
    )
    return _finish_captured_mouse_candidates(
        monitor_indices,
        image_paths,
        captured,
        capture_s,
        yolo_conf_threshold,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=refine_with_uia,
        click_window=click_window,
        caption_roi_screen=caption_roi_screen,
        landmark_geometry=landmark_geometry,
        defer_ocr=defer_ocr,
        live_uia_scan=live_uia_scan,
    )


def _mouse_select_fields_from_ocr_fallback_instruction(
    instruction: str,
    nearby_objects: list[str] | None,
) -> dict[str, Any]:
    """Parse OCR-twin fallback into select fields (FindAll / OCR channel).

    Used when UIA-first soft-misses into YOLO+OCR so similarity uses the twin
    instruction (e.g. ``「檔案總管」文字``) rather than the UIA hub anchor
    (e.g. ``Launch 檔案總管``) that scored below threshold against OCR.
    """
    instruction_text = str(instruction or "").strip()
    nearby = list(nearby_objects) if nearby_objects else None
    vision_mode, _instruction_body = split_vision_mode(instruction_text)
    vision_plan = _mouse_vision_plan(instruction_text, nearby)
    (
        anchor,
        offset_dx,
        offset_dy,
        nearby_from_instruction,
        char_target,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction(instruction_text)
    nearby_hints = merge_nearby_hints(nearby, nearby_from_instruction)
    return {
        "instruction_text": instruction_text,
        "nearby_objects": nearby,
        "recorded_anchor_match": False,
        "control_type_token": None,
        "vision_mode": vision_mode,
        "vision_plan": vision_plan,
        "allow_uia_select": vision_mode != "yolo_ocr",
        "filter_by_control_type": vision_mode == "uia",
        "anchor": anchor,
        "offset_dx": offset_dx,
        "offset_dy": offset_dy,
        "char_target": char_target,
        "char_occurrence": char_occurrence,
        "track_percent": track_percent,
        "match_anchor": anchor,
        "nearby_hints": nearby_hints,
        "nearby_labels": nearby_hints_to_labels(nearby_hints),
        "nearby_phrases": nearby_hints_to_phrases(nearby_hints),
    }


def _instruction_is_scrollbar_metric_hub(instruction: str) -> bool:
    """True for scrollbar track-percent or raw-Value drag/click hubs."""
    from cua_mcp.instruction_offset import (
        extract_scroll_value,
        extract_track_percent,
    )

    text = str(instruction or "").strip()
    if "滾動條" not in text:
        return False
    return (
        extract_track_percent(text) is not None
        or extract_scroll_value(text) is not None
    )


def _ocr_fallback_keeps_scrollbar_metric(
    original_instruction: str,
    fallback_instruction: str,
) -> bool:
    """False when a scrollbar+% / value hub would be rewritten to a non-bar twin."""
    if not _instruction_is_scrollbar_metric_hub(original_instruction):
        return True
    fb_anchor, *_rest = parse_mouse_target_instruction(
        str(fallback_instruction or "").strip()
    )
    return "滾動條" in str(fb_anchor or "")


# Cache replay sets this so a recorded anchor must match by similarity.
# A visual one-pass pick can click a different control that only means the same thing.
_require_similarity_match: ContextVar[bool] = ContextVar(
    "require_similarity_match", default=False
)

RECORDED_ANCHOR_MISS_MESSAGE = (
    "No mouse target matched the instruction on selected monitor(s)."
)

# The anchor-miss sentence stays in the text. move_mouse replay treats this
# failure as a step retry (overlay countdown) instead of a visual re-pick.
CLICK_WINDOW_MISS_MESSAGE = (
    "Recorded click_window is not on screen. " + RECORDED_ANCHOR_MISS_MESSAGE
)


def similarity_match_required() -> bool:
    """True while a cache replay is executing recorded mouse targets."""
    return _require_similarity_match.get()


def _nearby_landmark_coverage(
    detections: list[UiDetection],
    nearby_hints: list[Any] | None,
) -> tuple[int, int]:
    """Return ``(covered, hint_count)`` for recorded nearby landmarks."""
    hints = normalize_nearby_hints(nearby_hints)
    if not hints:
        return 0, 0
    covered = 0
    for hint in hints:
        label = (hint.label or "").strip()
        if not label:
            continue
        if any(
            _detection_similarity_to_query(det, label)
            >= _MOUSE_FILTER_SIMILARITY_THRESHOLD
            for det in detections
        ):
            covered += 1
    return covered, len(hints)


def _log_replay_nearby_landmark_coverage(
    detections: list[UiDetection],
    nearby_hints: list[Any] | None,
) -> None:
    """Log how many recorded nearby landmarks are visible (does not gate replay)."""
    if not similarity_match_required():
        return
    covered, total = _nearby_landmark_coverage(detections, nearby_hints)
    if total == 0:
        return
    _log_info(
        "move_mouse nearby landmarks "
        f"covered={covered} hints={total}"
    )


@contextmanager
def require_similarity_match() -> Iterator[None]:
    """Fail ``move_mouse`` when no detection is similar to the recorded anchor."""
    token = _require_similarity_match.set(True)
    try:
        yield
    finally:
        _require_similarity_match.reset(token)


# Soft-miss UI-change retry: MAD above this on the compare ROI means the screen
# moved under the locator and one immediate re-run is worth trying.
UI_CHANGE_MAD_THRESHOLD = 0.05

# Paint-lag: when in-hub YOLO sees no boxes under a live UIA hub, wait and
# re-grab before soft-miss / OCR-inside miss. Extra attempts after the first.
EMPTY_IN_HUB_YOLO_MAX_EXTRA = 2
EMPTY_IN_HUB_YOLO_SLEEP_S = 0.3


@dataclass(frozen=True)
class _UiChangeFingerprint:
    """Capture crop used to detect mid-locator UI churn after a soft miss."""

    monitor_index: int
    bgr: np.ndarray
    roi_xywh: tuple[int, int, int, int] | None
    source: str  # "click_window" | "full_monitor"


def _fingerprint_from_captured(
    captured: list[tuple[int, np.ndarray]],
    click_window: dict[str, Any] | None,
) -> _UiChangeFingerprint | None:
    """Build a compare crop from already-captured monitors (window ROI preferred)."""
    if not captured:
        return None
    if isinstance(click_window, dict):
        from src.recorder.window_snapshot import resolve_live_ocr_roi_local

        for monitor_index, bgr in captured:
            img_h, img_w = int(bgr.shape[0]), int(bgr.shape[1])
            live_roi = resolve_live_ocr_roi_local(
                click_window,
                image_w=img_w,
                image_h=img_h,
                monitor_offset=active_monitor_offset(monitor_index),
            )
            if live_roi is None:
                continue
            x, y, w, h = (int(v) for v in live_roi)
            if w < 1 or h < 1:
                continue
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            x = max(0, x)
            y = max(0, y)
            if x2 <= x or y2 <= y:
                continue
            crop = np.array(bgr[y:y2, x:x2], copy=True)
            return _UiChangeFingerprint(
                monitor_index=int(monitor_index),
                bgr=crop,
                roi_xywh=(x, y, x2 - x, y2 - y),
                source="click_window",
            )
    monitor_index, bgr = captured[0]
    return _UiChangeFingerprint(
        monitor_index=int(monitor_index),
        bgr=np.array(bgr, copy=True),
        roi_xywh=None,
        source="full_monitor",
    )


def _fresh_fingerprint_for_compare(
    click_window: dict[str, Any] | None,
) -> _UiChangeFingerprint | None:
    """Re-grab selected monitors and build a fingerprint with the same ROI policy."""
    _monitor_indices, _image_paths, captured, _capture_s = _grab_selected_monitors(
        click_window
    )
    return _fingerprint_from_captured(captured, click_window)


def _ui_change_mad(
    before: _UiChangeFingerprint,
    after: _UiChangeFingerprint,
) -> float | None:
    """Return MAD between two fingerprints, or ``None`` when compare fails."""
    from src.recorder.frame_similarity import bgr_mean_abs_diff

    try:
        return float(bgr_mean_abs_diff(before.bgr, after.bgr))
    except (ValueError, OSError, Exception):
        return None


def _annotate_ui_change_retry_meta(
    meta: dict[str, Any],
    *,
    mad: float,
    source: str,
) -> dict[str, Any]:
    """Attach UI-change retry fields to successful second-attempt metadata."""
    meta["ui_change_retry"] = True
    meta["ui_change_mad"] = float(mad)
    meta["ui_change_roi_source"] = source
    timing = meta.get("timing")
    if isinstance(timing, dict):
        timing = dict(timing)
        timing["ui_change_retry"] = True
        timing["ui_change_mad"] = float(mad)
        timing["ui_change_roi_source"] = source
        meta["timing"] = timing
    return meta


async def find_mouse_point(
    instruction: str,
    *,
    nearby_objects: list[str] | None = None,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    click_window: dict[str, Any] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
) -> tuple[int, int, dict[str, Any]] | None:
    """
    Capture selected monitor(s), build YOLO+OCR candidates, filter and pick via LLM.

    Instruction parsing overlaps with capture+YOLO+OCR; results merge before filtering.

    ``nearby_objects`` are optional landmark labels for spatial disambiguation.
    They are merged with any （附近有…） labels parsed from ``instruction``.

    ``landmark_geometry`` is an optional recorded constellation used during cache
    replay (``require_similarity_match``) for non-text anchors (e.g. empty
    ``輸入欄``), empty-space clicks with relative pixel offsets
    (``…個像素…的位置``), and on-object text anchors. Text uses an in-radius
    highest-similarity pick (never a synth click); a miss falls through to
    top-similarity / LLM, and still fails when no OCR label qualifies.

    ``anchor_text`` / ``control_type`` / ``vision_mode`` are optional structured
    match fields from recording compile. When ``anchor_text`` is set, matching
    uses that recorded name directly (no hub-wrapper unwrap) instead of
    re-deriving the name from ``instruction``.

    Returns ``(global_x, global_y, metadata)`` in virtual-desktop pixel space,
    or ``None`` when no YOLO candidates / no anchor match (soft miss).

    When ``click_window`` is set and the instruction is a system caption button
    (關閉視窗 / 最小化視窗 / 最大化視窗 / 縮小視窗), the point is taken from that
    window's DWM caption strip after WM_NCHITTEST confirms the button. That
    path skips capture, YOLO, and OCR. If the strip exists but the hit-test
    does not confirm the button, vision runs with the matching third of the
    strip as the ROI. A missing DWM strip keeps the window ROI.

    While ``require_similarity_match()`` is active (cache replay), a similarity
    miss returns ``None`` without the visual one-pass or Gemma ROI fallbacks,
    unless the directed nearby landmarks describe exactly one nearby place or
    recorded ``landmark_geometry`` can synthesize / pick a point.

    On soft miss, re-grabs and compares the click-window ROI (else first monitor)
    to the attempt capture. If MAD exceeds :data:`UI_CHANGE_MAD_THRESHOLD`, runs
    the locator once more before returning ``None``.

    Successful metadata includes ``timing`` with capture / YOLO / OCR / parse /
    select phase seconds for session time profiles.
    """
    from src.recorder.uia_replay_repair import take_yolo_ocr_fallback
    from src.recorder.window_snapshot import (
        ensure_recorded_click_window_maximized,
        ensure_recorded_click_window_on_screen,
    )

    # Restore minimized apps before maximize / locate. Pop OCR twin once so
    # ui_change_retry reuses the same slot instead of consuming the next one.
    on_screen_meta = await asyncio.to_thread(
        ensure_recorded_click_window_on_screen, click_window
    )
    maximize_meta = await asyncio.to_thread(
        ensure_recorded_click_window_maximized, click_window
    )
    if isinstance(on_screen_meta, dict):
        status = str(on_screen_meta.get("status") or "")
        if status in {
            "skipped_no_match",
            "restored",
            "foregrounded",
            "already_on_screen",
        }:
            _log_click_window_live_miss(
                click_window if isinstance(click_window, dict) else None,
                reason=f"click_window_on_screen status={status}",
            )
    ocr_fallback = take_yolo_ocr_fallback()

    def _with_prep_meta(
        point: tuple[int, int, dict[str, Any]],
    ) -> tuple[int, int, dict[str, Any]]:
        x, y, meta = point
        out = dict(meta)
        if on_screen_meta is not None:
            out["click_window_on_screen"] = on_screen_meta
        if maximize_meta is not None:
            out["click_window_maximize"] = maximize_meta
        return x, y, out

    result, fingerprint = await _find_mouse_point_attempt(
        instruction,
        nearby_objects=nearby_objects,
        yolo_conf_threshold=yolo_conf_threshold,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        hub_source=hub_source,
        recorded_efp_parents=recorded_efp_parents,
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
        ocr_fallback=ocr_fallback,
    )
    if result is not None:
        return _with_prep_meta(result)
    if fingerprint is None:
        return None

    fresh = await asyncio.to_thread(_fresh_fingerprint_for_compare, click_window)
    if fresh is None:
        _log_info("move_mouse ui_change_retry skipped; fresh capture empty")
        return None
    mad = _ui_change_mad(fingerprint, fresh)
    if mad is None:
        _log_info(
            "move_mouse ui_change_retry skipped; MAD compare failed "
            f"source={fingerprint.source}"
        )
        return None
    if mad <= UI_CHANGE_MAD_THRESHOLD:
        _log_info(
            "move_mouse ui_change_retry skipped "
            f"mad={mad:.4f} threshold={UI_CHANGE_MAD_THRESHOLD} "
            f"source={fingerprint.source}"
        )
        return None

    _log_info(
        "move_mouse ui_change_retry "
        f"mad={mad:.4f} threshold={UI_CHANGE_MAD_THRESHOLD} "
        f"source={fingerprint.source} roi={fingerprint.roi_xywh}"
    )
    result2, _fingerprint2 = await _find_mouse_point_attempt(
        instruction,
        nearby_objects=nearby_objects,
        yolo_conf_threshold=yolo_conf_threshold,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        hub_source=hub_source,
        recorded_efp_parents=recorded_efp_parents,
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
        ocr_fallback=ocr_fallback,
    )
    if result2 is None:
        return None
    gx, gy, meta = result2
    return _with_prep_meta(
        (
            gx,
            gy,
            _annotate_ui_change_retry_meta(
                meta, mad=mad, source=fingerprint.source
            ),
        )
    )


async def _find_mouse_point_attempt(
    instruction: str,
    *,
    nearby_objects: list[str] | None = None,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    click_window: dict[str, Any] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
    ocr_fallback: Any | None = None,
) -> tuple[
    tuple[int, int, dict[str, Any]] | None,
    _UiChangeFingerprint | None,
]:
    """One locator pass; returns ``(result, capture_fingerprint)``.

    ``ocr_fallback`` is popped once in :func:`find_mouse_point` and passed here
    so a ui_change_retry reuses the same twin instead of consuming the next slot.
    """
    instruction_text = (instruction or "").strip()
    if not instruction_text:
        raise ValueError("instruction must be non-empty")
    captured_for_fp: list[tuple[int, np.ndarray]] = []
    # Set by the toggle-state opposite-icon branch; stamped onto every return path.
    skip_following_actions = False
    skip_reason: str | None = None

    def _pack(
        *args: Any,
    ) -> tuple[
        tuple[int, int, dict[str, Any]] | None,
        _UiChangeFingerprint | None,
    ]:
        # Supports ``_pack(None)``, ``_pack(gx, gy, meta)``, and
        # ``_pack(_landmark_geometry_synth_meta(...))``.
        if len(args) == 1:
            result = args[0]
        elif len(args) == 3:
            result = (args[0], args[1], args[2])
        else:
            raise TypeError(
                f"_pack expected 1 or 3 args, got {len(args)}"
            )
        if (
            skip_following_actions
            and result is not None
            and len(result) >= 3
            and isinstance(result[2], dict)
        ):
            result[2]["skip_following_actions"] = True
            if skip_reason:
                result[2]["skip_reason"] = skip_reason
        return result, _fingerprint_from_captured(captured_for_fp, click_window)

    def _note_capture(frames: list[tuple[int, np.ndarray]]) -> None:
        captured_for_fp.clear()
        captured_for_fp.extend(frames)
    structured_anchor_text = (
        str(anchor_text).strip() if isinstance(anchor_text, str) else ""
    ) or None
    structured_control_type = (
        str(control_type).strip() if isinstance(control_type, str) else ""
    ) or None
    structured_vision_mode = (
        str(vision_mode).strip() if isinstance(vision_mode, str) else ""
    ) or None
    if structured_vision_mode not in (None, "uia", "yolo_ocr"):
        structured_vision_mode = None
    recorded_efp_name = (
        str(recorded_efp_name).strip() if isinstance(recorded_efp_name, str) else ""
    )
    recorded_efp_value = (
        str(recorded_efp_value).strip() if isinstance(recorded_efp_value, str) else ""
    )
    hub_source = _normalize_hub_source(hub_source)
    from src.recorder.uia_probe import _normalize_parents_chain

    recorded_efp_parents = _normalize_parents_chain(recorded_efp_parents) or None
    recorded_anchor_match = structured_anchor_text is not None

    total_started = time.perf_counter()
    caption_role = caption_role_from_instruction(instruction_text)
    if caption_role is not None and click_window:
        _notify_replay_phase("選取 · 標題列")
        caption_hit = await asyncio.to_thread(
            resolve_caption_button_mouse_point,
            instruction_text,
            click_window,
        )
        if caption_hit is not None:
            gx, gy, meta = caption_hit
            if nearby_objects:
                meta["nearby_objects"] = [
                    item.strip()
                    for item in nearby_objects
                    if isinstance(item, str) and item.strip()
                ]
            elapsed = time.perf_counter() - total_started
            meta["timing"] = _build_move_mouse_timing(
                total_s=elapsed,
                capture_s=0.0,
                vision={},
                parse_s=0.0,
                select_s=elapsed,
                select_phase="caption_button",
            )
            _log_info(
                "move_mouse caption button "
                f"role={caption_role} point=[{gx},{gy}]"
            )
            return _pack(gx, gy, meta)
        caption_roi_screen = await asyncio.to_thread(
            caption_button_cell_screen_rect,
            instruction_text,
            click_window,
        )
        if caption_roi_screen is not None:
            _log_info(
                "move_mouse caption button "
                f"role={caption_role} not confirmed; "
                f"vision roi={tuple(int(v) for v in caption_roi_screen)}"
            )
        else:
            _log_info(
                "move_mouse caption button "
                f"role={caption_role} not confirmed; using window vision"
            )
    else:
        caption_roi_screen = None

    parsed_vision_mode, _instruction_body = split_vision_mode(instruction_text)
    vision_mode = structured_vision_mode or parsed_vision_mode
    vision_plan = _mouse_vision_plan(instruction_text, nearby_objects)
    _log_info(
        f"move_mouse vision plan {vision_plan.describe()} vision_mode={vision_mode!r}"
    )

    parse_started = time.perf_counter()
    (
        anchor,
        offset_dx,
        offset_dy,
        nearby_from_instruction,
        char_target,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction(instruction_text)
    parse_s = time.perf_counter() - parse_started
    _notify_replay_primary_targets(
        parsed_anchor=anchor,
        anchor_text=structured_anchor_text,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        ocr_fallback=ocr_fallback,
    )
    match_anchor = anchor
    control_type_token = structured_control_type
    if recorded_anchor_match:
        # Match against the recorded name directly; keep a hub phrase for
        # suffix/type heuristics (圖示 / 按鈕 / …).
        match_anchor = structured_anchor_text or anchor
        policy_phrase = hub_phrase_from_match_fields(
            structured_anchor_text,
            structured_control_type,
            vision_mode=None,
        )
        if policy_phrase:
            anchor = policy_phrase
        _log_info(
            "move_mouse structured match "
            f"anchor_text={structured_anchor_text!r} "
            f"control_type={structured_control_type!r} "
            f"vision_mode={vision_mode!r}"
        )
    nearby_hints = merge_nearby_hints(nearby_objects, nearby_from_instruction)
    nearby_labels = nearby_hints_to_labels(nearby_hints)
    nearby_phrases = nearby_hints_to_phrases(nearby_hints)

    uia_first_chosen: UiDetection | None = None
    uia_first_reason = ""
    uia_yolo_subtarget_chosen: UiDetection | None = None
    uia_yolo_subtarget_method = "uia_yolo_subtarget"
    # True when offset_dx/dy came from yolo_ocr_fallback (twin-relative), not UIA.
    offset_from_twin_fallback = False
    # EFP hub used for twin containment clamp (set when a twin glyph is committed).
    twin_containment_hub: UiDetection | None = None
    uia_first_s = 0.0
    # Stage-1 YOLO started in the background while UIA runs (see _YoloPrefetch).
    yolo_prefetch: _YoloPrefetch | None = None
    # Phase seconds from vision passes later superseded (empty-pool recapture,
    # force-OCR re-run) so ``timing`` keeps matching wall-clock.
    prior_vision_passes: dict[str, Any] = {}
    uia_first_measured = False
    uia_snapshot_was_empty = False
    grabbed_frames = False
    uia_dets: list[UiDetection] = []
    captured: list[tuple[int, np.ndarray]] = []
    click_hwnd = 0
    if isinstance(click_window, dict):
        try:
            click_hwnd = int(click_window.get("hwnd") or 0)
        except (TypeError, ValueError):
            click_hwnd = 0
    repair_request = None
    if similarity_match_required():
        from src.recorder.uia_replay_repair import take_uia_replay_repair

        repair_request = take_uia_replay_repair()
        if repair_request is None:
            _log_info(
                "uia replay repair skipped: no repair slot "
                f"vision_mode={vision_mode!r}"
            )
        elif vision_mode != "yolo_ocr":
            _log_info(
                "uia replay repair skipped: vision_mode not yolo_ocr "
                f"vision_mode={vision_mode!r} "
                f"event={repair_request.event_index} "
                f"side={repair_request.side} "
                f"recorded={repair_request.recorded_text!r}"
            )
        else:
            _log_info(
                "uia replay repair armed "
                f"event={repair_request.event_index} "
                f"side={repair_request.side} "
                f"recorded={repair_request.recorded_text!r} "
                f"bbox={repair_request.recorded_bbox}"
            )
    # Skip repair only when analysis already stamped a UIA hub. A YOLO step may
    # still carry press-time EFP name/value/parents as a sidecar without
    # hub_source=uia_efp — those must remain repairable.
    if repair_request is not None and hub_source == "uia_efp":
        _log_info(
            "uia replay repair skipped: already_efp_hub "
            f"event={repair_request.event_index} "
            f"side={repair_request.side} "
            f"hub_source={hub_source!r}"
        )
        repair_request = None
    # YOLO→UIA repair via live EFP (no budgeted FindAll walk).
    repair_yolo = repair_request is not None and vision_mode == "yolo_ocr"
    uia_repair_task: asyncio.Task[Any] | None = None
    if repair_yolo and not isinstance(click_window, dict):
        _log_info(
            "uia replay repair miss "
            f"event={repair_request.event_index} side={repair_request.side} "
            f"recorded={repair_request.recorded_text!r} "
            "reason=no_click_window_for_efp"
        )
        repair_yolo = False
    allow_uia_select = vision_mode != "yolo_ocr"
    filter_by_control_type = vision_mode == "uia"
    constellation_yolo_dets: list[UiDetection] = []
    constellation_yolo_timing: dict[str, Any] = {}
    use_uia_efp_path = (
        hub_source == "uia_efp"
        or _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    )
    if (
        allow_uia_select
        and vision_plan.refine_with_uia
        and isinstance(click_window, dict)
        and click_hwnd
    ):
        monitor_indices, image_paths, captured, capture_s = await asyncio.to_thread(
            _grab_selected_monitors, click_window
        )
        _note_capture(captured)
        grabbed_frames = True

        def _data_item_lookup_by_name(
            name: str,
            value: str = "",
        ) -> tuple[tuple[int, int, int, int], str, str] | None:
            from src.recorder.uia_probe import find_uia_data_item_by_name
            from src.recorder.window_snapshot import find_matching_click_window

            live = find_matching_click_window(click_window)
            if live is None or not int(live.hwnd or 0):
                return None
            return find_uia_data_item_by_name(
                int(live.hwnd),
                str(name),
                value=str(value or ""),
            )

        def _efp_path_lookup(
            name: str,
            value: str,
            control_type_id: int | None,
            parents: list[dict[str, str]] | None,
        ) -> tuple[tuple[int, int, int, int], str, str, str] | None:
            from src.recorder.uia_probe import find_uia_leaf_by_efp_path
            from src.recorder.window_snapshot import find_matching_click_window

            live = find_matching_click_window(click_window)
            if live is None or not int(live.hwnd or 0):
                return None
            return find_uia_leaf_by_efp_path(
                int(live.hwnd),
                str(name),
                value=str(value or ""),
                control_type_id=control_type_id,
                parents=parents,
            )

        def _select_uia_snapshot(
            dets: list[UiDetection],
        ) -> tuple[UiDetection | None, str]:
            return _try_uia_first_unique_select(
                dets,
                anchor=match_anchor,
                nearby_hints=nearby_hints,
                nearby_labels=nearby_labels,
                nearby_phrases=nearby_phrases,
                filter_by_control_type=filter_by_control_type,
                control_type_token=control_type_token,
                recorded_anchor=recorded_anchor_match,
                landmark_geometry=landmark_geometry,
                recorded_efp_name=recorded_efp_name,
                recorded_efp_value=recorded_efp_value,
                recorded_efp_control_type=recorded_efp_control_type,
                hub_source=hub_source,
                recorded_efp_parents=recorded_efp_parents,
                data_item_lookup_fn=_data_item_lookup_by_name,
                efp_path_lookup_fn=_efp_path_lookup if use_uia_efp_path else None,
            )

        constellation_joint = _should_run_constellation_efp(
            hub_source=hub_source,
            landmark_geometry=landmark_geometry,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            anchor=match_anchor,
        )
        if _yolo_prefetch_enabled():
            _pf_skip = _subtarget_skip_flags(
                offset_dx=offset_dx,
                offset_dy=offset_dy,
                instruction_text=instruction_text,
                recorded_efp_name=recorded_efp_name,
                recorded_efp_value=recorded_efp_value,
                hub_source=hub_source,
                control_type_token=control_type_token,
            )
            _pf_crops: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
            try:
                for _pf_idx, _pf_bgr in captured:
                    _pf_crop = _live_window_yolo_crop(
                        click_window, _pf_idx, _pf_bgr, log_miss=False
                    )
                    if _pf_crop is not None:
                        _pf_crops.append((_pf_bgr, _pf_crop))
            except Exception as exc:
                _log_info(
                    f"move_mouse yolo prefetch crop failed: {type(exc).__name__}: {exc}"
                )
                _pf_crops = []
            if _should_prefetch_yolo(
                enabled=True,
                has_crop=len(_pf_crops) == 1,
                ocr_fallback_present=ocr_fallback is not None,
                skip_subtarget=bool(_pf_skip[1] or _pf_skip[3]),
                constellation_joint=bool(constellation_joint),
            ):
                try:
                    yolo_prefetch = _YoloPrefetch(
                        _pf_crops[0][0], _pf_crops[0][1], yolo_conf_threshold
                    )
                    _log_info(
                        "move_mouse yolo prefetch started "
                        f"crop={tuple(int(v) for v in _pf_crops[0][1])} "
                        f"constellation={bool(constellation_joint)}"
                    )
                except Exception as exc:
                    yolo_prefetch = None
                    _log_info(
                        "move_mouse yolo prefetch not started: "
                        f"{type(exc).__name__}: {exc}"
                    )
        uia_dets: list[UiDetection] = []
        uia_first_started = time.perf_counter()
        uia_first_measured = True
        select_pool: list[UiDetection] = []
        # Amber badge: current action is under UIA for the whole first-pass.
        # Nearby landmarks are always YOLO+OCR-labeled, but that OCR is support
        # for UIA-first — keep the path row on UIA until a YOLO+OCR *target*
        # commit (see below after ``uia_first_chosen is None`` select).
        _notify_replay_vision_path("uia")
        from src.recorder.uia_probe import is_child_hosting_container_control_type

        # Cheap unique efp_path before constellation YOLO. Container hubs skip
        # path-first center-click (empty-pool path would center the host).
        path_first_hit = False
        uia_first_chosen: UiDetection | None = None
        uia_first_reason = ""
        allow_path_first = (
            use_uia_efp_path
            and not is_child_hosting_container_control_type(control_type_token)
        )
        if allow_path_first:
            _notify_replay_phase("選取 · EFP路徑", vision_path="uia")
            early_chosen, early_reason = _select_uia_snapshot([])
            if early_chosen is not None and early_reason == "efp_path_hit":
                uia_first_chosen = early_chosen
                uia_first_reason = early_reason
                path_first_hit = True
                _log_info(
                    "move_mouse uia_first efp_path_hit before constellation YOLO "
                    f"center=[{early_chosen.cx},{early_chosen.cy}]"
                )
        if constellation_joint and not path_first_hit:
            _notify_replay_phase("選取 · OCR", vision_path="uia")
            scan_needed, _scan_reason = _live_uia_scan_needed(
                instruction_text,
                nearby_objects,
                control_type_token,
                track_percent=track_percent,
            )
            vision = await asyncio.to_thread(
                _finish_captured_mouse_candidates,
                monitor_indices,
                image_paths,
                captured,
                capture_s,
                yolo_conf_threshold,
                ocr_class_ids=frozenset(
                    {YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}
                ),
                refine_with_uia=False,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                landmark_geometry=landmark_geometry,
                **_live_uia_scan_kwargs(scan_needed),
                **_yolo_prefetch_kwargs(yolo_prefetch),
                defer_ocr=False,
            )
            (
                monitor_indices,
                image_paths,
                captured,
                _yolo_raw,
                constellation_yolo_timing,
            ) = vision
            _note_capture(captured)
            capture_s = float(
                constellation_yolo_timing.get("capture_s", capture_s)
            )
            deferred_constellation = _extract_deferred_ocr_pendings(
                constellation_yolo_timing
            )
            if deferred_constellation:
                # Label landmarks under UIA before EFP constellation match.
                constellation_yolo_dets, constellation_yolo_timing = (
                    await asyncio.to_thread(
                        _finish_deferred_ocr_pendings,
                        deferred_constellation,
                        timing_base={
                            **constellation_yolo_timing,
                            "capture_s": capture_s,
                        },
                        vision_path="uia",
                    )
                )
                capture_s = float(
                    constellation_yolo_timing.get("capture_s", capture_s)
                )
                _write_yolo_ocr_sidecars(
                    captured,
                    image_paths,
                    constellation_yolo_dets,
                    constellation_yolo_timing,
                )
            elif _yolo_raw:
                constellation_yolo_dets = list(_yolo_raw)
            else:
                constellation_yolo_dets = (
                    _constellation_yolo_dets_from_deferred_timing(
                        constellation_yolo_timing
                    )
                )
            select_pool = _sort_detections_reading_order(
                list(constellation_yolo_dets)
            )
            _log_info(
                "move_mouse uia_first constellation_yolo "
                f"n={len(constellation_yolo_dets)} "
                f"yolo_s={float(constellation_yolo_timing.get('yolo_s', 0.0)):.3f} "
                f"ocr_s={float(constellation_yolo_timing.get('ocr_s', 0.0)):.3f}"
            )
        if not path_first_hit:
            _notify_replay_phase("選取 · EFP路徑", vision_path="uia")
            uia_first_chosen, uia_first_reason = _select_uia_snapshot(select_pool)
        uia_first_s += time.perf_counter() - uia_first_started
        if uia_first_chosen is None:
            uia_snapshot_was_empty = not uia_dets
            _log_info(f"move_mouse uia_first miss reason={uia_first_reason}")
            if ocr_fallback is not None:
                keep_scrollbar_metric = _ocr_fallback_keeps_scrollbar_metric(
                    instruction_text,
                    str(ocr_fallback.instruction or ""),
                )
                if keep_scrollbar_metric:
                    _log_info(
                        "move_mouse uia miss; YOLO+OCR fallback "
                        f"instruction={ocr_fallback.instruction!r}"
                    )
                    fb_fields = _mouse_select_fields_from_ocr_fallback_instruction(
                        ocr_fallback.instruction,
                        list(ocr_fallback.nearby_objects) or None,
                    )
                    instruction_text = str(fb_fields["instruction_text"])
                    nearby_objects = fb_fields["nearby_objects"]
                    landmark_geometry = ocr_fallback.landmark_geometry
                    if hub_source is None:
                        hub_source = _normalize_hub_source(
                            getattr(ocr_fallback, "hub_source", None)
                        )
                    recorded_anchor_match = bool(fb_fields["recorded_anchor_match"])
                    control_type_token = fb_fields["control_type_token"]
                    vision_mode = str(fb_fields["vision_mode"] or "")
                    vision_plan = fb_fields["vision_plan"]
                    allow_uia_select = bool(fb_fields["allow_uia_select"])
                    filter_by_control_type = bool(fb_fields["filter_by_control_type"])
                    anchor = str(fb_fields["anchor"] or "")
                    offset_dx = int(fb_fields["offset_dx"])
                    offset_dy = int(fb_fields["offset_dy"])
                    offset_from_twin_fallback = True
                    char_target = fb_fields["char_target"]
                    char_occurrence = int(fb_fields["char_occurrence"] or 0)
                    track_percent = fb_fields["track_percent"]
                    match_anchor = str(fb_fields["match_anchor"] or "")
                    nearby_hints = list(fb_fields["nearby_hints"])
                    nearby_labels = list(fb_fields["nearby_labels"])
                    nearby_phrases = list(fb_fields["nearby_phrases"])
                else:
                    _log_info(
                        "move_mouse uia miss; keep scrollbar metric instruction "
                        f"original={instruction_text!r} "
                        f"ignored_twin={ocr_fallback.instruction!r}"
                    )
                    vision_mode = "yolo_ocr"
                    allow_uia_select = False
                    filter_by_control_type = False
                    recorded_anchor_match = False
                    control_type_token = None
                    vision_plan = _mouse_vision_plan(
                        instruction_text, nearby_objects
                    )
                    if hub_source is None:
                        hub_source = _normalize_hub_source(
                            getattr(ocr_fallback, "hub_source", None)
                        )
                    if ocr_fallback.landmark_geometry is not None:
                        landmark_geometry = ocr_fallback.landmark_geometry
                    offset_from_twin_fallback = False
                (
                    monitor_indices,
                    image_paths,
                    captured,
                    capture_s,
                ) = await asyncio.to_thread(
                    _grab_selected_monitors, click_window
                )
                _note_capture(captured)
                constellation_yolo_dets = []
                constellation_yolo_timing = {}
                _log_info(
                    "move_mouse uia→yolo fallback recapture before YOLO"
                )
            else:
                _log_info(
                    "move_mouse uia_efp miss; YOLO+OCR fallback without twin "
                    f"anchor={match_anchor!r}"
                )
                vision_mode = "yolo_ocr"
                allow_uia_select = False
                filter_by_control_type = False
                recorded_anchor_match = False
                control_type_token = None
                if "|" in str(match_anchor or ""):
                    match_anchor = (
                        str(match_anchor).split("|", 1)[0].strip() or match_anchor
                    )
                vision_plan = _MouseVisionPlan(
                    ocr_class_ids=frozenset(
                        {YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}
                    ),
                    refine_with_uia=True,
                )
                (
                    monitor_indices,
                    image_paths,
                    captured,
                    capture_s,
                ) = await asyncio.to_thread(
                    _grab_selected_monitors, click_window
                )
                _note_capture(captured)
                constellation_yolo_dets = []
                constellation_yolo_timing = {}
                _log_info(
                    "move_mouse uia→yolo empty-fallback recapture before YOLO"
                )
        (
            is_offset_click,
            skip_yolo_subtarget_empty_offset,
            require_ocr_input,
            skip_yolo_subtarget_scrollbar,
        ) = _subtarget_skip_flags(
            offset_dx=offset_dx,
            offset_dy=offset_dy,
            instruction_text=instruction_text,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            hub_source=hub_source,
            control_type_token=control_type_token,
        )
        skip_yolo_subtarget = bool(
            skip_yolo_subtarget_empty_offset
            or skip_yolo_subtarget_scrollbar
        )
        # EFP-verified constellation synth / neighbor / data_item is the click
        # target. efp_path_hit still refines via uia_yolo_subtarget for TEXT and
        # icon OCR twins (button caption glyphs, 展開節點, etc.).
        commit_efp_synth = uia_first_reason in (
            "landmark_efp_synth_hit",
            "landmark_efp_neighbor_hit",
            "uia_data_item_name_hit",
        )
        # In-hub twin gate: the subtarget path may only use a twin whose anchor
        # can lie inside the matched UIA hub. A whole-screen fallback anchored
        # on a distant landmark must never be applied to a box in the hub.
        in_hub_twin_fb: Any | None = None
        skip_in_hub_twin = False
        if (
            uia_first_chosen is not None
            and ocr_fallback is not None
            and not (skip_yolo_subtarget or commit_efp_synth)
        ):
            in_hub_twin_fb, in_hub_twin_reason = _select_in_hub_twin(
                ocr_fallback,
                tuple(int(v) for v in uia_first_chosen.bbox),
            )
            if in_hub_twin_fb is None:
                skip_in_hub_twin = True
                _log_info(
                    "move_mouse uia_yolo_subtarget skipped: "
                    f"{in_hub_twin_reason}; using UIA hit "
                    f"center=[{uia_first_chosen.cx},{uia_first_chosen.cy}]"
                )
        if uia_first_chosen is not None and (
            ocr_fallback is None
            or skip_yolo_subtarget
            or commit_efp_synth
            or skip_in_hub_twin
        ):
            if constellation_yolo_dets:
                detections = _sort_detections_reading_order(
                    [*uia_dets, *constellation_yolo_dets]
                )
            else:
                detections = _sort_detections_reading_order(uia_dets)
            yolo_s_hit = float(constellation_yolo_timing.get("yolo_s", 0.0))
            ocr_s_hit = float(constellation_yolo_timing.get("ocr_s", 0.0))
            icon_ocr_hit = float(
                constellation_yolo_timing.get("icon_ocr_retry_s", 0.0)
            )
            vision_timing = {
                "capture_s": capture_s,
                "uia_first_s": uia_first_s,
                "yolo_s": yolo_s_hit,
                "line_s": float(constellation_yolo_timing.get("line_s", 0.0)),
                "uia_input_s": float(
                    constellation_yolo_timing.get("uia_input_s", 0.0)
                ),
                "uia_scrollbar_s": float(
                    constellation_yolo_timing.get("uia_scrollbar_s", 0.0)
                ),
                "uia_text_s": float(
                    constellation_yolo_timing.get("uia_text_s", 0.0)
                ),
                "ocr_s": ocr_s_hit,
                "icon_ocr_retry_s": icon_ocr_hit,
                "total_s": (
                    float(capture_s)
                    + float(uia_first_s)
                    + yolo_s_hit
                    + ocr_s_hit
                    + icon_ocr_hit
                ),
                "vision_path": (
                    "uia_yolo_constellation_efp"
                    if constellation_yolo_dets
                    else "uia"
                ),
                "uia_first_hit": True,
            }
            for key in (
                "ocr_roi",
                "ocr_rois",
                "ocr_roi_pad",
                "ocr_reused",
                "ocr_fresh",
                "uia_text_orphans",
                "uia_text_ocr_skipped",
                "debug_layers",
                "debug_layers_by_monitor",
            ):
                if key in constellation_yolo_timing:
                    vision_timing[key] = constellation_yolo_timing[key]
            _notify_replay_vision_path(vision_timing.get("vision_path"))
            ocr_pendings = []
            if commit_efp_synth and ocr_fallback is not None:
                _log_info(
                    f"move_mouse uia_first={uia_first_reason}; "
                    "commit synth/neighbor, skip ocr_fallback"
                )
            elif skip_yolo_subtarget and ocr_fallback is not None:
                if skip_yolo_subtarget_empty_offset:
                    _log_info(
                        "move_mouse uia_first=hit; skip uia_yolo_subtarget "
                        "for empty-EFP relative-offset"
                    )
                else:
                    _log_info(
                        "move_mouse uia_first=hit; skip uia_yolo_subtarget"
                    )
            else:
                _log_info(
                    "move_mouse uia_first=hit; skipping YOLO"
                    if not constellation_yolo_dets
                    else "move_mouse uia_first=hit; constellation YOLO+landmark "
                    "OCR already ran"
                )
        elif uia_first_chosen is not None and ocr_fallback is not None:
            # Repaired YOLO step: UIA picked a real FindAll pane/item; YOLO
            # picks expand vs text inside that box.
            # Defer OCR so a unique in-box box of the fallback target class can
            # skip it (even when nearby landmarks inflate the OCR plan to both
            # TEXT and ELEMENT). Multiple in-box boxes of that class need OCR.
            # ``sub_fb`` is the twin cleared by ``_select_in_hub_twin`` (the
            # recorded ``in_hub_twin`` or a legacy fallback whose anchor fits
            # the hub). ``ocr_fallback`` stays the whole-screen fallback.
            sub_fb = in_hub_twin_fb if in_hub_twin_fb is not None else ocr_fallback
            fb_plan = _mouse_vision_plan(
                sub_fb.instruction,
                list(sub_fb.nearby_objects) or None,
            )
            (
                fb_anchor,
                _fb_dx,
                _fb_dy,
                _fb_nearby,
                _fb_char,
                _fb_occ,
                _fb_track,
            ) = parse_mouse_target_instruction(sub_fb.instruction)
            _notify_replay_phase("選取 · 子目標", vision_path="uia_yolo_subtarget")
            subtarget_yolo_roi = _subtarget_yolo_roi_screen_xyxy(uia_first_chosen)
            # Subtarget twins are text / icon glyphs inside the hub; the live UIA
            # input/scrollbar FindAll never feeds them (and found 0 boxes in 5s+).
            sub_scan_needed, _sub_scan_reason = _live_uia_scan_needed(
                sub_fb.instruction,
                list(sub_fb.nearby_objects) or None,
                None,
            )
            vision = await asyncio.to_thread(
                _finish_captured_mouse_candidates,
                monitor_indices,
                image_paths,
                captured,
                capture_s,
                yolo_conf_threshold,
                ocr_class_ids=fb_plan.ocr_class_ids,
                refine_with_uia=False,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                yolo_roi_screen=subtarget_yolo_roi,
                landmark_geometry=sub_fb.landmark_geometry,
                defer_ocr=True,
                **_live_uia_scan_kwargs(sub_scan_needed),
                **_yolo_prefetch_kwargs(yolo_prefetch),
            )
            (
                monitor_indices,
                image_paths,
                captured,
                yolo_detections,
                vision_timing,
            ) = vision
            _note_capture(captured)
            vision_timing["vision_path"] = "uia_yolo_subtarget"
            _notify_replay_vision_path("uia_yolo_subtarget")
            vision_timing["uia_first_hit"] = True
            deferred_pendings = _extract_deferred_ocr_pendings(vision_timing)
            if vision_timing.get("uia_first_pending") and not deferred_pendings:
                _log_info(
                    "move_mouse uia_yolo_subtarget ocr deferred but "
                    "_ocr_pending missing; using debug_layers for unique-box"
                )
            ocr_pendings = []
            preferred_cls = _uia_yolo_subtarget_preferred_class(fb_anchor)
            efp_subtarget_hit = False
            efp_subtarget_required_miss = False
            efp_fallback_det: UiDetection | None = None
            efp_gate_hub: UiDetection | None = None
            do_in_hub_ocr = False
            # Class set used for empty-pool paint-lag retries and EFP probing.
            if preferred_cls is not None:
                in_hub_probe_ids: frozenset[int] = frozenset({int(preferred_cls)})
            elif fb_plan.ocr_class_ids:
                in_hub_probe_ids = frozenset(
                    int(v) for v in fb_plan.ocr_class_ids
                )
            else:
                in_hub_probe_ids = frozenset(
                    {YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}
                )
            if not is_offset_click:
                in_hub_probe = _yolo_boxes_inside_uia_for_classes(
                    uia_first_chosen,
                    deferred_pendings,
                    vision_timing,
                    in_hub_probe_ids,
                )
                for empty_attempt in range(1, int(EMPTY_IN_HUB_YOLO_MAX_EXTRA) + 1):
                    if in_hub_probe:
                        break
                    # The recapture replaces ``vision_timing`` / ``capture_s``;
                    # bank the pass being discarded so timing stays whole.
                    _fold_prior_vision_pass(
                        prior_vision_passes,
                        vision_timing,
                        capture_s,
                        label=f"empty_pool_retry_{empty_attempt}",
                    )
                    (
                        monitor_indices,
                        image_paths,
                        captured,
                        yolo_detections,
                        vision_timing,
                        deferred_pendings,
                        capture_s,
                    ) = await _recapture_deferred_subtarget_yolo(
                        click_window=click_window,
                        caption_roi_screen=caption_roi_screen,
                        landmark_geometry=ocr_fallback.landmark_geometry,
                        yolo_conf_threshold=yolo_conf_threshold,
                        ocr_class_ids=fb_plan.ocr_class_ids,
                        note_capture=_note_capture,
                        yolo_roi_screen=subtarget_yolo_roi,
                        **_live_uia_scan_kwargs(sub_scan_needed),
                    )
                    if (
                        vision_timing.get("uia_first_pending")
                        and not deferred_pendings
                    ):
                        _log_info(
                            "move_mouse uia_yolo_subtarget ocr deferred but "
                            "_ocr_pending missing; using debug_layers "
                            "for unique-box"
                        )
                    in_hub_probe = _yolo_boxes_inside_uia_for_classes(
                        uia_first_chosen,
                        deferred_pendings,
                        vision_timing,
                        in_hub_probe_ids,
                    )
                    _log_info(
                        "move_mouse uia_yolo_subtarget empty_pool_retry "
                        f"attempt={empty_attempt} pool={len(in_hub_probe)}"
                    )
            if _recorded_efp_present(recorded_efp_name, recorded_efp_value):
                # Prefer live EFP Name/Value over OCR twin text for in-pane
                # disambiguation (e.g. 下載 vs 圖片 inside one Explorer pane).
                # Non-offset: EFP only gates the row; OCR/unique still picks the
                # twin glyph inside a padded leaf rect.
                efp_class_ids = in_hub_probe_ids
                efp_pool = _yolo_boxes_inside_uia_for_classes(
                    uia_first_chosen,
                    deferred_pendings,
                    vision_timing,
                    efp_class_ids,
                )
                if is_offset_click:
                    # Relative-offset: probe in-hub YOLO boxes and the
                    # offset synth point (empty-space destination). Soft-miss
                    # only when both miss — not when the in-hub pool is empty.
                    offset_synth = (
                        int(uia_first_chosen.cx) + int(offset_dx),
                        int(uia_first_chosen.cy) + int(offset_dy),
                    )
                    efp_det, efp_pt, efp_reason = (
                        _verify_geometry_candidates_with_efp(
                            efp_pool,
                            synth=offset_synth,
                            geom_det=None,
                            recorded_name=recorded_efp_name,
                            recorded_value=recorded_efp_value,
                            control_type_token=control_type_token,
                            recorded_efp_parents=recorded_efp_parents,
                        )
                    )
                    if efp_reason == "hit" and efp_det is not None:
                        uia_yolo_subtarget_chosen = efp_det
                        uia_yolo_subtarget_method = "uia_yolo_subtarget_efp"
                        if _offset_synth_lands_on_glyph(efp_det, offset_synth):
                            # The hub-relative offset only addresses this
                            # nested glyph; click its center, not center+offset.
                            offset_dx = 0
                            offset_dy = 0
                        detections = _sort_detections_reading_order(
                            [*uia_dets, *yolo_detections, efp_det]
                        )
                        efp_subtarget_hit = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp "
                            f"center=[{efp_det.cx},{efp_det.cy}] "
                            f"pool={len(efp_pool)} "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                    elif efp_reason == "synth_hit" and efp_pt is not None:
                        synth_det = _synth_detection_at_point(
                            efp_pt,
                            text=(
                                str(recorded_efp_name or "").strip() or None
                            ),
                        )
                        uia_yolo_subtarget_chosen = synth_det
                        uia_yolo_subtarget_method = (
                            "uia_yolo_subtarget_efp_synth"
                        )
                        # Synth already includes the instruction offset.
                        offset_dx = 0
                        offset_dy = 0
                        detections = _sort_detections_reading_order(
                            [*uia_dets, *yolo_detections, synth_det]
                        )
                        efp_subtarget_hit = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp_synth "
                            f"point=[{efp_pt[0]},{efp_pt[1]}] "
                            f"pool={len(efp_pool)} "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                    else:
                        efp_subtarget_required_miss = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp_miss "
                            f"pool={len(efp_pool)}; soft-miss "
                            "(skip unique_box_skip_ocr) "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                elif efp_pool:
                    efp_det, _efp_pt, efp_reason = (
                        _verify_geometry_candidates_with_efp(
                            efp_pool,
                            synth=(
                                int(uia_first_chosen.cx),
                                int(uia_first_chosen.cy),
                            ),
                            geom_det=None,
                            recorded_name=recorded_efp_name,
                            recorded_value=recorded_efp_value,
                            control_type_token=control_type_token,
                            recorded_efp_parents=recorded_efp_parents,
                        )
                    )
                    if efp_reason != "miss" and efp_det is not None:
                        # Gate only — do not commit pool det; OCR/unique picks
                        # the twin inside the padded leaf. FindAll hubs clamp
                        # to intersection(FindAll, EFP leaf) so parent panes
                        # like CoreInput cannot replace the Name leaf.
                        efp_fallback_det = efp_det
                        _leaf_name, _leaf_value, leaf_bbox = _probe_efp_leaf_at(
                            int(efp_det.cx), int(efp_det.cy)
                        )
                        efp_gate_hub = _subtarget_hub_for_efp_gate(
                            leaf_bbox=leaf_bbox,
                            uia_hub=uia_first_chosen,
                        )
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp gate "
                            f"fallback_center=[{efp_det.cx},{efp_det.cy}] "
                            f"gate={list(efp_gate_hub.bbox)!r} "
                            f"leaf_bbox="
                            f"{list(leaf_bbox) if leaf_bbox else None!r} "
                            f"pool={len(efp_pool)} "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                    else:
                        efp_subtarget_required_miss = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp_miss "
                            f"pool={len(efp_pool)}; soft-miss "
                            "(skip unique_box_skip_ocr) "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                else:
                    efp_subtarget_required_miss = True
                    _log_info(
                        "move_mouse uia_yolo_subtarget_efp_miss "
                        "pool=0; soft-miss (skip unique_box_skip_ocr) "
                        f"recorded_name={recorded_efp_name!r} "
                        f"recorded_value={recorded_efp_value!r}"
                    )
            if efp_subtarget_hit:
                pass
            elif efp_subtarget_required_miss:
                # Recorded EFP was required and missed. When UIA-first already
                # EFP-verified the hub (constellation / data_item name) or the
                # hub came from Name FindAll, keep that hub — do not clear into
                # OCR twin. FindAll soft-miss still tries OCR-inside under the
                # hub; verified constellation commits the hub center.
                # Other unverified hubs still adopt OCR-twin fallthrough.
                uia_yolo_subtarget_chosen = None
                if _keep_uia_first_on_subtarget_efp_soft_miss(
                    uia_first_reason, hub_source=hub_source
                ):
                    detections = _sort_detections_reading_order(
                        [*uia_dets, *yolo_detections, uia_first_chosen]
                    )
                    _log_info(
                        "move_mouse uia_yolo_subtarget_efp soft_miss; "
                        f"keeping UIA center reason={uia_first_reason!r}"
                    )
                else:
                    uia_first_chosen = None
                    _log_info(
                        "move_mouse uia_yolo_subtarget_efp soft_miss; "
                        "clearing uia_first for YOLO fallthrough; "
                        "adopting ocr_fallback instruction"
                    )
                    fb_fields = _mouse_select_fields_from_ocr_fallback_instruction(
                        ocr_fallback.instruction,
                        list(ocr_fallback.nearby_objects) or None,
                    )
                    instruction_text = str(fb_fields["instruction_text"])
                    nearby_objects = fb_fields["nearby_objects"]
                    landmark_geometry = ocr_fallback.landmark_geometry
                    if hub_source is None:
                        hub_source = _normalize_hub_source(
                            getattr(ocr_fallback, "hub_source", None)
                        )
                    recorded_anchor_match = bool(fb_fields["recorded_anchor_match"])
                    control_type_token = fb_fields["control_type_token"]
                    vision_mode = str(fb_fields["vision_mode"] or "")
                    vision_plan = fb_fields["vision_plan"]
                    allow_uia_select = bool(fb_fields["allow_uia_select"])
                    filter_by_control_type = bool(
                        fb_fields["filter_by_control_type"]
                    )
                    anchor = str(fb_fields["anchor"] or "")
                    offset_dx = int(fb_fields["offset_dx"])
                    offset_dy = int(fb_fields["offset_dy"])
                    offset_from_twin_fallback = True
                    char_target = fb_fields["char_target"]
                    char_occurrence = int(fb_fields["char_occurrence"] or 0)
                    track_percent = fb_fields["track_percent"]
                    match_anchor = str(fb_fields["match_anchor"] or "")
                    nearby_hints = list(fb_fields["nearby_hints"])
                    nearby_labels = list(fb_fields["nearby_labels"])
                    nearby_phrases = list(fb_fields["nearby_phrases"])
            else:
                do_in_hub_ocr = True
            if do_in_hub_ocr and uia_first_chosen is not None:
                sub_hub = (
                    efp_gate_hub
                    if efp_gate_hub is not None
                    else uia_first_chosen
                )
                toggle_opposite_id = _toggle_subtarget_opposite_icon_id(fb_anchor)
                unique_box: UiDetection | None = None
                if (
                    preferred_cls is not None
                    and toggle_opposite_id is None
                    and not require_ocr_input
                ):
                    unique_box = _unique_yolo_box_inside_uia(
                        sub_hub,
                        deferred_pendings,
                        vision_timing,
                        preferred_cls,
                    )
                if unique_box is not None:
                    # Backstop: only treat the sole in-hub box as the twin
                    # anchor when the twin offset keeps the click inside the
                    # hub. Otherwise the anchor is not this box; run OCR.
                    twin_dx, twin_dy = _twin_offsets_from_ocr_fallback(sub_fb)
                    twin_point = (
                        int(unique_box.cx) + int(twin_dx),
                        int(unique_box.cy) + int(twin_dy),
                    )
                    if not _leaf_bbox_contains_point(
                        uia_first_chosen.bbox, twin_point[0], twin_point[1]
                    ):
                        _log_info(
                            "move_mouse uia_yolo_subtarget unique_box_skip_ocr "
                            "rejected: twin offset leaves hub "
                            f"box=[{unique_box.cx},{unique_box.cy}] "
                            f"offset=({twin_dx},{twin_dy}) "
                            f"hub={list(uia_first_chosen.bbox)!r}; "
                            "running OCR"
                        )
                        unique_box = None
                if unique_box is not None:
                    chosen, method = _choose_uia_yolo_subtarget_in_hub(
                        hub=sub_hub,
                        labeled_detections=[],
                        anchor=fb_anchor,
                        preferred_cls=preferred_cls,
                        efp_fallback=efp_fallback_det,
                        unique_unlabeled=unique_box,
                    )
                    uia_yolo_subtarget_chosen = chosen
                    uia_yolo_subtarget_method = method
                    if chosen is not None:
                        twin_containment_hub = uia_first_chosen
                        adopted = _adopt_twin_glyph_offsets(
                            method=method,
                            ocr_fallback=sub_fb,
                        )
                        if adopted is not None:
                            offset_dx, offset_dy, offset_from_twin_fallback = (
                                adopted
                            )
                    detections = _sort_detections_reading_order(
                        [*uia_dets, *yolo_detections, unique_box]
                    )
                    _log_info(
                        "move_mouse uia_yolo_subtarget unique_box_skip_ocr "
                        f"anchor={fb_anchor!r} "
                        f"class_id={unique_box.class_id} "
                        f"center=[{unique_box.cx},{unique_box.cy}]"
                        + (
                            f" gate={list(sub_hub.bbox)!r}"
                            if efp_gate_hub is not None
                            else ""
                        )
                    )
                else:
                    force_cls_ids: frozenset[int] | set[int]
                    if preferred_cls is not None:
                        force_cls_ids = frozenset({int(preferred_cls)})
                    else:
                        force_cls_ids = (
                            frozenset(int(v) for v in fb_plan.ocr_class_ids)
                            if fb_plan.ocr_class_ids
                            else frozenset()
                        )
                    in_hub_pool = (
                        _subtarget_yolo_boxes_in_hub(
                            sub_hub,
                            deferred_pendings,
                            vision_timing,
                            force_cls_ids,
                        )
                        if force_cls_ids
                        else []
                    )
                    ocr_finished_for_subtarget = False
                    if deferred_pendings:
                        yolo_detections, vision_timing = await asyncio.to_thread(
                            _finish_deferred_ocr_pendings,
                            deferred_pendings,
                            timing_base=vision_timing,
                            vision_path="uia_yolo_subtarget",
                        )
                        capture_s = float(vision_timing.get("capture_s", 0.0))
                        vision_timing["vision_path"] = "uia_yolo_subtarget"
                        _notify_replay_vision_path("uia_yolo_subtarget")
                        vision_timing["uia_first_hit"] = True
                        ocr_finished_for_subtarget = True
                    elif (
                        preferred_cls is not None
                        and (
                            _subtarget_should_force_ocr_finish(
                                pending_count=0,
                                in_hub_count=len(in_hub_pool),
                                require_ocr_single_box=(
                                    toggle_opposite_id is not None
                                ),
                            )
                            or _subtarget_must_ocr_before_efp_fallback(
                                preferred_cls=preferred_cls,
                                unique_box=None,
                                efp_fallback=efp_fallback_det,
                                pending_count=0,
                                in_hub_count=len(in_hub_pool),
                                ocr_already_finished=False,
                            )
                        )
                    ):
                        # Pending lost / unlabeled geometry — re-finish so twin
                        # OCR can run before any EFP ocr_miss pane fallback.
                        _log_info(
                            "move_mouse uia_yolo_subtarget force_ocr "
                            "multi_box pending_missing "
                            f"n={len(in_hub_pool)} "
                            f"class_id={int(preferred_cls)} "
                            f"efp_fallback={efp_fallback_det is not None}"
                        )
                        # This re-run overwrites the phase keys below; bank the
                        # superseded pass (no new capture: frames are reused).
                        _fold_prior_vision_pass(
                            prior_vision_passes,
                            vision_timing,
                            0.0,
                            label="force_ocr",
                        )
                        force_vision = await asyncio.to_thread(
                            _finish_captured_mouse_candidates,
                            monitor_indices,
                            image_paths,
                            captured,
                            capture_s,
                            yolo_conf_threshold,
                            ocr_class_ids=fb_plan.ocr_class_ids,
                            refine_with_uia=False,
                            click_window=click_window,
                            caption_roi_screen=caption_roi_screen,
                            yolo_roi_screen=subtarget_yolo_roi,
                            landmark_geometry=ocr_fallback.landmark_geometry,
                            defer_ocr=False,
                            **_live_uia_scan_kwargs(sub_scan_needed),
                        )
                        (
                            monitor_indices,
                            image_paths,
                            captured,
                            yolo_detections,
                            force_timing,
                        ) = force_vision
                        _note_capture(captured)
                        capture_s = float(
                            force_timing.get("capture_s", capture_s)
                        )
                        for key in (
                            "yolo_s",
                            "line_s",
                            "uia_input_s",
                            "uia_scrollbar_s",
                            "uia_text_s",
                            "ocr_s",
                            "icon_ocr_retry_s",
                            "ocr_reused",
                            "ocr_fresh",
                            "ocr_roi",
                            "ocr_roi_pad",
                            "debug_layers",
                            "debug_layers_by_monitor",
                        ):
                            if key in force_timing:
                                vision_timing[key] = force_timing[key]
                        vision_timing["vision_path"] = "uia_yolo_subtarget"
                        _notify_replay_vision_path("uia_yolo_subtarget")
                        vision_timing["uia_first_hit"] = True
                        vision_timing["uia_yolo_subtarget_force_ocr"] = True
                        ocr_finished_for_subtarget = True
                    choose_efp_fallback = efp_fallback_det
                    if choose_efp_fallback is not None and require_ocr_input:
                        _log_info(
                            "move_mouse uia_yolo_subtarget skip_efp_fallback; "
                            "input hub requires OCR twin match"
                        )
                        choose_efp_fallback = None
                    # Refuse unlabeled EFP ocr_miss when OCR never ran.
                    if (
                        choose_efp_fallback is not None
                        and not ocr_finished_for_subtarget
                        and preferred_cls is not None
                    ):
                        _log_info(
                            "move_mouse uia_yolo_subtarget skip_efp_fallback; "
                            "OCR not finished for preferred twin"
                        )
                        choose_efp_fallback = None
                    opposite_toggle_det: UiDetection | None = None
                    if (
                        toggle_opposite_id is not None
                        and ocr_finished_for_subtarget
                    ):
                        toggle_classes = (
                            frozenset({int(preferred_cls)})
                            if preferred_cls is not None
                            else fb_plan.ocr_class_ids
                        )
                        target_icon_id = _toggle_subtarget_icon_id(fb_anchor)
                        target_hits = (
                            _in_hub_exact_icon_matches(
                                sub_hub,
                                yolo_detections,
                                target_icon_id,
                                ocr_class_ids=toggle_classes,
                            )
                            if target_icon_id
                            else []
                        )
                        if not target_hits:
                            opposite_hits = _in_hub_exact_icon_matches(
                                sub_hub,
                                yolo_detections,
                                toggle_opposite_id,
                                ocr_class_ids=toggle_classes,
                            )
                            if len(opposite_hits) == 1:
                                opposite_toggle_det = opposite_hits[0]
                    if opposite_toggle_det is not None:
                        chosen = opposite_toggle_det
                        method = "uia_yolo_subtarget_already_in_state"
                        uia_yolo_subtarget_chosen = chosen
                        uia_yolo_subtarget_method = method
                        skip_following_actions = True
                        skip_reason = f"already_in_state:{toggle_opposite_id}"
                        twin_containment_hub = uia_first_chosen
                        detections = _sort_detections_reading_order(
                            [*uia_dets, *yolo_detections, chosen]
                        )
                        _log_info(
                            "move_mouse uia_yolo_subtarget already_in_state "
                            f"anchor={fb_anchor!r} "
                            f"opposite={toggle_opposite_id!r} "
                            f"center=[{chosen.cx},{chosen.cy}] "
                            f"gate={list(sub_hub.bbox)!r}; "
                            "moving mouse and canceling following actions"
                        )
                    else:
                        chosen, method = _choose_uia_yolo_subtarget_in_hub(
                            hub=sub_hub,
                            labeled_detections=yolo_detections,
                            anchor=fb_anchor,
                            preferred_cls=preferred_cls,
                            efp_fallback=choose_efp_fallback,
                            ocr_class_ids=fb_plan.ocr_class_ids,
                        )
                        uia_yolo_subtarget_chosen = chosen
                        uia_yolo_subtarget_method = method
                        if chosen is not None:
                            twin_containment_hub = uia_first_chosen
                            adopted = _adopt_twin_glyph_offsets(
                                method=method,
                                ocr_fallback=sub_fb,
                            )
                            if adopted is not None:
                                (
                                    offset_dx,
                                    offset_dy,
                                    offset_from_twin_fallback,
                                ) = adopted
                        detections = _sort_detections_reading_order(
                            [
                                *uia_dets,
                                *yolo_detections,
                                *([chosen] if chosen is not None else []),
                            ]
                        )
                        if (
                            chosen is not None
                            and method == "uia_yolo_subtarget_efp_ocr"
                        ):
                            _log_info(
                                "move_mouse uia_yolo_subtarget_efp_ocr "
                                f"anchor={fb_anchor!r} "
                                f"center=[{chosen.cx},{chosen.cy}] "
                                f"gate={list(sub_hub.bbox)!r} "
                                f"text={chosen.text!r} "
                                f"icons={chosen.icons!r}"
                            )
                        elif (
                            chosen is not None
                            and method == "uia_yolo_subtarget_efp"
                        ):
                            _log_info(
                                "move_mouse uia_yolo_subtarget_efp "
                                f"center=[{chosen.cx},{chosen.cy}] "
                                f"gate={list(sub_hub.bbox)!r} "
                                "ocr_miss fallback "
                                f"recorded_name={recorded_efp_name!r} "
                                f"recorded_value={recorded_efp_value!r}"
                            )
                        elif chosen is not None:
                            _log_info(
                                "move_mouse uia_yolo_subtarget hit "
                                f"anchor={fb_anchor!r} "
                                f"center=[{chosen.cx},{chosen.cy}] "
                                f"text={chosen.text!r} "
                                f"icons={chosen.icons!r}"
                            )
                        else:
                            if (
                                str(uia_first_chosen.uia_control_type or "")
                                .strip()
                                .lower()
                                == "document"
                                and _fb_dx == 0
                                and _fb_dy == 0
                            ):
                                _log_info(
                                    "move_mouse uia_yolo_subtarget miss "
                                    f"anchor={fb_anchor!r} "
                                    f"hub={list(sub_hub.bbox)!r}; "
                                    "document hub subtarget miss; falling back to YOLO+OCR"
                                )
                                uia_first_chosen = None
                            else:
                                _log_info(
                                    "move_mouse uia_yolo_subtarget miss "
                                    f"anchor={fb_anchor!r} "
                                    f"hub={list(sub_hub.bbox)!r}; "
                                    "keeping UIA center"
                                )

    if uia_first_chosen is None:
        # Defer leftover OCR only when a UIA soft-select might skip it.
        # （YOLO+OCR）never commits via UIA, so OCR must run during capture
        # (and overlaps the parallel UIA replay-repair walk when present).
        # Nearby-landmark OCR after a UIA-first miss still keeps the amber path
        # on UIA; flip to YOLO+OCR only when the *click target* commits below.
        defer_ocr = bool(allow_uia_select)
        live_vision_path = (
            "uia" if (uia_first_measured or defer_ocr) else "yolo_ocr"
        )
        _notify_replay_phase(
            "選取 · YOLO" if defer_ocr else "選取 · OCR",
            vision_path=live_vision_path,
        )
        main_scan_needed, _main_scan_reason = _live_uia_scan_needed(
            instruction_text,
            nearby_objects,
            control_type_token,
            track_percent=track_percent,
        )
        if grabbed_frames:
            vision = await asyncio.to_thread(
                _finish_captured_mouse_candidates,
                monitor_indices,
                image_paths,
                captured,
                capture_s,
                yolo_conf_threshold,
                ocr_class_ids=vision_plan.ocr_class_ids,
                refine_with_uia=True,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                landmark_geometry=landmark_geometry,
                defer_ocr=False,
                **_live_uia_scan_kwargs(main_scan_needed),
            )
        else:
            vision = await asyncio.to_thread(
                _capture_and_detect_mouse_candidates,
                yolo_conf_threshold,
                ocr_class_ids=vision_plan.ocr_class_ids,
                refine_with_uia=vision_plan.refine_with_uia,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                landmark_geometry=landmark_geometry,
                defer_ocr=defer_ocr,
                **_live_uia_scan_kwargs(main_scan_needed),
            )
        monitor_indices, image_paths, captured, detections, vision_timing = vision
        _note_capture(captured)
        capture_s = float(vision_timing.get("capture_s", 0.0))
        if grabbed_frames:
            vision_timing["vision_path"] = live_vision_path
            _notify_replay_vision_path(live_vision_path)
            ocr_pendings = []
        else:
            vision_timing["vision_path"] = live_vision_path
            _notify_replay_vision_path(live_vision_path)
            ocr_pending_raw = vision_timing.pop("_ocr_pending", None)
            ocr_pendings = (
                list(ocr_pending_raw)
                if isinstance(ocr_pending_raw, list) and ocr_pending_raw
                else []
            )
            if (
                vision_timing.get("uia_first_pending")
                and not ocr_pendings
            ):
                _log_info(
                    "move_mouse ocr deferred flag set but _ocr_pending missing; "
                    "text OCR will not run"
                )

    def _timing_meta(*, select_s: float, select_phase: str) -> dict[str, Any]:
        timing_vision = dict(vision_timing)
        if uia_first_measured:
            timing_vision["uia_first_s"] = uia_first_s
        built = _build_move_mouse_timing(
            total_s=time.perf_counter() - total_started,
            capture_s=capture_s,
            vision=timing_vision,
            parse_s=parse_s,
            select_s=select_s,
            select_phase=select_phase,
            prior_passes=prior_vision_passes or None,
        )
        if yolo_prefetch is not None:
            # ``yolo_s`` above is only the time blocked on the prefetch; the
            # rest overlapped the UIA lookup.
            prefetch_fields = yolo_prefetch.timing_fields()
            built.update(prefetch_fields)
            _log_info(
                "move_mouse yolo prefetch summary "
                + " ".join(f"{k}={v}" for k, v in prefetch_fields.items())
            )
        return built

    # No-window callers still finish a deferred OCR pass. A click-window UIA hit
    # already set ``uia_first_chosen`` and must not be replaced.
    if (
        allow_uia_select
        and uia_first_chosen is None
        and ocr_pendings
        and detections
    ):
        uia_first_chosen, uia_first_reason = _try_uia_first_unique_select(
            detections,
            anchor=match_anchor,
            nearby_hints=nearby_hints,
            nearby_labels=nearby_labels,
            nearby_phrases=nearby_phrases,
            filter_by_control_type=filter_by_control_type,
            control_type_token=control_type_token,
            recorded_anchor=recorded_anchor_match,
            landmark_geometry=landmark_geometry,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            hub_source=hub_source,
            recorded_efp_parents=recorded_efp_parents,
        )
        if uia_first_chosen is None:
            _log_info(f"move_mouse uia_first miss reason={uia_first_reason}")
            # Still landmark/candidate labeling; path flips at YOLO target commit.
            pending_path = (
                "uia" if (uia_first_measured or allow_uia_select) else "yolo_ocr"
            )
            detections, vision_timing = await asyncio.to_thread(
                _finish_deferred_ocr_pendings,
                ocr_pendings,
                timing_base=vision_timing,
                vision_path=pending_path,
            )
            capture_s = float(vision_timing.get("capture_s", 0.0))
            vision_timing["vision_path"] = pending_path
            _notify_replay_vision_path(pending_path)
            _write_yolo_ocr_sidecars(
                captured, image_paths, detections, vision_timing
            )
            if detections:
                _log_info(
                    "move_mouse all_ocr_candidates (after deferred OCR):\n"
                    + _format_ui_candidates_text(detections, include_geometry=True)
                )
        else:
            # Soft-select recovered UIA; leftover OCR is skipped. Path stayed UIA
            # during the deferred YOLO capture — keep / reaffirm it here.
            vision_timing["uia_first_hit"] = True
            vision_timing["vision_path"] = "uia"
            vision_timing.pop("uia_first_pending", None)
            ocr_pendings = []
            _notify_replay_phase("選取 · EFP路徑", vision_path="uia")
            _log_info("move_mouse uia_first=hit; skipping leftover OCR")
    elif ocr_pendings and not detections:
        # Should not happen (pending implies partial candidates), but finish anyway.
        pending_path = (
            "uia" if (uia_first_measured or allow_uia_select) else "yolo_ocr"
        )
        detections, vision_timing = await asyncio.to_thread(
            _finish_deferred_ocr_pendings,
            ocr_pendings,
            timing_base=vision_timing,
            vision_path=pending_path,
        )
        capture_s = float(vision_timing.get("capture_s", 0.0))
        vision_timing["vision_path"] = pending_path
        ocr_pendings = []
    elif ocr_pendings and not allow_uia_select:
        # Safety net: （YOLO+OCR）normally runs OCR during capture (defer_ocr=
        # False). If a pending still arrives, finish it before select/repair.
        # After UIA-first, keep UIA on the badge until the target commits.
        pending_path = "uia" if uia_first_measured else "yolo_ocr"
        detections, vision_timing = await asyncio.to_thread(
            _finish_deferred_ocr_pendings,
            ocr_pendings,
            timing_base=vision_timing,
            vision_path=pending_path,
        )
        capture_s = float(vision_timing.get("capture_s", 0.0))
        vision_timing["vision_path"] = pending_path
        ocr_pendings = []
        _write_yolo_ocr_sidecars(
            captured, image_paths, detections, vision_timing
        )
        if detections:
            _log_info(
                "move_mouse all_ocr_candidates (after deferred OCR):\n"
                + _format_ui_candidates_text(detections, include_geometry=True)
            )

    if repair_yolo:
        from src.recorder.uia_replay_repair import attempt_uia_replay_repair

        if ocr_pendings:
            detections, vision_timing = await asyncio.to_thread(
                _finish_deferred_ocr_pendings,
                ocr_pendings,
                timing_base=vision_timing,
                vision_path="yolo_ocr",
            )
            capture_s = float(vision_timing.get("capture_s", 0.0))
            vision_timing["vision_path"] = "yolo_ocr"
            ocr_pendings = []
        assert repair_request is not None
        # Empty labeled pools: repair chooses via ElementFromPoint + OCR confirm.
        repaired = attempt_uia_replay_repair(
            repair_request,
            click_window,
            [],
            _labeled_ocr_confirm_boxes(detections),
            uia_scrollbar_boxes=[],
            uia_input_boxes=[],
            live_uia_snapshot=None,
        )
        if repaired is not None:
            gx, gy, repair_meta = repaired
            image_path = image_paths[0] if image_paths else ""
            repair_meta["anchor_instruction"] = instruction_text
            repair_meta["nearby_objects"] = nearby_phrases
            repair_meta["screenshot_path"] = image_path
            repair_meta["screenshot_paths"] = image_paths
            efp_s = repair_meta.get("element_from_point_s")
            if isinstance(efp_s, (int, float)) and not isinstance(efp_s, bool):
                vision_timing["element_from_point_s"] = float(efp_s)
            efp_n = repair_meta.get("element_from_point_n")
            if isinstance(efp_n, int) and not isinstance(efp_n, bool):
                vision_timing["element_from_point_n"] = int(efp_n)
            select_phase = "uia_replay_repair"
            # Same-run: YOLO already ran for this step — prefer a unique
            # in-box sub-target (expand glyph vs label) like later UIA runs.
            target_kind = str(repair_meta.get("target_kind") or "")
            bbox_raw = repair_meta.get("target_bbox")
            if (
                target_kind not in ("scrollbar", "input")
                and isinstance(bbox_raw, dict)
                and detections
            ):
                try:
                    uia_box = (
                        int(bbox_raw["x"]),
                        int(bbox_raw["y"]),
                        int(bbox_raw["w"]),
                        int(bbox_raw["h"]),
                    )
                except (KeyError, TypeError, ValueError):
                    uia_box = None
                if uia_box is not None and uia_box[2] > 0 and uia_box[3] > 0:
                    uia_shell = _detection_from_bbox(
                        uia_box,
                        YOLO_CLASS_TEXT,
                        text=str(repair_meta.get("target_text") or ""),
                        source="uia",
                    )
                    subtargets = _yolo_subtargets_inside_uia(
                        uia_shell,
                        detections,
                        match_anchor,
                        ocr_class_ids=vision_plan.ocr_class_ids,
                    )
                    if len(subtargets) == 1:
                        chosen = subtargets[0]
                        gx, gy = chosen.cx, chosen.cy
                        select_phase = "uia_yolo_subtarget"
                        repair_meta["selection_method"] = "uia_yolo_subtarget"
                        repair_meta["class_name"] = chosen.class_name
                        repair_meta["target_kind"] = chosen.class_name
                        repair_meta["target_text"] = chosen.text or ""
                        repair_meta["target_icons"] = chosen.icons or []
                        repair_meta["image_center"] = {"x": gx, "y": gy}
                        repair_meta["resolved_center"] = {"x": gx, "y": gy}
                        repair_meta["target_bbox"] = {
                            "x": chosen.bbox[0],
                            "y": chosen.bbox[1],
                            "w": chosen.bbox[2],
                            "h": chosen.bbox[3],
                        }
                        vision_timing["vision_path"] = "uia_yolo_subtarget"
                        _notify_replay_vision_path("uia_yolo_subtarget")
                        _log_info(
                            "move_mouse uia_replay_repair yolo_subtarget hit "
                            f"anchor={match_anchor!r} "
                            f"center=[{gx},{gy}] "
                            f"text={chosen.text!r} icons={chosen.icons!r}"
                        )
                    else:
                        _log_info(
                            "move_mouse uia_replay_repair yolo_subtarget miss "
                            f"anchor={match_anchor!r} n={len(subtargets)}; "
                            "keeping UIA repair center"
                        )
            repair_meta["timing"] = _timing_meta(
                select_s=0.0, select_phase=select_phase
            )
            return _pack(gx, gy, repair_meta)

    selection_method: str | None = None
    if uia_first_chosen is not None:
        select_started = time.perf_counter()
        if uia_yolo_subtarget_chosen is not None:
            chosen = uia_yolo_subtarget_chosen
            selection_method = uia_yolo_subtarget_method
            select_phase = uia_yolo_subtarget_method
            hub_for_twin = twin_containment_hub or uia_first_chosen
            # Twin center must stay inside the EFP hub; else discard twin.
            if (
                str(selection_method or "") != "uia_yolo_subtarget_efp_synth"
                and not _leaf_bbox_contains_point(
                    hub_for_twin.bbox, int(chosen.cx), int(chosen.cy)
                )
            ):
                _log_info(
                    "move_mouse twin center outside EFP hub; keeping hub "
                    f"twin=[{chosen.cx},{chosen.cy}] "
                    f"hub={list(hub_for_twin.bbox)!r}"
                )
                chosen = uia_first_chosen
                if uia_first_reason in (
                    "landmark_efp_hit",
                    "landmark_efp_synth_hit",
                    "landmark_efp_neighbor_hit",
                    "uia_data_item_name_hit",
                    "efp_path_hit",
                ):
                    selection_method = uia_first_reason
                    select_phase = uia_first_reason
                else:
                    selection_method = "uia_first_unique"
                    select_phase = "select_unique"
                if offset_from_twin_fallback:
                    offset_dx = 0
                    offset_dy = 0
                    offset_from_twin_fallback = False
                twin_containment_hub = None
            elif str(selection_method or "") in _TWIN_GLYPH_SUBTARGET_METHODS:
                twin_containment_hub = hub_for_twin
        else:
            chosen = uia_first_chosen
            if uia_first_reason in (
                "landmark_efp_hit",
                "landmark_efp_synth_hit",
                "landmark_efp_neighbor_hit",
                "uia_data_item_name_hit",
                "efp_path_hit",
            ):
                selection_method = uia_first_reason
                select_phase = uia_first_reason
            else:
                selection_method = "uia_first_unique"
                select_phase = "select_unique"
            # Twin-relative offset must not apply to a bare hub.
            if offset_from_twin_fallback:
                _log_info(
                    "move_mouse clear twin-relative offset on hub keep "
                    f"dx={offset_dx} dy={offset_dy}"
                )
                offset_dx = 0
                offset_dy = 0
                offset_from_twin_fallback = False
        idx = 0
        selected_text = chosen.text
        select_s = time.perf_counter() - select_started
        nearby_matches: list[UiDetection] = []
        # Jump to resolve / meta construction (same as unique path below).
        resolved_x = chosen.cx + offset_dx
        resolved_y = chosen.cy + offset_dy
        char_center: dict[str, int] | None = None
        if char_target:
            char_point = _resolve_char_target_point(
                chosen,
                captured,
                char_target,
                char_occurrence=char_occurrence,
            )
            if char_point is not None:
                resolved_x, resolved_y = char_point
                char_center = {"x": resolved_x, "y": resolved_y}
            else:
                _log_info(
                    "move_mouse char target fallback to anchor center "
                    f"char={char_target!r} occurrence={char_occurrence} "
                    f"anchor=[{chosen.cx},{chosen.cy}]"
                )
        elif track_percent is not None and chosen.class_name == "scrollbar":
            resolved_x, resolved_y = point_from_scrollbar_percent(
                chosen.bbox, track_percent
            )
        elif twin_containment_hub is not None and not _leaf_bbox_contains_point(
            twin_containment_hub.bbox, int(resolved_x), int(resolved_y)
        ):
            clamped_x, clamped_y, clamp_mode = _contain_twin_point_in_hub(
                resolved_x, resolved_y, twin_containment_hub.bbox
            )
            _log_info(
                "move_mouse clamp twin+offset into EFP hub "
                f"from=[{resolved_x},{resolved_y}] "
                f"to=[{clamped_x},{clamped_y}] mode={clamp_mode} "
                f"hub={list(twin_containment_hub.bbox)!r}"
            )
            resolved_x, resolved_y = clamped_x, clamped_y
            offset_dx = int(resolved_x) - int(chosen.cx)
            offset_dy = int(resolved_y) - int(chosen.cy)
        image_path = image_paths[0] if image_paths else ""
        overlay = _live_html_overlay_fields(
            chosen,
            detections,
            nearby_matches,
            nearby_hints,
        )
        meta = {
            "selected_index": idx,
            "class_name": chosen.class_name,
            "image_center": {"x": chosen.cx, "y": chosen.cy},
            "resolved_center": {"x": resolved_x, "y": resolved_y},
            "relative_offset": {"dx": offset_dx, "dy": offset_dy},
            "track_percent": track_percent,
            "char_target": char_target,
            "char_occurrence": char_occurrence,
            "anchor_instruction": instruction_text,
            "nearby_objects": nearby_phrases,
            "screenshot_path": image_path,
            "screenshot_paths": image_paths,
            "target_kind": chosen.class_name,
            "target_text": chosen.text or "",
            "target_icons": chosen.icons or [],
            "target_bbox": {
                "x": chosen.bbox[0],
                "y": chosen.bbox[1],
                "w": chosen.bbox[2],
                "h": chosen.bbox[3],
            },
            "peer_bboxes": overlay["peer_bboxes"],
            "landmarks": overlay["landmarks"],
            "selection_method": selection_method,
            "timing": _timing_meta(
                select_s=select_s, select_phase=select_phase
            ),
        }
        if selected_text is not None:
            meta["selected_text"] = selected_text
        if char_center is not None:
            meta["char_center"] = char_center
        return _pack(resolved_x, resolved_y, meta)

    # UIA-first missed (or never ran): the click target is now YOLO+OCR.
    # Landmark OCR above may have kept the amber path on UIA — flip only here.
    vision_timing["vision_path"] = "yolo_ocr"
    vision_timing["uia_first_hit"] = False
    _notify_replay_vision_path("yolo_ocr")

    if not detections:
        if similarity_match_required():
            _log_info(
                "move_mouse: no YOLO candidates; similarity match required, "
                "skipping Gemma ROI fallback"
            )
            return _pack(None)
        # Stage B: Gemma ROI → YOLO/OCR on crop → index pick.
        _log_info(
            "move_mouse: no YOLO candidates; trying Gemma ROI + YOLO-on-crop fallback"
        )
        from cua_mcp.gemma_roi_refine import resolve_target_via_gemma_roi

        select_started = time.perf_counter()
        grounded = await resolve_target_via_gemma_roi(
            instruction_text,
            image_paths=image_paths,
            monitor_indices=monitor_indices,
            captured=captured,
            yolo_conf_threshold=yolo_conf_threshold,
        )
        select_s = time.perf_counter() - select_started
        if grounded is None:
            _log_info("move_mouse: Gemma ROI fallback found nothing")
            return _pack(None)
        gx, gy, roi_meta = grounded
        gx = int(gx) + offset_dx
        gy = int(gy) + offset_dy
        meta = dict(roi_meta)
        meta["relative_offset"] = {"dx": offset_dx, "dy": offset_dy}
        meta["resolved_center"] = {"x": gx, "y": gy}
        meta["anchor_instruction"] = instruction_text
        meta["nearby_objects"] = nearby_phrases
        meta["char_target"] = char_target
        meta["char_occurrence"] = char_occurrence
        meta["track_percent"] = track_percent
        meta["timing"] = _timing_meta(select_s=select_s, select_phase="gemma_roi")
        return _pack(gx, gy, meta)

    anchor_matches, nearby_matches = _filter_mouse_candidates(
        detections,
        match_anchor,
        nearby_labels,
        recorded_anchor=recorded_anchor_match,
    )
    _log_info(
        f"move_mouse after_filter anchor={len(anchor_matches)} "
        f"nearby={len(nearby_matches)} "
        f"anchor={match_anchor!r} nearby_labels={nearby_phrases!r}"
    )
    _log_move_mouse_detections("after_filter anchor_matches", anchor_matches)
    _log_move_mouse_detections("after_filter nearby_matches", nearby_matches)

    _log_replay_nearby_landmark_coverage(detections, nearby_hints)

    selected_text: str | None = None
    select_phase = "select"
    select_started = time.perf_counter()
    is_offset_click = bool(offset_dx or offset_dy) or _is_relative_offset_position(
        instruction_text
    )

    # Empty-space / relative-offset clicks: prefer constellation over raw pixels.
    if (
        similarity_match_required()
        and landmark_geometry is not None
        and is_offset_click
    ):
        geom_hit = _resolve_with_landmark_geometry(
            detections,
            landmark_geometry,
            anchor=anchor,
            nearby_hints=nearby_hints,
            synth_only=True,
        )
        if geom_hit is not None:
            _geom_det, geom_point, geom_method = geom_hit
            if _synth_point_within_bounds(
                geom_point,
                captured=captured,
                click_window=click_window,
            ):
                select_s = time.perf_counter() - select_started
                _log_info(
                    "move_mouse: landmark geometry synth for offset click "
                    f"point=[{geom_point[0]},{geom_point[1]}] "
                    f"(ignoring raw pixel offset dx={offset_dx} dy={offset_dy})"
                )
                return _pack(_landmark_geometry_synth_meta(
                    point=geom_point,
                    offset_dx=0,
                    offset_dy=0,
                    track_percent=track_percent,
                    char_target=char_target,
                    char_occurrence=char_occurrence,
                    instruction_text=instruction_text,
                    nearby_phrases=nearby_phrases,
                    image_paths=image_paths,
                    selection_method=geom_method,
                    timing=_timing_meta(
                        select_s=select_s, select_phase=geom_method
                    ),
                ))
            _log_info(
                "move_mouse: landmark_geometry_synth_out_of_bounds "
                f"point=[{geom_point[0]},{geom_point[1]}] "
                "(offset click; continuing select)"
            )

    # On-object text + constellation: radius gate, then highest similarity.
    # Never synth-click text; miss falls through to top-similarity / LLM.
    used_geometry = False
    if (
        similarity_match_required()
        and landmark_geometry is not None
        and _anchor_is_text(anchor)
        and not is_offset_click
    ):
        text_hit = _resolve_text_anchor_with_landmark_geometry(
            detections,
            landmark_geometry,
            match_anchor=match_anchor,
            recorded_anchor=recorded_anchor_match,
        )
        if text_hit is not None:
            chosen, _geom_point, selection_method = text_hit
            idx = _index_or_append_detection(detections, chosen)
            select_phase = selection_method
            used_geometry = True
            _log_info(
                "move_mouse: text landmark geometry radius-similarity pick "
                f"center=[{chosen.cx},{chosen.cy}] method={selection_method} "
                f"anchor={match_anchor!r}"
            )

    if used_geometry:
        pass
    elif not anchor_matches:
        # On-object text anchors must still resolve via OCR/similarity (or the
        # radius-similarity path above). Non-text may still snap to a near-synth
        # detection / landmark-unique; bare constellation synth is refused.
        if (
            similarity_match_required()
            and _anchor_is_text(anchor)
            and not is_offset_click
        ):
            _log_info(
                "move_mouse: no similarity match for text anchor; "
                "failing step (no constellation synth for 文字)"
            )
            return _pack(None)
        if (
            similarity_match_required()
            and landmark_geometry is not None
            and not _anchor_is_text(anchor)
        ):
            geom_hit = _resolve_with_landmark_geometry(
                detections,
                landmark_geometry,
                anchor=anchor,
                nearby_hints=nearby_hints,
            )
            if geom_hit is not None:
                geom_det, geom_point, geom_method = geom_hit
                if geom_det is not None:
                    chosen = geom_det
                    idx = detections.index(geom_det)
                    selection_method = geom_method
                    select_phase = geom_method
                    _log_info(
                        "move_mouse: landmark geometry pick "
                        f"center=[{chosen.cx},{chosen.cy}] method={geom_method}"
                    )
                else:
                    # On-object: never click bare synth (empty-space uses
                    # synth_only above). Defend against stale (None, synth) hits.
                    _log_info(
                        "move_mouse: landmark_geometry_synth_refused "
                        f"point=[{geom_point[0]},{geom_point[1]}] "
                        "(on-object; no near detection)"
                    )
        unique = _unique_target_from_landmarks(
            detections,
            nearby_hints,
            anchor=anchor,
        )
        if unique is not None and selection_method is None:
            chosen = unique
            idx = detections.index(unique)
            selection_method = "landmark_unique"
            select_phase = "landmark_unique"
            _log_info(
                "move_mouse: landmark-unique fallback "
                f"center=[{chosen.cx},{chosen.cy}] "
                f"nearby_labels={nearby_phrases!r}"
            )
        elif selection_method is not None:
            pass
        elif similarity_match_required():
            _log_info(
                "move_mouse: no similarity anchor matches; similarity match required, "
                "skipping visual one-pass fallback"
            )
            return _pack(None)
        else:
            # Stage A: similarity miss but detections exist → Gemma pick among all.
            _log_info(
                "move_mouse: no similarity anchor matches; "
                "trying visual one-pass fallback over all detections"
            )
            from cua_mcp.gemma_roi_refine import pick_candidate_with_gemma

            try:
                idx, selected_text, chosen = await pick_candidate_with_gemma(
                    instruction_text,
                    detections,
                    image_paths,
                )
            except Exception as exc:
                _log_info(
                    "move_mouse: visual one-pass fallback failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                return _pack(None)
            selection_method = "visual_one_pass_fallback"
            select_phase = "visual_one_pass"
            _log_info(
                "move_mouse: visual one-pass fallback "
                f"index={idx} text={selected_text!r} center=[{chosen.cx},{chosen.cy}]"
            )
            nearby_matches = []
    else:
        before_nearby = len(anchor_matches)
        admitted_unknowns = _admit_unknown_icon_peers(
            detections,
            anchor_matches,
            nearby_matches,
            nearby_hints,
            anchor=anchor,
        )
        if admitted_unknowns:
            centers = ", ".join(f"({d.cx},{d.cy})" for d in admitted_unknowns)
            _log_info(
                "move_mouse: admitted blank unknown icon peers "
                f"count={len(admitted_unknowns)} centers=[{centers}] "
                f"labeled_anchors={before_nearby}"
            )
            anchor_matches = _merge_anchor_detections(
                anchor_matches, admitted_unknowns
            )
        after_admit = len(anchor_matches)
        anchor_matches = _prefilter_anchors_by_nearby(
            anchor_matches, nearby_matches, nearby_hints
        )
        if len(anchor_matches) != before_nearby or admitted_unknowns:
            _log_info(
                "move_mouse nearby prefilter "
                f"anchors {before_nearby} -> {after_admit} admitted -> "
                f"{len(anchor_matches)} nearby_labels={nearby_phrases!r}"
            )
        _log_move_mouse_detections("anchors_after_nearby", anchor_matches)

        # Cache replay with recorded constellation: prefer geometry over LLM pick
        # (e.g. multiple 輸入欄 class matches). On-object text uses the
        # radius-similarity path above (never synth among anchors).
        # When recorded ElementFromPoint Name/Value is present, verify (and
        # retry nearer candidates) before committing the geometry pick.
        if (
            similarity_match_required()
            and landmark_geometry is not None
            and not _anchor_is_text(anchor)
            and not is_offset_click
        ):
            geom_hit = _resolve_with_landmark_geometry(
                detections,
                landmark_geometry,
                anchor=anchor,
                nearby_hints=nearby_hints,
                candidate_pool=anchor_matches,
            )
            if geom_hit is not None:
                geom_det, geom_point, geom_method = geom_hit
                efp_present = _recorded_efp_present(
                    recorded_efp_name, recorded_efp_value
                )
                hard_efp = _efp_gate_required_for_hub(
                    instruction=instruction_text,
                    anchor=match_anchor or anchor,
                    control_type_token=control_type_token,
                    recorded_efp_name=recorded_efp_name,
                    recorded_efp_value=recorded_efp_value,
                )
                if hard_efp and uia_snapshot_was_empty:
                    # Dead UIA tree: do not let empty ElementFromPoint veto OCR.
                    hard_efp = False
                    _log_info(
                        "move_mouse: soft EFP gate after empty UIA snapshot "
                        f"vision_mode={vision_mode!r}"
                    )
                skip_geom_after_hard_miss = False
                if efp_present:
                    efp_det, efp_point, efp_reason = (
                        _verify_geometry_candidates_with_efp(
                            list(anchor_matches),
                            synth=geom_point,
                            geom_det=geom_det,
                            recorded_name=recorded_efp_name,
                            recorded_value=recorded_efp_value,
                            control_type_token=control_type_token,
                            recorded_efp_parents=recorded_efp_parents,
                        )
                    )
                    if efp_reason == "hit" and efp_det is not None:
                        chosen = efp_det
                        idx = _index_or_append_detection(detections, efp_det)
                        selection_method = "landmark_geometry_efp_pick"
                        select_phase = selection_method
                        used_geometry = True
                        _log_info(
                            "move_mouse: landmark geometry EFP pick among anchors "
                            f"center=[{chosen.cx},{chosen.cy}] "
                            f"pool={len(anchor_matches)}"
                        )
                    elif efp_reason == "synth_hit" and efp_point is not None:
                        efp_resolved = (
                            int(efp_point[0]) + int(offset_dx),
                            int(efp_point[1]) + int(offset_dy),
                        )
                        if _synth_point_within_bounds(
                            efp_resolved,
                            captured=captured,
                            click_window=click_window,
                        ):
                            select_s = time.perf_counter() - select_started
                            _log_info(
                                "move_mouse: landmark geometry EFP synth among anchors "
                                f"point=[{efp_point[0]},{efp_point[1]}] "
                                f"pool={len(anchor_matches)}"
                            )
                            return _pack(_landmark_geometry_synth_meta(
                                point=efp_point,
                                offset_dx=offset_dx,
                                offset_dy=offset_dy,
                                track_percent=track_percent,
                                char_target=char_target,
                                char_occurrence=char_occurrence,
                                instruction_text=instruction_text,
                                nearby_phrases=nearby_phrases,
                                image_paths=image_paths,
                                selection_method="landmark_geometry_efp_synth",
                                timing=_timing_meta(
                                    select_s=select_s,
                                    select_phase="landmark_geometry_efp_synth",
                                ),
                            ))
                        _log_info(
                            "move_mouse: landmark_geometry_synth_out_of_bounds "
                            f"point=[{efp_resolved[0]},{efp_resolved[1]}] "
                            "(efp synth; continuing select)"
                        )
                        skip_geom_after_hard_miss = True
                    elif hard_efp:
                        _log_info(
                            "move_mouse: landmark_geometry_efp_miss among anchors "
                            f"vision_mode={vision_mode!r} pool={len(anchor_matches)}"
                        )
                        if vision_mode == "uia":
                            # Geometry/UIA locate failed Name/Value gate.
                            return _pack(None)
                        # yolo_ocr hard gate: skip geometry commit; continue select.
                        skip_geom_after_hard_miss = True
                    else:
                        _log_info(
                            "move_mouse: landmark_geometry_efp_miss soft_input_hub "
                            f"vision_mode={vision_mode!r} pool={len(anchor_matches)}; "
                            "commit geometry without EFP"
                        )
                if not used_geometry and not skip_geom_after_hard_miss:
                    if geom_det is not None:
                        chosen = geom_det
                        idx = detections.index(geom_det)
                        selection_method = geom_method
                        select_phase = geom_method
                        used_geometry = True
                        _log_info(
                            "move_mouse: landmark geometry pick among anchors "
                            f"center=[{chosen.cx},{chosen.cy}] method={geom_method} "
                            f"pool={len(anchor_matches)}"
                        )
                    else:
                        _log_info(
                            "move_mouse: landmark_geometry_synth_refused "
                            f"point=[{geom_point[0]},{geom_point[1]}] "
                            f"pool={len(anchor_matches)} "
                            "(on-object; no near detection)"
                        )

        selection_done = bool(used_geometry)
        if (
            not selection_done
            and _recorded_efp_present(recorded_efp_name, recorded_efp_value)
            and anchor_matches
        ):
            # Recorded press-time Name/Value: prefer live EFP among the shortlist.
            # Input/scrollbar hubs soft-miss into unique/LLM; labeled hubs hard-fail.
            hard_efp = _efp_gate_required_for_hub(
                instruction=instruction_text,
                anchor=match_anchor or anchor,
                control_type_token=control_type_token,
                recorded_efp_name=recorded_efp_name,
                recorded_efp_value=recorded_efp_value,
            )
            if hard_efp and uia_snapshot_was_empty:
                hard_efp = False
                _log_info(
                    "move_mouse: soft EFP gate after empty UIA snapshot "
                    f"vision_mode={vision_mode!r} pool={len(anchor_matches)}"
                )
            mean_cx = int(
                round(sum(int(d.cx) for d in anchor_matches) / len(anchor_matches))
            )
            mean_cy = int(
                round(sum(int(d.cy) for d in anchor_matches) / len(anchor_matches))
            )
            efp_det, _efp_point, efp_reason = _verify_geometry_candidates_with_efp(
                list(anchor_matches),
                synth=(mean_cx, mean_cy),
                geom_det=None,
                recorded_name=recorded_efp_name,
                recorded_value=recorded_efp_value,
                control_type_token=control_type_token,
                recorded_efp_parents=recorded_efp_parents,
            )
            if efp_reason == "hit" and efp_det is not None:
                chosen = efp_det
                idx = _index_or_append_detection(detections, efp_det)
                selection_method = "anchor_efp_pick"
                select_phase = selection_method
                selection_done = True
                _log_info(
                    "move_mouse: anchor_efp_pick "
                    f"center=[{chosen.cx},{chosen.cy}] pool={len(anchor_matches)}"
                )
                # Refine to in-hub YOLO/OCR twin when available; apply twin offset.
                empty_efp_space = bool(
                    (
                        bool(offset_dx or offset_dy)
                        or _is_relative_offset_position(instruction_text)
                    )
                    and not _recorded_efp_present(
                        recorded_efp_name, recorded_efp_value
                    )
                )
                hub_fb: Any | None = None
                if ocr_fallback is not None and not empty_efp_space:
                    hub_fb, hub_fb_reason = _select_in_hub_twin(
                        ocr_fallback,
                        tuple(int(v) for v in chosen.bbox),
                    )
                    if hub_fb is None:
                        _log_info(
                            "move_mouse: anchor_efp_pick twin skipped: "
                            f"{hub_fb_reason}"
                        )
                        if offset_from_twin_fallback:
                            offset_dx = 0
                            offset_dy = 0
                            offset_from_twin_fallback = False
                if hub_fb is not None:
                    fb_anchor_ref = str(
                        parse_mouse_target_instruction(
                            str(hub_fb.instruction or "")
                        )[0]
                        or ""
                    )
                    preferred_cls = _uia_yolo_subtarget_preferred_class(
                        fb_anchor_ref
                    )
                    twin, twin_method = _choose_uia_yolo_subtarget_in_hub(
                        hub=chosen,
                        labeled_detections=list(detections),
                        anchor=fb_anchor_ref,
                        preferred_cls=preferred_cls,
                        efp_fallback=None,
                        ocr_class_ids=(
                            frozenset({int(preferred_cls)})
                            if preferred_cls is not None
                            else None
                        ),
                    )
                    if twin is not None and _leaf_bbox_contains_point(
                        chosen.bbox, int(twin.cx), int(twin.cy)
                    ):
                        hub_before_twin = chosen
                        chosen = twin
                        idx = _index_or_append_detection(detections, twin)
                        selection_method = twin_method
                        select_phase = twin_method
                        twin_containment_hub = hub_before_twin
                        adopted = _adopt_twin_glyph_offsets(
                            method=twin_method,
                            ocr_fallback=hub_fb,
                        )
                        if adopted is not None:
                            offset_dx, offset_dy, offset_from_twin_fallback = (
                                adopted
                            )
                        _log_info(
                            "move_mouse: anchor_efp_pick twin refine "
                            f"method={twin_method} "
                            f"center=[{chosen.cx},{chosen.cy}] "
                            f"offset=[{offset_dx},{offset_dy}]"
                        )
                    elif offset_from_twin_fallback:
                        _log_info(
                            "move_mouse: anchor_efp_pick no unique twin; "
                            "clear twin-relative offset on hub "
                            f"dx={offset_dx} dy={offset_dy}"
                        )
                        offset_dx = 0
                        offset_dy = 0
                        offset_from_twin_fallback = False
            elif hard_efp:
                soft_painted_icon = _soft_efp_miss_for_painted_icon(
                    instruction=instruction_text,
                    anchor=match_anchor or anchor,
                    control_type_token=control_type_token,
                    recorded_efp_name=recorded_efp_name,
                    anchor_matches=list(anchor_matches),
                )
                if soft_painted_icon:
                    _log_info(
                        "move_mouse: anchor_efp_miss soft_painted_icon "
                        f"pool={len(anchor_matches)} "
                        f"recorded_name={recorded_efp_name!r} "
                        f"recorded_value={recorded_efp_value!r}; continue select"
                    )
                else:
                    _log_info(
                        "move_mouse: anchor_efp_miss "
                        f"pool={len(anchor_matches)} "
                        f"recorded_name={recorded_efp_name!r} "
                        f"recorded_value={recorded_efp_value!r}"
                    )
                    return _pack(None)
            else:
                _log_info(
                    "move_mouse: anchor_efp_miss soft_input_hub "
                    f"pool={len(anchor_matches)} "
                    f"recorded_name={recorded_efp_name!r} "
                    f"recorded_value={recorded_efp_value!r}; continue select"
                )
        if not selection_done:
            if len(anchor_matches) == 1:
                idx = 0
                chosen = anchor_matches[0]
                select_phase = "select_unique"
                _log_info(
                    "move_mouse: single anchor candidate after filter; "
                    "skipping LLM pick"
                )
            else:
                pool_idx, selected_text = await _select_center_with_llm(
                    anchor,
                    anchor_matches,
                    image_paths,
                    neighbor_candidates=nearby_matches,
                    nearby_labels=nearby_phrases,
                )
                idx = pool_idx
                chosen = anchor_matches[pool_idx]
                select_phase = "llm_pick"
                _log_info(
                    f"move_mouse: LLM picked index={pool_idx} "
                    f"text={selected_text!r} center=[{chosen.cx},{chosen.cy}]"
                )
    select_s = time.perf_counter() - select_started

    # similar_function_describe runs on move_mouse_visual only (see visual_mouse.py).

    if (
        offset_from_twin_fallback
        and str(selection_method or "") not in _TWIN_GLYPH_SUBTARGET_METHODS
        and twin_containment_hub is None
    ):
        _log_info(
            "move_mouse clear twin-relative offset without twin commit "
            f"dx={offset_dx} dy={offset_dy} method={selection_method!r}"
        )
        offset_dx = 0
        offset_dy = 0
        offset_from_twin_fallback = False

    resolved_x = chosen.cx + offset_dx
    resolved_y = chosen.cy + offset_dy
    char_center: dict[str, int] | None = None
    if char_target:
        char_point = _resolve_char_target_point(
            chosen,
            captured,
            char_target,
            char_occurrence=char_occurrence,
        )
        if char_point is not None:
            resolved_x, resolved_y = char_point
            char_center = {"x": resolved_x, "y": resolved_y}
            _log_info(
                "move_mouse char target applied "
                f"char={char_target!r} occurrence={char_occurrence} "
                f"resolved=[{resolved_x},{resolved_y}]"
            )
        else:
            _log_info(
                "move_mouse char target fallback to anchor center "
                f"char={char_target!r} occurrence={char_occurrence} "
                f"anchor=[{chosen.cx},{chosen.cy}]"
            )
    elif track_percent is not None:
        scrollbar = chosen
        if chosen.class_name != "scrollbar":
            scrollbar = next(
                (det for det in anchor_matches if det.class_name == "scrollbar"),
                chosen,
            )
        if scrollbar.class_name == "scrollbar":
            resolved_x, resolved_y = point_from_scrollbar_percent(
                scrollbar.bbox, track_percent
            )
            chosen = scrollbar
            _log_info(
                "move_mouse scrollbar track percent applied "
                f"percent={track_percent} "
                f"bbox={list(scrollbar.bbox)} "
                f"resolved=[{resolved_x},{resolved_y}]"
            )
        elif offset_dx or offset_dy:
            _log_info(
                "move_mouse relative offset applied "
                f"dx={offset_dx} dy={offset_dy} "
                f"anchor=[{chosen.cx},{chosen.cy}] resolved=[{resolved_x},{resolved_y}]"
            )
    elif offset_dx or offset_dy:
        _log_info(
            "move_mouse relative offset applied "
            f"dx={offset_dx} dy={offset_dy} "
            f"anchor=[{chosen.cx},{chosen.cy}] resolved=[{resolved_x},{resolved_y}]"
        )

    if twin_containment_hub is not None and not _leaf_bbox_contains_point(
        twin_containment_hub.bbox, int(resolved_x), int(resolved_y)
    ):
        clamped_x, clamped_y, clamp_mode = _contain_twin_point_in_hub(
            resolved_x, resolved_y, twin_containment_hub.bbox
        )
        _log_info(
            "move_mouse clamp twin+offset into EFP hub "
            f"from=[{resolved_x},{resolved_y}] "
            f"to=[{clamped_x},{clamped_y}] mode={clamp_mode} "
            f"hub={list(twin_containment_hub.bbox)!r}"
        )
        resolved_x, resolved_y = clamped_x, clamped_y
        offset_dx = int(resolved_x) - int(chosen.cx)
        offset_dy = int(resolved_y) - int(chosen.cy)

    # YOLO+OCR fallthrough: same EFP Name/Value + parents gate as UIA-first.
    # Labeled hubs hard-fail; input/scrollbar keep soft Name/Value but parents
    # still veto. Empty UIA snapshot softens Name/Value only.
    if _recorded_efp_sidecar_present(
        recorded_efp_name,
        recorded_efp_value,
        recorded_efp_parents,
        recorded_efp_control_type,
        recorded_efp_toggle_state,
    ):
        hard_nv = _efp_gate_required_for_hub(
            instruction=instruction_text,
            anchor=match_anchor or anchor,
            control_type_token=control_type_token,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
        )
        if hard_nv and uia_snapshot_was_empty:
            hard_nv = False
            _log_info(
                "move_mouse: soft YOLO EFP name/value after empty UIA snapshot "
                f"vision_mode={vision_mode!r} center=[{chosen.cx},{chosen.cy}]"
            )
        gate_hwnd: int | None = None
        if click_window:
            try:
                from src.recorder.window_snapshot import find_matching_click_window

                live_win = find_matching_click_window(click_window)
                if live_win is not None and int(live_win.hwnd or 0) > 0:
                    gate_hwnd = int(live_win.hwnd)
            except Exception:
                gate_hwnd = None
        if not _efp_identity_and_parents_agree_at(
            int(chosen.cx),
            int(chosen.cy),
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            recorded_efp_parents=recorded_efp_parents,
            recorded_efp_control_type=recorded_efp_control_type,
            recorded_efp_toggle_state=recorded_efp_toggle_state,
            hwnd=gate_hwnd,
            require_name_value=hard_nv,
            log_prefix="move_mouse yolo_ocr_efp_gate",
        ):
            _log_info(
                "move_mouse: yolo_ocr_efp_gate_miss "
                f"center=[{chosen.cx},{chosen.cy}] "
                f"phase={select_phase!r} "
                f"recorded_name={recorded_efp_name!r} "
                f"recorded_value={recorded_efp_value!r} "
                f"require_name_value={hard_nv}"
            )
            return _pack(None)

    image_path = image_paths[0] if image_paths else ""
    overlay = _live_html_overlay_fields(
        chosen,
        detections,
        nearby_matches,
        nearby_hints,
    )
    meta: dict[str, Any] = {
        "selected_index": idx,
        "class_name": chosen.class_name,
        "image_center": {"x": chosen.cx, "y": chosen.cy},
        "resolved_center": {"x": resolved_x, "y": resolved_y},
        "relative_offset": {"dx": offset_dx, "dy": offset_dy},
        "track_percent": track_percent,
        "char_target": char_target,
        "char_occurrence": char_occurrence,
        "anchor_instruction": instruction_text,
        "nearby_objects": nearby_phrases,
        "screenshot_path": image_path,
        "screenshot_paths": image_paths,
        "target_kind": chosen.class_name,
        "target_text": chosen.text or "",
        "target_icons": chosen.icons or [],
        "target_bbox": {
            "x": chosen.bbox[0],
            "y": chosen.bbox[1],
            "w": chosen.bbox[2],
            "h": chosen.bbox[3],
        },
        "peer_bboxes": overlay["peer_bboxes"],
        "landmarks": overlay["landmarks"],
        "timing": _timing_meta(select_s=select_s, select_phase=select_phase),
    }
    if selected_text is not None:
        meta["selected_text"] = selected_text
    if char_center is not None:
        meta["resolved_char_center"] = char_center
    if selection_method is not None:
        meta["selection_method"] = selection_method
    return _pack(resolved_x, resolved_y, meta)


async def resolve_mouse_point(
    instruction: str,
    *,
    nearby_objects: list[str] | None = None,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    click_window: dict[str, Any] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
) -> tuple[int, int, dict[str, Any]]:
    """
    Capture selected monitor(s), build YOLO+OCR candidates, filter and pick via LLM.

    Instruction parsing overlaps with capture+YOLO+OCR (see ``find_mouse_point``).

    ``nearby_objects`` are optional landmark labels for spatial disambiguation.
    They are merged with any （附近有…） labels parsed from ``instruction``.

    Returns ``(global_x, global_y, metadata)`` in virtual-desktop pixel space.
    Raises ``ValueError`` when the target is not found.
    """
    found = await find_mouse_point(
        instruction,
        nearby_objects=nearby_objects,
        yolo_conf_threshold=yolo_conf_threshold,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        hub_source=hub_source,
        recorded_efp_parents=recorded_efp_parents,
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
    )
    if found is None:
        raise ValueError(RECORDED_ANCHOR_MISS_MESSAGE)
    return found
