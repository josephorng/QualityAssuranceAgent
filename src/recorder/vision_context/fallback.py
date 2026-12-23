"""Rank detections near a point, scrollbar promotion, YOLO/OCR fallback and in-hub twin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
from PIL import Image

if TYPE_CHECKING:
    import numpy as np

from cua_mcp.color_spatial_segment import (
    ColorSegmentResult,
    load_color_segment_params,
    segment_image_by_color,
    spatial_region_rank_for_detections,
)
from cua_mcp.scrollbar_arrows import (
    point_in_bbox,
)
from cua_mcp.select_ui_element import UiDetection, _format_ui_candidates_text
from src.recorder.vision_context.detections import (
    _candidate_text_from_dicts,
    _detection_to_dict,
    _candidate_bbox_tuple,
)
from src.recorder.vision_context.nearest import (
    _nearest_candidates,
)
from src.recorder.vision_context.click_primary import (
    ensure_click_primary_candidate,
    _promote_click_primary_detections,
)
from src.recorder.vision_context.field_hints import (
    format_field_context_hint,
)
from src.recorder.vision_context.nearby_hints import (
    _annotate_clicked_char_target,
)
from src.recorder.vision_context.uia_ranking import (
    _ui_detection_to_segment,
)
from src.recorder.vision_context.scrollbar_tracks import (
    _uia_content_leaf_owns_point,
    annotate_scrollbar_track,
)


def _yolo_ocr_fallback_vision_from_payload(
    block: dict[str, Any] | None,
    *,
    local_cursor: Any = None,
) -> dict[str, Any] | None:
    """Rebuild a compact YOLO+OCR twin vision from a persisted fallback block."""
    if not isinstance(block, dict):
        return None
    candidates = block.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    local = block.get("local_cursor", local_cursor)
    if isinstance(local, (list, tuple)) and len(local) == 2:
        cursor: tuple[int, int] | list[Any] | None = (int(local[0]), int(local[1]))
    else:
        cursor = local
    twin: dict[str, Any] = {
        "used_vision": True,
        "candidate_text": str(block.get("candidate_text") or ""),
        "local_cursor": cursor,
        "candidates": candidates,
        "detection_count": block.get("detection_count", len(candidates)),
        "field_context": format_field_context_hint(
            {
                "candidates": candidates,
                "local_cursor": cursor,
            }
        ),
        "vision_path": "yolo_ocr",
    }
    track = block.get("scrollbar_track")
    if isinstance(track, dict):
        twin["scrollbar_track"] = track
    return twin


def _persistable_yolo_ocr_fallback(vision: dict[str, Any] | None) -> dict[str, Any] | None:
    """JSON block stored beside primary candidates for a durable OCR twin."""
    if not isinstance(vision, dict):
        return None
    candidates = vision.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    block: dict[str, Any] = {
        "candidates": candidates,
        "candidate_text": str(vision.get("candidate_text") or ""),
        "detection_count": vision.get("detection_count", len(candidates)),
        "vision_path": "yolo_ocr",
    }
    local = vision.get("local_cursor")
    if isinstance(local, (list, tuple)) and len(local) == 2:
        block["local_cursor"] = [int(local[0]), int(local[1])]
    track = vision.get("scrollbar_track")
    if isinstance(track, dict):
        block["scrollbar_track"] = track
    return block


def _rank_detections_near_point(
    bgr: np.ndarray,
    all_detections: list[UiDetection],
    local_x: int,
    local_y: int,
) -> tuple[list[dict[str, Any]], str]:
    """Rank detections near a click and return candidate dicts + text."""
    if not all_detections:
        return [], ""
    segment_result: ColorSegmentResult | None = None
    try:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        segment_result = segment_image_by_color(
            Image.fromarray(rgb, mode="RGB"),
            params=load_color_segment_params(),
            detections=[_ui_detection_to_segment(det) for det in all_detections],
        )
    except Exception:
        segment_result = None
    nearest = _nearest_candidates(
        all_detections,
        local_x,
        local_y,
        segment_result=segment_result,
    )
    nearest = _promote_click_primary_detections(nearest, local_x, local_y)
    candidate_text = _format_ui_candidates_text(nearest) if nearest else ""
    spatial_ranks: dict[tuple[int, int, int, int], int] = {}
    if segment_result is not None and nearest:
        landmark_box = tuple(int(v) for v in nearest[0].bbox)
        spatial_ranks = spatial_region_rank_for_detections(
            landmark_box,
            segment_result,
            [_ui_detection_to_segment(det) for det in all_detections],
            cursor_xy=(local_x, local_y),
        )
    candidate_dicts = [
        _detection_to_dict(
            det,
            spatial_region_rank=spatial_ranks.get(tuple(int(v) for v in det.bbox), 0),
        )
        for det in nearest
    ]
    if candidate_dicts:
        _annotate_clicked_char_target(bgr, candidate_dicts, local_x, local_y)
    return candidate_dicts, candidate_text


def _demote_covering_scrollbars_owned_by_leaf(
    candidates: list[dict[str, Any]],
    *,
    local_x: int,
    local_y: int,
    content_leaf_detections: list[UiDetection],
) -> list[dict[str, Any]]:
    """Drop covering scrollbars when a tighter UIA content leaf owns the click.

    Keeps thin-bar scrollbars that are not owned by a smaller leaf. Returns the
    original list object when nothing is removed.
    """
    if not candidates or not content_leaf_detections:
        return candidates
    kept: list[dict[str, Any]] = []
    removed = False
    for cand in candidates:
        if not isinstance(cand, dict):
            kept.append(cand)
            continue
        if str(cand.get("class_name") or "").strip() != "scrollbar":
            kept.append(cand)
            continue
        bbox = _candidate_bbox_tuple(cand)
        if bbox is None or not point_in_bbox(local_x, local_y, bbox):
            kept.append(cand)
            continue
        if _uia_content_leaf_owns_point(
            content_leaf_detections,
            local_x,
            local_y,
            scrollbar_bbox=bbox,
        ):
            removed = True
            continue
        kept.append(cand)
    return kept if removed and kept else candidates


def _promote_scrollbar_track_candidate(
    candidates: list[dict[str, Any]],
    track: dict[str, Any],
) -> list[dict[str, Any]]:
    """Move a scrollbar matching ``track`` bbox to index 0 when present."""
    if not candidates or not isinstance(track, dict):
        return candidates
    track_bbox = track.get("bbox")
    if not (
        isinstance(track_bbox, (list, tuple)) and len(track_bbox) >= 4
    ):
        # Fall back: any scrollbar candidate as primary.
        for index, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                continue
            if str(cand.get("class_name") or "").strip() != "scrollbar":
                continue
            if index == 0:
                return candidates
            out = list(candidates)
            out.insert(0, out.pop(index))
            return out
        return candidates
    want = tuple(int(v) for v in track_bbox[:4])
    for index, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue
        if str(cand.get("class_name") or "").strip() != "scrollbar":
            continue
        bbox = _candidate_bbox_tuple(cand)
        if bbox is None:
            continue
        if tuple(int(v) for v in bbox[:4]) != want:
            continue
        if index == 0:
            return candidates
        out = list(candidates)
        out.insert(0, out.pop(index))
        return out
    # Track bbox may be the thumb; promote any scrollbar candidate.
    for index, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue
        if str(cand.get("class_name") or "").strip() != "scrollbar":
            continue
        if index == 0:
            return candidates
        out = list(candidates)
        out.insert(0, out.pop(index))
        return out
    return candidates


def _yolo_ocr_fallback_vision_from_detections(
    bgr: np.ndarray,
    detections: list[UiDetection],
    local_x: int,
    local_y: int,
    *,
    content_leaf_detections: list[UiDetection] | None = None,
) -> dict[str, Any] | None:
    """Build a compact YOLO+OCR twin vision ranked at the click point.

    When ``content_leaf_detections`` is provided (UIA primary path), those
    leaves participate in ``annotate_scrollbar_track``'s leaf-owns-point guard
    so Excel ``data_item`` cells do not become ``滾動條的N%處``. Covering
    scrollbars owned by such a leaf are then demoted so twin primary becomes a
    nearby YOLO/OCR landmark instead of bare ``滾動條``. When a track is kept,
    a scrollbar candidate is forced primary so the twin stays a bar hub.
    """
    if not detections:
        return None
    candidate_dicts, candidate_text = _rank_detections_near_point(
        bgr, detections, local_x, local_y
    )
    if not candidate_dicts:
        return None
    twin: dict[str, Any] = {
        "used_vision": True,
        "candidate_text": candidate_text,
        "local_cursor": (local_x, local_y),
        "candidates": candidate_dicts,
        "detection_count": len(detections),
        "field_context": format_field_context_hint(
            {
                "candidates": candidate_dicts,
                "local_cursor": (local_x, local_y),
            }
        ),
        "vision_path": "yolo_ocr",
    }
    leaf_pool: list[UiDetection] = list(detections)
    if content_leaf_detections:
        leaf_pool.extend(content_leaf_detections)
    track = annotate_scrollbar_track(
        {
            "candidates": candidate_dicts,
            "candidate_text": candidate_text,
        },
        local_x=local_x,
        local_y=local_y,
        all_detections=leaf_pool,
        require_point_inside=True,
    )
    if track is not None:
        twin["scrollbar_track"] = track
        # Prefer a scrollbar candidate as primary so YOLO twin instructions stay
        # ``滾動條的N%處`` even when an overlapping element/icon ranks nearer.
        promoted = _promote_scrollbar_track_candidate(
            candidate_dicts, track
        )
        twin["candidates"] = promoted
        twin["candidate_text"] = _candidate_text_from_dicts(promoted)
        twin["field_context"] = format_field_context_hint(
            {
                "candidates": promoted,
                "local_cursor": (local_x, local_y),
            }
        )
        return twin
    if content_leaf_detections:
        demoted = _demote_covering_scrollbars_owned_by_leaf(
            candidate_dicts,
            local_x=local_x,
            local_y=local_y,
            content_leaf_detections=content_leaf_detections,
        )
        if demoted is not candidate_dicts:
            twin["candidates"] = demoted
            ensure_click_primary_candidate(twin)
            twin["candidate_text"] = _candidate_text_from_dicts(twin["candidates"])
            twin["field_context"] = format_field_context_hint(
                {
                    "candidates": twin["candidates"],
                    "local_cursor": (local_x, local_y),
                }
            )
    return twin


def _uia_primary_hub_bbox(
    all_detections: list[UiDetection] | None,
) -> tuple[int, int, int, int] | None:
    """Local bbox of the UIA primary (first detection) when it is a real hub."""
    if not all_detections:
        return None
    primary = all_detections[0]
    if str(primary.source or "").strip() not in ("uia", "uia_efp"):
        return None
    bx, by, bw, bh = (int(v) for v in primary.bbox)
    if bw <= 0 or bh <= 0:
        return None
    return bx, by, bw, bh


def _in_hub_twin_vision_from_detections(
    bgr: np.ndarray,
    fallback_detections: list[UiDetection],
    hub_bbox: tuple[int, int, int, int],
    local_x: int,
    local_y: int,
) -> dict[str, Any] | None:
    """Build a YOLO+OCR twin whose anchors all lie inside ``hub_bbox``.

    The whole-screen twin may anchor on a distant landmark. This twin keeps only
    detections whose centre is inside the UIA hub so replay can resolve a glyph
    inside the matched element without borrowing an unrelated anchor. Returns
    ``None`` when the hub contains no usable detection.
    """
    bx, by, bw, bh = (int(v) for v in hub_bbox)
    inside = [
        det
        for det in fallback_detections
        if bx <= int(det.cx) < bx + bw and by <= int(det.cy) < by + bh
    ]
    if not inside:
        return None
    twin = _yolo_ocr_fallback_vision_from_detections(
        bgr,
        inside,
        local_x,
        local_y,
    )
    if twin is None:
        return None
    twin["hub_bbox"] = [bx, by, bw, bh]
    return twin


def _persistable_in_hub_twin(
    vision: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """JSON block for the in-hub twin: the fallback block plus ``hub_bbox``."""
    block = _persistable_yolo_ocr_fallback(vision)
    if block is None or not isinstance(vision, dict):
        return None
    hub = vision.get("hub_bbox")
    if isinstance(hub, (list, tuple)) and len(hub) == 4:
        block["hub_bbox"] = [int(v) for v in hub]
    return block


def _in_hub_twin_vision_from_payload(
    block: dict[str, Any] | None,
    *,
    local_cursor: Any = None,
) -> dict[str, Any] | None:
    """Rebuild a compact in-hub twin vision from a persisted block."""
    twin = _yolo_ocr_fallback_vision_from_payload(block, local_cursor=local_cursor)
    if twin is None or not isinstance(block, dict):
        return None
    hub = block.get("hub_bbox")
    if isinstance(hub, (list, tuple)) and len(hub) == 4:
        twin["hub_bbox"] = [int(v) for v in hub]
    return twin
