"""Primary/peer rects and nearby landmark overlay matching."""

from __future__ import annotations

from typing import Any

from src.common.nearby_side import (
    NearbyHint,
    anchor_satisfies_side,
    extract_nearby_hints_by_location,
    extract_nearby_hints_from_instruction,
    merge_nearby_hints,
    normalize_nearby_hints,
    side_to_schema_value,
)
from src.recorder.vision_context._constants import (
    _CONTAINER_LANDMARK_CLASSES,
)
from src.recorder.vision_context.detections import (
    _point_to_bbox_distance_sq,
    _as_bbox_xywh,
    _candidate_center,
)
from src.recorder.vision_context.nearby_hints import (
    _candidate_label_for_hint,
    _click_xy_from_vision,
)


def bbox_xywh_to_ltrb(
    bbox: tuple[int, int, int, int] | list[int],
) -> tuple[int, int, int, int]:
    """Convert ``(x, y, w, h)`` to ``(left, top, right, bottom)``."""
    x, y, w, h = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    return x, y, x + w, y + h


def primary_target_rect_ltrb(vision: dict[str, Any] | None) -> tuple[int, int, int, int] | None:
    """Return the primary click-target bbox as LTRB, or None when unavailable."""
    if not isinstance(vision, dict):
        return None
    candidates = vision.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return None
    bbox = _as_bbox_xywh(candidates[0].get("bbox"))
    if bbox is None:
        return None
    return bbox_xywh_to_ltrb(bbox)


def same_class_peer_rects_ltrb(
    vision: dict[str, Any] | None,
    *,
    class_name: str | None = None,
) -> list[tuple[int, int, int, int]]:
    """Return LTRB boxes for every other ``input`` / ``scrollbar`` peer.

    When the primary (or ``class_name``) is ``input`` or ``scrollbar``, every
    other candidate of that class is returned so HTML overlays can show the
    full ambiguous set. The primary itself is omitted (drawn separately).
    """
    if not isinstance(vision, dict):
        return []
    candidates = vision.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return []
    primary = candidates[0]
    kind = (class_name or str(primary.get("class_name") or "")).strip()
    if kind not in _CONTAINER_LANDMARK_CLASSES:
        return []
    primary_bbox = _as_bbox_xywh(primary.get("bbox"))
    peers: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("class_name") or "").strip() != kind:
            continue
        bbox = _as_bbox_xywh(candidate.get("bbox"))
        if bbox is None:
            continue
        if primary_bbox is not None and bbox == primary_bbox:
            continue
        ltrb = bbox_xywh_to_ltrb(bbox)
        if ltrb in seen:
            continue
        seen.add(ltrb)
        peers.append(ltrb)
    return peers


def _hints_for_overlay(
    instruction: str,
    *,
    location: str = "附近",
    nearby_objects: list[Any] | None = None,
) -> list[NearbyHint]:
    """Hints from the instruction (by location) plus optional tool nearby_objects."""
    buckets = extract_nearby_hints_by_location(instruction or "")
    hints = list(buckets.get(location) or [])
    if location == "附近" and not hints:
        hints = extract_nearby_hints_from_instruction(instruction or "")
    if nearby_objects:
        hints = merge_nearby_hints(hints, normalize_nearby_hints(nearby_objects))
    return hints


def _labels_match_for_overlay(candidate_label: str, hint_label: str) -> bool:
    if candidate_label == hint_label:
        return True
    # Allow bare quoted names to match typed labels: 「A1」 ↔ 「A1」文字.
    bare = hint_label if hint_label.startswith("「") and hint_label.endswith("」") else None
    if bare and candidate_label.startswith(bare):
        return True
    bare_c = (
        candidate_label
        if candidate_label.startswith("「") and candidate_label.endswith("」")
        else None
    )
    return bool(bare_c and hint_label.startswith(bare_c))


def match_nearby_landmark_overlays(
    vision: dict[str, Any] | None,
    instruction: str,
    *,
    location: str = "附近",
    nearby_objects: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Resolve instruction landmarks to screenshot-local LTRB overlays.

    Each item is ``{"label", "side", "rect"}`` where ``rect`` is LTRB and
    ``side`` is the schema string (or None). Matching prefers candidates whose
    directed side relative to the primary matches the hint.
    """
    if not isinstance(vision, dict):
        return []
    candidates = vision.get("candidates") or []
    if len(candidates) < 2 or not isinstance(candidates[0], dict):
        return []
    primary = candidates[0]
    primary_bbox = _as_bbox_xywh(primary.get("bbox"))
    click_xy = _click_xy_from_vision(vision, primary=primary)
    hints = _hints_for_overlay(
        instruction,
        location=location,
        nearby_objects=nearby_objects,
    )
    if not hints:
        return []

    overlays: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for hint in hints:
        if not hint.label or hint.label in seen_labels:
            continue
        best: tuple[float, int, dict[str, Any]] | None = None
        for order, candidate in enumerate(candidates[1:]):
            if not isinstance(candidate, dict):
                continue
            label = _candidate_label_for_hint(candidate)
            if not label or not _labels_match_for_overlay(label, hint.label):
                continue
            bbox = _as_bbox_xywh(candidate.get("bbox"))
            if bbox is None:
                continue
            center = _candidate_center(candidate)
            if center is None:
                continue
            if hint.side is not None:
                if primary_bbox is None:
                    continue
                if not anchor_satisfies_side(
                    primary_bbox,
                    center[0],
                    center[1],
                    hint.side,
                    landmark_bbox=bbox,
                ):
                    continue
            if click_xy is not None:
                dist_sq = _point_to_bbox_distance_sq(click_xy[0], click_xy[1], bbox)
            elif primary_bbox is not None:
                pcx = primary_bbox[0] + primary_bbox[2] // 2
                pcy = primary_bbox[1] + primary_bbox[3] // 2
                dist_sq = _point_to_bbox_distance_sq(pcx, pcy, bbox)
            else:
                dist_sq = float(order)
            row = (
                dist_sq,
                order,
                {
                    "label": hint.label,
                    "side": side_to_schema_value(hint.side),
                    "rect": bbox_xywh_to_ltrb(bbox),
                },
            )
            if best is None or row[0] < best[0] or (
                row[0] == best[0] and row[1] < best[1]
            ):
                best = row
        if best is not None:
            seen_labels.add(hint.label)
            overlays.append(best[2])
    return overlays


def resolve_click_overlay_geometry(
    vision: dict[str, Any] | None,
    instruction: str,
    *,
    location: str = "附近",
    nearby_objects: list[Any] | None = None,
) -> tuple[
    tuple[int, int, int, int] | None,
    list[dict[str, Any]],
    list[tuple[int, int, int, int]],
]:
    """Return ``(target_ltrb, landmark_overlays, same_class_peers)`` for HTML baking.

    ``same_class_peers`` lists every other ``input`` / ``scrollbar`` when the
    primary target is one of those classes.
    """
    target = primary_target_rect_ltrb(vision)
    landmarks = match_nearby_landmark_overlays(
        vision,
        instruction,
        location=location,
        nearby_objects=nearby_objects,
    )
    peers = same_class_peer_rects_ltrb(vision)
    return target, landmarks, peers
