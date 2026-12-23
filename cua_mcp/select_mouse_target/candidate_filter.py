"""Similarity prefilters, candidate filtering, and unknown-icon peers."""

from __future__ import annotations

from cua_mcp.select_ui_element import (
    UiDetection,
)
from src.common.nearby_side import (
    NearbyHint,
    normalize_nearby_hints,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from cua_mcp.select_mouse_target.detections import (
    _is_unknown_detection,
    _has_actual_icon_labels,
    _has_actual_visible_text,
)
from cua_mcp.select_mouse_target.similarity import (
    _expand_keep_indices_with_similar,
    _detection_similarity_to_query,
    _MOUSE_FILTER_SIMILARITY_THRESHOLD,
)
from cua_mcp.select_mouse_target.landmarks import (
    _hint_covered_by_neighbors,
)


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
