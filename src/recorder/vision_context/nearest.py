"""Nearest candidates around a click, including directional side neighbors."""

from __future__ import annotations

from cua_mcp.color_spatial_segment import (
    ColorSegmentResult,
    reorder_detections_for_landmark,
)
from cua_mcp.select_ui_element import UiDetection
from src.common.nearby_side import (
    LandmarkCell,
)
from src.recorder.vision_context._constants import (
    _MIN_NEARBY_TEXT_CANDIDATES,
    _MIN_NEARBY_ICON_CANDIDATES,
    _MIN_MULTI_CHAR_TEXT_PER_SIDE,
    _DIRECTIONAL_LANDMARK_CELLS,
)
from src.recorder.vision_context.detections import (
    _is_multi_char_text_detection,
    _is_icon_detection,
    _nearest_detection_rank_key,
    _detection_directional_cell,
)
from src.recorder.vision_context.uia_ranking import (
    UNASSIGNED_UIA_PARENT_RANK,
)


def _append_directional_side_neighbors(
    nearest: list[UiDetection],
    scored: list[UiDetection],
    *,
    limit: int | None,
    min_multi_char_text_per_side: int = _MIN_MULTI_CHAR_TEXT_PER_SIDE,
) -> list[UiDetection]:
    """Grow ``nearest`` so recording HTML has rich per-side landmark choices.

    1. Prefer at least ``min_multi_char_text_per_side`` multi-character text
       neighbors in each of the eight directed cells (上/下/左/右/左上/…).
    2. Then append every remaining neighbor on those eight sides (any type),
       preserving distance order from ``scored``.

    Center-band detections are left to the earlier quota pass. ``limit`` still
    caps the final list when set.
    """
    if len(nearest) < 1 or len(scored) < 2:
        return nearest
    if limit is not None and len(nearest) >= limit:
        return nearest

    primary_bbox = nearest[0].bbox
    kept_ids = {id(det) for det in nearest}
    text_target = max(int(min_multi_char_text_per_side), 0)

    per_side_text: dict[LandmarkCell, int] = {
        cell: 0 for cell in _DIRECTIONAL_LANDMARK_CELLS
    }
    for det in nearest[1:]:
        cell = _detection_directional_cell(primary_bbox, det)
        if cell is not None and _is_multi_char_text_detection(det):
            per_side_text[cell] += 1

    if text_target > 0:
        for det in scored[1:]:
            if id(det) in kept_ids:
                continue
            if not _is_multi_char_text_detection(det):
                continue
            cell = _detection_directional_cell(primary_bbox, det)
            if cell is None or per_side_text[cell] >= text_target:
                continue
            nearest.append(det)
            kept_ids.add(id(det))
            per_side_text[cell] += 1
            if limit is not None and len(nearest) >= limit:
                return nearest

    for det in scored[1:]:
        if id(det) in kept_ids:
            continue
        if _detection_directional_cell(primary_bbox, det) is None:
            continue
        nearest.append(det)
        kept_ids.add(id(det))
        if limit is not None and len(nearest) >= limit:
            break
    return nearest


def _nearest_candidates(
    detections: list[UiDetection],
    local_x: int,
    local_y: int,
    *,
    limit: int | None = None,
    min_multi_char_text_neighbors: int | None = _MIN_NEARBY_TEXT_CANDIDATES,
    min_icon_neighbors: int | None = _MIN_NEARBY_ICON_CANDIDATES,
    segment_result: ColorSegmentResult | None = None,
    parent_ranks: dict[tuple[int, int, int, int], int] | None = None,
) -> list[UiDetection]:
    """Return detections sorted by point-to-bbox distance (closest first).

    ``parent_ranks`` (UIA parent-bbox ranks) stably reorders the neighbors after
    the primary so landmarks in the closer parent come first; it takes
    precedence over ``segment_result`` when both are given.

    When several boxes contain the cursor (distance 0), prefer by content:
    multi-char text, then control-chrome icons, then other text, then other
    icons, then others; within a tier, prefer the smallest bbox.

    By default, always includes the nearest detection as primary, then keeps
    appending neighbors until both quotas are met:

    - ``min_multi_char_text_neighbors`` multi-character text detections
    - ``min_icon_neighbors`` detections with icon metadata

    After the quotas, prefers at least
    ``_MIN_MULTI_CHAR_TEXT_PER_SIDE`` multi-character text neighbors in each of
    the eight directed 9-grid sides, then keeps **all** remaining neighbors on
    those sides (cardinals and diagonals) so recording HTML can offer every
    directed nearby choice. Center-band neighbors stay quota-only.

    Icons misclassified as text with 0–1 visible characters do not count toward
    the text quota. There is no fixed candidate cap unless ``limit`` is set; if
    either quota cannot be filled from remaining detections, includes the rest.

    Pass ``min_multi_char_text_neighbors=None`` (or 0) to return the full
    distance-ranked list (optionally truncated by ``limit``), ignoring icon
    quotas as well.
    """
    if not detections:
        return []
    scored = sorted(
        detections,
        key=lambda d: _nearest_detection_rank_key(d, local_x, local_y),
    )
    if parent_ranks and len(scored) > 1:
        primary = scored[0]
        neighbors = sorted(
            scored[1:],
            key=lambda det: parent_ranks.get(
                tuple(int(v) for v in det.bbox),
                UNASSIGNED_UIA_PARENT_RANK,
            ),
        )
        scored = [primary, *neighbors]
    elif segment_result is not None and len(scored) > 1:
        primary = scored[0]
        neighbors = reorder_detections_for_landmark(
            tuple(int(v) for v in primary.bbox),
            segment_result,
            scored[1:],
            lambda det: tuple(int(v) for v in det.bbox),
        )
        scored = [primary, *neighbors]
    if not min_multi_char_text_neighbors:
        return scored if limit is None else scored[:limit]

    text_target = max(int(min_multi_char_text_neighbors), 0)
    icon_target = max(int(min_icon_neighbors or 0), 0)

    nearest: list[UiDetection] = [scored[0]]
    multi_char_texts = 1 if _is_multi_char_text_detection(scored[0]) else 0
    icon_count = 1 if _is_icon_detection(scored[0]) else 0
    for det in scored[1:]:
        if multi_char_texts >= text_target and icon_count >= icon_target:
            break
        nearest.append(det)
        if _is_multi_char_text_detection(det):
            multi_char_texts += 1
        if _is_icon_detection(det):
            icon_count += 1
        if limit is not None and len(nearest) >= limit:
            break
    return _append_directional_side_neighbors(nearest, scored, limit=limit)
