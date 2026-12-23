"""Resolve targets from nearby landmark geometry and sides."""

from __future__ import annotations

from typing import Any

import numpy as np

from cua_mcp.geometry import (
    iou_xywh,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from src.common.nearby_side import (
    NearbyHint,
    anchor_satisfies_side,
    normalize_nearby_hints,
)
from cua_mcp.yolo_onnx import (
    PICKER_CLASS_UNKNOWN,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.eye.capture import active_monitor_offset
from cua_mcp.select_mouse_target.detections import (
    DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD,
    _detection_preference_score,
)
from cua_mcp.select_mouse_target.similarity import (
    _detection_similarity_to_query,
    _MOUSE_FILTER_SIMILARITY_THRESHOLD,
)
from cua_mcp.select_mouse_target.candidate_filter import (
    _ICON_PEER_FALLBACK_MAX_SIDE_PX,
    _is_blank_unknown_icon_candidate,
)
from cua_mcp.select_mouse_target.landmarks import (
    _LANDMARK_CLOSEST_GAP_TIE_PX,
    _box_edge_gap,
    _detections_same_place,
    _UIA_LABELED_ANCHOR_SUFFIXES,
    _anchor_type_suffix,
)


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
