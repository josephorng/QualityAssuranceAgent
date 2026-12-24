"""Nearby landmark hints: tiers, char targets, and minimal locating hints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import numpy as np

from cua_mcp.char_target import detect_clicked_char
from cua_mcp.icon_map import is_pua_char, is_unknown_icon_record
from cua_mcp.select_mouse_target.landmarks import (
    _box_edge_gap,
    _detections_same_place,
    _prefilter_anchors_by_nearby,
)
from cua_mcp.select_mouse_target.similarity import (
    _MOUSE_FILTER_SIMILARITY_THRESHOLD,
    _detection_similarity_to_query,
    _detections_label_similar,
)
from cua_mcp.select_ui_element import UiDetection
from src.common.nearby_side import (
    NearbyHint,
    Side,
    landmark_cell_from_anchor_bbox,
    side_from_anchor_bbox,
)
from src.recorder.vision_context._constants import (
    _DIRECTED_LOCATE_SIDES,
    _DIRECTED_SIDE_ORDER,
    _MAX_UNIQUENESS_GROW_TRIALS,
    _NEARBY_COMPILE_CANDIDATE_CAP,
    _CONTAINER_LANDMARK_CLASSES,
    _TIER0_CELL_RANK,
    _TIER0_NON_CARDINAL_RANK,
)
from src.recorder.vision_context.detections import (
    _point_to_bbox_distance_sq,
    _visible_text,
    _is_multi_char_text_candidate,
    _point_inside_bbox,
    _drop_point_inside_candidate,
    _as_bbox_xywh,
    _dict_to_detection,
    _candidate_text_from_dicts,
    _candidate_center,
)
from src.recorder.vision_context.field_hints import (
    _candidate_meaningful_content_label,
    _scrollbar_adjacent_content_labels,
    format_field_context_hint,
    format_drag_candidate_anchor,
)
from src.recorder.vision_context.yolo_payload import (
    vision_from_yolo_ocr,
)


def _candidate_label_for_hint(candidate: dict[str, Any]) -> str | None:
    """Return a hub-style label for a nearby-context hint, or None if not meaningful.

    Bare class labels ``輸入欄`` and ``滾動條`` are kept so empty inputs and
    scrollbars can be selected in recording HTML. ``未知`` labels are kept here
    so an unknown click target can still be named; nearby-landmark pickers drop
    them via ``_is_unknown_nearby_landmark``. Generic ``文字`` / ``元素`` /
    ``按鈕`` alone are still dropped.
    """
    anchor = format_drag_candidate_anchor(candidate)
    if anchor is None:
        return None
    generic_only = {"文字", "元素", "按鈕"}
    if anchor in generic_only:
        return None
    return anchor


def _is_unknown_nearby_landmark(label: str, candidate: dict[str, Any]) -> bool:
    """True when a neighbor is an unknown-class detection and must not be a landmark.

    Unknown boxes (including PUA-only OCR such as 「」未知) are not stable
    references at playback, so they are excluded from auto-picked nearby comments
    and from the recording HTML landmark list.
    """
    if str(candidate.get("class_name") or "").strip() == "unknown":
        return True
    return not label or label == "未知" or label.endswith("未知")


def _is_stable_disambiguation_label(label: str, candidate: dict[str, Any]) -> bool:
    """True when ``label`` is stable enough to auto-pick as a nearby landmark.

    Drops unknown-class anchors, PUA-containing phrases, and quoted OCR that
    starts with underscore noise (e.g. 「_未分類黏署」).
    """
    if _is_unknown_nearby_landmark(label, candidate):
        return False
    if any(is_pua_char(ch) for ch in label):
        return False
    if label.startswith("「") and "」" in label:
        inner = label[1 : label.index("」")]
        if inner.startswith("_"):
            return False
    return True


def _label_already_in_instruction(label: str, instruction: str) -> bool:
    """True when the label's quoted name or full phrase already appears in the instruction."""
    if label in instruction:
        return True
    if label.startswith("「") and "」" in label:
        inner = label.split("」", 1)[0][1:]
        if inner and f"「{inner}」" in instruction:
            return True
    return False


def _label_frequencies(candidates: list[Any]) -> dict[str, int]:
    """Count how often each hint label appears among ``candidates``.

    A label occurring more than once cannot be pinned down at playback: the side
    check passes against *any* matching detection, so the hint stops identifying
    a specific landmark.
    """
    freq: dict[str, int] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        label = _candidate_label_for_hint(candidate)
        if label:
            freq[label] = freq.get(label, 0) + 1
    return freq


def _nearby_hint_tier(candidate: dict[str, Any], label: str) -> int:
    """Lower tier is preferred when selecting nearby landmarks.

    Multi-character text landmarks rank first. Single-character text (often an
    icon misclassified as text) and other non-icon labels are middle; icons last.
    """
    if label.endswith("圖示"):
        return 2
    if _is_multi_char_text_candidate(candidate, label):
        return 0
    return 1


def _tier0_cell_rank(
    candidate: dict[str, Any],
    *,
    primary_bbox: tuple[int, int, int, int] | None,
) -> int:
    """Lower is preferred for Tier-0 text: left, right, top, then bottom of target."""
    if primary_bbox is None:
        return _TIER0_NON_CARDINAL_RANK
    center = _candidate_center(candidate)
    if center is None:
        return _TIER0_NON_CARDINAL_RANK
    cell = landmark_cell_from_anchor_bbox(
        primary_bbox,
        center[0],
        center[1],
        landmark_bbox=_as_bbox_xywh(candidate.get("bbox")),
    )
    return _TIER0_CELL_RANK.get(cell, _TIER0_NON_CARDINAL_RANK)


def primary_candidate_char_target(vision: dict[str, Any]) -> tuple[str, int] | None:
    """Return ``(char, occurrence_0based)`` from the primary candidate, if annotated."""
    candidates = vision.get("candidates") or []
    if not candidates:
        return None
    primary = candidates[0]
    clicked_char = primary.get("clicked_char")
    if not isinstance(clicked_char, str) or not clicked_char:
        return None
    raw_index = primary.get("clicked_char_index", 0)
    try:
        occurrence = int(raw_index)
    except (TypeError, ValueError):
        occurrence = 0
    if occurrence < 0:
        occurrence = 0
    return clicked_char, occurrence


def recording_primary_char_target(
    run_root: Path,
    event_index: int,
) -> tuple[str, str, int] | None:
    """Return ``(visible_text, char, occurrence)`` for the primary click target."""
    vision = vision_from_yolo_ocr(run_root, event_index)
    parsed = primary_candidate_char_target(vision)
    if parsed is None:
        return None
    candidates = vision.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return None
    visible = _visible_text(candidates[0].get("text"))
    if not visible:
        return None
    clicked_char, occurrence = parsed
    return visible, clicked_char, occurrence


def _annotate_clicked_char_target(
    bgr: np.ndarray,
    candidates: list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> None:
    """Store clicked character metadata on the primary text candidate when applicable."""
    if not candidates:
        return
    primary = candidates[0]
    if str(primary.get("class_name") or "").strip() != "text":
        return
    visible = _visible_text(primary.get("text"))
    if len(visible) <= 1:
        return
    if not _drop_point_inside_candidate(local_x, local_y, primary):
        return

    bbox = _as_bbox_xywh(primary.get("bbox"))
    if bbox is None:
        return

    detected = detect_clicked_char(bgr, bbox, local_x, text=visible)
    if detected is None:
        return
    clicked_char, occurrence = detected
    primary["clicked_char"] = clicked_char
    primary["clicked_char_index"] = occurrence


def _click_xy_from_vision(
    vision: dict[str, Any],
    *,
    primary: dict[str, Any] | None = None,
) -> tuple[int, int] | None:
    """Return screenshot-local click coords, falling back to primary center."""
    local = vision.get("local_cursor")
    if isinstance(local, (list, tuple)) and len(local) == 2:
        return int(local[0]), int(local[1])
    if primary is not None:
        return _candidate_center(primary)
    return None


def _neighbor_side_for_candidate(
    candidate: dict[str, Any],
    *,
    primary_bbox: tuple[int, int, int, int] | None,
    click_xy: tuple[int, int] | None,
) -> Side | None:
    """Assign a script side for a neighbor landmark.

    When the click falls inside an ``input`` / ``scrollbar`` bbox, use
    ``Side.INSIDE``. Otherwise fall back to the 9-section grid (or None).
    """
    class_name = str(candidate.get("class_name") or "").strip()
    cand_bbox = _as_bbox_xywh(candidate.get("bbox"))
    if (
        class_name in _CONTAINER_LANDMARK_CLASSES
        and click_xy is not None
        and cand_bbox is not None
        and _point_inside_bbox(click_xy[0], click_xy[1], cand_bbox)
    ):
        return Side.INSIDE
    if primary_bbox is not None:
        center = _candidate_center(candidate)
        if center is not None:
            return side_from_anchor_bbox(
                primary_bbox,
                center[0],
                center[1],
                landmark_bbox=cand_bbox,
            )
    return None


def _collect_containing_container_hints(
    candidates: list[Any],
    *,
    instruction: str,
    click_xy: tuple[int, int] | None,
) -> list[NearbyHint]:
    """Force-include 輸入欄 / 滾動條 landmarks that contain the click point.

    Skips ``candidates[0]`` (the primary click target).
    """
    if click_xy is None or len(candidates) < 2:
        return []
    hints: list[NearbyHint] = []
    seen: set[str] = set()
    for candidate in candidates[1:]:
        if not isinstance(candidate, dict):
            continue
        class_name = str(candidate.get("class_name") or "").strip()
        if class_name not in _CONTAINER_LANDMARK_CLASSES:
            continue
        cand_bbox = _as_bbox_xywh(candidate.get("bbox"))
        if cand_bbox is None:
            continue
        if not _point_inside_bbox(click_xy[0], click_xy[1], cand_bbox):
            continue
        label = _candidate_label_for_hint(candidate)
        if not label or label in seen:
            continue
        if _label_already_in_instruction(label, instruction):
            continue
        seen.add(label)
        hints.append(NearbyHint(label=label, side=Side.INSIDE))
    return hints



def _is_known_icon_candidate(candidate: dict[str, Any], label: str) -> bool:
    """True when ``candidate`` is a known (non-unknown) icon landmark."""
    if not label.endswith("圖示"):
        return False
    icons = candidate.get("icons")
    if not isinstance(icons, list) or not icons:
        return False
    for icon in icons:
        if not isinstance(icon, dict):
            continue
        chinese_id = str(icon.get("chinese_id") or "").strip()
        if not chinese_id:
            continue
        if is_unknown_icon_record(icon):
            continue
        return True
    return False


@dataclass(frozen=True)
class _LocateLandmark:
    """One directed neighbor eligible as a closest-per-side landmark."""

    hint: NearbyHint
    gap: float
    is_text: bool


def _eligible_locate_landmarks(
    candidates: list[Any],
    *,
    instruction: str,
    primary: UiDetection,
    primary_bbox: tuple[int, int, int, int] | None,
    click_xy: tuple[int, int] | None,
    reserved_labels: set[str],
) -> list[_LocateLandmark]:
    """Unique directed neighbors stable enough to auto-pick as landmarks."""
    label_freq = _label_frequencies(candidates)
    seen: set[str] = set(reserved_labels)
    pool: list[_LocateLandmark] = []
    for candidate in candidates[1:]:
        if not isinstance(candidate, dict):
            continue
        label = _candidate_label_for_hint(candidate)
        if not label or label in seen:
            continue
        if not _is_stable_disambiguation_label(label, candidate):
            continue
        if label_freq.get(label, 1) != 1:
            continue
        if _label_already_in_instruction(label, instruction):
            continue
        det = _dict_to_detection(candidate)
        if det is None or _detections_same_place(primary, det):
            continue
        is_text = _is_multi_char_text_candidate(candidate, label)
        is_icon = _is_known_icon_candidate(candidate, label)
        if not is_text and not is_icon:
            continue
        side = _neighbor_side_for_candidate(
            candidate,
            primary_bbox=primary_bbox,
            click_xy=click_xy,
        )
        if side is None:
            continue
        seen.add(label)
        pool.append(
            _LocateLandmark(
                hint=NearbyHint(label=label, side=side),
                gap=_box_edge_gap(primary.bbox, det.bbox),
                is_text=is_text,
            )
        )
    pool.sort(key=lambda item: (0 if item.is_text else 1, item.gap, item.hint.label))
    return pool


def _closest_directed_landmarks(
    pool: list[_LocateLandmark],
) -> list[_LocateLandmark]:
    """Closest unique multi-char text per side; else closest known icon on that side."""
    best: dict[Side, _LocateLandmark] = {}
    for item in pool:
        side = item.hint.side
        if side is None or side not in _DIRECTED_LOCATE_SIDES:
            continue
        prev = best.get(side)
        if prev is None:
            best[side] = item
            continue
        # Text always beats icon on the same side; among the same kind, closer wins.
        item_key = (0 if item.is_text else 1, item.gap, item.hint.label)
        prev_key = (0 if prev.is_text else 1, prev.gap, prev.hint.label)
        if item_key < prev_key:
            best[side] = item
    return [best[side] for side in _DIRECTED_SIDE_ORDER if side in best]


def _candidates_to_detections(candidates: list[Any]) -> list[UiDetection]:
    """Convert persisted candidate dicts to ``UiDetection`` rows (skip invalid)."""
    out: list[UiDetection] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        det = _dict_to_detection(candidate)
        if det is not None:
            out.append(det)
    return out


def _ambiguous_primary_peers(
    primary: UiDetection,
    detections: list[UiDetection],
) -> list[UiDetection]:
    """Same-class inputs/scrollbars or same-value text/icon peers of ``primary``."""
    peers: list[UiDetection] = []
    for det in detections:
        if det is primary or _detections_same_place(primary, det):
            continue
        if primary.class_name in ("input", "scrollbar"):
            if det.class_name == primary.class_name:
                peers.append(det)
            continue
        if _detections_label_similar(primary, det):
            peers.append(det)
    return peers


def _nearby_matches_for_hints(
    detections: list[UiDetection],
    hints: list[NearbyHint],
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """Detections whose labels match any hint (replay nearby pool)."""
    if not detections or not hints:
        return []
    matches: list[UiDetection] = []
    seen: set[int] = set()
    for det in detections:
        if id(det) in seen:
            continue
        if any(
            _detection_similarity_to_query(det, hint.label) >= threshold for hint in hints
        ):
            seen.add(id(det))
            matches.append(det)
    return matches


def _prefilter_kept_among_peers(
    primary: UiDetection,
    peers: list[UiDetection],
    detections: list[UiDetection],
    hints: list[NearbyHint],
) -> tuple[int, bool]:
    """Return ``(kept_count, uniquely_primary)`` from replay nearby prefilter."""
    anchors = [primary, *peers]
    if not hints:
        return len(anchors), False
    nearby_matches = _nearby_matches_for_hints(detections, hints)
    kept = _prefilter_anchors_by_nearby(anchors, nearby_matches, hints)
    if not kept:
        return 0, False
    unique = len(kept) == 1 and (
        kept[0] is primary or _detections_same_place(kept[0], primary)
    )
    return len(kept), unique


def _hints_uniquely_prefilter_primary(
    primary: UiDetection,
    peers: list[UiDetection],
    detections: list[UiDetection],
    hints: list[NearbyHint],
) -> bool:
    """True when replay ``_prefilter_anchors_by_nearby`` keeps only ``primary``."""
    _kept, unique = _prefilter_kept_among_peers(primary, peers, detections, hints)
    return unique


def _grow_locating_hints_for_prefilter_uniqueness(
    *,
    primary: UiDetection,
    peers: list[UiDetection],
    detections: list[UiDetection],
    prefix_hints: list[NearbyHint],
    seed: list[NearbyHint],
    pool: list[_LocateLandmark],
    max_trials: int = _MAX_UNIQUENESS_GROW_TRIALS,
) -> list[NearbyHint]:
    """Greedily add pool landmarks until prefilter keeps only ``primary``.

    Tries at most ``max_trials`` additions (Excel OCR dumps can have hundreds of
    lookalike peers). Returns the locating portion (not ``prefix_hints``). On
    failure, returns the best-effort locating set with the smallest kept peer
    set (seed if none improve).
    """
    used_labels = {hint.label for hint in prefix_hints} | {hint.label for hint in seed}
    current = list(seed)
    best = list(seed)
    best_kept, unique = _prefilter_kept_among_peers(
        primary, peers, detections, [*prefix_hints, *current]
    )
    if unique:
        return current
    if best_kept <= 0:
        best_kept = len(peers) + 1
    current_kept = best_kept
    trials = 0

    for item in pool:
        if trials >= max(0, int(max_trials)):
            break
        label = item.hint.label
        if not label or label in used_labels:
            continue
        trials += 1
        trial = [*current, item.hint]
        kept, trial_unique = _prefilter_kept_among_peers(
            primary, peers, detections, [*prefix_hints, *trial]
        )
        if trial_unique:
            return trial
        if kept <= 0 or kept >= current_kept:
            continue
        current = trial
        used_labels.add(label)
        current_kept = kept
        if kept < best_kept:
            best = list(trial)
            best_kept = kept
    return best


def _pick_minimal_locating_hints(
    candidates: list[Any],
    *,
    instruction: str,
    reserved_labels: set[str],
    primary_bbox: tuple[int, int, int, int] | None,
    click_xy: tuple[int, int] | None,
    prefix_hints: list[NearbyHint] | None = None,
    grow_for_uniqueness: bool = True,
) -> list[NearbyHint]:
    """Closest unique multi-char text per side (else icon), plus spare neighbors.

    Spare budget starts at 1 and grows by one for each directed side that has
    neither a unique multi-char text nor a known icon. Spares prefer unused
    multi-char text (closest first); when none remain, unused known icons fill
    the rest.

    When ``grow_for_uniqueness`` is True and the primary has ambiguous peers
    (same-value text/icon, or multiple inputs/scrollbars), grow the seed with
    more eligible landmarks until replay's ``_prefilter_anchors_by_nearby``
    keeps only the primary (budgeted). ``prefix_hints`` (forced container /
    scrollbar-content) count toward that check but are not returned. If
    uniqueness cannot be proven after the trial budget, keep the best-effort
    set (smallest kept peer set, else the original seed).

    Pass ``grow_for_uniqueness=False`` for ``hub_source=uia_efp`` hubs: replay
    verifies with live EFP Name/Value (+ parents), so OCR uniqueness-grow is
    unused work.
    """
    if len(candidates) < 2 or not isinstance(candidates[0], dict):
        return []
    primary = _dict_to_detection(candidates[0])
    if primary is None:
        return []
    pool = _eligible_locate_landmarks(
        candidates,
        instruction=instruction,
        primary=primary,
        primary_bbox=primary_bbox,
        click_xy=click_xy,
        reserved_labels=reserved_labels,
    )
    directed = _closest_directed_landmarks(pool)
    picked = [item.hint for item in directed]
    filled_sides = {item.hint.side for item in directed if item.hint.side is not None}
    empty_side_count = sum(
        1 for side in _DIRECTED_SIDE_ORDER if side not in filled_sides
    )
    spare_count = 1 + empty_side_count
    used_labels = {hint.label for hint in picked}
    # Pool is text-before-icon, closest-first; take unused texts then icons.
    for item in pool:
        if spare_count <= 0:
            break
        label = item.hint.label
        if not label or label in used_labels:
            continue
        picked.append(item.hint)
        used_labels.add(label)
        spare_count -= 1

    if not grow_for_uniqueness:
        return picked

    detections = _candidates_to_detections(candidates)
    # Re-bind primary to the detection instance from ``detections`` so peer
    # identity checks share object identity with the prefilter anchor list.
    primary_det = next(
        (
            det
            for det in detections
            if _detections_same_place(primary, det)
        ),
        primary,
    )
    peers = _ambiguous_primary_peers(primary_det, detections)
    if not peers:
        return picked

    prefix = list(prefix_hints or ())
    return _grow_locating_hints_for_prefilter_uniqueness(
        primary=primary_det,
        peers=peers,
        detections=detections,
        prefix_hints=prefix,
        seed=picked,
        pool=pool,
    )


def _ranked_eligible_nearby_hints(
    vision: dict[str, Any],
    *,
    instruction: str,
    reserved_labels: set[str] | None = None,
) -> list[NearbyHint]:
    """All eligible directed neighbors ordered closest-first (text before icons)."""
    candidates = vision.get("candidates") or []
    if len(candidates) < 2 or not isinstance(candidates[0], dict):
        return []
    primary = candidates[0]
    primary_bbox = _as_bbox_xywh(primary.get("bbox"))
    click_xy = _click_xy_from_vision(vision, primary=primary)
    primary_det = _dict_to_detection(primary)
    if primary_det is None:
        return []
    pool = _eligible_locate_landmarks(
        candidates,
        instruction=instruction,
        primary=primary_det,
        primary_bbox=primary_bbox,
        click_xy=click_xy,
        reserved_labels=set(reserved_labels or ()),
    )
    # Also surface unique non-text/non-icon neighbors (e.g. bare 輸入欄 not containing
    # the click) for the uncapped HTML ranking list.
    label_freq = _label_frequencies(candidates)
    seen = {item.hint.label for item in pool} | set(reserved_labels or ())
    extras: list[tuple[float, NearbyHint]] = []
    for candidate in candidates[1:]:
        if not isinstance(candidate, dict):
            continue
        label = _candidate_label_for_hint(candidate)
        if not label or label in seen:
            continue
        if _is_unknown_nearby_landmark(label, candidate):
            continue
        if _label_already_in_instruction(label, instruction):
            continue
        if label_freq.get(label, 1) > 1 and not label.endswith(("輸入欄", "滾動條")):
            continue
        det = _dict_to_detection(candidate)
        if det is None or _detections_same_place(primary_det, det):
            continue
        side = _neighbor_side_for_candidate(
            candidate,
            primary_bbox=primary_bbox,
            click_xy=click_xy,
        )
        gap = _box_edge_gap(primary_det.bbox, det.bbox)
        seen.add(label)
        extras.append((gap, NearbyHint(label=label, side=side)))
    extras.sort(key=lambda row: (row[0], row[1].label))
    return [item.hint for item in pool] + [hint for _gap, hint in extras]


def list_prioritized_nearby_hints(
    vision: dict[str, Any],
    *,
    instruction: str,
) -> list[NearbyHint]:
    """Return all nearby hints in rank order, with no auto-pick cap.

    Containing ``input`` / ``scrollbar`` landmarks come first (``side=inside``),
    then every other eligible neighbor closest-first (multi-char text before
    known icons).
    """
    candidates = vision.get("candidates") or []
    if len(candidates) < 2 or not isinstance(candidates[0], dict):
        return []
    primary = candidates[0]
    click_xy = _click_xy_from_vision(vision, primary=primary)
    forced = _collect_containing_container_hints(
        candidates,
        instruction=instruction,
        click_xy=click_xy,
    )
    ranked = _ranked_eligible_nearby_hints(
        vision,
        instruction=instruction,
        reserved_labels={hint.label for hint in forced},
    )
    return [*forced, *ranked]


def _collect_scrollbar_adjacent_content_hints(
    candidates: list[Any],
    *,
    primary: dict[str, Any],
    primary_bbox: tuple[int, int, int, int] | None,
    click_xy: tuple[int, int] | None,
    instruction: str,
    reserved_labels: set[str],
) -> list[NearbyHint]:
    """Force-include scrollable content beside a primary scrollbar as a landmark.

    Content used to be baked into ``「X」文字區域的滾動條``; it now lives in the
    nearby parenthetical so the anchor stays bare ``滾動條``.
    """
    if primary.get("class_name") != "scrollbar" or primary_bbox is None:
        return []
    adjacent = _scrollbar_adjacent_content_labels(
        [c for c in candidates if isinstance(c, dict)],
        primary_bbox,
    )
    if not adjacent:
        return []
    target_raw = adjacent[0]
    for candidate in candidates[1:]:
        if not isinstance(candidate, dict):
            continue
        if _candidate_meaningful_content_label(candidate) != target_raw:
            continue
        label = _candidate_label_for_hint(candidate)
        if not label or label in reserved_labels:
            continue
        if _is_unknown_nearby_landmark(label, candidate):
            continue
        if instruction and _label_already_in_instruction(label, instruction):
            continue
        side = _neighbor_side_for_candidate(
            candidate,
            primary_bbox=primary_bbox,
            click_xy=click_xy,
        )
        return [NearbyHint(label=label, side=side)]
    # Fallback: synthesize a text label when OCR sits in the content strip but
    # was not kept as a separate neighbor candidate.
    synth = f"「{target_raw}」文字"
    if synth in reserved_labels:
        return []
    if instruction and _label_already_in_instruction(synth, instruction):
        return []
    _x, _y, w, h = primary_bbox
    default_side = Side.RIGHT if h >= w else Side.BELOW
    return [NearbyHint(label=synth, side=default_side)]


def _vision_skips_nearby_uniqueness_grow(vision: dict[str, Any] | None) -> bool:
    """True when primary hub is ``uia_efp`` (replay verifies via EFP Name/Value)."""
    if not isinstance(vision, dict):
        return False
    candidates = vision.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return False
    source = str(candidates[0].get("source") or "").strip().lower()
    return source == "uia_efp"


def trim_vision_candidates_near_click(
    vision: dict[str, Any] | None,
    *,
    max_candidates: int = _NEARBY_COMPILE_CANDIDATE_CAP,
) -> dict[str, Any] | None:
    """Return a copy of ``vision`` keeping primary + nearest ``max_candidates-1``.

    Used when rebuilding YOLO fallback instructions / landmark geometry so dense
    Excel OCR dumps (hundreds of cells) do not dominate nearby compile cost.
    Full ``yolo_ocr/event_NNN.json`` stays on disk for HTML/debug.
    """
    if not isinstance(vision, dict):
        return vision
    candidates = vision.get("candidates")
    if not isinstance(candidates, list) or len(candidates) <= max(1, int(max_candidates)):
        return vision
    primary = candidates[0]
    if not isinstance(primary, dict):
        return vision
    click_xy = _click_xy_from_vision(vision, primary=primary)
    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for order, candidate in enumerate(candidates[1:]):
        if not isinstance(candidate, dict):
            continue
        bbox = _as_bbox_xywh(candidate.get("bbox"))
        if click_xy is not None and bbox is not None:
            dist_sq = _point_to_bbox_distance_sq(click_xy[0], click_xy[1], bbox)
        else:
            dist_sq = float(order)
        ranked.append((dist_sq, order, candidate))
    ranked.sort(key=lambda row: (row[0], row[1]))
    keep = max(0, int(max_candidates) - 1)
    trimmed = [primary, *[row[2] for row in ranked[:keep]]]
    out = dict(vision)
    out["candidates"] = trimmed
    out["detection_count"] = len(trimmed)
    out["candidate_text"] = _candidate_text_from_dicts(trimmed)
    out["field_context"] = format_field_context_hint(
        {
            "candidates": trimmed,
            "local_cursor": vision.get("local_cursor"),
        }
    )
    return out


def collect_nearby_hints(
    vision: dict[str, Any],
    *,
    instruction: str,
    grow_for_uniqueness: bool | None = None,
) -> list[NearbyHint]:
    """Collect directed landmarks near the click.

    Forced containing ``input`` / ``scrollbar`` landmarks (``side=inside``) come
    first. When the primary target is a scrollbar, adjacent content is forced
    next. Then the closest unique multi-character text on each of the eight
    directed sides, falling back to the closest known icon when a side has no
    unique text. Spare budget starts at one and grows by one per empty directed
    side (no text and no icon); spares prefer unused multi-character text, then
    unused known icons. When the primary is ambiguous among same-value text/icon
    peers or multiple inputs/scrollbars, locating hints grow until replay's
    nearby prefilter keeps only the primary (budgeted; skipped for
    ``uia_efp`` hubs).

    Pass ``grow_for_uniqueness`` to override the auto gate (``uia_efp`` → False).
    """
    candidates = vision.get("candidates") or []
    if len(candidates) < 2 or not isinstance(candidates[0], dict):
        return []
    primary = candidates[0]
    primary_bbox = _as_bbox_xywh(primary.get("bbox"))
    click_xy = _click_xy_from_vision(vision, primary=primary)
    forced = _collect_containing_container_hints(
        candidates,
        instruction=instruction,
        click_xy=click_xy,
    )
    content_hints = _collect_scrollbar_adjacent_content_hints(
        candidates,
        primary=primary,
        primary_bbox=primary_bbox,
        click_xy=click_xy,
        instruction=instruction,
        reserved_labels={hint.label for hint in forced},
    )
    reserved = {hint.label for hint in forced} | {hint.label for hint in content_hints}
    prefix_hints = [*forced, *content_hints]
    do_grow = (
        bool(grow_for_uniqueness)
        if grow_for_uniqueness is not None
        else not _vision_skips_nearby_uniqueness_grow(vision)
    )
    locating = _pick_minimal_locating_hints(
        candidates,
        instruction=instruction,
        reserved_labels=reserved,
        primary_bbox=primary_bbox,
        click_xy=click_xy,
        prefix_hints=prefix_hints,
        grow_for_uniqueness=do_grow,
    )
    return [*prefix_hints, *locating]


def collect_nearby_hint_labels(
    vision: dict[str, Any],
    *,
    instruction: str,
) -> list[str]:
    """Collect auto-picked nearby candidate labels, skipping the primary target."""
    return [
        hint.label
        for hint in collect_nearby_hints(vision, instruction=instruction)
    ]
