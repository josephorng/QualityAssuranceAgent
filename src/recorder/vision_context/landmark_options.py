"""Recording page landmark, primary-target, and pick-target options."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.nearby_side import (
    side_to_schema_value,
    side_to_zh,
)
from src.recorder.vision_context._constants import (
    _MAX_PRIMARY_TARGET_OPTIONS,
    _MAX_PICK_TARGET_OPTIONS,
    _MAX_NEARBY_LANDMARK_OPTIONS_PER_SIDE,
)
from src.recorder.vision_context.detections import (
    _point_to_bbox_distance_sq,
    _as_bbox_xywh,
)
from src.recorder.vision_context.nearby_hints import (
    _candidate_label_for_hint,
    _is_unknown_nearby_landmark,
    _label_already_in_instruction,
    _click_xy_from_vision,
    _neighbor_side_for_candidate,
)
from src.recorder.vision_context.yolo_payload import (
    load_yolo_ocr_payload,
    vision_from_yolo_ocr,
)
from src.recorder.vision_context.uia_ranking import (
    UNASSIGNED_UIA_PARENT_RANK,
)


def list_nearby_landmark_options(
    vision: dict[str, Any],
    *,
    instruction: str = "",
) -> list[dict[str, Any]]:
    """Return labelable neighbor landmarks for the recording HTML picker.

    Each option is ``{"label", "side", "display"}`` where ``side`` is the schema
    string (e.g. ``lower_left``) or ``None``. Skips the primary candidate, generic
    labels, and labels already present in the base instruction (after
    nearby comments are stripped) so the click target itself is excluded.
    When the click is inside a neighbor ``input`` / ``scrollbar``, ``side`` is
    ``inside`` (裡面).

    Per directed side (and ``inside`` / undirected), keeps at most
    ``_MAX_NEARBY_LANDMARK_OPTIONS_PER_SIDE`` options, preferring those closest
    to the click (``local_cursor``, else primary center).
    """
    from src.common.nearby_side import strip_nearby_context_comments

    candidates = vision.get("candidates") or []
    if len(candidates) < 2:
        return []

    primary = candidates[0]
    if not isinstance(primary, dict):
        return []
    primary_bbox = _as_bbox_xywh(primary.get("bbox"))
    click_xy = _click_xy_from_vision(vision, primary=primary)

    base_instruction = strip_nearby_context_comments(instruction) if instruction else ""

    # ((uia_parent_rank, spatial_rank), distance_sq, order, option) — closest per
    # side for the HTML picker. Payloads without ``uia_parent_rank`` tie on it.
    pending: list[tuple[tuple[int, int], float, int, dict[str, Any]]] = []
    seen: set[str] = set()
    for order, candidate in enumerate(candidates[1:]):
        if not isinstance(candidate, dict):
            continue
        label = _candidate_label_for_hint(candidate)
        if not label or label in seen:
            continue
        if _is_unknown_nearby_landmark(label, candidate):
            continue
        if base_instruction and _label_already_in_instruction(label, base_instruction):
            continue
        seen.add(label)
        side = _neighbor_side_for_candidate(
            candidate,
            primary_bbox=primary_bbox,
            click_xy=click_xy,
        )
        if side is not None:
            display = f"{label}（{side_to_zh(side)}）"
        else:
            display = label
        bbox = _as_bbox_xywh(candidate.get("bbox"))
        if click_xy is not None and bbox is not None:
            dist_sq = _point_to_bbox_distance_sq(click_xy[0], click_xy[1], bbox)
        else:
            dist_sq = float(order)
        spatial_rank = int(candidate.get("spatial_region_rank", 0))
        try:
            parent_rank = int(
                candidate.get("uia_parent_rank", UNASSIGNED_UIA_PARENT_RANK)
            )
        except (TypeError, ValueError):
            parent_rank = UNASSIGNED_UIA_PARENT_RANK
        pending.append(
            (
                (parent_rank, spatial_rank),
                dist_sq,
                order,
                {
                    "label": label,
                    "side": side_to_schema_value(side),
                    "display": display,
                },
            )
        )

    by_side: dict[
        str | None, list[tuple[tuple[int, int], float, int, dict[str, Any]]]
    ] = {}
    for item in pending:
        side_key = item[3].get("side")
        if side_key is None or side_key == "":
            bucket: str | None = None
        else:
            bucket = str(side_key)
        by_side.setdefault(bucket, []).append(item)

    kept: list[tuple[tuple[int, int], float, int, dict[str, Any]]] = []
    for items in by_side.values():
        items.sort(key=lambda row: (row[0], row[1], row[2]))
        kept.extend(items[:_MAX_NEARBY_LANDMARK_OPTIONS_PER_SIDE])
    kept.sort(key=lambda row: (row[0], row[1], row[2]))
    return [option for _, _, _, option in kept]


def load_recording_landmark_options(
    run_root: Path,
    event_index: int,
    *,
    kind: str,
    instruction: str = "",
) -> dict[str, list[dict[str, Any]]]:
    """Load landmark option groups for a recording event.

    Returns ``{"start": [...]}`` for click/scroll, or ``{"start": [...], "end": [...]}``
    for drag (終點 from ``_end_filtered`` with ``_end`` fallback).
    """
    start_vision = vision_from_yolo_ocr(run_root, event_index, suffix="")
    start_options = list_nearby_landmark_options(
        start_vision, instruction=instruction
    )
    if kind != "drag":
        return {"start": start_options}

    end_vision = drag_end_vision(run_root, event_index)
    end_options = list_nearby_landmark_options(end_vision, instruction=instruction)
    return {"start": start_options, "end": end_options}


def drag_end_yolo_suffix(run_root: Path, event_index: int) -> str:
    """Prefer ``_end_filtered`` when it has candidates; otherwise ``_end``."""
    filtered = load_yolo_ocr_payload(
        run_root, event_index, suffix="_end_filtered"
    )
    if isinstance(filtered, dict) and filtered.get("candidates"):
        return "_end_filtered"
    return "_end"


def drag_end_vision(run_root: Path, event_index: int) -> dict[str, Any]:
    """Load destination vision for a drag event (filtered file when present)."""
    return vision_from_yolo_ocr(
        run_root,
        event_index,
        suffix=drag_end_yolo_suffix(run_root, event_index),
    )


def list_primary_target_options(
    vision: dict[str, Any],
    *,
    max_options: int | None = _MAX_PRIMARY_TARGET_OPTIONS,
    mark_current: bool = True,
) -> list[dict[str, Any]]:
    """Return selectable primary click/drag targets from ranked candidates.

    Each option is ``{"index", "label", "display"}``. Index 0 is the current
    primary when ``mark_current`` is True. Candidates without a meaningful
    hub-style label are omitted. When ``max_options`` is set, only that many
    leading candidates (``candidates`` order) are considered.
    """
    candidates = vision.get("candidates") or []
    if not isinstance(candidates, list) or not candidates:
        return []

    limited = candidates if max_options is None else candidates[:max_options]
    options: list[dict[str, Any]] = []
    for index, candidate in enumerate(limited):
        if not isinstance(candidate, dict):
            continue
        label = _candidate_label_for_hint(candidate)
        if not label:
            continue
        display = f"{label}（目前）" if mark_current and index == 0 else label
        options.append({"index": index, "label": label, "display": display})
    return options


def list_pick_target_options(vision: dict[str, Any]) -> list[dict[str, Any]]:
    """Return labeled detections for choosing a click point when ``cursor_xy`` is unset."""
    return list_primary_target_options(
        vision,
        max_options=_MAX_PICK_TARGET_OPTIONS,
        mark_current=False,
    )


def load_recording_primary_target_options(
    run_root: Path,
    event_index: int,
    *,
    kind: str,
) -> dict[str, list[dict[str, Any]]]:
    """Load primary-target option groups for a recording event.

    Returns ``{"start": [...]}`` for click/scroll/hold, or
    ``{"start": [...], "end": [...]}`` for drag.
    """
    start_options = list_primary_target_options(
        vision_from_yolo_ocr(run_root, event_index, suffix="")
    )
    if kind != "drag":
        return {"start": start_options}
    end_options = list_primary_target_options(
        drag_end_vision(run_root, event_index)
    )
    return {"start": start_options, "end": end_options}


def load_recording_pick_target_options(
    run_root: Path,
    event_index: int,
) -> list[dict[str, Any]]:
    """Load pick-target options for a pointer event that still has no ``cursor_xy``."""
    return list_pick_target_options(
        vision_from_yolo_ocr(run_root, event_index, suffix="")
    )
