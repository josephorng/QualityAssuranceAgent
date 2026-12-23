"""Candidate keys, nearby context comments, and offset phrases for instructions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.io_utils import write_json
from src.common.nearby_side import (
    NearbyHint,
    format_nearby_context_comment,
    merge_nearby_hints,
    strip_nearby_context_comments,
)
from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.vision_context.detections import (
    _bbox_area,
    _visible_text,
    _bbox_center_inside,
    _drop_point_inside_candidate,
    _as_bbox_xywh,
    _candidate_text_from_dicts,
    _candidate_center,
    _candidate_bbox_tuple,
)
from src.recorder.vision_context.click_primary import (
    _candidate_usable_non_decorative_icon,
)
from src.recorder.vision_context.field_hints import (
    format_drag_relative_offset_phrase,
    _candidate_display_label,
)
from src.recorder.vision_context.nearby_hints import (
    collect_nearby_hints,
)
from src.recorder.vision_context.yolo_payload import (
    load_yolo_ocr_payload,
)
from src.recorder.vision_context.scrollbar_tracks import (
    scrollbar_track_percent_phrase,
)


def local_to_global_xy(
    event: RecordedEvent,
    local_xy: tuple[int, int],
) -> tuple[int, int]:
    """Map screenshot-local coords to global desktop coords via ``monitor_offset``."""
    lx, ly = local_xy
    if event.monitor_offset is not None:
        ox, oy = event.monitor_offset
        return lx + ox, ly + oy
    return lx, ly


def candidate_bbox_key(candidate: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Return a comparable ``(x, y, w, h)`` key for matching re-detected boxes."""
    return _candidate_bbox_tuple(candidate)


def reorder_yolo_ocr_primary(
    run_root: Path,
    event_index: int,
    primary_index: int,
    *,
    suffix: str = "",
) -> dict[str, Any]:
    """Move ``candidates[primary_index]`` to index 0 and persist ``yolo_ocr``.

    Regenerates ``candidate_text`` to match the new order. Returns the updated
    payload. Raises ``ValueError`` when the file/index is invalid. No-op write
    when ``primary_index`` is already 0 (still returns the payload).
    """
    if not isinstance(primary_index, int) or primary_index < 0:
        raise ValueError("invalid primary index")

    path = Path(run_root) / "yolo_ocr" / f"event_{int(event_index):03d}{suffix}.json"
    payload = load_yolo_ocr_payload(run_root, event_index, suffix=suffix)
    if payload is None:
        raise ValueError("yolo_ocr not found")

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("no candidates")
    if primary_index >= len(candidates):
        raise ValueError("primary index out of range")

    if primary_index != 0:
        reordered = list(candidates)
        chosen = reordered.pop(primary_index)
        reordered.insert(0, chosen)
        payload = dict(payload)
        payload["candidates"] = reordered
        payload["candidate_text"] = _candidate_text_from_dicts(reordered)
        write_json(path, payload)
    return payload


def append_nearby_context_comment(
    instruction: str,
    vision: dict[str, Any],
    hints: list[NearbyHint] | None = None,
) -> str:
    """Append a nearby-context parenthetical comment when vision data is available."""
    if not vision.get("used_vision"):
        return instruction
    if hints is None:
        hints = collect_nearby_hints(vision, instruction=instruction)
    comment = format_nearby_context_comment(
        hints,
        location="附近",
    )
    if comment is None:
        return instruction
    return instruction + comment


def _is_scrollbar_track_percent_drag(
    instruction: str,
    vision: dict[str, Any],
    destination: dict[str, Any],
) -> bool:
    """True for ``從滾動條的N%處拖到M%處`` style track drags."""
    if not scrollbar_track_percent_phrase(vision):
        return False
    if not scrollbar_track_percent_phrase(destination):
        return False
    cleaned = strip_nearby_context_comments(instruction)
    return "滾動條" in cleaned and "拖到" in cleaned


def append_drag_nearby_context_comments(
    instruction: str,
    vision: dict[str, Any],
    destination: dict[str, Any],
    start_hints: list[NearbyHint] | None = None,
    end_hints: list[NearbyHint] | None = None,
) -> str:
    """Insert start nearby comment before 拖到; append destination comment at end.

    Scrollbar track-percent drags use a single trailing ``（在…）`` comment
    (merged start+end landmarks) instead of split 起點/終點 parentheticals.
    """
    if not vision.get("used_vision"):
        return instruction

    if start_hints is None:
        start_hints = collect_nearby_hints(vision, instruction=instruction)
    if end_hints is None:
        end_hints = collect_nearby_hints(destination, instruction=instruction)

    if _is_scrollbar_track_percent_drag(instruction, vision, destination):
        merged = merge_nearby_hints(start_hints, end_hints)
        comment = format_nearby_context_comment(merged, location="附近")
        if comment is None:
            return instruction
        return instruction + comment

    result = instruction
    start_comment = format_nearby_context_comment(
        start_hints,
        location="起點",
    )
    if start_comment and "拖到" in result:
        drag_at = result.index("拖到")
        result = result[:drag_at] + start_comment + result[drag_at:]

    dest_comment = format_nearby_context_comment(
        end_hints,
        location="終點",
    )
    if dest_comment:
        result = result + dest_comment

    return result


def _candidate_matches_anchor(candidate: dict[str, Any], anchor: str) -> bool:
    """True when candidate visible text, raw text, or icon label equals ``anchor``."""
    text = _visible_text(candidate.get("text"))
    if text and text == anchor:
        return True
    raw = str(candidate.get("text") or "").strip()
    if raw and raw == anchor:
        return True
    for icon in candidate.get("icons") or []:
        if not isinstance(icon, dict):
            continue
        label = str(icon.get("chinese_id") or icon.get("id") or "").strip()
        if label == anchor:
            return True
    return False


def format_drag_destination_offset_hints(
    destination: dict[str, Any],
    *,
    omit_when_inside: bool = True,
) -> str:
    """Format per-candidate drop offsets for the drag destination LLM prompt.

    ``omit_when_inside`` keeps click hints quiet when the pointer is inside the
    anchor box. Drag recording passes False so an in-box point still reports
    its center offset.
    """
    local = destination.get("local_cursor")
    if not isinstance(local, (list, tuple)) or len(local) != 2:
        return "(none)"
    drop_x, drop_y = int(local[0]), int(local[1])
    candidates = destination.get("candidates") or []
    if not candidates:
        return "(none)"

    lines: list[str] = []
    for index, candidate in enumerate(candidates):
        label = _candidate_display_label(candidate)
        if omit_when_inside and _drop_point_inside_candidate(drop_x, drop_y, candidate):
            lines.append(f"[index {index}] {label}: (on anchor, offset negligible)")
            continue
        center = _candidate_center(candidate)
        if center is None:
            continue
        dx = drop_x - center[0]
        dy = drop_y - center[1]
        phrase = format_drag_relative_offset_phrase(dx, dy)
        if phrase is None:
            lines.append(f"[index {index}] {label}: (on anchor, offset negligible)")
        else:
            lines.append(f"[index {index}] {label}: {phrase}")
    return "\n".join(lines) if lines else "(none)"


def candidate_anchor_name(candidate: dict[str, Any]) -> str | None:
    """Return the label used to match a candidate in drag offset lookup.

    Prefer visible OCR text over icon labels (same order as format_drag_candidate_anchor).
    """
    visible = _visible_text(candidate.get("text"))
    if visible:
        return visible
    for icon in candidate.get("icons") or []:
        if not isinstance(icon, dict):
            continue
        label = str(icon.get("chinese_id") or icon.get("id") or "").strip()
        if label:
            return label
    raw = str(candidate.get("text") or "").strip()
    return raw or None


def candidate_offset_for_instruction(
    destination: dict[str, Any],
    anchor_text: str,
    *,
    omit_when_inside: bool = True,
) -> str | None:
    """Return the offset phrase for an anchor named in a pointer instruction.

    Clicks pass the default and skip the phrase when the pointer is inside the
    anchor box. Drag recording passes ``omit_when_inside=False`` so replay can
    aim at the recorded point inside that box.
    """
    anchor = anchor_text.strip()
    if not anchor:
        return None
    local = destination.get("local_cursor")
    if not isinstance(local, (list, tuple)) or len(local) != 2:
        return None
    drop_x, drop_y = int(local[0]), int(local[1])
    for candidate in destination.get("candidates") or []:
        if not _candidate_matches_anchor(candidate, anchor):
            continue
        if omit_when_inside and _drop_point_inside_candidate(drop_x, drop_y, candidate):
            return None
        center = _candidate_center(candidate)
        if center is None:
            continue
        return format_drag_relative_offset_phrase(drop_x - center[0], drop_y - center[1])
    return None


def _efp_primary_hosts_nested_icon_click(
    candidates: list[dict[str, Any]],
    drop_x: int,
    drop_y: int,
) -> bool:
    """True when an EFP Input primary contains a nested icon under the click.

    The UIA primary names the field; the OCR/YOLO icon the user actually hit is
    only a sub-region. Replay would otherwise aim at the field center, so the
    click point must be carried as an offset. Plain clicks on the field body
    (no nested icon under the cursor) keep the bare field hub.
    """
    primary = candidates[0]
    if not isinstance(primary, dict):
        return False
    if str(primary.get("source") or "").strip().lower() != "uia_efp":
        return False
    if str(primary.get("class_name") or "").strip() != "input":
        return False
    pb = _as_bbox_xywh(primary.get("bbox"))
    if pb is None:
        return False
    primary_area = _bbox_area(pb)
    for candidate in candidates[1:]:
        if not isinstance(candidate, dict):
            continue
        if not _candidate_usable_non_decorative_icon(candidate):
            continue
        cb = _as_bbox_xywh(candidate.get("bbox"))
        if cb is None or _bbox_area(cb) >= primary_area:
            continue
        if not _bbox_center_inside(pb, cb):
            continue
        if _drop_point_inside_candidate(drop_x, drop_y, candidate):
            return True
    return False


def primary_candidate_offset(vision: dict[str, Any]) -> str | None:
    """Return relative-pixel offset from the nearest candidate, or None if on-target."""
    candidates = vision.get("candidates") or []
    if not candidates:
        return None
    local = vision.get("local_cursor")
    if not isinstance(local, (list, tuple)) or len(local) != 2:
        return None
    drop_x, drop_y = int(local[0]), int(local[1])
    primary = candidates[0]
    if _drop_point_inside_candidate(
        drop_x, drop_y, primary
    ) and not _efp_primary_hosts_nested_icon_click(candidates, drop_x, drop_y):
        return None
    center = _candidate_center(primary)
    if center is None:
        return None
    return format_drag_relative_offset_phrase(drop_x - center[0], drop_y - center[1])
