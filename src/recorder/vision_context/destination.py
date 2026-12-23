"""Drag destination candidates and the filtered destination vision."""

from __future__ import annotations

from typing import Any

from cua_mcp.select_ui_element import UiDetection, _format_ui_candidates_text
from src.recorder.vision_context.detections import (
    _candidate_dict_to_detection,
    _detection_to_dict,
    _copy_recorded_vision_mode,
)
from src.recorder.vision_context.nearest import (
    _nearest_candidates,
)
from src.recorder.vision_context.click_primary import (
    _destination_target_at_point,
)
from src.recorder.vision_context.field_hints import (
    format_field_context_hint,
)
from src.recorder.vision_context.instruction_text import (
    format_drag_destination_offset_hints,
)


def _destination_candidates(
    all_detections: list[UiDetection],
    end_local: tuple[int, int],
) -> list[UiDetection]:
    """Return destination candidates at the drop point.

    When the drop lands inside a text/element, pin that hit as index 0 and
    append the usual nearest neighbors (deduped).
    """
    nearest = _nearest_candidates(all_detections, end_local[0], end_local[1])
    hit = _destination_target_at_point(all_detections, end_local[0], end_local[1])
    if hit is None:
        return nearest
    others = [det for det in nearest if det != hit]
    return [hit, *others]


def _build_filtered_destination_vision(
    end_result: dict[str, Any],
    *,
    end_local: tuple[int, int],
) -> dict[str, Any]:
    """Build destination vision with drop hit pinned first, then nearest neighbors."""
    all_detections = end_result.get("all_detections")
    if isinstance(all_detections, list) and all_detections:
        filtered = _destination_candidates(all_detections, end_local)
        candidate_dicts = [_detection_to_dict(d) for d in filtered]
        candidate_text = (
            _format_ui_candidates_text(filtered)
            if filtered
            else "(no destination candidates)"
        )
    else:
        candidate_dicts = list(end_result.get("candidates", []))
        filtered = [_candidate_dict_to_detection(c) for c in candidate_dicts]
        candidate_text = (
            _format_ui_candidates_text(filtered)
            if filtered
            else "(no destination candidates)"
        )

    vision = {
        "used_vision": bool(end_result.get("used_vision")),
        "candidate_text": candidate_text,
        "local_cursor": end_local,
        "candidates": candidate_dicts,
        "detection_count": end_result.get("detection_count", 0),
        "field_context": format_field_context_hint(
            {
                "candidates": candidate_dicts,
                "local_cursor": end_local,
            }
        ),
    }
    vision["destination_offset_hints"] = format_drag_destination_offset_hints(
        vision,
        omit_when_inside=False,
    )
    _copy_recorded_vision_mode(end_result, vision)
    fallback_detections = end_result.get("yolo_ocr_fallback_detections")
    if isinstance(fallback_detections, list) and fallback_detections:
        twin_filtered = _destination_candidates(fallback_detections, end_local)
        if twin_filtered:
            twin_dicts = [_detection_to_dict(d) for d in twin_filtered]
            twin: dict[str, Any] = {
                "used_vision": True,
                "candidate_text": _format_ui_candidates_text(twin_filtered),
                "local_cursor": end_local,
                "candidates": twin_dicts,
                "detection_count": len(fallback_detections),
                "field_context": format_field_context_hint(
                    {
                        "candidates": twin_dicts,
                        "local_cursor": end_local,
                    }
                ),
                "vision_path": "yolo_ocr",
            }
            twin["destination_offset_hints"] = format_drag_destination_offset_hints(
                twin,
                omit_when_inside=False,
            )
            vision["yolo_ocr_fallback_vision"] = twin
    elif isinstance(end_result.get("yolo_ocr_fallback_vision"), dict):
        vision["yolo_ocr_fallback_vision"] = end_result["yolo_ocr_fallback_vision"]
    return vision
