"""Build vision context from a full screenshot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cua_mcp.select_ui_element import _format_ui_candidates_text
from src.common.io_utils import imread_bgr, write_json
from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.vision_context.text_cache import (
    vision_source_fingerprint,
    resolve_event_screenshot_path,
)
from src.recorder.vision_context.detections import (
    _detection_to_dict,
)
from src.recorder.vision_context.uia_ranking import (
    _attach_vision_path_fields,
)
from src.recorder.vision_context.recording_uia import (
    _prefetched_uia_from_snapshot,
)
from src.recorder.vision_context.detect import (
    _detect_recording_mouse_targets,
)


def build_vision_context_full_image(
    event: RecordedEvent,
    *,
    run_dir: Path,
    persist_debug: bool = True,
    image_path: str | None = None,
    debug_name: str | None = None,
    source_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Run YOLO+OCR on the full screenshot without a click point.

    Persists every detection (reading order) so the user can pick a click target.
    ``cursor_xy`` / ``local_cursor`` stay null until a target is chosen.
    """
    empty: dict[str, Any] = {
        "used_vision": False,
        "candidate_text": "",
        "local_cursor": None,
        "candidates": [],
        "detection_count": 0,
    }
    fingerprint = source_fingerprint or vision_source_fingerprint(event)

    resolved = resolve_event_screenshot_path(
        event,
        run_dir,
        image_path=image_path,
        debug_name=debug_name,
    )
    resolved_image_path = str(resolved) if resolved is not None else (image_path or event.screenshot_path or "")
    load_error: str | None = None
    bgr = None
    if resolved is None:
        load_error = "找不到截圖檔"
    else:
        bgr = imread_bgr(resolved)
        if bgr is None:
            load_error = "無法讀取截圖"

    if load_error is not None:
        empty["yolo_error"] = load_error
        if persist_debug:
            write_json(
                run_dir / "yolo_ocr" / f"event_{event.index:03d}{debug_name or ''}.json",
                {
                    "event_index": event.index,
                    "image_path": resolved_image_path,
                    "cursor_xy": None,
                    "local_cursor": None,
                    "candidate_text": "",
                    "candidates": [],
                    "detection_count": 0,
                    "yolo_error": load_error,
                    "source_fingerprint": fingerprint,
                },
            )
        return empty

    assert bgr is not None
    offset = event.monitor_offset if event.monitor_offset is not None else (0, 0)
    yolo_error: str | None = None
    vision_timing: dict[str, Any] = {}
    img_h, img_w = bgr.shape[:2]
    uia_prefetched = _prefetched_uia_from_snapshot(
        event.uia_snapshot if isinstance(event.uia_snapshot, dict) else None,
        monitor_offset=offset,
        image_w=img_w,
        image_h=img_h,
        ocr_roi=None,
        window_screen_xywh=None,
    )
    try:
        all_detections, vision_timing = _detect_recording_mouse_targets(
            bgr,
            coord_offset=offset,
            uia_prefetched=uia_prefetched,
        )
    except RuntimeError as exc:
        all_detections = []
        yolo_error = str(exc)

    candidate_dicts = [_detection_to_dict(det) for det in all_detections]
    candidate_text = _format_ui_candidates_text(all_detections) if all_detections else ""
    payload: dict[str, Any] = {
        "event_index": event.index,
        "image_path": resolved_image_path,
        "cursor_xy": None,
        "local_cursor": None,
        "candidate_text": candidate_text,
        "candidates": candidate_dicts,
        "detection_count": len(all_detections),
        "source_fingerprint": fingerprint,
    }
    if yolo_error:
        payload["yolo_error"] = yolo_error
    if vision_timing.get("recording_ocr_deferred") is not None:
        payload["recording_ocr_deferred"] = bool(
            vision_timing.get("recording_ocr_deferred")
        )
        payload["recording_uia_sufficient"] = bool(
            vision_timing.get("recording_uia_sufficient")
        )
    _attach_vision_path_fields(payload, vision_timing)

    if persist_debug:
        suffix = debug_name or ""
        debug_path = run_dir / "yolo_ocr" / f"event_{event.index:03d}{suffix}.json"
        write_json(debug_path, payload)

    result: dict[str, Any] = {
        "used_vision": bool(candidate_dicts),
        "candidate_text": candidate_text,
        "local_cursor": None,
        "candidates": candidate_dicts,
        "detection_count": len(all_detections),
        "bgr": bgr,
        "all_detections": all_detections,
        "yolo_error": yolo_error,
        "field_context": "(none)",
        "recording_ocr_deferred": vision_timing.get("recording_ocr_deferred"),
        "recording_uia_sufficient": vision_timing.get("recording_uia_sufficient"),
        "vision_path": vision_timing.get("vision_path"),
    }
    reason = vision_timing.get("vision_path_reason")
    if isinstance(reason, str) and reason.strip():
        result["vision_path_reason"] = reason.strip()
    return result
