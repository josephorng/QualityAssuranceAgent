"""Per-event YOLO/OCR run and the build_vision_context entry point."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from src.common.io_utils import write_json
from src.recorder.models import (
    POINTER_EVENT_KINDS,
    RecordedEvent,
)
from src.recorder.vision_context.text_cache import (
    vision_source_fingerprint,
)
from src.recorder.vision_context.fallback import (
    _persistable_yolo_ocr_fallback,
)
from src.recorder.vision_context.detections import (
    _local_cursor,
    _local_end_cursor,
)
from src.recorder.vision_context.field_hints import (
    format_field_context_hint,
)
from src.recorder.vision_context.destination import (
    _build_filtered_destination_vision,
)
from src.recorder.vision_context.scrollbar_press import (
    _drag_ends_share_monitor,
    press_scrollbar_screen_xyxy,
)
from src.recorder.vision_context.full_image import (
    build_vision_context_full_image,
)
from src.recorder.vision_context.at_point import (
    build_vision_context_at_point,
)
from src.recorder.vision_context.scrollbar_tracks import (
    _compact_vision_point,
    _align_drag_scrollbar_tracks_with_press,
)


def run_pointer_event_yolo_ocr(
    event: RecordedEvent,
    *,
    run_dir: Path,
    persist_debug: bool = True,
) -> dict[str, Any]:
    """Run YOLO+OCR for a pointer event and persist ``yolo_ocr`` JSON (no LLM)."""
    empty: dict[str, Any] = {
        "used_vision": False,
        "candidate_text": "",
        "local_cursor": None,
        "candidates": [],
        "detection_count": 0,
    }
    if event.kind not in POINTER_EVENT_KINDS:
        return empty

    from src.recorder.uia_probe import apply_recorded_efp_same_bbox_wrapper

    apply_recorded_efp_same_bbox_wrapper(event)
    fingerprint = vision_source_fingerprint(event)

    if event.kind == "drag":
        start_local = _local_cursor(event)
        end_local = _local_end_cursor(event)
        if start_local is None or end_local is None:
            return empty

        end_image = event.end_screenshot_path or event.screenshot_path
        # A release off the bar still belongs to the press scrollbar when both
        # shots share a monitor. A cross-monitor drop keeps the raw end point.
        press_scrollbar = (
            press_scrollbar_screen_xyxy(event)
            if _drag_ends_share_monitor(event)
            else None
        )
        # Same-monitor drops store the mouse-down frame in both paths. A
        # cross-monitor drop uses that other monitor's mouse-down frame.
        # Run YOLO+OCR concurrently either way.
        with ThreadPoolExecutor(max_workers=2) as pool:
            start_future = pool.submit(
                build_vision_context_at_point,
                event,
                local_x=start_local[0],
                local_y=start_local[1],
                run_dir=run_dir,
                persist_debug=persist_debug,
                reference_xy=event.cursor_xy,
                image_path=event.screenshot_path,
                debug_name="",
                source_fingerprint=fingerprint,
                uia_snapshot=event.uia_snapshot,
            )
            end_future = pool.submit(
                build_vision_context_at_point,
                event,
                local_x=end_local[0],
                local_y=end_local[1],
                run_dir=run_dir,
                persist_debug=persist_debug,
                reference_xy=event.end_xy,
                image_path=end_image,
                debug_name="_end",
                source_fingerprint=fingerprint,
                uia_snapshot=event.end_uia_snapshot,
                click_window=event.end_click_window,
                monitor_offset=(
                    event.end_monitor_offset
                    if event.end_monitor_offset is not None
                    else event.monitor_offset
                ),
                press_scrollbar_screen_xyxy=press_scrollbar,
            )
            start_result = start_future.result()
            end_result = end_future.result()
        start_compact = _compact_vision_point(start_result)
        end_compact = _build_filtered_destination_vision(
            end_result,
            end_local=end_local,
        )
        _align_drag_scrollbar_tracks_with_press(
            start_compact,
            end_compact,
            start_local=start_local,
            end_local=end_local,
            all_detections=end_result.get("all_detections")
            if isinstance(end_result.get("all_detections"), list)
            else None,
            force_primary_end=True,
            force_dest_twin=True,
        )
        if persist_debug:
            filtered_payload: dict[str, Any] = {
                "event_index": event.index,
                "local_cursor": list(end_local),
                "candidate_text": end_compact["candidate_text"],
                "candidates": end_compact["candidates"],
                "detection_count": end_compact.get("detection_count", 0),
                "source_fingerprint": fingerprint,
            }
            if isinstance(end_compact.get("scrollbar_track"), dict):
                filtered_payload["scrollbar_track"] = end_compact["scrollbar_track"]
            twin_block = _persistable_yolo_ocr_fallback(
                end_compact.get("yolo_ocr_fallback_vision")
                if isinstance(end_compact.get("yolo_ocr_fallback_vision"), dict)
                else None
            )
            if twin_block is not None:
                filtered_payload["yolo_ocr_fallback"] = twin_block
            write_json(
                run_dir / "yolo_ocr" / f"event_{event.index:03d}_end_filtered.json",
                filtered_payload,
            )
        combined_error = start_compact.get("yolo_error") or end_result.get("yolo_error")
        return {
            **start_compact,
            "used_vision": bool(start_compact["used_vision"] or end_compact["used_vision"]),
            "destination": end_compact,
            "field_context": start_compact["field_context"],
            "destination_field_context": end_compact["field_context"],
            **({"yolo_error": combined_error} if combined_error else {}),
        }

    local = _local_cursor(event)
    if local is None:
        result = build_vision_context_full_image(
            event,
            run_dir=run_dir,
            persist_debug=persist_debug,
            source_fingerprint=fingerprint,
        )
        result.pop("bgr", None)
        result.pop("all_detections", None)
        return result

    result = build_vision_context_at_point(
        event,
        local_x=local[0],
        local_y=local[1],
        run_dir=run_dir,
        persist_debug=persist_debug,
        reference_xy=event.cursor_xy,
        source_fingerprint=fingerprint,
    )
    result.pop("bgr", None)
    result.pop("all_detections", None)
    result["field_context"] = format_field_context_hint(result)
    return result


async def build_vision_context(
    event: RecordedEvent,
    *,
    run_dir: Path,
    persist_debug: bool = True,
    log_info: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run YOLO+OCR for pointer events; return context for the LLM.

    Offloads blocking Triton HTTP to a worker thread so the event loop can
    overlap LLM work and other events' vision.
    """
    _ = log_info
    return await asyncio.to_thread(
        run_pointer_event_yolo_ocr,
        event,
        run_dir=run_dir,
        persist_debug=persist_debug,
    )
