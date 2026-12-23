"""Build vision context at a click point."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
from PIL import Image

from cua_mcp.color_spatial_segment import (
    ColorSegmentResult,
    color_segment_to_json_dict,
    load_color_segment_params,
    segment_image_by_color,
    spatial_region_rank_for_detections,
)
from cua_mcp.select_ui_element import UiDetection, _format_ui_candidates_text
from src.common.io_utils import imread_bgr, write_json
from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.vision_context._constants import (
    _UIA_SNAPSHOT_UNSET,
)
from src.recorder.vision_context.text_cache import (
    vision_source_fingerprint,
    resolve_event_screenshot_path,
)
from src.recorder.vision_context.fallback import (
    _persistable_yolo_ocr_fallback,
    _yolo_ocr_fallback_vision_from_detections,
    _uia_primary_hub_bbox,
    _in_hub_twin_vision_from_detections,
    _persistable_in_hub_twin,
)
from src.recorder.vision_context.detections import (
    _detection_to_dict,
)
from src.recorder.vision_context.nearest import (
    _nearest_candidates,
)
from src.recorder.vision_context.click_primary import (
    _promote_click_primary_detections,
)
from src.recorder.vision_context.field_hints import (
    format_field_context_hint,
)
from src.recorder.vision_context.nearby_hints import (
    _annotate_clicked_char_target,
)
from src.recorder.vision_context.uia_ranking import (
    _ui_detection_to_segment,
    UNASSIGNED_UIA_PARENT_RANK,
    _uia_parent_ranks_for_event,
    _maybe_demote_uia_path_for_weak_efp_ocr_disagree,
    _maybe_demote_uia_path_for_non_uia_primary,
    _attach_vision_path_fields,
)
from src.recorder.vision_context.scrollbar_press import (
    _screen_xyxy_to_local_xywh,
)
from src.recorder.vision_context.recording_uia import (
    _prefetched_uia_from_snapshot,
)
from src.recorder.vision_context.detect import (
    _detect_recording_mouse_targets,
)
from src.recorder.vision_context.scrollbar_tracks import (
    annotate_scrollbar_track,
)


def build_vision_context_at_point(
    event: RecordedEvent,
    *,
    local_x: int,
    local_y: int,
    run_dir: Path,
    persist_debug: bool = True,
    reference_xy: tuple[int, int] | None = None,
    image_path: str | None = None,
    debug_name: str | None = None,
    source_fingerprint: str | None = None,
    click_window: dict[str, Any] | None = None,
    monitor_offset: tuple[int, int] | None = None,
    uia_snapshot: dict[str, Any] | None | object = _UIA_SNAPSHOT_UNSET,
    press_scrollbar_screen_xyxy: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Run YOLO+OCR and rank candidates nearest to explicit screenshot-local coords.

    ``click_window`` overrides the event press-time window used as the OCR ROI.
    Pass the drag release window when ranking the drop point.

    ``monitor_offset`` is the origin of the screenshot being read. A live window
    match is in screen coordinates and is shifted by this origin. The stored
    ``rect`` is already image-local and is not shifted again. Defaults to the
    event press-time monitor.

    ``press_scrollbar_screen_xyxy`` is the press scrollbar in screen coordinates.
    A drag release counts as that bar after the cross-axis snap. ``local_cursor``
    stays the raw release point.
    """
    empty: dict[str, Any] = {
        "used_vision": False,
        "candidate_text": "",
        "local_cursor": (local_x, local_y),
        "candidates": [],
        "detection_count": 0,
    }
    from src.recorder.uia_probe import apply_recorded_efp_same_bbox_wrapper

    apply_recorded_efp_same_bbox_wrapper(event)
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
                    "cursor_xy": list(reference_xy) if reference_xy else None,
                    "local_cursor": [local_x, local_y],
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
    if monitor_offset is not None:
        screenshot_offset = (int(monitor_offset[0]), int(monitor_offset[1]))
    else:
        screenshot_offset = offset
    yolo_error: str | None = None
    # Live match uses the window's current screen rect for OCR ROI geometry and,
    # when the hwnd is still matchable, for UIA input/scrollbar/text refine.
    # Stored ``rect`` stays image-local when that match is missing.
    stored_window = click_window if click_window is not None else event.click_window
    click_window_payload = stored_window if isinstance(stored_window, dict) else None
    enhance_roi = None
    live_input_hwnd: int | None = None
    live_input_window_screen_xywh: tuple[int, int, int, int] | None = None
    if click_window_payload is not None:
        from src.recorder.window_snapshot import (
            find_matching_click_window,
            resolve_ocr_roi_local,
        )

        img_h, img_w = bgr.shape[:2]
        enhance_roi = resolve_ocr_roi_local(
            click_window_payload,
            image_w=img_w,
            image_h=img_h,
            monitor_offset=screenshot_offset,
        )
        live = find_matching_click_window(click_window_payload)
        if live is not None:
            live_input_hwnd = int(live.hwnd)
            live_input_window_screen_xywh = live.screen_rect()
    chosen_snapshot = (
        event.uia_snapshot if uia_snapshot is _UIA_SNAPSHOT_UNSET else uia_snapshot
    )
    uia_prefetched = None
    if isinstance(chosen_snapshot, dict):
        img_h, img_w = bgr.shape[:2]
        uia_prefetched = _prefetched_uia_from_snapshot(
            chosen_snapshot,
            monitor_offset=screenshot_offset,
            image_w=img_w,
            image_h=img_h,
            ocr_roi=enhance_roi,
            window_screen_xywh=live_input_window_screen_xywh,
        )
    forced_scrollbar_bbox: tuple[int, int, int, int] | None = None
    if press_scrollbar_screen_xyxy is not None:
        forced_scrollbar_bbox = _screen_xyxy_to_local_xywh(
            press_scrollbar_screen_xyxy,
            screenshot_offset,
        )
    vision_timing: dict = {}
    efp_payload = (
        event.element_from_point
        if isinstance(event.element_from_point, dict)
        else None
    )
    focused_payload = (
        event.focused_element
        if isinstance(getattr(event, "focused_element", None), dict)
        else None
    )
    try:
        all_detections, vision_timing = _detect_recording_mouse_targets(
            bgr,
            coord_offset=offset,
            ocr_roi=enhance_roi,
            live_input_hwnd=None if uia_prefetched is not None else live_input_hwnd,
            live_input_monitor_offset=screenshot_offset,
            live_input_window_screen_xywh=live_input_window_screen_xywh,
            timing_out=vision_timing,
            local_x=local_x,
            local_y=local_y,
            uia_prefetched=uia_prefetched,
            forced_scrollbar_bbox=forced_scrollbar_bbox,
            element_from_point=efp_payload,
            efp_monitor_offset=screenshot_offset,
            focused_element=focused_payload,
        )
    except RuntimeError as exc:
        all_detections = []
        yolo_error = str(exc)

    # Weak-EFP safety: if UIA won but OCR nearest hub disagrees, demote to YOLO.
    fallback_for_demote = vision_timing.get("yolo_ocr_fallback_detections")
    if (
        vision_timing.get("vision_path") == "uia"
        and isinstance(fallback_for_demote, list)
        and fallback_for_demote
    ):
        yolo_probe = _nearest_candidates(
            fallback_for_demote,
            local_x,
            local_y,
        )
        yolo_probe = _promote_click_primary_detections(yolo_probe, local_x, local_y)
        uia_probe = _nearest_candidates(all_detections, local_x, local_y)
        uia_probe = _promote_click_primary_detections(uia_probe, local_x, local_y)
        uia_text = uia_probe[0].text if uia_probe else None
        yolo_text = yolo_probe[0].text if yolo_probe else None
        if _maybe_demote_uia_path_for_weak_efp_ocr_disagree(
            vision_timing=vision_timing,
            element_from_point=efp_payload,
            uia_primary_text=uia_text,
            yolo_primary_text=yolo_text,
        ) or (
            # A release snapped onto the press bar is owned by that bar, not
            # by the OCR text nearest to the off-track pointer.
            vision_timing.get("efp_peer_bbox_source") != "forced_press_scrollbar"
            and _maybe_demote_uia_path_for_non_uia_primary(
                vision_timing=vision_timing,
                uia_primary=uia_probe[0] if uia_probe else None,
                detections=all_detections,
            )
        ):
            all_detections = list(fallback_for_demote)
            vision_timing.pop("yolo_ocr_fallback_detections", None)

    nearest: list[UiDetection] = []
    candidate_text = ""
    segment_result: ColorSegmentResult | None = None
    # UIA parent bboxes (recorded on the press EFP) rank landmarks first; SLIC
    # color segmentation only runs when no usable parent chain exists.
    parent_ranks = _uia_parent_ranks_for_event(
        efp_payload,
        all_detections,
        click_xy=(local_x, local_y),
        monitor_offset=screenshot_offset,
        image_size=(bgr.shape[1], bgr.shape[0]),
    )
    if all_detections:
        if not parent_ranks:
            segment_detections = [
                _ui_detection_to_segment(det) for det in all_detections
            ]
            try:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                segment_result = segment_image_by_color(
                    Image.fromarray(rgb, mode="RGB"),
                    params=load_color_segment_params(),
                    detections=segment_detections,
                )
            except Exception:
                segment_result = None
        nearest = _nearest_candidates(
            all_detections,
            local_x,
            local_y,
            segment_result=segment_result,
            parent_ranks=parent_ranks or None,
        )
        # Click point is the geometric reference; promote a containing target or
        # a nearby-style landmark to candidates[0] for instruction naming.
        nearest = _promote_click_primary_detections(nearest, local_x, local_y)
        candidate_text = _format_ui_candidates_text(nearest)

    spatial_ranks: dict[tuple[int, int, int, int], int] = {}
    if segment_result is not None and nearest:
        landmark_box = tuple(int(v) for v in nearest[0].bbox)
        spatial_ranks = spatial_region_rank_for_detections(
            landmark_box,
            segment_result,
            [_ui_detection_to_segment(det) for det in all_detections],
            cursor_xy=(local_x, local_y),
        )

    candidate_dicts = [
        _detection_to_dict(
            det,
            spatial_region_rank=spatial_ranks.get(tuple(int(v) for v in det.bbox), 0),
            uia_parent_rank=(
                parent_ranks.get(
                    tuple(int(v) for v in det.bbox),
                    UNASSIGNED_UIA_PARENT_RANK,
                )
                if parent_ranks
                else None
            ),
        )
        for det in nearest
    ]
    if all_detections and candidate_dicts:
        _annotate_clicked_char_target(bgr, candidate_dicts, local_x, local_y)
    payload: dict[str, Any] = {
        "event_index": event.index,
        "image_path": resolved_image_path,
        "cursor_xy": list(reference_xy) if reference_xy else None,
        "local_cursor": [local_x, local_y],
        "candidate_text": candidate_text,
        "candidates": candidate_dicts,
        "detection_count": len(all_detections),
        "source_fingerprint": fingerprint,
    }
    if vision_timing.get("recording_ocr_deferred") is not None:
        payload["recording_ocr_deferred"] = bool(
            vision_timing.get("recording_ocr_deferred")
        )
        payload["recording_uia_sufficient"] = bool(
            vision_timing.get("recording_uia_sufficient")
        )
    _attach_vision_path_fields(payload, vision_timing)
    debug_layers = vision_timing.get("debug_layers")
    if isinstance(debug_layers, dict):
        payload["debug_layers"] = debug_layers
    if segment_result is not None:
        landmark_box_for_segment: tuple[int, int, int, int] | None = None
        if nearest:
            landmark_box_for_segment = tuple(int(v) for v in nearest[0].bbox)
        else:
            landmark_box_for_segment = (local_x - 1, local_y - 1, 2, 2)
        payload["color_segment"] = color_segment_to_json_dict(
            segment_result,
            landmark_box=landmark_box_for_segment,
            cursor_xy=(local_x, local_y),
        )
    if yolo_error:
        payload["yolo_error"] = yolo_error

    vision_for_track: dict[str, Any] = {
        "candidates": candidate_dicts,
        "candidate_text": candidate_text,
    }
    track = annotate_scrollbar_track(
        vision_for_track,
        local_x=local_x,
        local_y=local_y,
        all_detections=all_detections or None,
        require_point_inside=True,
    )
    if track is not None:
        payload["scrollbar_track"] = track
        payload["candidates"] = vision_for_track["candidates"]
        payload["candidate_text"] = vision_for_track.get("candidate_text") or candidate_text
        candidate_dicts = payload["candidates"]
        candidate_text = payload["candidate_text"]

    fallback_detections = vision_timing.get("yolo_ocr_fallback_detections")
    yolo_ocr_fallback_vision: dict[str, Any] | None = None
    in_hub_twin_checked = False
    in_hub_twin_vision: dict[str, Any] | None = None
    if isinstance(fallback_detections, list) and fallback_detections:
        content_leaves: list[UiDetection] | None = None
        if (
            vision_timing.get("vision_path") == "uia"
            and isinstance(all_detections, list)
            and all_detections
        ):
            content_leaves = all_detections
        yolo_ocr_fallback_vision = _yolo_ocr_fallback_vision_from_detections(
            bgr,
            fallback_detections,
            local_x,
            local_y,
            content_leaf_detections=content_leaves,
        )
        persistable = _persistable_yolo_ocr_fallback(yolo_ocr_fallback_vision)
        if persistable is not None:
            payload["yolo_ocr_fallback"] = persistable
        # In-hub twin: only for a plain UIA-primary click. A hub bbox is the
        # precondition; the twin itself is omitted when no detection lies in it.
        hub_bbox = (
            _uia_primary_hub_bbox(all_detections)
            if vision_timing.get("vision_path") == "uia" and event.kind != "drag"
            else None
        )
        if hub_bbox is not None:
            in_hub_twin_checked = True
            in_hub_twin_vision = _in_hub_twin_vision_from_detections(
                bgr,
                fallback_detections,
                hub_bbox,
                local_x,
                local_y,
            )
            payload["in_hub_twin_checked"] = True
            in_hub_block = _persistable_in_hub_twin(in_hub_twin_vision)
            if in_hub_twin_vision is not None and in_hub_block is None:
                in_hub_twin_vision = None
            if in_hub_block is not None:
                payload["in_hub_twin"] = in_hub_block

    if persist_debug:
        suffix = debug_name or ""
        debug_path = run_dir / "yolo_ocr" / f"event_{event.index:03d}{suffix}.json"
        write_json(debug_path, payload)

    result: dict[str, Any] = {
        "used_vision": True,
        "candidate_text": candidate_text,
        "local_cursor": (local_x, local_y),
        "candidates": candidate_dicts,
        "detection_count": len(all_detections),
        "bgr": bgr,
        "all_detections": all_detections,
        "yolo_error": yolo_error,
        "field_context": format_field_context_hint(
            {
                "candidates": candidate_dicts,
                "local_cursor": (local_x, local_y),
            }
        ),
        "vision_path": vision_timing.get("vision_path"),
    }
    reason = vision_timing.get("vision_path_reason")
    if isinstance(reason, str) and reason.strip():
        result["vision_path_reason"] = reason.strip()
    if track is not None:
        result["scrollbar_track"] = track
    if isinstance(fallback_detections, list) and fallback_detections:
        result["yolo_ocr_fallback_detections"] = fallback_detections
    if yolo_ocr_fallback_vision is not None:
        result["yolo_ocr_fallback_vision"] = yolo_ocr_fallback_vision
    if in_hub_twin_checked:
        result["in_hub_twin_checked"] = True
    if in_hub_twin_vision is not None:
        result["in_hub_twin_vision"] = in_hub_twin_vision
    return result
