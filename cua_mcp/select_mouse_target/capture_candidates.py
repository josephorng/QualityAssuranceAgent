"""Capture monitors and detect mouse candidates; OCR-fallback select fields."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np

from cua_mcp.instruction_offset import (
    parse_mouse_target_instruction,
    split_vision_mode,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _format_ui_candidates_text,
    _sort_detections_reading_order,
)
from src.common.io_utils import imwrite_bgr
from src.common.nearby_side import (
    merge_nearby_hints,
    nearby_hints_to_labels,
    nearby_hints_to_phrases,
)
from cua_mcp.yolo_onnx import (
    DEFAULT_CONF_YOLOV26_END2END,
)
from src.common.monitor_prompt import selected_eye_monitor_indices
from src.common.run_state import (
    log_info_if_ready as _log_info,
    ts_name,
)
from src.eye.capture import active_monitor_offset, grab_monitor_bgr, monitor_details
from cua_mcp.select_mouse_target._shared import (
    _run_manager,
    EMPTY_IN_HUB_YOLO_SLEEP_S,
)
from cua_mcp.select_mouse_target.vision_plan import (
    _mouse_vision_plan,
    _live_uia_scan_kwargs,
)
from cua_mcp.select_mouse_target.detections import (
    _offset_detection,
)
from cua_mcp.select_mouse_target.timing import (
    _vision_roi_fields,
    _ocr_reuse_count_fields,
    _notify_replay_vision_path,
)
from cua_mcp.select_mouse_target.yolo_prefetch import (
    _YoloPrefetch,
    _yolo_prefetch_kwargs,
)
from cua_mcp.select_mouse_target.ocr_pending import (
    _MouseOcrPending,
)
from cua_mcp.select_mouse_target.monitor_detect import (
    _collect_monitor_detections,
)
from cua_mcp.select_mouse_target.disambiguate import (
    _write_yolo_ocr_sidecars,
)
from cua_mcp.select_mouse_target.uia_subtargets import (
    _extract_deferred_ocr_pendings,
    _detections_from_uia_prefetched,
)


async def _recapture_deferred_subtarget_yolo(
    *,
    click_window: dict[str, Any] | None,
    caption_roi_screen: tuple[int, int, int, int] | None,
    landmark_geometry: dict[str, Any] | None,
    yolo_conf_threshold: float,
    ocr_class_ids: frozenset[int] | set[int] | list[int] | None,
    note_capture: Any | None = None,
    yolo_roi_screen: tuple[int, int, int, int] | None = None,
    live_uia_scan: bool = True,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    list[UiDetection],
    dict[str, Any],
    list[_MouseOcrPending],
    float,
]:
    """Sleep, re-grab, and run deferred YOLO for empty in-hub paint lag."""
    await asyncio.sleep(float(EMPTY_IN_HUB_YOLO_SLEEP_S))
    monitor_indices, image_paths, captured, capture_s = await asyncio.to_thread(
        _grab_selected_monitors, click_window
    )
    if callable(note_capture):
        note_capture(captured)
    vision = await asyncio.to_thread(
        _finish_captured_mouse_candidates,
        monitor_indices,
        image_paths,
        captured,
        capture_s,
        yolo_conf_threshold,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=False,
        click_window=click_window,
        caption_roi_screen=caption_roi_screen,
        yolo_roi_screen=yolo_roi_screen,
        landmark_geometry=landmark_geometry,
        defer_ocr=True,
        **_live_uia_scan_kwargs(live_uia_scan),
    )
    (
        monitor_indices,
        image_paths,
        captured,
        yolo_detections,
        vision_timing,
    ) = vision
    if callable(note_capture):
        note_capture(captured)
    vision_timing["vision_path"] = "uia_yolo_subtarget"
    _notify_replay_vision_path("uia_yolo_subtarget")
    vision_timing["uia_first_hit"] = True
    deferred_pendings = _extract_deferred_ocr_pendings(vision_timing)
    return (
        monitor_indices,
        image_paths,
        captured,
        yolo_detections,
        vision_timing,
        deferred_pendings,
        float(capture_s),
    )


def _live_uia_snapshot_for_click_window(
    click_window: dict[str, Any] | None,
) -> tuple[Any, dict[str, Any]] | None:
    """FindAll for a repair walk. Does not grab the desktop, so it can overlap OCR.

    The recorded hwnd is often stale on a later replay. ``find_matching_click_window``
    keeps it when it still belongs to that window, and otherwise matches process and title.
    """
    if not isinstance(click_window, dict):
        return None
    from src.recorder.uia_probe import snapshot_uia_screen
    from src.recorder.window_snapshot import find_matching_click_window

    live = find_matching_click_window(click_window)
    if live is None or not int(live.hwnd or 0):
        return None
    snapshot = snapshot_uia_screen(int(live.hwnd))
    if not isinstance(snapshot, dict):
        return None
    return live, snapshot


def _extra_monitor_index_for_click_window(
    click_window: dict[str, Any] | None,
    selected: list[int],
) -> int | None:
    """Return the live click_window home monitor when it is not already selected.

    Home monitor = contains window center, else largest overlap among physical
    monitors (``monitor_details`` indices ``>= 1``). Returns ``None`` when there
    is nothing to add (no payload, all-screens selected, no live match, or home
    already selected). Short-circuits before any ``mss`` call when possible.
    """
    if not isinstance(click_window, dict):
        return None
    selected_list = [int(i) for i in selected]
    if 0 in selected_list:
        return None
    from src.recorder.window_snapshot import find_matching_click_window

    live = find_matching_click_window(click_window)
    if live is None:
        return None
    left, top, w, h = live.screen_rect()
    if w <= 0 or h <= 0:
        return None
    cx, cy = left + w // 2, top + h // 2

    physical = [m for m in monitor_details() if int(m["index"]) >= 1]
    if not physical:
        return None
    home: int | None = None
    best_area = 0
    for m in physical:
        ml, mt, mw, mh = (
            int(m["left"]),
            int(m["top"]),
            int(m["width"]),
            int(m["height"]),
        )
        if ml <= cx < ml + mw and mt <= cy < mt + mh:
            home = int(m["index"])
            break
        area = max(0, min(left + w, ml + mw) - max(left, ml)) * max(
            0, min(top + h, mt + mh) - max(top, mt)
        )
        if area > best_area:
            home = int(m["index"])
            best_area = area
    if home is None:
        return None
    max_idx = len(physical)
    resolved_selected = {min(max(int(i), 0), max_idx) for i in selected_list}
    if home in resolved_selected:
        return None
    return home


def _pick_captured_monitor_for_window(
    captured: list[tuple[int, np.ndarray]],
    live: Any,
) -> tuple[int, np.ndarray, tuple[int, int]] | None:
    """Choose the capture whose monitor best covers ``live``.

    Prefer the monitor that contains the window center. If none does, pick the
    monitor with the largest intersection area with the window. Returns ``None``
    when nothing overlaps (no phantom mapping onto an unrelated capture).
    """
    if not captured:
        return None
    left = int(getattr(live, "left", 0) or 0)
    top = int(getattr(live, "top", 0) or 0)
    width = max(0, int(getattr(live, "width", 0) or 0))
    height = max(0, int(getattr(live, "height", 0) or 0))
    cx = left + width // 2
    cy = top + height // 2

    best_area = 0
    best: tuple[int, np.ndarray, tuple[int, int]] | None = None
    for monitor_index, bgr in captured:
        offset = active_monitor_offset(monitor_index)
        mon_h, mon_w = bgr.shape[:2]
        ox, oy = int(offset[0]), int(offset[1])
        if ox <= cx < ox + mon_w and oy <= cy < oy + mon_h:
            return (monitor_index, bgr, offset)
        ix0 = max(left, ox)
        iy0 = max(top, oy)
        ix1 = min(left + width, ox + mon_w)
        iy1 = min(top + height, oy + mon_h)
        area = max(0, ix1 - ix0) * max(0, iy1 - iy0)
        if area > best_area:
            best_area = area
            best = (monitor_index, bgr, offset)
    if best is not None and best_area > 0:
        return best
    return None


def _detections_from_live_uia_snapshot(
    captured: list[tuple[int, np.ndarray]],
    live: Any,
    snapshot: dict[str, Any],
) -> list[UiDetection]:
    """Map a finished FindAll onto the captured monitor. Screen-space boxes."""
    if not captured:
        return []
    from src.recorder.uia_probe import uia_snapshot_image_local

    picked = _pick_captured_monitor_for_window(captured, live)
    if picked is None:
        return []
    _monitor_index, bgr, offset = picked
    height, width = bgr.shape[:2]
    prefetched = uia_snapshot_image_local(
        snapshot,
        monitor_offset=offset,
        image_w=width,
        image_h=height,
        ocr_roi=None,
        window_screen_xywh=None,
    )
    local = _detections_from_uia_prefetched(prefetched)
    return [_offset_detection(det, int(offset[0]), int(offset[1])) for det in local]


def _uia_only_detections_for_click_window(
    captured: list[tuple[int, np.ndarray]],
    click_window: dict[str, Any] | None,
) -> list[UiDetection]:
    """FindAll under the live click hwnd and return screen-space UIA candidates."""
    if not captured:
        return []
    found = _live_uia_snapshot_for_click_window(click_window)
    if found is None:
        return []
    live, snapshot = found
    return _detections_from_live_uia_snapshot(captured, live, snapshot)


def _grab_selected_monitors(
    click_window: dict[str, Any] | None = None,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    float,
]:
    """Grab selected monitors once. Desktop grabbers stay on this thread.

    When ``click_window``'s live home monitor is not already selected, append it
    so YOLO/UIA see the window without requiring the user to pick every display.
    """
    paths = _run_manager().require_paths()
    monitor_indices = list(selected_eye_monitor_indices())
    extra = _extra_monitor_index_for_click_window(click_window, monitor_indices)
    if extra is not None:
        _log_info(
            f"move_mouse click_window on unselected monitor={extra}; "
            "adding to capture"
        )
        monitor_indices.append(extra)
    stamp = ts_name()
    image_paths: list[str] = []
    captured: list[tuple[int, np.ndarray]] = []

    _log_info(f"move_mouse resolve monitors={monitor_indices}")
    capture_started = time.perf_counter()
    for monitor_index in monitor_indices:
        name = f"{stamp}_mon{monitor_index}.png"
        out = paths.yolo_ocr_dir / name
        try:
            _resolved_idx, bgr = grab_monitor_bgr(monitor_index)
        except Exception as exc:
            _log_info(
                f"move_mouse grab failed monitor={monitor_index} "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        image_path = str(out.resolve())
        if not imwrite_bgr(out, bgr):
            _log_info(f"move_mouse could not write captured image path={image_path}")
        image_paths.append(image_path)
        captured.append((monitor_index, bgr))
    return monitor_indices, image_paths, captured, time.perf_counter() - capture_started


def _finish_captured_mouse_candidates(
    monitor_indices: list[int],
    image_paths: list[str],
    captured: list[tuple[int, np.ndarray]],
    capture_s: float,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    click_window: dict[str, Any] | None = None,
    caption_roi_screen: tuple[int, int, int, int] | None = None,
    yolo_roi_screen: tuple[int, int, int, int] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    defer_ocr: bool = False,
    live_uia_scan: bool = True,
    yolo_prefetch: "_YoloPrefetch | None" = None,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    list[UiDetection],
    dict[str, Any],
]:
    """YOLO+OCR on frames already grabbed.

    ``yolo_prefetch`` is a background Stage-1 YOLO result for ``captured``
    (same frame object); ignored when the frame or crop does not match.

    ``live_uia_scan=False`` skips the live UIA input/scrollbar FindAll.

    When ``click_window`` resolves to a live hwnd, UIA inputs/scrollbars
    prefer-replace overlapping YOLO boxes inside ``_detect_mouse_targets_from_bgr``.
    UIA labeled text is not mixed into OCR candidates.
    ``yolo_roi_screen`` (screen xyxy) is the hub OCR/admission gate for twins;
    Stage-1 YOLO uses the live window crop (or full-frame), not that hub rect.
    """
    from src.recorder.landmark_geometry import landmark_geometry_centers

    vision_timing: dict[str, Any] = {}
    all_detections = _collect_monitor_detections(
        captured,
        yolo_conf_threshold=yolo_conf_threshold,
        timing_out=vision_timing,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=refine_with_uia,
        click_window=click_window,
        caption_roi_screen=caption_roi_screen,
        yolo_roi_screen=yolo_roi_screen,
        landmark_centers_image=landmark_geometry_centers(landmark_geometry),
        defer_ocr=defer_ocr,
        live_uia_scan=live_uia_scan,
        **_yolo_prefetch_kwargs(yolo_prefetch),
    )
    detections = _sort_detections_reading_order(all_detections)
    _log_info(
        f"move_mouse yolo_candidates={len(detections)}"
        + (" (ocr deferred)" if vision_timing.get("uia_first_pending") else "")
    )
    if detections:
        _log_info(
            "move_mouse all_ocr_candidates:\n"
            + _format_ui_candidates_text(detections, include_geometry=True)
        )
    _write_yolo_ocr_sidecars(captured, image_paths, detections, vision_timing)
    timing: dict[str, Any] = {
        "capture_s": capture_s,
        "yolo_s": float(vision_timing.get("yolo_s", 0.0)),
        "line_s": float(vision_timing.get("line_s", 0.0)),
        "uia_input_s": float(vision_timing.get("uia_input_s", 0.0)),
        "uia_scrollbar_s": float(vision_timing.get("uia_scrollbar_s", 0.0)),
        "uia_text_s": float(vision_timing.get("uia_text_s", 0.0)),
        "ocr_s": float(vision_timing.get("ocr_s", 0.0)),
        "icon_ocr_retry_s": float(vision_timing.get("icon_ocr_retry_s", 0.0)),
        "total_s": capture_s + float(vision_timing.get("total_s", 0.0)),
    }
    timing.update(_vision_roi_fields(vision_timing))
    timing.update(_ocr_reuse_count_fields(vision_timing))
    pending = vision_timing.get("_ocr_pending")
    if not (isinstance(pending, list) and pending):
        pending = vision_timing.get("ocr_pending")
    if isinstance(pending, list) and pending:
        timing["_ocr_pending"] = pending
        timing["ocr_pending"] = pending
        timing["uia_first_pending"] = True
    if "debug_layers_by_monitor" in vision_timing:
        timing["debug_layers_by_monitor"] = vision_timing["debug_layers_by_monitor"]
    if "debug_layers" in vision_timing:
        timing["debug_layers"] = vision_timing["debug_layers"]
    return monitor_indices, image_paths, captured, detections, timing


def _capture_and_detect_mouse_candidates(
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    click_window: dict[str, Any] | None = None,
    caption_roi_screen: tuple[int, int, int, int] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    defer_ocr: bool = False,
    live_uia_scan: bool = True,
) -> tuple[
    list[int],
    list[str],
    list[tuple[int, np.ndarray]],
    list[UiDetection],
    dict[str, Any],
]:
    """
    Capture selected monitor(s) and build YOLO+OCR candidates.

    Sync helper so it can overlap with instruction parsing via ``asyncio.to_thread``.
    Capture stays sequential — desktop grabbers are often not concurrent-safe.

    Screenshots are grabbed to BGR in memory for inference, then written once for
    meta / multimodal paths (no PNG decode round-trip).

    Returns ``(monitor_indices, image_paths, captured, detections, timing)`` where
    ``timing`` includes ``capture_s`` plus summed vision phases.

    When ``defer_ocr=True``, leftover OCR is skipped when class candidates
    exist; ``timing["_ocr_pending"]`` holds finish state for a later pass.
    """
    monitor_indices, image_paths, captured, capture_s = _grab_selected_monitors(
        click_window
    )
    return _finish_captured_mouse_candidates(
        monitor_indices,
        image_paths,
        captured,
        capture_s,
        yolo_conf_threshold,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=refine_with_uia,
        click_window=click_window,
        caption_roi_screen=caption_roi_screen,
        landmark_geometry=landmark_geometry,
        defer_ocr=defer_ocr,
        live_uia_scan=live_uia_scan,
    )


def _mouse_select_fields_from_ocr_fallback_instruction(
    instruction: str,
    nearby_objects: list[str] | None,
) -> dict[str, Any]:
    """Parse OCR-twin fallback into select fields (FindAll / OCR channel).

    Used when UIA-first soft-misses into YOLO+OCR so similarity uses the twin
    instruction (e.g. ``「檔案總管」文字``) rather than the UIA hub anchor
    (e.g. ``Launch 檔案總管``) that scored below threshold against OCR.
    """
    instruction_text = str(instruction or "").strip()
    nearby = list(nearby_objects) if nearby_objects else None
    vision_mode, _instruction_body = split_vision_mode(instruction_text)
    vision_plan = _mouse_vision_plan(instruction_text, nearby)
    (
        anchor,
        offset_dx,
        offset_dy,
        nearby_from_instruction,
        char_target,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction(instruction_text)
    nearby_hints = merge_nearby_hints(nearby, nearby_from_instruction)
    return {
        "instruction_text": instruction_text,
        "nearby_objects": nearby,
        "recorded_anchor_match": False,
        "control_type_token": None,
        "vision_mode": vision_mode,
        "vision_plan": vision_plan,
        "allow_uia_select": vision_mode != "yolo_ocr",
        "filter_by_control_type": vision_mode == "uia",
        "anchor": anchor,
        "offset_dx": offset_dx,
        "offset_dy": offset_dy,
        "char_target": char_target,
        "char_occurrence": char_occurrence,
        "track_percent": track_percent,
        "match_anchor": anchor,
        "nearby_hints": nearby_hints,
        "nearby_labels": nearby_hints_to_labels(nearby_hints),
        "nearby_phrases": nearby_hints_to_phrases(nearby_hints),
    }


def _instruction_is_scrollbar_metric_hub(instruction: str) -> bool:
    """True for scrollbar track-percent or raw-Value drag/click hubs."""
    from cua_mcp.instruction_offset import (
        extract_scroll_value,
        extract_track_percent,
    )

    text = str(instruction or "").strip()
    if "滾動條" not in text:
        return False
    return (
        extract_track_percent(text) is not None
        or extract_scroll_value(text) is not None
    )


def _ocr_fallback_keeps_scrollbar_metric(
    original_instruction: str,
    fallback_instruction: str,
) -> bool:
    """False when a scrollbar+% / value hub would be rewritten to a non-bar twin."""
    if not _instruction_is_scrollbar_metric_hub(original_instruction):
        return True
    fb_anchor, *_rest = parse_mouse_target_instruction(
        str(fallback_instruction or "").strip()
    )
    return "滾動條" in str(fb_anchor or "")
