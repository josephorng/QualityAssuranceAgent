"""Disambiguate similar picks, YOLO/OCR sidecars, deferred OCR, and phrase matches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cua_mcp.select_ui_element import (
    UiDetection,
    _describe_ui_candidate_functions,
    _select_center_with_functions,
    _sort_detections_reading_order,
)
from src.common.io_utils import write_json
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from src.eye.capture import active_monitor_offset
from cua_mcp.select_mouse_target.detections import (
    _offset_detection,
)
from cua_mcp.select_mouse_target.timing import (
    _vision_roi_fields,
    _ocr_reuse_count_fields,
    _notify_replay_phase,
    _add_vision_phase_timing,
)
from cua_mcp.select_mouse_target.ocr_cache import (
    _ui_detection_candidate_dict,
)
from cua_mcp.select_mouse_target.ocr_pending import (
    _MouseOcrPending,
    _finish_mouse_ocr_pending,
)
from cua_mcp.select_mouse_target.similarity import (
    _expand_keep_indices_with_similar,
    _anchor_indices_by_exact_match,
    _detections_similar_to,
)
from cua_mcp.select_mouse_target.overlays import (
    _write_indexed_bbox_overlay_images,
)
from cua_mcp.select_mouse_target.landmarks import (
    _anchor_type_suffix,
)


async def _maybe_disambiguate_similar_selection(
    *,
    chosen: UiDetection,
    initial_idx: int,
    selected_text: str | None,
    detections: list[UiDetection],
    image_paths: list[str],
    monitor_indices: list[int],
    overlay_dir: Path,
    overlay_stamp: str,
    anchor: str,
    nearby_phrases: list[str],
    nearby_matches: list[UiDetection],
) -> tuple[UiDetection, int, str | None, dict[str, Any]]:
    """
    When other YOLO detections share labels with ``chosen``, describe peers and re-pick.

    Returns ``(chosen, selected_index, selected_text, extra_meta)``. ``extra_meta`` is
    empty when disambiguation is skipped.
    """
    similar = _detections_similar_to(chosen, detections)
    if len(similar) <= 1:
        return chosen, initial_idx, selected_text, {}

    peer_centers = ", ".join(f"({d.cx},{d.cy})" for d in similar)
    _log_info(
        "similar_function_describe peers "
        f"count={len(similar)} centers=[{peer_centers}] "
        f"initial_center=({chosen.cx},{chosen.cy})"
    )
    annotated_paths = _write_indexed_bbox_overlay_images(
        similar,
        image_paths,
        monitor_indices,
        overlay_dir,
        stamp=overlay_stamp,
    )
    functions = await _describe_ui_candidate_functions(
        anchor,
        similar,
        annotated_paths,
    )
    pool_idx, new_text = await _select_center_with_functions(
        anchor,
        similar,
        functions,
        annotated_paths,
        neighbor_candidates=nearby_matches,
        nearby_labels=nearby_phrases,
    )
    new_chosen = similar[pool_idx]
    changed = (new_chosen.cx, new_chosen.cy) != (chosen.cx, chosen.cy)
    _log_info(
        "similar_function_describe re-pick "
        f"index={pool_idx} changed={changed} "
        f"center=[{new_chosen.cx},{new_chosen.cy}] "
        f"text={new_text!r}"
    )
    extra: dict[str, Any] = {
        "disambiguation": "similar_function_describe",
        "similar_count": len(similar),
        "function_descriptions": {
            str(i): functions[i] for i in range(len(functions))
        },
        "initial_selected_index": initial_idx,
        "initial_center": {"x": chosen.cx, "y": chosen.cy},
        "indexed_screenshot_paths": annotated_paths,
    }
    return new_chosen, pool_idx, new_text, extra


def _write_yolo_ocr_sidecars(
    captured: list[tuple[int, np.ndarray]],
    image_paths: list[str],
    detections: list[UiDetection],
    vision_timing: dict[str, Any],
) -> None:
    """Persist image-local YOLO/UIA debug layers next to each capture PNG."""
    layers_by_monitor = vision_timing.get("debug_layers_by_monitor")
    if not isinstance(layers_by_monitor, dict):
        layers_by_monitor = {}
        single = vision_timing.get("debug_layers")
        if isinstance(single, dict) and len(captured) == 1:
            layers_by_monitor = {int(captured[0][0]): single}
    for (monitor_index, bgr), image_path in zip(captured, image_paths, strict=False):
        layers = layers_by_monitor.get(int(monitor_index))
        if not isinstance(layers, dict):
            continue
        left, top = active_monitor_offset(monitor_index)
        img_h, img_w = bgr.shape[:2]
        local_dets = [
            _offset_detection(det, -left, -top)
            for det in detections
            if left <= int(det.cx) < left + img_w and top <= int(det.cy) < top + img_h
        ]
        sidecar = {
            "image_path": image_path,
            "monitor_index": int(monitor_index),
            "monitor_offset": [int(left), int(top)],
            "candidates": [_ui_detection_candidate_dict(det) for det in local_dets],
            "detection_count": len(local_dets),
            "debug_layers": layers,
            "source": "move_mouse_capture",
        }
        try:
            write_json(Path(image_path).with_suffix(".json"), sidecar)
        except Exception as exc:
            _log_info(
                f"move_mouse debug_layers write failed path={image_path} "
                f"{type(exc).__name__}: {exc}"
            )


def _finish_deferred_ocr_pendings(
    pendings: list[_MouseOcrPending],
    *,
    timing_base: dict[str, Any],
    vision_path: str | None = None,
) -> tuple[list[UiDetection], dict[str, Any]]:
    """Complete deferred leftover OCR for each monitor and merge timing.

    Finish-pass timings replace the deferred pre-OCR vision phase values
    (they already include YOLO/UIA from the pending snapshot).

    ``vision_path`` keeps the amber badge honest during OCR: pass a ``uia_*``
    / ``uia`` token while OCR only labels landmarks (or subtarget glyphs) for
    UIA-first. Pass ``yolo_ocr`` only when finishing OCR for a committed
    YOLO+OCR click-target fallback (or a pure YOLO+OCR step).
    """
    if pendings:
        _notify_replay_phase("選取 · OCR", vision_path=vision_path)
    all_detections: list[UiDetection] = []
    merged_vision: dict[str, Any] = {
        "yolo_s": 0.0,
        "line_s": 0.0,
        "uia_input_s": 0.0,
        "uia_scrollbar_s": 0.0,
        "uia_text_s": 0.0,
        "ocr_s": 0.0,
        "icon_ocr_retry_s": 0.0,
        "total_s": 0.0,
    }
    layers_by_monitor: dict[int, Any] = {}
    for pending in pendings:
        local_timing: dict[str, Any] = {}
        local = _finish_mouse_ocr_pending(pending, timing_out=local_timing)
        left, top = pending.coord_offset
        all_detections.extend(_offset_detection(d, left, top) for d in local)
        _add_vision_phase_timing(merged_vision, local_timing)
        layers = local_timing.get("debug_layers")
        cache_key = pending.ocr_cache_key
        if isinstance(layers, dict) and cache_key is not None:
            layers_by_monitor[int(cache_key)] = layers
    if layers_by_monitor:
        merged_vision["debug_layers_by_monitor"] = layers_by_monitor
        merged_vision["debug_layers"] = next(iter(layers_by_monitor.values()))
    # Preserve ROI / UIA assist counts from the deferred pass when finish did
    # not re-emit them (finish always does via _timing_payload_with_roi).
    for key in (
        "ocr_roi",
        "ocr_rois",
        "ocr_roi_pad",
        "uia_text_orphans",
        "uia_text_ocr_skipped",
    ):
        if key not in merged_vision and key in timing_base:
            merged_vision[key] = timing_base[key]
    capture_s = float(timing_base.get("capture_s", 0.0))
    timing: dict[str, Any] = {
        "capture_s": capture_s,
        "yolo_s": float(merged_vision.get("yolo_s", 0.0)),
        "line_s": float(merged_vision.get("line_s", 0.0)),
        "uia_input_s": float(merged_vision.get("uia_input_s", 0.0)),
        "uia_scrollbar_s": float(merged_vision.get("uia_scrollbar_s", 0.0)),
        "uia_text_s": float(merged_vision.get("uia_text_s", 0.0)),
        "ocr_s": float(merged_vision.get("ocr_s", 0.0)),
        "icon_ocr_retry_s": float(merged_vision.get("icon_ocr_retry_s", 0.0)),
        "total_s": capture_s + float(merged_vision.get("total_s", 0.0)),
        "uia_first_hit": False,
    }
    timing.update(_vision_roi_fields(merged_vision))
    timing.update(_ocr_reuse_count_fields(merged_vision))
    if "debug_layers_by_monitor" in merged_vision:
        timing["debug_layers_by_monitor"] = merged_vision["debug_layers_by_monitor"]
    if "debug_layers" in merged_vision:
        timing["debug_layers"] = merged_vision["debug_layers"]
    return _sort_detections_reading_order(all_detections), timing


def _phrase_match_pool(
    detections: list[UiDetection],
    phrase: str,
    *,
    control_type_token: str | None = None,
) -> list[UiDetection]:
    """Keep detections of ``phrase``'s UIA type. Empty typed set falls back to all."""
    from src.recorder.uia_probe import (
        UIA_CONTROL_TYPE_SUFFIX,
        control_token_for_suffix,
    )

    token = (control_type_token or "").strip() or None
    # Replay FindAll inputs/scrollbars are class_name boxes (no uia_control_type).
    # Keep them before the UIA-suffix wipe so Name shortlist cannot unique-hit
    # a sibling Text label after a soft constellation EFP miss.
    if token in ("input", "scrollbar"):
        typed = [
            det for det in detections if (det.class_name or "") == token
        ]
        if typed:
            return typed
        _log_info(
            "control_type_fallback "
            f"phrase={phrase!r} token={token} detections={len(detections)}"
        )
        return detections
    if token and token not in UIA_CONTROL_TYPE_SUFFIX:
        # YOLO-only tokens (icon/…) are not UIA control types.
        token = None
    if not token:
        token = control_token_for_suffix(_anchor_type_suffix(phrase))
    if not token:
        return detections
    typed = [det for det in detections if (det.uia_control_type or "") == token]
    if typed:
        return typed
    _log_info(
        "control_type_fallback "
        f"phrase={phrase!r} token={token} detections={len(detections)}"
    )
    return detections


def _matches_for_phrase(
    detections: list[UiDetection],
    phrase: str,
    *,
    control_type_token: str | None = None,
    recorded_anchor: bool = False,
) -> list[UiDetection]:
    """Exact name matches for one phrase, inside its control-type pool when present.

    UIA Name/Value is deterministic, so this path never uses fuzzy similarity.
    """
    pool = _phrase_match_pool(
        detections, phrase, control_type_token=control_type_token
    )
    indices = _anchor_indices_by_exact_match(
        pool, phrase, recorded_anchor=recorded_anchor
    )
    if not indices:
        return []
    expanded = _expand_keep_indices_with_similar(pool, indices)
    return [pool[index] for index in expanded]
