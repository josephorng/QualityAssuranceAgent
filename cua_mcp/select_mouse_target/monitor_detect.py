"""Collect detections per monitor, char targets, and click-window logs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from cua_mcp.char_target import resolve_char_screen_point
from cua_mcp.read_screen_text.ocr_image import (
    ocr_box_with_spans,
    ocr_mode_for_yolo_class,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from src.eye.capture import active_monitor_offset
from cua_mcp.select_mouse_target._shared import (
    DEFAULT_OCR_ROI_PAD,
    _log_click_window_live_miss,
    CLICK_WINDOW_MISS_MESSAGE,
)
from cua_mcp.select_mouse_target.detections import (
    _offset_detection,
)
from cua_mcp.select_mouse_target.timing import (
    _add_vision_phase_timing,
)
from cua_mcp.select_mouse_target.yolo_prefetch import (
    _landmarks_clearly_outside_window,
    _live_window_yolo_crop,
    _YoloPrefetch,
    _yolo_prefetch_kwargs,
)
from cua_mcp.select_mouse_target.ocr_pending import (
    _OcrPendingList,
    _MouseOcrPending,
)
from cua_mcp.select_mouse_target.detect_bgr import (
    _detect_mouse_targets_from_bgr,
)


def _detections_for_captured_monitor(
    monitor_index: int,
    bgr: np.ndarray,
    *,
    yolo_conf_threshold: float,
    timing_out: dict[str, Any] | None = None,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    ocr_roi: tuple[int, int, int, int] | None = None,
    ocr_roi_pad: int = DEFAULT_OCR_ROI_PAD,
    yolo_crop_roi: tuple[int, int, int, int] | None = None,
    live_input_hwnd: int | None = None,
    live_input_window_screen_xywh: tuple[int, int, int, int] | None = None,
    defer_ocr: bool = False,
    pending_out: list[_MouseOcrPending] | None = None,
    live_uia_scan: bool = True,
    yolo_prefetch: "_YoloPrefetch | None" = None,
) -> list[UiDetection]:
    """YOLO+OCR on one monitor image, then map boxes into virtual-desktop coords."""
    left, top = active_monitor_offset(monitor_index)
    local_candidates = _detect_mouse_targets_from_bgr(
        bgr,
        yolo_conf_threshold=yolo_conf_threshold,
        coord_offset=(left, top),
        timing_out=timing_out,
        ocr_class_ids=ocr_class_ids,
        refine_with_uia=refine_with_uia,
        ocr_roi=ocr_roi,
        ocr_roi_pad=ocr_roi_pad,
        ocr_cache_key=monitor_index,
        yolo_crop_roi=yolo_crop_roi,
        live_input_hwnd=live_input_hwnd,
        live_input_monitor_offset=(left, top),
        live_input_window_screen_xywh=live_input_window_screen_xywh,
        defer_ocr=defer_ocr,
        pending_out=pending_out,
        live_uia_scan=live_uia_scan,
        **_yolo_prefetch_kwargs(yolo_prefetch),
    )
    return [_offset_detection(d, left, top) for d in local_candidates]


def _monitor_capture_for_global_point(
    captured: list[tuple[int, np.ndarray]],
    global_x: int,
    global_y: int,
) -> tuple[int, np.ndarray, int, int] | None:
    """Return ``(monitor_index, bgr, left, top)`` for a virtual-desktop point."""
    for monitor_index, bgr in captured:
        left, top = active_monitor_offset(monitor_index)
        img_h, img_w = bgr.shape[:2]
        if left <= global_x < left + img_w and top <= global_y < top + img_h:
            return monitor_index, bgr, left, top
    if captured:
        monitor_index, bgr = captured[0]
        left, top = active_monitor_offset(monitor_index)
        return monitor_index, bgr, left, top
    return None


def _resolve_char_target_point(
    chosen: UiDetection,
    captured: list[tuple[int, np.ndarray]],
    char_target: str,
    *,
    char_occurrence: int,
) -> tuple[int, int] | None:
    """Resolve a char-target instruction to global virtual-desktop coordinates."""
    monitor_info = _monitor_capture_for_global_point(captured, chosen.cx, chosen.cy)
    if monitor_info is None:
        return None

    _monitor_index, bgr, left, top = monitor_info
    img_h, img_w = bgr.shape[:2]
    bx, by, bw, bh = chosen.bbox
    local_bbox = (bx - left, by - top, bw, bh)
    mode = ocr_mode_for_yolo_class(chosen.class_id)
    _text, spans = ocr_box_with_spans(bgr, local_bbox, mode=mode)
    local_point = resolve_char_screen_point(
        local_bbox,
        spans,
        char_target,
        occurrence=char_occurrence,
        img_w=img_w,
        img_h=img_h,
    )
    if local_point is None:
        return None
    return local_point[0] + left, local_point[1] + top


def _screen_xyxy_to_image_roi(
    screen_xyxy: tuple[int, int, int, int],
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Clip a screen ``(left, top, right, bottom)`` rect to image-local xywh."""
    from src.recorder.window_snapshot.ocr_roi import _clip_xywh_to_image

    left, top, right, bottom = (int(v) for v in screen_xyxy)
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    return _clip_xywh_to_image(
        (left - ox, top - oy, right - left, bottom - top),
        image_w=image_w,
        image_h=image_h,
    )


def _any_monitor_has_live_click_window(
    captured: list[tuple[int, np.ndarray]],
    click_window: dict[str, Any],
) -> bool:
    """True when a live match of ``click_window`` intersects a captured image."""
    from src.recorder.window_snapshot import resolve_live_ocr_roi_local

    for monitor_index, bgr in captured:
        img_h, img_w = bgr.shape[:2]
        live_roi = resolve_live_ocr_roi_local(
            click_window,
            image_w=img_w,
            image_h=img_h,
            monitor_offset=active_monitor_offset(monitor_index),
        )
        if live_roi is not None:
            return True
    return False


def _collect_monitor_detections(
    captured: list[tuple[int, np.ndarray]],
    *,
    yolo_conf_threshold: float,
    timing_out: dict[str, Any] | None = None,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    refine_with_uia: bool = True,
    click_window: dict[str, Any] | None = None,
    ocr_roi_pad: int = DEFAULT_OCR_ROI_PAD,
    caption_roi_screen: tuple[int, int, int, int] | None = None,
    yolo_roi_screen: tuple[int, int, int, int] | None = None,
    landmark_centers_image: list[tuple[float, float]] | None = None,
    defer_ocr: bool = False,
    live_uia_scan: bool = True,
    yolo_prefetch: "_YoloPrefetch | None" = None,
) -> list[UiDetection]:
    """
    Run YOLO+OCR on captured monitors.

    ``yolo_prefetch`` forwards a background Stage-1 YOLO result for the same
    frame/crop (see :class:`_YoloPrefetch`).

    ``live_uia_scan=False`` skips the live UIA input/scrollbar FindAll.

    Capture stays sequential (caller); inference runs in parallel when there is more
    than one monitor so Triton/ORT work can overlap.

    When ``timing_out`` is set, accumulates per-monitor ``yolo_s`` / ``line_s`` /
    ``ocr_s`` / ``icon_ocr_retry_s`` / ``total_s`` (sums across monitors) and
    records ``ocr_roi`` / ``ocr_rois`` when ROI gating was applied.

    When ``defer_ocr=True``, leftover OCR is skipped and any ``_MouseOcrPending``
    objects are stored on ``timing_out["_ocr_pending"]`` for a later finish pass.

    When ``click_window`` is set, each monitor resolves an OCR/gate ROI via
    :func:`resolve_ocr_roi_local` (live match, else recorded rect). Stage 1 YOLO
    crops only when a **live** match exists
    (:func:`resolve_live_ocr_roi_local`) and recorded landmark centers (if any)
    all lie inside the recorded window. A monitor with no live window is not
    searched. If no captured monitor intersects a live match, this raises
    :exc:`ValueError` (:data:`CLICK_WINDOW_MISS_MESSAGE`) instead of scanning
    other windows. Landmark centers that sit outside the recorded window still
    use a full-frame search, but only after a live window was found.

    ``caption_roi_screen`` replaces that window rect with one caption-button cell
    (screen ``left, top, right, bottom``). Monitors that miss the cell are skipped.
    If the cell misses every image, detection falls back to the window ROI.
    Both Stage-1 YOLO and OCR use that tight cell.

    ``yolo_roi_screen`` is the UIA-hub OCR/admission gate for subtarget twins
    (expand icon, etc.); it wins over ``caption_roi_screen`` when both are set.
    Stage-1 YOLO does **not** tight-crop to this hub — it uses the live window
    crop (same as the default ``click_window`` path) or full-frame when no live
    window crop exists. OCR and candidate admission stay hub-gated.
    If any monitor has an OCR ROI, monitors that do not intersect it are skipped.
    Full-frame detection runs when ``click_window`` is missing, or when a live
    window exists but no monitor ROI intersects the captures.
    """
    if not captured:
        if timing_out is not None:
            timing_out.clear()
            timing_out.update(
                {
                    "yolo_s": 0.0,
                    "line_s": 0.0,
                    "uia_input_s": 0.0,
                    "uia_scrollbar_s": 0.0,
                    "uia_text_s": 0.0,
                    "ocr_s": 0.0,
                    "icon_ocr_retry_s": 0.0,
                    "total_s": 0.0,
                }
            )
        return []

    # Lazy import: avoid cua_mcp ↔ recorder circular import at module load.
    from src.recorder.window_snapshot import (
        find_matching_click_window,
        resolve_live_ocr_roi_local,
        resolve_ocr_roi_local,
        resolve_recorded_ocr_roi_local,
    )

    landmark_centers = list(landmark_centers_image or [])
    live_click_window = (
        find_matching_click_window(click_window) if click_window is not None else None
    )
    live_input_hwnd = (
        int(live_click_window.hwnd) if live_click_window is not None else None
    )
    live_input_window_screen_xywh = (
        live_click_window.screen_rect() if live_click_window is not None else None
    )

    def _gate_roi(
        monitor_index: int,
        bgr: np.ndarray,
    ) -> tuple[int, int, int, int] | None:
        if click_window is None:
            return None
        img_h, img_w = bgr.shape[:2]
        return resolve_ocr_roi_local(
            click_window,
            image_w=img_w,
            image_h=img_h,
            monitor_offset=active_monitor_offset(monitor_index),
        )

    def _yolo_crop_for_window(
        monitor_index: int,
        bgr: np.ndarray,
    ) -> tuple[int, int, int, int] | None:
        """Live-window crop for Stage 1 YOLO, or None for full-frame."""
        return _live_window_yolo_crop(click_window, monitor_index, bgr)

    def _live_hwnd_for_monitor(
        monitor_index: int,
        bgr: np.ndarray,
    ) -> tuple[int | None, tuple[int, int, int, int] | None]:
        """Pass live hwnd only when ``resolve_live_ocr_roi_local`` hits this monitor."""
        if live_input_hwnd is None or click_window is None:
            return None, None
        img_h, img_w = bgr.shape[:2]
        live_roi = resolve_live_ocr_roi_local(
            click_window,
            image_w=img_w,
            image_h=img_h,
            monitor_offset=active_monitor_offset(monitor_index),
        )
        if live_roi is None:
            return None, None
        return live_input_hwnd, live_input_window_screen_xywh

    # (monitor_index, bgr, gate_roi, yolo_crop_roi)
    planned: list[
        tuple[
            int,
            np.ndarray,
            tuple[int, int, int, int] | None,
            tuple[int, int, int, int] | None,
        ]
    ] = []
    if yolo_roi_screen is not None:
        # Hub OCR gate for UIA-hub twins; Stage-1 YOLO stays on window/full-frame.
        # Tight hub crops were unstable for ~10px tree chevrons (展開/收合節點).
        for monitor_index, bgr in captured:
            img_h, img_w = bgr.shape[:2]
            gate = _screen_xyxy_to_image_roi(
                yolo_roi_screen,
                image_w=img_w,
                image_h=img_h,
                monitor_offset=active_monitor_offset(monitor_index),
            )
            crop = (
                _yolo_crop_for_window(monitor_index, bgr)
                if gate is not None and click_window is not None
                else None
            )
            planned.append((monitor_index, bgr, gate, crop))
        if any(gate is not None for _idx, _bgr, gate, _crop in planned):
            _log_info(
                "move_mouse subtarget_hub ocr_roi "
                f"screen={tuple(int(v) for v in yolo_roi_screen)}; "
                "yolo=window_or_full"
            )
        else:
            _log_info(
                "move_mouse subtarget_hub ocr_roi missed every monitor; "
                "using window roi"
            )
            planned = []
    elif caption_roi_screen is not None:
        for monitor_index, bgr in captured:
            img_h, img_w = bgr.shape[:2]
            roi = _screen_xyxy_to_image_roi(
                caption_roi_screen,
                image_w=img_w,
                image_h=img_h,
                monitor_offset=active_monitor_offset(monitor_index),
            )
            # Caption cell — crop Stage-1 YOLO and gate OCR to it.
            planned.append((monitor_index, bgr, roi, roi))
        if any(gate is not None for _idx, _bgr, gate, _crop in planned):
            _log_info(
                "move_mouse caption_button roi "
                f"screen={tuple(int(v) for v in caption_roi_screen)}"
            )
        else:
            _log_info(
                "move_mouse caption_button roi missed every monitor; "
                "using window roi"
            )
            planned = []

    if not planned:
        if click_window is not None and not _any_monitor_has_live_click_window(
            captured, click_window
        ):
            from src.recorder.window_snapshot import is_desktop_shell_click_window

            if is_desktop_shell_click_window(click_window):
                # Progman/WorkerW mismatch or stale shell hwnd: still scan the
                # captured monitor(s) so YOLO+OCR can find desktop icons.
                _log_click_window_live_miss(
                    click_window,
                    reason="desktop click_window live miss; scanning full monitor(s)",
                )
                planned = [
                    (monitor_index, bgr, None, None)
                    for monitor_index, bgr in captured
                ]
            else:
                _log_click_window_live_miss(
                    click_window,
                    reason="fail: no live click_window match",
                )
                raise ValueError(CLICK_WINDOW_MISS_MESSAGE)
        landmarks_outside = False
        if not planned:
            for monitor_index, bgr in captured:
                if click_window is None or not landmark_centers:
                    break
                img_h, img_w = bgr.shape[:2]
                recorded_roi = resolve_recorded_ocr_roi_local(
                    click_window,
                    image_w=img_w,
                    image_h=img_h,
                    monitor_offset=active_monitor_offset(monitor_index),
                )
                if _landmarks_clearly_outside_window(recorded_roi, landmark_centers):
                    landmarks_outside = True
                    _log_info(
                        "move_mouse yolo full-frame: landmarks outside recorded window "
                        f"monitor={monitor_index} roi={recorded_roi} "
                        f"landmarks={len(landmark_centers)}"
                    )
                    break
            if landmarks_outside:
                # Need desktop-wide detections; do not gate OCR to the window.
                planned = [
                    (monitor_index, bgr, None, None) for monitor_index, bgr in captured
                ]
            else:
                for monitor_index, bgr in captured:
                    gate = _gate_roi(monitor_index, bgr)
                    crop = (
                        _yolo_crop_for_window(monitor_index, bgr)
                        if gate is not None
                        else None
                    )
                    # A recorded rect must not pull in a monitor the live window
                    # does not intersect. Those monitors are dropped below.
                    if click_window is not None and crop is None:
                        gate = None
                    planned.append((monitor_index, bgr, gate, crop))

    if any(gate is not None for _idx, _bgr, gate, _crop in planned):
        skipped = [idx for idx, _bgr, gate, _crop in planned if gate is None]
        planned = [item for item in planned if item[2] is not None]
        if skipped:
            _log_info(
                "move_mouse skip monitors without ocr_roi "
                f"skipped={skipped} kept={[idx for idx, _bgr, _gate, _crop in planned]}"
            )

    pending_acc: list[_MouseOcrPending] = _OcrPendingList()

    if len(planned) == 1:
        monitor_index, bgr, gate, crop = planned[0]
        live_hwnd, live_win = _live_hwnd_for_monitor(monitor_index, bgr)
        dets = _detections_for_captured_monitor(
            monitor_index,
            bgr,
            yolo_conf_threshold=yolo_conf_threshold,
            timing_out=timing_out,
            ocr_class_ids=ocr_class_ids,
            refine_with_uia=refine_with_uia,
            ocr_roi=gate,
            ocr_roi_pad=ocr_roi_pad,
            yolo_crop_roi=crop,
            live_input_hwnd=live_hwnd,
            live_input_window_screen_xywh=live_win,
            defer_ocr=defer_ocr,
            pending_out=pending_acc if defer_ocr else None,
            live_uia_scan=live_uia_scan,
            **_yolo_prefetch_kwargs(yolo_prefetch),
        )
        if timing_out is not None:
            layers = timing_out.get("debug_layers")
            if isinstance(layers, dict):
                timing_out["debug_layers_by_monitor"] = {int(monitor_index): layers}
            if defer_ocr and pending_acc:
                # Keep both keys: some packaging paths drop private ``_`` attrs.
                timing_out["_ocr_pending"] = pending_acc
                timing_out["ocr_pending"] = pending_acc
        return dets

    all_detections: list[UiDetection] = []
    per_monitor_timings: list[tuple[int, dict[str, Any]]] = []

    def _detect_one(
        monitor_index: int,
        bgr: np.ndarray,
        ocr_roi: tuple[int, int, int, int] | None,
        yolo_crop_roi: tuple[int, int, int, int] | None,
    ) -> tuple[int, list[UiDetection], dict[str, Any], list[_MouseOcrPending]]:
        local_timing: dict[str, Any] = {}
        local_pending: list[_MouseOcrPending] = _OcrPendingList()
        live_hwnd, live_win = _live_hwnd_for_monitor(monitor_index, bgr)
        dets = _detections_for_captured_monitor(
            monitor_index,
            bgr,
            yolo_conf_threshold=yolo_conf_threshold,
            timing_out=local_timing,
            ocr_class_ids=ocr_class_ids,
            refine_with_uia=refine_with_uia,
            ocr_roi=ocr_roi,
            ocr_roi_pad=ocr_roi_pad,
            yolo_crop_roi=yolo_crop_roi,
            live_input_hwnd=live_hwnd,
            live_input_window_screen_xywh=live_win,
            defer_ocr=defer_ocr,
            pending_out=local_pending if defer_ocr else None,
            live_uia_scan=live_uia_scan,
            **_yolo_prefetch_kwargs(yolo_prefetch),
        )
        return int(monitor_index), dets, local_timing, local_pending

    with ThreadPoolExecutor(max_workers=len(planned)) as pool:
        futures = [
            pool.submit(_detect_one, monitor_index, bgr, gate, crop)
            for monitor_index, bgr, gate, crop in planned
        ]
        for future in futures:
            monitor_index, dets, local_timing, local_pending = future.result()
            all_detections.extend(dets)
            per_monitor_timings.append((monitor_index, local_timing))
            pending_acc.extend(local_pending)

    if timing_out is not None:
        timing_out.clear()
        timing_out.update(
            {
                "yolo_s": 0.0,
                "line_s": 0.0,
                "uia_input_s": 0.0,
                "uia_scrollbar_s": 0.0,
                "uia_text_s": 0.0,
                "ocr_s": 0.0,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.0,
            }
        )
        layers_by_monitor: dict[int, Any] = {}
        any_pending = False
        for monitor_index, local_timing in per_monitor_timings:
            _add_vision_phase_timing(timing_out, local_timing)
            if local_timing.get("uia_first_pending"):
                any_pending = True
            layers = local_timing.get("debug_layers")
            if isinstance(layers, dict):
                layers_by_monitor[int(monitor_index)] = layers
        if layers_by_monitor:
            timing_out["debug_layers_by_monitor"] = layers_by_monitor
            # Keep a representative copy for callers that only read debug_layers.
            timing_out["debug_layers"] = next(iter(layers_by_monitor.values()))
        if defer_ocr and pending_acc:
            timing_out["_ocr_pending"] = pending_acc
            timing_out["ocr_pending"] = pending_acc
            timing_out["uia_first_pending"] = True
        elif any_pending:
            timing_out["uia_first_pending"] = True
    return all_detections
