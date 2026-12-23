"""Public entry points: find_mouse_point and resolve_mouse_point."""

from __future__ import annotations

import asyncio
from typing import Any

from cua_mcp.yolo_onnx import (
    DEFAULT_CONF_YOLOV26_END2END,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from cua_mcp.select_mouse_target._shared import (
    _log_click_window_live_miss,
    RECORDED_ANCHOR_MISS_MESSAGE,
    UI_CHANGE_MAD_THRESHOLD,
)
from cua_mcp.select_mouse_target.ui_change import (
    _fresh_fingerprint_for_compare,
    _ui_change_mad,
    _annotate_ui_change_retry_meta,
)
from cua_mcp.select_mouse_target.attempt import (
    _find_mouse_point_attempt,
)


async def find_mouse_point(
    instruction: str,
    *,
    nearby_objects: list[str] | None = None,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    click_window: dict[str, Any] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
) -> tuple[int, int, dict[str, Any]] | None:
    """
    Capture selected monitor(s), build YOLO+OCR candidates, filter and pick via LLM.

    Instruction parsing overlaps with capture+YOLO+OCR; results merge before filtering.

    ``nearby_objects`` are optional landmark labels for spatial disambiguation.
    They are merged with any （附近有…） labels parsed from ``instruction``.

    ``landmark_geometry`` is an optional recorded constellation used during cache
    replay (``require_similarity_match``) for non-text anchors (e.g. empty
    ``輸入欄``), empty-space clicks with relative pixel offsets
    (``…個像素…的位置``), and on-object text anchors. Text uses an in-radius
    highest-similarity pick (never a synth click); a miss falls through to
    top-similarity / LLM, and still fails when no OCR label qualifies.

    ``anchor_text`` / ``control_type`` / ``vision_mode`` are optional structured
    match fields from recording compile. When ``anchor_text`` is set, matching
    uses that recorded name directly (no hub-wrapper unwrap) instead of
    re-deriving the name from ``instruction``.

    Returns ``(global_x, global_y, metadata)`` in virtual-desktop pixel space,
    or ``None`` when no YOLO candidates / no anchor match (soft miss).

    When ``click_window`` is set and the instruction is a system caption button
    (關閉視窗 / 最小化視窗 / 最大化視窗 / 縮小視窗), the point is taken from that
    window's DWM caption strip after WM_NCHITTEST confirms the button. That
    path skips capture, YOLO, and OCR. If the strip exists but the hit-test
    does not confirm the button, vision runs with the matching third of the
    strip as the ROI. A missing DWM strip keeps the window ROI.

    While ``require_similarity_match()`` is active (cache replay), a similarity
    miss returns ``None`` without the visual one-pass or Gemma ROI fallbacks,
    unless the directed nearby landmarks describe exactly one nearby place or
    recorded ``landmark_geometry`` can synthesize / pick a point.

    On soft miss, re-grabs and compares the click-window ROI (else first monitor)
    to the attempt capture. If MAD exceeds :data:`UI_CHANGE_MAD_THRESHOLD`, runs
    the locator once more before returning ``None``.

    Successful metadata includes ``timing`` with capture / YOLO / OCR / parse /
    select phase seconds for session time profiles.
    """
    from src.recorder.uia_replay_repair import take_yolo_ocr_fallback
    from src.recorder.window_snapshot import (
        ensure_recorded_click_window_maximized,
        ensure_recorded_click_window_on_screen,
    )

    # Restore minimized apps before maximize / locate. Pop OCR twin once so
    # ui_change_retry reuses the same slot instead of consuming the next one.
    on_screen_meta = await asyncio.to_thread(
        ensure_recorded_click_window_on_screen, click_window
    )
    maximize_meta = await asyncio.to_thread(
        ensure_recorded_click_window_maximized, click_window
    )
    if isinstance(on_screen_meta, dict):
        status = str(on_screen_meta.get("status") or "")
        if status in {
            "skipped_no_match",
            "restored",
            "foregrounded",
            "already_on_screen",
        }:
            _log_click_window_live_miss(
                click_window if isinstance(click_window, dict) else None,
                reason=f"click_window_on_screen status={status}",
            )
    ocr_fallback = take_yolo_ocr_fallback()

    def _with_prep_meta(
        point: tuple[int, int, dict[str, Any]],
    ) -> tuple[int, int, dict[str, Any]]:
        x, y, meta = point
        out = dict(meta)
        if on_screen_meta is not None:
            out["click_window_on_screen"] = on_screen_meta
        if maximize_meta is not None:
            out["click_window_maximize"] = maximize_meta
        return x, y, out

    result, fingerprint = await _find_mouse_point_attempt(
        instruction,
        nearby_objects=nearby_objects,
        yolo_conf_threshold=yolo_conf_threshold,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        hub_source=hub_source,
        recorded_efp_parents=recorded_efp_parents,
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
        ocr_fallback=ocr_fallback,
    )
    if result is not None:
        return _with_prep_meta(result)
    if fingerprint is None:
        return None

    fresh = await asyncio.to_thread(_fresh_fingerprint_for_compare, click_window)
    if fresh is None:
        _log_info("move_mouse ui_change_retry skipped; fresh capture empty")
        return None
    mad = _ui_change_mad(fingerprint, fresh)
    if mad is None:
        _log_info(
            "move_mouse ui_change_retry skipped; MAD compare failed "
            f"source={fingerprint.source}"
        )
        return None
    if mad <= UI_CHANGE_MAD_THRESHOLD:
        _log_info(
            "move_mouse ui_change_retry skipped "
            f"mad={mad:.4f} threshold={UI_CHANGE_MAD_THRESHOLD} "
            f"source={fingerprint.source}"
        )
        return None

    _log_info(
        "move_mouse ui_change_retry "
        f"mad={mad:.4f} threshold={UI_CHANGE_MAD_THRESHOLD} "
        f"source={fingerprint.source} roi={fingerprint.roi_xywh}"
    )
    result2, _fingerprint2 = await _find_mouse_point_attempt(
        instruction,
        nearby_objects=nearby_objects,
        yolo_conf_threshold=yolo_conf_threshold,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        hub_source=hub_source,
        recorded_efp_parents=recorded_efp_parents,
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
        ocr_fallback=ocr_fallback,
    )
    if result2 is None:
        return None
    gx, gy, meta = result2
    return _with_prep_meta(
        (
            gx,
            gy,
            _annotate_ui_change_retry_meta(
                meta, mad=mad, source=fingerprint.source
            ),
        )
    )


async def resolve_mouse_point(
    instruction: str,
    *,
    nearby_objects: list[str] | None = None,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    click_window: dict[str, Any] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
) -> tuple[int, int, dict[str, Any]]:
    """
    Capture selected monitor(s), build YOLO+OCR candidates, filter and pick via LLM.

    Instruction parsing overlaps with capture+YOLO+OCR (see ``find_mouse_point``).

    ``nearby_objects`` are optional landmark labels for spatial disambiguation.
    They are merged with any （附近有…） labels parsed from ``instruction``.

    Returns ``(global_x, global_y, metadata)`` in virtual-desktop pixel space.
    Raises ``ValueError`` when the target is not found.
    """
    found = await find_mouse_point(
        instruction,
        nearby_objects=nearby_objects,
        yolo_conf_threshold=yolo_conf_threshold,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        hub_source=hub_source,
        recorded_efp_parents=recorded_efp_parents,
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
    )
    if found is None:
        raise ValueError(RECORDED_ANCHOR_MISS_MESSAGE)
    return found
