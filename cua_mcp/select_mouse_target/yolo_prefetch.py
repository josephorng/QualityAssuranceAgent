"""OCR ROI point checks, YOLO crops, and the YOLO prefetch worker."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Any

import numpy as np

from cua_mcp.geometry import (
    point_in_rect_xywh,
)
from cua_mcp.yolo_onnx import (
    MOUSE_TARGET_CLASS_IDS,
    run_yolo_onnx_end2end,
)
from src.eye.capture import active_monitor_offset
from cua_mcp.select_mouse_target._shared import (
    DEFAULT_OCR_ROI_PAD,
    _log_click_window_live_miss,
)
from cua_mcp.select_mouse_target.timing import (
    _round_timing_s,
)
from cua_mcp.select_mouse_target.landmarks import (
    _is_relative_offset_position,
)
from cua_mcp.select_mouse_target.efp_identity import (
    _recorded_efp_present,
)


def _bbox_center_in_ocr_roi(
    bbox: tuple[int, int, int, int],
    ocr_roi: tuple[int, int, int, int] | None,
    *,
    pad: int = DEFAULT_OCR_ROI_PAD,
) -> bool:
    """True when bbox center is inside padded ``ocr_roi`` (or ROI is unset)."""
    if ocr_roi is None:
        return True
    x, y, w, h = (int(v) for v in bbox)
    return point_in_rect_xywh(x + w * 0.5, y + h * 0.5, ocr_roi, pad=pad)


def _point_outside_roi_xywh(
    x: float,
    y: float,
    roi: tuple[int, int, int, int],
) -> bool:
    """True when ``(x, y)`` is outside ``roi`` xywh (no pad)."""
    return not point_in_rect_xywh(x, y, roi, pad=0)


def _landmarks_clearly_outside_window(
    roi: tuple[int, int, int, int] | None,
    centers: list[tuple[float, float]] | None,
) -> bool:
    """True when any recorded landmark center falls outside the window ROI."""
    if roi is None or not centers:
        return False
    return any(_point_outside_roi_xywh(cx, cy, roi) for cx, cy in centers)


def _offset_xyxy_rows(xyxy: np.ndarray, ox: int, oy: int) -> np.ndarray:
    """Translate ``xyxy`` rows by ``(ox, oy)``."""
    if xyxy.size == 0:
        return xyxy
    out = np.asarray(xyxy, dtype=np.float32).copy()
    out[:, 0] += float(ox)
    out[:, 1] += float(oy)
    out[:, 2] += float(ox)
    out[:, 3] += float(oy)
    return out


def _yolo_prefetch_enabled() -> bool:
    """``CUA_YOLO_PREFETCH=0`` disables the background YOLO prefetch."""
    raw = os.environ.get("CUA_YOLO_PREFETCH", "1")
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


def _live_window_yolo_crop(
    click_window: dict[str, Any] | None,
    monitor_index: int,
    bgr: np.ndarray,
    *,
    log_miss: bool = True,
) -> tuple[int, int, int, int] | None:
    """Live-window crop (image-local xywh) for Stage-1 YOLO, or None for full-frame."""
    if click_window is None:
        return None
    from src.recorder.window_snapshot import resolve_live_ocr_roi_local

    img_h, img_w = bgr.shape[:2]
    live_roi = resolve_live_ocr_roi_local(
        click_window,
        image_w=img_w,
        image_h=img_h,
        monitor_offset=active_monitor_offset(monitor_index),
    )
    if live_roi is None:
        if log_miss:
            _log_click_window_live_miss(
                click_window,
                reason=f"no live click_window match monitor={monitor_index}",
            )
        return None
    return live_roi


def _crop_bgr_for_yolo(
    bgr: np.ndarray,
    crop_roi: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Clamp ``crop_roi`` (xywh) to ``bgr``; ``(view, (x0, y0))`` or None if empty."""
    h, w = bgr.shape[:2]
    rx, ry, rw, rh = (int(v) for v in crop_roi)
    rx2 = max(rx, min(w, rx + max(0, rw)))
    ry2 = max(ry, min(h, ry + max(0, rh)))
    rx = max(0, min(rx, w))
    ry = max(0, min(ry, h))
    if rx2 > rx and ry2 > ry:
        return bgr[ry:ry2, rx:rx2], (rx, ry)
    return None


def _normalize_crop_key(
    crop_roi: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    if crop_roi is None:
        return None
    x, y, cw, ch = (int(v) for v in crop_roi)
    return (x, y, cw, ch)


class _YoloPrefetch:
    """Stage-1 YOLO for one frame, started in a background thread.

    The first YOLO pass depends only on the frame, the live-window crop and the
    confidence threshold, not on the UIA result, so it can overlap the UIA
    lookup. Consumers must call :meth:`matches` first; a mismatching frame or
    crop just runs YOLO inline as before, so a wrong prediction is harmless.
    """

    def __init__(
        self,
        bgr: np.ndarray,
        crop_roi: tuple[int, int, int, int],
        conf_threshold: float,
    ) -> None:
        cropped = _crop_bgr_for_yolo(bgr, crop_roi)
        if cropped is None:
            raise ValueError("empty yolo crop")
        self._bgr = bgr
        self._crop_key = _normalize_crop_key(crop_roi)
        self._conf = float(conf_threshold)
        self._input, self._origin = cropped
        self.prefetch_s = 0.0
        self.wait_s = 0.0
        self.hits = 0
        self.submitted_at = time.perf_counter()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-prefetch")
        self._future = executor.submit(self._run)
        # Queued work still runs; the worker thread exits afterwards.
        executor.shutdown(wait=False)

    def _run(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        started = time.perf_counter()
        try:
            xyxy, scores, class_ids = run_yolo_onnx_end2end(
                self._input,
                class_ids=set(MOUSE_TARGET_CLASS_IDS),
                conf_threshold=self._conf,
                enhance_roi=None,
                enhance_roi_pad=0,
            )
            return (
                np.array(xyxy, copy=True),
                np.array(scores, copy=True),
                np.array(class_ids, copy=True),
            )
        finally:
            self.prefetch_s = time.perf_counter() - started

    def matches(
        self,
        bgr: np.ndarray,
        crop_roi: tuple[int, int, int, int] | None,
        conf_threshold: float,
    ) -> bool:
        return (
            bgr is self._bgr
            and _normalize_crop_key(crop_roi) == self._crop_key
            and float(conf_threshold) == self._conf
        )

    def take(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Block for the result in crop coordinates (raises if the run failed)."""
        started = time.perf_counter()
        try:
            xyxy, scores, class_ids = self._future.result()
        finally:
            self.wait_s += time.perf_counter() - started
        self.hits += 1
        return np.array(xyxy, copy=True), np.array(scores, copy=True), np.array(
            class_ids, copy=True
        )

    def timing_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "yolo_prefetch_used": bool(self.hits),
            "yolo_prefetch_s": _round_timing_s(self.prefetch_s),
        }
        if self.hits:
            fields["yolo_prefetch_wait_s"] = _round_timing_s(self.wait_s)
            fields["yolo_overlap_saved_s"] = _round_timing_s(
                max(0.0, self.prefetch_s - self.wait_s)
            )
        return fields


def _subtarget_skip_flags(
    *,
    offset_dx: int,
    offset_dy: int,
    instruction_text: str,
    recorded_efp_name: str | None,
    recorded_efp_value: str | None,
    hub_source: str | None,
    control_type_token: str | None,
) -> tuple[bool, bool, bool, bool]:
    """``(is_offset_click, skip_empty_offset, require_ocr_input, skip_scrollbar)``.

    Leaf/input/scrollbar hubs may still have an in-hub twin. The subtarget YOLO
    pass is skipped for: an empty-EFP relative-offset click (empty-space click
    committed as anchor+(dx,dy)); and a non-offset click on a scrollbar hub (the
    track itself). A non-offset click on an EFP input / combo box runs the pass
    with ``require_ocr_input``: only an OCR match against the twin text may move
    the click off the hub center, since any glyph inside the field probes back
    to the same Edit leaf. Depends only on instruction/recording fields, so it
    can be evaluated before UIA runs.
    """
    is_offset_click = bool(offset_dx or offset_dy) or _is_relative_offset_position(
        instruction_text
    )
    hub = str(hub_source or "").strip().lower()
    ctype = str(control_type_token or "").strip().lower()
    skip_empty_offset = bool(
        is_offset_click
        and not _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    )
    require_ocr_input = bool(
        not is_offset_click and hub == "uia_efp" and ctype in {"input", "combo_box"}
    )
    skip_scrollbar = bool(
        not is_offset_click and hub == "uia_efp" and ctype == "scrollbar"
    )
    return is_offset_click, skip_empty_offset, require_ocr_input, skip_scrollbar


def _yolo_prefetch_kwargs(prefetch: "_YoloPrefetch | None") -> dict[str, Any]:
    """Kwargs for ``_finish_captured_mouse_candidates`` (empty when unused)."""
    return {} if prefetch is None else {"yolo_prefetch": prefetch}


def _should_prefetch_yolo(
    *,
    enabled: bool,
    has_crop: bool,
    ocr_fallback_present: bool,
    skip_subtarget: bool,
    constellation_joint: bool,
) -> bool:
    """Predict whether this step will run the first YOLO pass after UIA.

    Needs the live-window crop (no crop means ``enhance_roi`` is the hub, which
    is only known after UIA). YOLO is expected for the constellation pass and
    for the in-hub subtarget pass.
    """
    if not enabled or not has_crop:
        return False
    return bool(constellation_joint or (ocr_fallback_present and not skip_subtarget))
