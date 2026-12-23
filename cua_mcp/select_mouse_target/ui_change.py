"""Similarity-match flags, miss messages, landmark coverage, and UI change fingerprints."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from collections.abc import Iterator
from typing import Any

import numpy as np

from cua_mcp.select_ui_element import (
    UiDetection,
)
from src.common.nearby_side import (
    normalize_nearby_hints,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from src.eye.capture import active_monitor_offset
from cua_mcp.select_mouse_target.similarity import (
    _detection_similarity_to_query,
    _MOUSE_FILTER_SIMILARITY_THRESHOLD,
)
from cua_mcp.select_mouse_target.capture_candidates import (
    _grab_selected_monitors,
)


# Cache replay sets this so a recorded anchor must match by similarity.
# A visual one-pass pick can click a different control that only means the same thing.
_require_similarity_match: ContextVar[bool] = ContextVar(
    "require_similarity_match", default=False
)


def similarity_match_required() -> bool:
    """True while a cache replay is executing recorded mouse targets."""
    return _require_similarity_match.get()


def _nearby_landmark_coverage(
    detections: list[UiDetection],
    nearby_hints: list[Any] | None,
) -> tuple[int, int]:
    """Return ``(covered, hint_count)`` for recorded nearby landmarks."""
    hints = normalize_nearby_hints(nearby_hints)
    if not hints:
        return 0, 0
    covered = 0
    for hint in hints:
        label = (hint.label or "").strip()
        if not label:
            continue
        if any(
            _detection_similarity_to_query(det, label)
            >= _MOUSE_FILTER_SIMILARITY_THRESHOLD
            for det in detections
        ):
            covered += 1
    return covered, len(hints)


def _log_replay_nearby_landmark_coverage(
    detections: list[UiDetection],
    nearby_hints: list[Any] | None,
) -> None:
    """Log how many recorded nearby landmarks are visible (does not gate replay)."""
    if not similarity_match_required():
        return
    covered, total = _nearby_landmark_coverage(detections, nearby_hints)
    if total == 0:
        return
    _log_info(
        "move_mouse nearby landmarks "
        f"covered={covered} hints={total}"
    )


@contextmanager
def require_similarity_match() -> Iterator[None]:
    """Fail ``move_mouse`` when no detection is similar to the recorded anchor."""
    token = _require_similarity_match.set(True)
    try:
        yield
    finally:
        _require_similarity_match.reset(token)


@dataclass(frozen=True)
class _UiChangeFingerprint:
    """Capture crop used to detect mid-locator UI churn after a soft miss."""

    monitor_index: int
    bgr: np.ndarray
    roi_xywh: tuple[int, int, int, int] | None
    source: str  # "click_window" | "full_monitor"


def _fingerprint_from_captured(
    captured: list[tuple[int, np.ndarray]],
    click_window: dict[str, Any] | None,
) -> _UiChangeFingerprint | None:
    """Build a compare crop from already-captured monitors (window ROI preferred)."""
    if not captured:
        return None
    if isinstance(click_window, dict):
        from src.recorder.window_snapshot import resolve_live_ocr_roi_local

        for monitor_index, bgr in captured:
            img_h, img_w = int(bgr.shape[0]), int(bgr.shape[1])
            live_roi = resolve_live_ocr_roi_local(
                click_window,
                image_w=img_w,
                image_h=img_h,
                monitor_offset=active_monitor_offset(monitor_index),
            )
            if live_roi is None:
                continue
            x, y, w, h = (int(v) for v in live_roi)
            if w < 1 or h < 1:
                continue
            x2 = min(img_w, x + w)
            y2 = min(img_h, y + h)
            x = max(0, x)
            y = max(0, y)
            if x2 <= x or y2 <= y:
                continue
            crop = np.array(bgr[y:y2, x:x2], copy=True)
            return _UiChangeFingerprint(
                monitor_index=int(monitor_index),
                bgr=crop,
                roi_xywh=(x, y, x2 - x, y2 - y),
                source="click_window",
            )
    monitor_index, bgr = captured[0]
    return _UiChangeFingerprint(
        monitor_index=int(monitor_index),
        bgr=np.array(bgr, copy=True),
        roi_xywh=None,
        source="full_monitor",
    )


def _fresh_fingerprint_for_compare(
    click_window: dict[str, Any] | None,
) -> _UiChangeFingerprint | None:
    """Re-grab selected monitors and build a fingerprint with the same ROI policy."""
    _monitor_indices, _image_paths, captured, _capture_s = _grab_selected_monitors(
        click_window
    )
    return _fingerprint_from_captured(captured, click_window)


def _ui_change_mad(
    before: _UiChangeFingerprint,
    after: _UiChangeFingerprint,
) -> float | None:
    """Return MAD between two fingerprints, or ``None`` when compare fails."""
    from src.recorder.frame_similarity import bgr_mean_abs_diff

    try:
        return float(bgr_mean_abs_diff(before.bgr, after.bgr))
    except (ValueError, OSError, Exception):
        return None


def _annotate_ui_change_retry_meta(
    meta: dict[str, Any],
    *,
    mad: float,
    source: str,
) -> dict[str, Any]:
    """Attach UI-change retry fields to successful second-attempt metadata."""
    meta["ui_change_retry"] = True
    meta["ui_change_mad"] = float(mad)
    meta["ui_change_roi_source"] = source
    timing = meta.get("timing")
    if isinstance(timing, dict):
        timing = dict(timing)
        timing["ui_change_retry"] = True
        timing["ui_change_mad"] = float(mad)
        timing["ui_change_roi_source"] = source
        meta["timing"] = timing
    return meta
