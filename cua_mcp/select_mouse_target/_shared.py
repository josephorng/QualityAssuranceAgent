"""Shared defaults, miss messages, the run-state manager accessor, and click-window miss logs."""

from __future__ import annotations

from typing import Any

from src.common.run_state import (
    RunStateManager,
    get_run_state_manager,
    log_info_if_ready as _log_info,
)


DEFAULT_OCR_ROI_PAD = 0
# YOLO boxes must overlap at least this much before identical screen pixels
# can reuse the previous frame's OCR string.
OCR_REUSE_MIN_IOU = 0.85


def _run_manager() -> RunStateManager:
    """Always resolve the current singleton (never cache): ``reset_run_state_manager`` replaces it."""
    return get_run_state_manager()


def _click_window_identity_log(
    label: str,
    info: dict[str, Any] | Any | None,
) -> str:
    """Compact title/process/hwnd fragment for move_mouse diagnostics."""
    if info is None:
        return f"{label} title=None process=None hwnd=None"
    if isinstance(info, dict):
        title = info.get("title")
        process = info.get("process_name")
        hwnd = info.get("hwnd")
    else:
        title = getattr(info, "title", None)
        process = getattr(info, "process_name", None)
        hwnd = getattr(info, "hwnd", None)
    return f"{label} title={title!r} process={process!r} hwnd={hwnd!r}"


def _log_click_window_live_miss(
    click_window: dict[str, Any] | None,
    *,
    reason: str,
) -> None:
    """Log recorded vs live-match vs foreground identity on click_window miss."""
    from src.recorder.window_snapshot import (
        find_matching_click_window,
        sample_foreground_click_window,
    )

    try:
        live_match = (
            find_matching_click_window(click_window)
            if isinstance(click_window, dict)
            else None
        )
    except Exception:
        live_match = None
    try:
        foreground = sample_foreground_click_window()
    except Exception:
        foreground = None
    _log_info(
        f"move_mouse {reason}: "
        f"{_click_window_identity_log('recorded', click_window)}; "
        f"{_click_window_identity_log('live_match', live_match)}; "
        f"{_click_window_identity_log('foreground', foreground)}"
    )


RECORDED_ANCHOR_MISS_MESSAGE = (
    "No mouse target matched the instruction on selected monitor(s)."
)

# The anchor-miss sentence stays in the text. move_mouse replay treats this
# failure as a step retry (overlay countdown) instead of a visual re-pick.
CLICK_WINDOW_MISS_MESSAGE = (
    "Recorded click_window is not on screen. " + RECORDED_ANCHOR_MISS_MESSAGE
)


# Soft-miss UI-change retry: MAD above this on the compare ROI means the screen
# moved under the locator and one immediate re-run is worth trying.
UI_CHANGE_MAD_THRESHOLD = 0.05

# Paint-lag: when in-hub YOLO sees no boxes under a live UIA hub, wait and
# re-grab before soft-miss / OCR-inside miss. Extra attempts after the first.
EMPTY_IN_HUB_YOLO_MAX_EXTRA = 2
EMPTY_IN_HUB_YOLO_SLEEP_S = 0.3
