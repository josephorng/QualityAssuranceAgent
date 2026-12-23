"""Queued events, deferred capture jobs, before-shot records, and ignore rects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from cua_mcp.geometry import point_in_rect_xywh
from src.recorder.window_snapshot import (
    ClickWindowInfo,
    WindowInfo,
)
from src.recorder.capture._constants import (
    _PRE_TYPE_FOCUS_MAX_DIST_PX,
)


@dataclass(frozen=True)
class _PendingPreTypeShot:
    """Settled UI frame captured before the next text_input or key_press."""

    path: str
    monitor_index: int
    monitor_offset: tuple[int, int]
    focus_xy: tuple[int, int]

    def as_finalize_tuple(self) -> tuple[str, int, tuple[int, int]]:
        return self.path, self.monitor_index, self.monitor_offset


@dataclass(frozen=True)
class _RawBeforeShot:
    """In-memory before-shot from the grab-only loop (encode on adopt)."""

    frame_id: int
    rgb: bytes
    size: tuple[int, int]
    monitor_index: int
    monitor_offset: tuple[int, int]


@dataclass
class _DeferredCaptureJob:
    """Screenshot / UIA work deferred off the low-level input hook threads.

    Windows silently removes ``WH_KEYBOARD_LL`` / ``WH_MOUSE_LL`` hooks when the
    callback takes too long. Keep hook handlers cheap; run capture work here.
    """

    action: str
    # begin_text_input | flush_text_input | keyboard_event | settle_pre_key
    # | pending_left_press | pending_right_press | pending_drag_end
    # | emit_left_gesture | emit_right_gesture | mouse_pointer_event
    # | seed_settle_windows | read_clipboard_paste | idle_efp
    # | append_record_log | restart_keyboard_listener
    # idle_efp: ElementFromPoint LED label (no FindAll warm)
    meta: dict[str, Any] | None = None
    pending_pre_type: _PendingPreTypeShot | None = None
    pending_pre_key: _PendingPreTypeShot | None = None
    last_click_xy: tuple[int, int] | None = None
    mouse_xy: tuple[int, int] | None = None
    flush_chars: list[str] | None = None
    flush_meta: dict[str, Any] | None = None
    shared_end_index: int | None = None
    shared_end_monitor: int | None = None
    shared_end_offset: tuple[int, int] | None = None
    kind: str | None = None
    cursor_xy: tuple[int, int] | None = None
    end_xy: tuple[int, int] | None = None
    event_index: int | None = None
    timestamp_utc: str | None = None
    key: str | None = None
    keys: list[str] | None = None
    text: str | None = None
    button: str | None = None
    modifiers: list[str] | None = None
    scroll_delta: int | None = None
    duration_seconds: float | None = None
    press_seq: int | None = None
    text_event_index: int | None = None
    # Newest before-shot raw frame finished before this hook. Pinned until adopt.
    settle_frame: _RawBeforeShot | None = None
    # Hook-safe latch diagnosis (no I/O); worker writes it to record.log on adopt.
    settle_latch_note: str | None = None
    windows_before: tuple[WindowInfo, ...] | None = None
    click_window: ClickWindowInfo | None = None
    # Drag release window under end_xy (screen coords); localized at persist.
    end_click_window: ClickWindowInfo | None = None
    signals_before: dict[str, Any] | None = None
    refresh_pre_type: bool = False
    # time.monotonic() when the gesture happened, for the window-settle sleep.
    action_monotonic: float | None = None
    # Text flushed by a later gesture: after-sample is the settle cache from
    # before that gesture, not a live read taken after it has changed the UI.
    window_after_sealed: bool = False
    sealed_windows_after: tuple[WindowInfo, ...] | None = None
    sealed_signals_after: dict[str, Any] | None = None


def _pre_type_focus_still_valid(
    pending_focus: tuple[int, int] | None,
    current_focus: tuple[int, int] | None,
    *,
    max_dist_px: float = _PRE_TYPE_FOCUS_MAX_DIST_PX,
) -> bool:
    """Return True when the pre-type frame still matches the live typing focus."""
    if pending_focus is None or current_focus is None:
        return False
    dx = int(pending_focus[0]) - int(current_focus[0])
    dy = int(pending_focus[1]) - int(current_focus[1])
    return (dx * dx + dy * dy) <= int(max_dist_px * max_dist_px)


IgnoreRect = tuple[int, int, int, int]
# Provider may return one rect, several rects (hub + stop overlay), or None.
IgnoreRectProvider = Callable[[], IgnoreRect | list[IgnoreRect] | None]


@dataclass(frozen=True)
class _QueuedEvent:
    kind: str
    cursor_xy: tuple[int, int] | None
    event_index: int
    timestamp_utc: str
    screenshot_path: str = ""
    monitor_index: int | None = None
    monitor_offset: tuple[int, int] | None = None
    button: str | None = None
    modifiers: list[str] | None = None
    key: str | None = None
    keys: list[str] | None = None
    text: str | None = None
    scroll_delta: int | None = None
    duration_seconds: float | None = None
    anchor_click_xy: tuple[int, int] | None = None
    focus_rect: tuple[int, int, int, int] | None = None
    ocr_clip_rect: tuple[int, int, int, int] | None = None
    end_xy: tuple[int, int] | None = None
    end_screenshot_path: str = ""
    end_monitor_index: int | None = None
    end_monitor_offset: tuple[int, int] | None = None
    windows_before: tuple[WindowInfo, ...] | None = None
    # Press-time ClickWindowInfo (screen coords); localized at persist.
    click_window: ClickWindowInfo | None = None
    # Drag release ClickWindowInfo under end_xy (screen coords); localized at persist.
    end_click_window: ClickWindowInfo | None = None
    # Press-time UIA snapshot (screen xyxy). None when the walk did not run.
    uia_snapshot: dict[str, Any] | None = None
    # Drag-release UIA snapshot.
    end_uia_snapshot: dict[str, Any] | None = None
    # Feasibility: ElementFromPoint Name/Value at press cursor.
    element_from_point: dict[str, Any] | None = None
    # Light/UIA sample copied from the pre-click cache at input time.
    signals_before: dict[str, Any] | None = None
    # time.monotonic() when the gesture happened. The window-step thread sleeps
    # only the remainder of the settle delay from this instant.
    action_monotonic: float | None = None
    # Text flushed by the next gesture. The after list is the pre-gesture cache.
    window_after_sealed: bool = False
    windows_after: tuple[WindowInfo, ...] | None = None
    signals_after: dict[str, Any] | None = None
    # Typing-burst IME summary persisted on text_input events.
    ime: dict[str, Any] | None = None


def _point_in_rect(x: int, y: int, rect: tuple[int, int, int, int] | None) -> bool:
    if rect is None:
        return False
    return point_in_rect_xywh(x, y, rect)


def _normalize_ignore_rects(
    value: IgnoreRect | list[IgnoreRect] | None,
) -> list[IgnoreRect]:
    if value is None:
        return []
    if isinstance(value, list):
        return [rect for rect in value if rect is not None]
    return [value]


def _point_in_any_rect(x: int, y: int, rects: list[IgnoreRect]) -> bool:
    return any(_point_in_rect(x, y, rect) for rect in rects)
