"""Pending left/right/hold/drag gestures and deferred clicks."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from src.recorder.models import (
    utc_now_iso,
)
from src.recorder.window_snapshot import (
    WindowInfo,
)
from src.recorder.capture._constants import (
    _DOUBLE_CLICK_INTERVAL_S,
    _DRAG_THRESHOLD_PX,
    _HOLD_THRESHOLD_S,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
)
from src.recorder.capture.keys import (
    _ordered_modifiers,
)
from src.recorder.capture.screenshots import (
    _discard_pending_drag_end_capture_files,
)


class PendingGesturesMixin:
    """Pending left/right/hold/drag gestures and deferred clicks."""


    def _cancel_pending_click_timer(self) -> None:
        with self._lock:
            pending = self._pending_click_timer
            self._pending_click_timer = None
        if pending is not None:
            pending.cancel()

    def _flush_superseded_pending_left_gesture(self) -> None:
        """Emit a pending deferred left click/hold/drag before a new press replaces it.

        Left clicks stay pending for ``_DOUBLE_CLICK_INTERVAL_S`` after mouse-up.
        A second press at a different location used to cancel that timer and
        overwrite ``_pending_click_coords`` without emitting — dropping the first
        click (e.g.「篩選」then a quick flyout pick). Flush first, same as stop.
        """
        self._cancel_pending_click_timer()
        with self._lock:
            pending_coords = self._pending_click_coords
            pending_down_at = self._pending_click_down_at
            left_press_dragging = self._left_press_dragging
            last_move_xy = self._last_move_xy
        if pending_coords is None:
            return
        sx, sy, button = pending_coords
        if left_press_dragging and last_move_xy is not None:
            ex, ey = last_move_xy
            if abs(sx - ex) > _DRAG_THRESHOLD_PX or abs(sy - ey) > _DRAG_THRESHOLD_PX:
                self._flush_pending_drag(sx, sy, ex, ey, button)
                return
        hold_duration = (
            time.monotonic() - pending_down_at if pending_down_at is not None else 0.0
        )
        if hold_duration >= _HOLD_THRESHOLD_S:
            self._flush_pending_hold(sx, sy, button, hold_duration)
            return
        self._flush_pending_click(sx, sy, button)

    def _discard_pending_drag_end_captures(self) -> None:
        with self._lock:
            captures = self._pending_drag_end_captures
            self._pending_drag_end_captures = None
        _discard_pending_drag_end_capture_files(captures)

    def _capture_pending_drag_end_screens(self) -> None:
        """Grab every monitor at mouse-down for a possible cross-monitor drop."""
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_drag_end_captures is not None:
                return
            if self._left_press_seq in self._drag_end_captures:
                return
            press_seq = self._left_press_seq
        self._enqueue(
            _DeferredCaptureJob(
                action="pending_drag_end",
                press_seq=press_seq,
            )
        )

    def _take_pending_left_event_index_locked(self) -> int:
        """Consume the mouse-down reserved index, or allocate if missing."""
        reserved = self._pending_click_event_index
        self._pending_click_event_index = None
        if reserved is not None:
            return int(reserved)
        index = self._next_index
        self._next_index += 1
        return index

    def _clear_pending_left_gesture(self) -> None:
        self._discard_pending_drag_end_captures()
        with self._lock:
            seq = self._left_press_seq
            stale = self._left_press_captures.pop(seq, None)
            drag_stale = self._drag_end_captures.pop(seq, None)
            self._left_press_seq += 1
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._pending_click_event_index = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            self._pending_screenshot = None
            self._pending_windows_before = None
            self._pending_signals_before = None
            self._pending_click_window = None
            self._left_press_click_windows.pop(seq, None)
            self._left_press_uia.pop(seq, None)
            self._left_press_efp.pop(seq, None)
            self._left_press_efp_idle.pop(seq, None)
            self._left_press_signals.pop(seq, None)
        self._discard_press_capture_entry(stale)
        self._discard_drag_end_capture_entry(drag_stale)

    def _clear_pending_right_gesture_locked(
        self,
        *,
        discard_capture: bool = True,
    ) -> tuple[
        tuple[tuple[str, int, tuple[int, int]] | None, tuple[WindowInfo, ...] | None] | None,
        tuple[str, int, tuple[int, int]] | None,
    ]:
        """Clear pending right-button gesture state.

        ``discard_capture=False`` (flush → emit) only drops mouse-down coords so
        a second mouse-up cannot flush again. Keep ``press_seq`` and the per-press
        maps (captures / EFP / click_window / signals) plus pending screenshot
        fallbacks for ``emit_right_gesture`` — same contract as left-click emit.
        """
        seq = self._right_press_seq
        stale = self._right_press_captures.pop(seq, None) if discard_capture else None
        if discard_capture:
            self._right_press_seq += 1
        self._pending_right_coords = None
        self._pending_right_down_at = None
        self._pending_right_timestamp_utc = None
        self._pending_right_modifiers = None
        if not discard_capture:
            # Emit worker still owns press maps + pending fallbacks.
            return None, None
        pending_shot = self._pending_right_screenshot
        self._pending_right_screenshot = None
        self._pending_right_windows_before = None
        self._pending_right_signals_before = None
        self._pending_right_click_window = None
        self._right_press_click_windows.pop(seq, None)
        self._right_press_uia.pop(seq, None)
        self._right_press_efp.pop(seq, None)
        self._right_press_efp_idle.pop(seq, None)
        self._right_press_signals.pop(seq, None)
        return stale, pending_shot

    def _clear_pending_right_gesture(self) -> None:
        with self._lock:
            stale, pending_shot = self._clear_pending_right_gesture_locked(
                discard_capture=True,
            )
        self._discard_press_capture_entry(stale)
        if pending_shot is not None:
            src = Path(pending_shot[0])
            if src.is_file():
                try:
                    src.unlink()
                except OSError:
                    pass

    def _snapshot_pressed_modifiers(self) -> list[str] | None:
        with self._lock:
            return _ordered_modifiers(self._pressed_modifiers)

    def _schedule_deferred_click(self, x: int, y: int, button: str, down_at: float) -> None:
        delay = max(0.0, _DOUBLE_CLICK_INTERVAL_S - (time.monotonic() - down_at))
        self._cancel_pending_click_timer()
        timer = threading.Timer(
            delay,
            self._emit_pending_click,
            args=(x, y, button),
        )
        timer.daemon = True
        with self._lock:
            self._pending_click_timer = timer
        timer.start()

    def _flush_pending_click(self, x: int, y: int, button: str) -> None:
        self._emit_pending_left_gesture(
            kind="click",
            x=x,
            y=y,
            button=button,
        )

    def _emit_pending_left_gesture(
        self,
        *,
        kind: str,
        x: int,
        y: int,
        button: str,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Emit a deferred left click/double-click via ``emit_left_gesture``.

        Keeps the first-press capture maps (UIA / EFP / click_window) so the
        worker can attach ``uia_snapshot``. Clears only the deferred-click
        timer/coords so a following mouse-up does not emit again.
        """
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return False
            if self._pending_click_coords != (x, y, button):
                return False
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        # Recover before reserving the click index so text_input sorts earlier.
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return False
            if self._pending_click_coords != (x, y, button):
                return False
            click_index = self._take_pending_left_event_index_locked()
            press_seq = self._left_press_seq
            resolved_timestamp = (
                timestamp_utc
                or self._pending_click_timestamp_utc
                or utc_now_iso()
            )
            modifiers = self._pending_click_modifiers
            action_monotonic = self._pending_click_down_at or time.monotonic()
            self._pending_click_timer = None
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._claim_after_owner(click_index)
        shared_mon, shared_off = self._monitor_fields_at_point(x, y)
        self._flush_pending_text_input(
            shared_end_index=click_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._discard_pending_drag_end_captures()
        self._remember_pointer_cursor((x, y))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_left_gesture",
                kind=kind,
                cursor_xy=(x, y),
                event_index=click_index,
                timestamp_utc=resolved_timestamp,
                button=button,
                modifiers=modifiers,
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
            )
        )
        return True

    def _flush_pending_hold(
        self,
        x: int,
        y: int,
        button: str,
        duration_seconds: float,
        release_xy: tuple[int, int] | None = None,
    ) -> None:
        # Keep the release point when the pointer moved a little during the
        # hold: a short scrollbar-thumb drag stays under the drag threshold, and
        # analysis promotes it to a drag only when the scroll value changed.
        end_xy: tuple[int, int] | None = None
        if release_xy is not None:
            rx, ry = int(release_xy[0]), int(release_xy[1])
            if (rx, ry) != (int(x), int(y)):
                end_xy = (rx, ry)
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            if self._pending_click_coords != (x, y, button):
                return
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_click_coords != (x, y, button):
                return
            hold_index = self._take_pending_left_event_index_locked()
            press_seq = self._left_press_seq
            timestamp_utc = self._pending_click_timestamp_utc or utc_now_iso()
            modifiers = self._pending_click_modifiers
            action_monotonic = self._pending_click_down_at or time.monotonic()
            self._pending_click_timer = None
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._claim_after_owner(hold_index)
        shared_mon, shared_off = self._monitor_fields_at_point(x, y)
        self._flush_pending_text_input(
            shared_end_index=hold_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._discard_pending_drag_end_captures()
        self._remember_pointer_cursor((x, y))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_left_gesture",
                kind="hold",
                cursor_xy=(x, y),
                end_xy=end_xy,
                event_index=hold_index,
                timestamp_utc=timestamp_utc,
                button=button,
                modifiers=modifiers,
                duration_seconds=round(float(duration_seconds), 3),
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
            )
        )

    def _flush_pending_right(
        self,
        x: int,
        y: int,
        *,
        kind: str,
        duration_seconds: float | None = None,
    ) -> None:
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            if self._pending_right_coords != (x, y):
                return
            press_windows = self._pending_right_windows_before
            press_signals = self._pending_right_signals_before
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_right_coords != (x, y):
                return
            right_index = self._next_index
            self._next_index += 1
            press_seq = self._right_press_seq
            timestamp_utc = self._pending_right_timestamp_utc or utc_now_iso()
            modifiers = self._pending_right_modifiers
            action_monotonic = self._pending_right_down_at or time.monotonic()
            press_windows = self._pending_right_windows_before
            press_signals = self._pending_right_signals_before
            # Keep press_seq + capture/EFP maps for the emit worker (mirrors left).
            self._clear_pending_right_gesture_locked(discard_capture=False)
        self._claim_after_owner(right_index)
        shared_mon, shared_off = self._monitor_fields_at_point(x, y)
        self._flush_pending_text_input(
            shared_end_index=right_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._remember_pointer_cursor((x, y))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_right_gesture",
                kind=kind,
                cursor_xy=(x, y),
                event_index=right_index,
                timestamp_utc=timestamp_utc,
                button="right",
                modifiers=modifiers,
                duration_seconds=(
                    round(float(duration_seconds), 3) if duration_seconds is not None else None
                ),
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
            )
        )

    def _flush_pending_drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        button: str,
    ) -> None:
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            if self._pending_click_coords != (x1, y1, button):
                return
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_click_coords != (x1, y1, button):
                return
            drag_index = self._take_pending_left_event_index_locked()
            press_seq = self._left_press_seq
            pending_drag_end = self._pending_drag_end_captures
            self._pending_drag_end_captures = None
            # Claim the slot even when the mouse-down grab is still queued.
            # None means the worker should fill this slot. Stop must not delete
            # those files out from under the emit job.
            if pending_drag_end is not None or press_seq not in self._drag_end_captures:
                self._drag_end_captures[press_seq] = pending_drag_end
            timestamp_utc = self._pending_click_timestamp_utc or utc_now_iso()
            modifiers = self._pending_click_modifiers
            action_monotonic = self._pending_click_down_at or time.monotonic()
            self._pending_click_timer = None
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._claim_after_owner(drag_index)
        end_click_window = self._click_window_payload_at(x2, y2)
        # Text after shares the drag *press* before-shot (start monitor).
        shared_mon, shared_off = self._monitor_fields_at_point(x1, y1)
        self._flush_pending_text_input(
            shared_end_index=drag_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._remember_pointer_cursor((x2, y2))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_left_gesture",
                kind="drag",
                cursor_xy=(x1, y1),
                end_xy=(x2, y2),
                event_index=drag_index,
                timestamp_utc=timestamp_utc,
                button=button,
                modifiers=modifiers,
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
                end_click_window=end_click_window,
            )
        )
