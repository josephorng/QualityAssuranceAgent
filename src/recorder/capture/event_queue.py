"""Queue pointer and keyboard events."""

from __future__ import annotations

import time
from pathlib import Path

from src.recorder.models import (
    screenshot_path_for_event_end,
    utc_now_iso,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
    _QueuedEvent,
)


class EventQueueMixin:
    """Queue pointer and keyboard events."""


    def _queue_event(self, item: _QueuedEvent) -> None:
        self._enqueue(item)

    def _remember_pointer_cursor(self, cursor_xy: tuple[int, int]) -> None:
        with self._lock:
            self._last_pointer_cursor_xy = cursor_xy

    def _queue_pointer_event_immediate(
        self,
        *,
        kind: str,
        cursor_xy: tuple[int, int],
        button: str | None = None,
        scroll_delta: int | None = None,
        modifiers: list[str] | None = None,
        timestamp_utc: str | None = None,
        event_index: int | None = None,
    ) -> None:
        """Reserve an index and enqueue screenshot/UIA work off the mouse hook thread.

        Pass ``event_index`` to reuse an index reserved earlier (e.g. first press
        of a double-click).
        """
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            reserved_index = event_index
        # One settle-cache copy feeds the flushed text, this event's before-sample,
        # and the previous event's after-cache.
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        shared_mon, shared_off = self._monitor_fields_at_point(
            int(cursor_xy[0]),
            int(cursor_xy[1]),
        )
        # Recover before reserving this gesture's index so synthesized text sorts
        # before the following click/scroll/etc.
        self._recover_missed_text_before_flush(signals_before)
        with self._lock:
            if self._run_dir is None:
                return
            if reserved_index is None:
                index = self._next_index
                self._next_index += 1
            else:
                index = reserved_index
        self._flush_pending_text_input(
            shared_end_index=index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=windows_before,
            sealed_signals=signals_before,
            seal_sample_supplied=True,
        )
        self._remember_pointer_cursor(cursor_xy)
        # Pre-click window list comes from the settle cache. click_window is one
        # WindowFromPoint (no full window scan) and stays on the hook.
        # Screenshot stays deferred.
        self._seal_open_after_cache(windows_before, signals_before)
        self._claim_after_owner(index)
        click_window = self._click_window_payload_at(int(cursor_xy[0]), int(cursor_xy[1]))
        settle_frame, settle_latch_note = self._latch_settle_frame(
            int(cursor_xy[0]),
            int(cursor_xy[1]),
        )
        self._enqueue(
            _DeferredCaptureJob(
                action="mouse_pointer_event",
                kind=kind,
                cursor_xy=cursor_xy,
                event_index=index,
                timestamp_utc=action_timestamp_utc,
                button=button,
                modifiers=modifiers,
                scroll_delta=scroll_delta,
                windows_before=windows_before or None,
                click_window=click_window,
                signals_before=signals_before,
                refresh_pre_type=True,
                settle_frame=settle_frame,
                settle_latch_note=settle_latch_note,
                action_monotonic=time.monotonic(),
            )
        )

    def _queue_keyboard_event_immediate(
        self,
        *,
        kind: str,
        cursor_xy: tuple[int, int] | None,
        key: str | None = None,
        keys: list[str] | None = None,
        text: str | None = None,
        timestamp_utc: str | None = None,
        event_index: int | None = None,
    ) -> None:
        """Reserve indices and enqueue screenshot work off the keyboard hook thread."""
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        with self._lock:
            if self._run_dir is None:
                return
            if event_index is None:
                index = self._next_index
                self._next_index += 1
            else:
                index = event_index
            # Hand off the list object. A paste slot inside it can still be
            # filled by an earlier queued clipboard read before this job runs.
            flush_chars = self._pending_text_chars
            flush_meta = self._pending_text_meta
            ime_payload = self._pending_ime_payload_locked()
            self._pending_text_chars = []
            self._pending_text_caret = 0
            self._pending_text_meta = None
            self._pending_ime_saw_chinese = None
            self._pending_ime_lang_id = None
            self._cancel_pre_key_settle_timer_locked()
            pending_pre_key = self._pending_pre_key_screenshot
            self._pending_pre_key_screenshot = None
        if flush_meta is not None and ime_payload is not None:
            flush_meta["ime"] = ime_payload
        shared_index = index if cursor_xy is not None else None
        shared_mon: int | None = None
        shared_off: tuple[int, int] | None = None
        if cursor_xy is not None:
            shared_mon, shared_off = self._monitor_fields_at_point(
                int(cursor_xy[0]),
                int(cursor_xy[1]),
            )
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        self._seal_open_after_cache(windows_before, signals_before)
        self._claim_after_owner(index)
        self._enqueue(
            _DeferredCaptureJob(
                action="keyboard_event",
                kind=kind,
                cursor_xy=cursor_xy,
                event_index=index,
                timestamp_utc=action_timestamp_utc,
                key=key,
                keys=keys,
                text=text,
                action_monotonic=time.monotonic(),
                flush_chars=flush_chars or None,
                flush_meta=flush_meta,
                shared_end_index=shared_index,
                shared_end_monitor=shared_mon,
                shared_end_offset=shared_off,
                pending_pre_key=pending_pre_key,
                windows_before=windows_before,
                signals_before=signals_before,
                refresh_pre_type=True,
                window_after_sealed=windows_before is not None,
                sealed_windows_after=windows_before,
                sealed_signals_after=signals_before,
            )
        )

    def _adopt_typing_monitor_settle_end_shot(
        self,
        run_dir: Path,
        text_index: int,
        typing_monitor: int,
    ) -> tuple[str, int, tuple[int, int]] | None:
        """JPEG-encode the typing monitor's before-shot cache for cross-monitor OCR.

        No live mss grab: reuse ``_last_settle_frames`` for the typing display.
        """
        dest = screenshot_path_for_event_end(run_dir, text_index)
        frame = self._latest_settle_frame_for_monitor(int(typing_monitor))
        if frame is None:
            if dest.is_file():
                return str(dest), int(typing_monitor), (0, 0)
            return None
        if dest.is_file():
            return (
                str(dest),
                int(frame.monitor_index),
                (int(frame.monitor_offset[0]), int(frame.monitor_offset[1])),
            )
        encoded, _note = self._encode_raw_before_shot(frame, dest, write_durable=False)
        return encoded
