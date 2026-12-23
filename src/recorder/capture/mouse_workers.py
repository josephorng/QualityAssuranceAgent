"""Worker steps for presses, gestures, and pointer events."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.recorder.models import (
    screenshot_path_for_event,
    utc_now_iso,
)
from src.recorder.verify_signals import (
    read_scroll_sample,
)
from src.recorder.capture._constants import (
    _DRAG_END_UNCLAIMED,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
    _QueuedEvent,
)
from src.recorder.capture.screenshots import (
    _pending_capture_path,
    _pending_right_capture_path,
    _capture_all_monitors_to_pending,
    _discard_pending_drag_end_capture_files,
    _finalize_drag_end_screenshot,
    _release_monitor_index,
    _copy_mouse_down_screenshot_as_drag_end,
    _finalize_screenshot,
)
from src.recorder.capture.scroll_signals import (
    _merge_scroll_into_signals,
    _signals_have_scroll,
)


class MouseWorkersMixin:
    """Worker steps for presses, gestures, and pointer events."""


    def _worker_pending_left_press(self, job: _DeferredCaptureJob) -> None:
        if job.press_seq is None or job.cursor_xy is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        with self._lock:
            run_dir = self._run_dir
            idle_efp = self._left_press_efp_idle.get(job.press_seq)
            click_window = self._left_press_click_windows.get(job.press_seq)
        if run_dir is None:
            self._unpin_settle_frame(job.settle_frame)
            return

        # Live EFP when idle is empty/unusable, or when a flyout press still
        # carries behind-popup Items View idle (must not skip HWND-scoped probe).
        live_efp: dict[str, Any] | None = None
        if not self._idle_efp_reusable_for_press(idle_efp, click_window):
            idle_efp = None
            live_efp = self._probe_element_from_point_at(
                job.cursor_xy,
                run_dir=run_dir,
                press_seq=job.press_seq,
            )
        efp = self._resolve_press_element_from_point(
            live_efp,
            idle_efp,
            run_dir=run_dir,
            press_seq=job.press_seq,
            cursor_xy=job.cursor_xy,
            uia_snapshot=None,
        )
        efp = self._latch_press_scroll_before(job, efp)

        # Typing OCR/after no longer live-grabs on press; flush adopts the next
        # before (same monitor) or the typing-monitor settle cache (cross-mon).

        pending_dest = _pending_capture_path(run_dir, job.press_seq)
        try:
            info = self._pending_screenshot_from_settle_or_capture(
                run_dir,
                int(job.cursor_xy[0]),
                int(job.cursor_xy[1]),
                pending_dest,
                job.settle_frame,
                settle_latch_note=job.settle_latch_note,
                press_seq=job.press_seq,
            )
        except Exception as exc:
            self._log_before_shot(
                run_dir,
                f"press_seq={job.press_seq} adopt_exception "
                f"{type(exc).__name__}: {exc}",
            )
            info = None
        with self._lock:
            prev = self._left_press_captures.get(job.press_seq)
            windows_before = prev[1] if prev is not None else None
            self._left_press_captures[job.press_seq] = (info, windows_before)
            self._left_press_efp[job.press_seq] = efp
            self._left_press_uia[job.press_seq] = None
            if self._left_press_seq == job.press_seq:
                self._pending_screenshot = info
                if windows_before is not None:
                    self._pending_windows_before = windows_before

    def _worker_pending_right_press(self, job: _DeferredCaptureJob) -> None:
        if job.press_seq is None or job.cursor_xy is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        with self._lock:
            run_dir = self._run_dir
            idle_efp = self._right_press_efp_idle.get(job.press_seq)
            click_window = self._right_press_click_windows.get(job.press_seq)
        if run_dir is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        live_efp: dict[str, Any] | None = None
        if not self._idle_efp_reusable_for_press(idle_efp, click_window):
            idle_efp = None
            live_efp = self._probe_element_from_point_at(
                job.cursor_xy,
                run_dir=run_dir,
                press_seq=job.press_seq,
            )
        efp = self._resolve_press_element_from_point(
            live_efp,
            idle_efp,
            run_dir=run_dir,
            press_seq=job.press_seq,
            cursor_xy=job.cursor_xy,
            uia_snapshot=None,
        )
        pending_dest = _pending_right_capture_path(run_dir, job.press_seq)
        try:
            info = self._pending_screenshot_from_settle_or_capture(
                run_dir,
                int(job.cursor_xy[0]),
                int(job.cursor_xy[1]),
                pending_dest,
                job.settle_frame,
                settle_latch_note=job.settle_latch_note,
                press_seq=job.press_seq,
            )
        except Exception as exc:
            self._log_before_shot(
                run_dir,
                f"press_seq={job.press_seq} adopt_exception "
                f"{type(exc).__name__}: {exc}",
            )
            info = None
        with self._lock:
            prev = self._right_press_captures.get(job.press_seq)
            windows_before = prev[1] if prev is not None else None
            self._right_press_captures[job.press_seq] = (info, windows_before)
            self._right_press_efp[job.press_seq] = efp
            self._right_press_uia[job.press_seq] = None
            if self._right_press_seq == job.press_seq:
                self._pending_right_screenshot = info
                if windows_before is not None:
                    self._pending_right_windows_before = windows_before

    def _worker_pending_drag_end(self, job: _DeferredCaptureJob) -> None:
        if job.press_seq is None:
            return
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None:
            return
        try:
            captures = _capture_all_monitors_to_pending(run_dir)
        except Exception:
            return
        with self._lock:
            claimed = self._drag_end_captures.get(job.press_seq, _DRAG_END_UNCLAIMED)
            gesture_gone = (
                job.press_seq not in self._left_press_captures
                and job.press_seq != self._left_press_seq
                and claimed is _DRAG_END_UNCLAIMED
            )
            if gesture_gone:
                # Gesture already cleared without emit; drop files.
                _discard_pending_drag_end_capture_files(captures)
                return
            if claimed is _DRAG_END_UNCLAIMED:
                self._drag_end_captures[job.press_seq] = captures
                if self._left_press_seq == job.press_seq:
                    self._pending_drag_end_captures = captures
                return
            if claimed is None:
                # Mouse-up already reserved this slot. Keep the files off the
                # pending pointer so stop() cannot unlink them before emit.
                self._drag_end_captures[job.press_seq] = captures
                return
            _discard_pending_drag_end_capture_files(captures)

    def _worker_emit_left_gesture(self, job: _DeferredCaptureJob) -> None:
        if job.event_index is None or job.kind is None or job.cursor_xy is None:
            return
        with self._lock:
            run_dir = self._run_dir
            press_seq = job.press_seq
            entry = (
                self._left_press_captures.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            click_window = (
                self._left_press_click_windows.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._left_press_uia.pop(press_seq, None)
            uia_snapshot = None
            element_from_point = (
                self._left_press_efp.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._left_press_efp_idle.pop(press_seq, None)
            signals_before = (
                self._left_press_signals.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            drag_end = (
                self._drag_end_captures.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if entry is None and press_seq is not None and self._left_press_seq == press_seq:
                entry = (self._pending_screenshot, self._pending_windows_before)
                click_window = self._pending_click_window
                if signals_before is None:
                    signals_before = self._pending_signals_before
                self._pending_screenshot = None
                self._pending_windows_before = None
                self._pending_signals_before = None
                self._pending_click_window = None
            if drag_end is None and press_seq is not None and self._left_press_seq == press_seq:
                drag_end = self._pending_drag_end_captures
                self._pending_drag_end_captures = None
        if run_dir is None:
            self._discard_press_capture_entry(entry)
            self._discard_drag_end_capture_entry(drag_end)
            return

        pending_shot = entry[0] if entry is not None else None
        pending_windows = entry[1] if entry is not None else None
        if not pending_windows:
            pending_windows = self._start_windows_before()
        if not signals_before:
            signals_before = self._start_signals_before()
        # Drag fallback: when idle EFP did not latch a press-time scroll, sample
        # the press pin after release. Never overwrite a real before (post-drag
        # pin reads see the resting value and erase the delta).
        if (
            job.kind == "drag"
            and job.cursor_xy is not None
            and not _signals_have_scroll(signals_before)
        ):
            pin_xy = (int(job.cursor_xy[0]), int(job.cursor_xy[1]))
            try:
                sample = read_scroll_sample(cursor_xy=pin_xy)
            except Exception:
                sample = {}
            if isinstance(sample, dict):
                signals_before = _merge_scroll_into_signals(
                    signals_before,
                    sample.get("scroll"),
                    scroll_source=(
                        str(sample["scroll_source"])
                        if isinstance(sample.get("scroll_source"), str)
                        else None
                    ),
                    scroll_host=(
                        sample["scroll_host"]
                        if isinstance(sample.get("scroll_host"), dict)
                        else None
                    ),
                )
        self._log_before_shot_finalize(
            run_dir,
            event_index=job.event_index,
            press_seq=press_seq,
            pending_shot=pending_shot,
            side="left",
        )
        shot_path, mon_idx, mon_offset = _finalize_screenshot(
            run_dir,
            job.event_index,
            job.cursor_xy,
            pending_shot,
        )
        end_shot_path = ""
        end_mon_idx: int | None = None
        end_mon_offset: tuple[int, int] | None = None
        if job.kind == "drag" and job.end_xy is not None:
            release_mon = _release_monitor_index(job.end_xy)
            if (
                release_mon is not None
                and int(release_mon) == int(mon_idx)
                and shot_path
                and Path(shot_path).is_file()
            ):
                # Drop stayed on the press monitor: both anchors share that frame.
                end_shot_path, end_mon_idx, end_mon_offset = (
                    _copy_mouse_down_screenshot_as_drag_end(
                        run_dir,
                        job.event_index,
                        shot_path,
                        mon_idx,
                        mon_offset,
                    )
                )
                self._discard_drag_end_capture_entry(drag_end)
            else:
                end_shot_path, end_mon_idx, end_mon_offset = (
                    _finalize_drag_end_screenshot(
                        run_dir,
                        job.event_index,
                        job.end_xy,
                        drag_end,
                        fallback_mon_idx=mon_idx,
                        fallback_mon_offset=mon_offset,
                    )
                )
        else:
            self._discard_drag_end_capture_entry(drag_end)

        # Drag notify waits for window-step; end_uia stays absent (no FindAll).
        if job.kind == "drag":
            with self._lock:
                self._uia_notify_wait[int(job.event_index)] = 1

        self._persist_queued_event(
            _QueuedEvent(
                kind=job.kind,
                cursor_xy=job.cursor_xy,
                end_xy=job.end_xy,
                event_index=job.event_index,
                timestamp_utc=job.timestamp_utc or utc_now_iso(),
                screenshot_path=shot_path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                end_screenshot_path=end_shot_path,
                end_monitor_index=end_mon_idx,
                end_monitor_offset=end_mon_offset,
                button=job.button,
                modifiers=job.modifiers,
                duration_seconds=job.duration_seconds,
                windows_before=pending_windows,
                click_window=click_window,
                end_click_window=job.end_click_window,
                uia_snapshot=uia_snapshot,
                end_uia_snapshot=None,
                element_from_point=(
                    element_from_point if isinstance(element_from_point, dict) else None
                ),
                signals_before=signals_before,
                action_monotonic=job.action_monotonic,
            )
        )
        if job.refresh_pre_type:
            refresh_xy = job.end_xy if job.kind == "drag" and job.end_xy is not None else job.cursor_xy
            self._refresh_pending_pre_type(refresh_xy)

    def _worker_emit_right_gesture(self, job: _DeferredCaptureJob) -> None:
        if job.event_index is None or job.kind is None or job.cursor_xy is None:
            return
        with self._lock:
            run_dir = self._run_dir
            press_seq = job.press_seq
            entry = (
                self._right_press_captures.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            click_window = (
                self._right_press_click_windows.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._right_press_uia.pop(press_seq, None)
            uia_snapshot = None
            element_from_point = (
                self._right_press_efp.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._right_press_efp_idle.pop(press_seq, None)
            signals_before = (
                self._right_press_signals.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if entry is None and press_seq is not None and self._right_press_seq == press_seq:
                entry = (self._pending_right_screenshot, self._pending_right_windows_before)
                click_window = self._pending_right_click_window
                if signals_before is None:
                    signals_before = self._pending_right_signals_before
                self._pending_right_screenshot = None
                self._pending_right_windows_before = None
                self._pending_right_signals_before = None
                self._pending_right_click_window = None
        if run_dir is None:
            self._discard_press_capture_entry(entry)
            return
        pending_shot = entry[0] if entry is not None else None
        pending_windows = entry[1] if entry is not None else None
        if not pending_windows:
            pending_windows = self._start_windows_before()
        if not signals_before:
            signals_before = self._start_signals_before()
        self._log_before_shot_finalize(
            run_dir,
            event_index=job.event_index,
            press_seq=press_seq,
            pending_shot=pending_shot,
            side="right",
        )
        shot_path, mon_idx, mon_offset = _finalize_screenshot(
            run_dir,
            job.event_index,
            job.cursor_xy,
            pending_shot,
        )
        self._persist_queued_event(
            _QueuedEvent(
                kind=job.kind,
                cursor_xy=job.cursor_xy,
                event_index=job.event_index,
                timestamp_utc=job.timestamp_utc or utc_now_iso(),
                screenshot_path=shot_path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                button=job.button or "right",
                modifiers=job.modifiers,
                duration_seconds=job.duration_seconds,
                windows_before=pending_windows,
                click_window=click_window,
                uia_snapshot=uia_snapshot,
                element_from_point=(
                    element_from_point if isinstance(element_from_point, dict) else None
                ),
                signals_before=signals_before,
                action_monotonic=job.action_monotonic,
            )
        )
        if job.refresh_pre_type:
            self._refresh_pending_pre_type(job.cursor_xy)

    def _worker_mouse_pointer_event(self, job: _DeferredCaptureJob) -> None:
        if job.event_index is None or job.kind is None or job.cursor_xy is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        dest = screenshot_path_for_event(run_dir, job.event_index)
        try:
            shot_path, mon_idx, mon_offset = self._pending_screenshot_from_settle_or_capture(
                run_dir,
                int(job.cursor_xy[0]),
                int(job.cursor_xy[1]),
                dest,
                job.settle_frame,
                settle_latch_note=job.settle_latch_note,
                press_seq=job.press_seq,
            )
        except Exception as exc:
            self._log_before_shot(
                run_dir,
                f"event={job.event_index} adopt_exception "
                f"{type(exc).__name__}: {exc} path=live_capture",
            )
            shot_path, mon_idx, mon_offset = self._capture_immediate_screenshot(
                run_dir,
                job.event_index,
                job.cursor_xy,
            )
        efp = self._probe_element_from_point_at(
            job.cursor_xy,
            run_dir=run_dir,
            event_index=job.event_index,
        )
        # Recording no longer attaches FindAll snapshots (EFP + YOLO only).
        self._persist_queued_event(
            _QueuedEvent(
                kind=job.kind,
                cursor_xy=job.cursor_xy,
                event_index=job.event_index,
                timestamp_utc=job.timestamp_utc or utc_now_iso(),
                screenshot_path=shot_path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                button=job.button,
                modifiers=job.modifiers,
                scroll_delta=job.scroll_delta,
                windows_before=job.windows_before or self._start_windows_before(),
                click_window=job.click_window,
                uia_snapshot=None,
                element_from_point=efp if isinstance(efp, dict) else None,
                signals_before=job.signals_before or self._start_signals_before(),
                action_monotonic=job.action_monotonic,
            )
        )
        if job.refresh_pre_type:
            self._refresh_pending_pre_type(job.cursor_xy)
