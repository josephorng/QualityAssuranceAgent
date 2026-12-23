"""Pause, resume, retry countdown, stop, and close."""

from __future__ import annotations

from src.common.run_control import (
    pause_run,
    resume_run,
)
from src.common.runs_report_server import (
    stop_runs_report_server,
)


class RunButtonsMixin:
    """Pause, resume, retry countdown, stop, and close."""

    def _on_pause_run(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        pause_run()
        self._set_pause_button_paused()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(True)
        self._freeze_replay_progress_for_pause()
        self._status.configure(text="已暫停（點繼續以恢復）")

    def _on_resume_run(self) -> None:
        self._close_replay_editor()
        self._cancel_replay_rerecord()
        self._cancel_retry_countdown()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        resume_run()
        self._set_run_button_running()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(False)
        self._unfreeze_replay_progress_after_resume()
        self._status.configure(text="執行中…")

    def _hold_retry_pause(self) -> None:
        """Cancel the retry countdown and leave the run paused."""
        self._cancel_retry_countdown()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        self._set_pause_button_paused()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(True)
        self._freeze_replay_progress_for_pause()
        self._status.configure(text="已暫停（點繼續以恢復）")

    def _start_retry_countdown(self) -> None:
        """Pause is already set. Show countdown, then resume unless 繼續 is clicked."""
        from src.common.settings import script_retry_wait_seconds

        self._cancel_retry_countdown()
        self._retry_countdown_left = script_retry_wait_seconds()
        self._set_pause_button_paused()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(True)
            overlay.set_countdown(self._retry_countdown_left)
        self._status.configure(text=f"已暫停（{self._retry_countdown_left} 秒後繼續）")
        self._retry_countdown_after_id = self.after(1000, self._tick_retry_countdown)

    def _tick_retry_countdown(self) -> None:
        self._retry_countdown_after_id = None
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._cancel_retry_countdown()
            return
        self._retry_countdown_left -= 1
        overlay = self._replay_overlay
        if self._retry_countdown_left <= 0:
            if overlay is not None:
                overlay.set_countdown(None)
            self._on_resume_run()
            return
        if overlay is not None:
            overlay.set_countdown(self._retry_countdown_left)
        self._status.configure(text=f"已暫停（{self._retry_countdown_left} 秒後繼續）")
        self._retry_countdown_after_id = self.after(1000, self._tick_retry_countdown)

    def _cancel_retry_countdown(self) -> None:
        after_id = self._retry_countdown_after_id
        was_counting = after_id is not None or self._retry_countdown_left > 0
        self._retry_countdown_after_id = None
        self._retry_countdown_left = 0
        if after_id is not None:
            try:
                self.after_cancel(after_id)
            except Exception:
                pass
        if not was_counting:
            return
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_countdown(None)

    def _on_stop_run(self) -> None:
        from main import request_coordinator_cancel

        self._close_replay_editor()
        self._cancel_retry_countdown()

        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._release_replay_overlay()
            return
        self._user_requested_stop = True
        self._status.configure(text="正在停止…")
        # Unblock a paused wait so cancel can proceed promptly.
        resume_run()
        if self._bridge is not None:
            self._bridge.request_stop()
        if not request_coordinator_cancel():
            self._stop_cancel_remaining = 30
            self.after(50, self._try_coordinator_cancel)

    def _try_coordinator_cancel(self) -> None:
        from main import request_coordinator_cancel

        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        if request_coordinator_cancel():
            return
        self._stop_cancel_remaining -= 1
        if self._stop_cancel_remaining > 0:
            self.after(50, self._try_coordinator_cancel)

    def _on_close(self) -> None:
        if not self._confirm_proceed_with_unsaved_script():
            return
        if not self._confirm_proceed_with_unsaved_smart():
            return
        if self._is_analysis_running():
            self._analysis_cancel_event.set()
        self._destroy_recording_stop_overlay()
        self._destroy_replay_overlay()
        session = self._recording_session
        prefetch = self._vision_prefetch
        hotkey = self._recording_hotkey
        if session is not None and session.is_active():
            self._hide_hub_before_final_capture()
            session.stop()
            if prefetch is not None:
                prefetch.drain_and_stop(timeout=5.0)
        elif self._is_recording_finalizing():
            self._wait_for_recording_finalize()
            if prefetch is not None:
                prefetch.drain_and_stop(timeout=5.0)
        if hotkey is not None:
            hotkey.unregister()
        stop_runs_report_server()
        self._join_report_write_threads()
        self.destroy()
