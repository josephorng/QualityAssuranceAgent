"""Replay step tracking, progress, and the replay control overlay."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from src.common.io_utils import read_json
from src.common.run_control import (
    active_step_event_index,
    active_step_index,
    active_step_instruction,
    is_paused,
    request_step_jump,
    set_pointer_target_callback,
    set_step_progress_callback,
    set_step_targets_callback,
    set_step_vision_path_callback,
    step_progress_phase,
    step_targets,
    step_vision_path,
    take_pending_step_jump,
    step_error,
)
from src.common.script_helper import (
    collect_recording_instructions,
    parse_executable_lines_from_text,
    recording_run_dir,
)
# Heavy recorder stack (uia_probe / mss / pynput / vision) is imported lazily in
# ``_ensure_recorder_imports`` so hub window + splash dismiss are not blocked by it.
if TYPE_CHECKING:
    from src.recorder.stop_overlay import (
        ReplayControlOverlay,
    )
from src.hub import recorder_stack


class ReplayOverlayMixin:
    """Replay step tracking, progress, and the replay control overlay."""

    def _remember_replay_steps(self, raw: str, recording_dir: Path | None) -> None:
        """Cache step text for the overlay and enable edit only for a recording."""
        if recording_dir is not None:
            instructions, _outcomes = collect_recording_instructions(recording_dir)
            self._replay_step_instructions = instructions
        else:
            self._replay_step_instructions = parse_executable_lines_from_text(raw)
        self._active_recording_dir = recording_dir
        self._replay_event_indices = []
        self._replay_nav_held = False
        self._replay_step_errors = {}
        self._replay_hold_for_error = False
        take_pending_step_jump()
        self._replay_nav_index = 0 if self._replay_step_instructions else None
        self._replay_run_index = 0
        self._pending_replay_delete = None
        overlay = self._replay_overlay
        if overlay is None:
            return
        overlay.set_edit_enabled(recording_dir is not None)
        self._apply_active_step_to_overlay(overlay)

    def _replay_display_index(self) -> int | None:
        if self._replay_nav_index is not None:
            return self._replay_nav_index
        active = active_step_index()
        if active is not None:
            return active
        if self._replay_step_instructions:
            return 0
        return None

    def _show_replay_step(self, index: int | None) -> None:
        overlay = self._replay_overlay
        if overlay is None:
            return
        total = len(self._replay_step_instructions)
        snippet = ""
        if index is not None and 0 <= index < total:
            snippet = self._replay_step_instructions[index]
        error = self._replay_step_errors.get(index, "") if index is not None else ""
        overlay.set_step(index, snippet, total, error=error)

    def _apply_active_step_to_overlay(self, overlay: ReplayControlOverlay) -> None:
        del overlay
        self._show_replay_step(self._replay_display_index())

    def _on_replay_step_delta(self, delta: int) -> None:
        """Pause and queue a jump to an earlier or later step."""
        total = len(self._replay_step_instructions)
        if total <= 0:
            return
        current = self._replay_display_index()
        if current is None:
            current = 0
        target = max(0, min(total - 1, current + delta))
        if target == current and (
            (delta < 0 and current == 0) or (delta > 0 and current >= total - 1)
        ):
            return
        self._replay_nav_held = True
        self._replay_nav_index = target
        self._replay_run_index = target
        request_step_jump(target)
        self._on_pause_run()
        self._show_replay_step(target)

    def _on_script_steps_from_worker(
        self,
        lines: list[str],
        event_indices: list[int | None],
    ) -> None:
        """Keep the overlay step list aligned with the run, including recording edits."""

        def apply() -> None:
            if self._replay_hold_for_error:
                return
            self._replay_step_instructions = list(lines)
            self._replay_event_indices = list(event_indices)
            if self._replay_nav_index is not None and lines:
                self._replay_nav_index = min(self._replay_nav_index, len(lines) - 1)
            elif self._replay_nav_index is None and lines:
                active = active_step_index()
                self._replay_nav_index = active if active is not None else 0
            if self._replay_nav_held:
                self._show_replay_step(self._replay_nav_index)
                return
            self._show_replay_step(self._replay_display_index())

        try:
            self.after(0, apply)
        except Exception:
            return

    def _on_active_step_from_worker(self, step_index: int | None) -> None:
        """Refresh the replay overlay label from the coordinator thread."""
        instruction = active_step_instruction()
        event_index = active_step_event_index()
        phase = step_progress_phase()

        def apply() -> None:
            if self._replay_hold_for_error:
                return
            self._active_replay_event_index = event_index
            if step_index is not None and not step_error(step_index):
                self._replay_step_errors.pop(step_index, None)
            if step_index is not None and isinstance(instruction, str) and instruction:
                while len(self._replay_step_instructions) <= step_index:
                    self._replay_step_instructions.append("")
                self._replay_step_instructions[step_index] = instruction
            if self._replay_nav_held and step_index != self._replay_nav_index:
                return
            self._replay_nav_held = False
            if step_index is not None:
                self._replay_nav_index = step_index
            self._show_replay_step(self._replay_display_index())
            self._on_replay_active_step_progress(step_index, phase=phase)

        try:
            self.after(0, apply)
        except Exception:
            return

    @staticmethod
    def _format_replay_elapsed(elapsed_seconds: float) -> str:
        total = max(0, int(elapsed_seconds))
        minutes, seconds = divmod(total, 60)
        hours, minutes = divmod(minutes, 60)
        if hours > 0:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _replay_badge_step_text(self, step_index: int | None = None) -> str:
        index = step_index if step_index is not None else self._replay_progress_step_index
        total = len(self._replay_step_instructions)
        if index is None:
            return "重播中"
        if total > 0:
            return f"重播中 · 步驟 {index + 1}/{total}"
        return f"重播中 · 步驟 {index + 1}"

    def _replay_elapsed_seconds(self) -> float:
        elapsed = max(0.0, float(self._replay_elapsed_base_s))
        started = self._replay_elapsed_segment_started_at
        if started is not None:
            elapsed += max(0.0, time.monotonic() - started)
        return elapsed

    def _refresh_replay_monitor_progress(self) -> None:
        frames = self._replay_monitor_frames
        if frames is None:
            return
        phase = self._replay_progress_phase
        path = self._replay_progress_path
        elapsed_text = ""
        if self._replay_progress_step_index is not None or phase or path or self._replay_elapsed_segment_started_at is not None or self._replay_elapsed_base_s > 0:
            elapsed_text = self._format_replay_elapsed(self._replay_elapsed_seconds())
        frames.set_progress(
            step_text=self._replay_badge_step_text(),
            path_text=path,
            efp_target=self._replay_progress_efp_target,
            yolo_ocr_target=self._replay_progress_yolo_ocr_target,
            phase=phase,
            elapsed_text=elapsed_text,
        )

    def _stop_replay_elapsed_timer(self, *, clear_badge: bool = False) -> None:
        after_id = self._replay_elapsed_after_id
        self._replay_elapsed_after_id = None
        if after_id is not None:
            try:
                self.after_cancel(after_id)
            except Exception:
                pass
        self._replay_elapsed_segment_started_at = None
        self._replay_elapsed_base_s = 0.0
        self._replay_progress_phase = ""
        self._replay_progress_phase_before_pause = ""
        self._replay_progress_path = ""
        self._replay_progress_efp_target = ""
        self._replay_progress_yolo_ocr_target = ""
        self._replay_progress_step_index = None
        if clear_badge:
            frames = self._replay_monitor_frames
            if frames is not None:
                frames.clear_progress()

    def _schedule_replay_elapsed_tick(self) -> None:
        if self._replay_elapsed_after_id is not None:
            return
        if self._replay_monitor_frames is None:
            return
        self._replay_elapsed_after_id = self.after(1000, self._tick_replay_elapsed)

    def _tick_replay_elapsed(self) -> None:
        self._replay_elapsed_after_id = None
        if self._replay_monitor_frames is None:
            return
        if self._replay_progress_step_index is None and not self._replay_progress_phase:
            return
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _start_replay_step_elapsed(self, step_index: int, *, phase: str = "") -> None:
        self._replay_progress_step_index = step_index
        self._replay_elapsed_base_s = 0.0
        self._replay_elapsed_segment_started_at = None if is_paused() else time.monotonic()
        self._replay_progress_path = ""
        self._replay_progress_efp_target = ""
        self._replay_progress_yolo_ocr_target = ""
        cleaned = str(phase or "").strip()
        if is_paused():
            self._replay_progress_phase_before_pause = cleaned or "執行中"
            self._replay_progress_phase = "暫停"
        else:
            self._replay_progress_phase = cleaned or "執行中"
            self._replay_progress_phase_before_pause = self._replay_progress_phase
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_replay_active_step_progress(
        self,
        step_index: int | None,
        *,
        phase: str = "",
    ) -> None:
        if step_index is None:
            self._stop_replay_elapsed_timer(clear_badge=True)
            return
        if self._replay_progress_step_index != step_index:
            self._start_replay_step_elapsed(step_index, phase=phase)
            return
        cleaned = str(phase or "").strip()
        if cleaned:
            self._set_replay_progress_phase(cleaned)
        else:
            self._refresh_replay_monitor_progress()

    def _set_replay_progress_phase(self, phase: str) -> None:
        cleaned = str(phase or "").strip()
        if is_paused():
            if cleaned and cleaned != "暫停":
                self._replay_progress_phase_before_pause = cleaned
            self._replay_progress_phase = "暫停"
        else:
            self._replay_progress_phase = cleaned or self._replay_progress_phase or "執行中"
            if cleaned:
                self._replay_progress_phase_before_pause = cleaned
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_step_progress_from_worker(self, phase: str) -> None:
        """Update the「重播中」badge phase from a worker/tool thread."""

        def apply() -> None:
            self._set_replay_progress_phase(phase)

        try:
            self.after(0, apply)
        except Exception:
            return

    def _set_replay_progress_path(self, path: str) -> None:
        self._replay_progress_path = str(path or "").strip()
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_step_vision_path_from_worker(self, path: str) -> None:
        """Update the「重播中」badge resolve path from a worker/tool thread."""

        def apply() -> None:
            self._set_replay_progress_path(path)

        try:
            self.after(0, apply)
        except Exception:
            return

    def _set_replay_progress_targets(
        self, efp_target: str, yolo_ocr_target: str
    ) -> None:
        self._replay_progress_efp_target = str(efp_target or "").strip()
        self._replay_progress_yolo_ocr_target = str(yolo_ocr_target or "").strip()
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_pointer_target_from_worker(self, x: int, y: int) -> None:
        """Move replay overlays off ``(x, y)`` before the worker clicks there."""
        applied = threading.Event()

        def apply() -> None:
            try:
                overlay = self._replay_overlay
                if overlay is not None:
                    overlay.avoid_pointer(int(x), int(y))
                frames = self._replay_monitor_frames
                if frames is not None:
                    frames.avoid_pointer(int(x), int(y))
            finally:
                applied.set()

        if threading.current_thread() is threading.main_thread():
            apply()
            return
        try:
            self.after(0, apply)
        except Exception:
            return
        applied.wait(timeout=0.25)

    def _on_step_targets_from_worker(
        self, efp_target: str, yolo_ocr_target: str
    ) -> None:
        """Update the「重播中」badge EFP & YOLO+OCR targets from a worker/tool thread."""

        def apply() -> None:
            self._set_replay_progress_targets(efp_target, yolo_ocr_target)

        try:
            self.after(0, apply)
        except Exception:
            return

    def _freeze_replay_progress_for_pause(self) -> None:
        started = self._replay_elapsed_segment_started_at
        if started is not None:
            self._replay_elapsed_base_s += max(0.0, time.monotonic() - started)
            self._replay_elapsed_segment_started_at = None
        if self._replay_progress_phase and self._replay_progress_phase != "暫停":
            self._replay_progress_phase_before_pause = self._replay_progress_phase
        if self._replay_progress_step_index is not None or self._replay_progress_phase:
            self._replay_progress_phase = "暫停"
            self._refresh_replay_monitor_progress()

    def _unfreeze_replay_progress_after_resume(self) -> None:
        if self._replay_progress_step_index is None and not self._replay_progress_phase:
            return
        restored = self._replay_progress_phase_before_pause.strip() or "執行中"
        self._replay_progress_phase = restored
        if self._replay_elapsed_segment_started_at is None:
            self._replay_elapsed_segment_started_at = time.monotonic()
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _sync_replay_steps_from_worker(self, raw: str, script_path: Path) -> None:
        """Publish the queue item's steps on the Tk thread before that script starts."""
        recording_dir = recording_run_dir(script_path)
        applied = threading.Event()

        def apply() -> None:
            try:
                self._remember_replay_steps(raw, recording_dir)
            finally:
                applied.set()

        try:
            self.after(0, apply)
        except Exception:
            self._remember_replay_steps(raw, recording_dir)
            return
        applied.wait(timeout=5.0)

    def _show_replay_overlay(self) -> None:
        self._destroy_replay_overlay()
        overlay = recorder_stack.ReplayControlOverlay(
            self,
            on_pause=self._on_pause_run,
            on_resume=self._on_resume_run,
            on_hold_pause=self._hold_retry_pause,
            on_stop=self._on_stop_run,
            on_edit=self._on_edit_replay_step,
            on_delete=self._on_delete_replay_step,
            on_rerecord=self._on_rerecord_replay_step,
            on_insert_rerecord=self._on_insert_rerecord_replay_step,
            on_cancel_rerecord=self._cancel_replay_rerecord,
            on_finish_rerecord=self._on_finish_replay_rerecord,
            on_save_edit=self._on_save_replay_step_edit,
            on_open_report=self._on_open_replay_step_report,
            on_previous=lambda: self._on_replay_step_delta(-1),
            on_next=lambda: self._on_replay_step_delta(1),
            edit_enabled=self._active_recording_dir is not None,
        )
        self._replay_overlay = overlay
        self._apply_active_step_to_overlay(overlay)
        self._replay_monitor_frames = recorder_stack.ReplayMonitorFrameOverlay(
            self,
            monitor_indices=self._selected_monitor_indices(),
        )
        set_pointer_target_callback(self._on_pointer_target_from_worker)
        set_step_progress_callback(self._on_step_progress_from_worker)
        set_step_vision_path_callback(self._on_step_vision_path_from_worker)
        set_step_targets_callback(self._on_step_targets_from_worker)
        existing_phase = step_progress_phase()
        existing_path = step_vision_path()
        existing_efp, existing_yolo = step_targets()
        if existing_path:
            self._replay_progress_path = existing_path
        if existing_efp or existing_yolo:
            self._replay_progress_efp_target = existing_efp
            self._replay_progress_yolo_ocr_target = existing_yolo
        active = active_step_index()
        if active is not None:
            self._on_replay_active_step_progress(active, phase=existing_phase)
            if existing_path:
                self._set_replay_progress_path(existing_path)
            if existing_efp or existing_yolo:
                self._set_replay_progress_targets(existing_efp, existing_yolo)

    def _destroy_replay_monitor_frames(self) -> None:
        self._stop_replay_elapsed_timer(clear_badge=False)
        frames = self._replay_monitor_frames
        self._replay_monitor_frames = None
        if frames is not None:
            frames.destroy()

    def _destroy_replay_overlay(self) -> None:
        set_pointer_target_callback(None)
        set_step_progress_callback(None)
        set_step_vision_path_callback(None)
        set_step_targets_callback(None)
        self._destroy_replay_monitor_frames()
        self._cancel_retry_countdown()
        self._cancel_replay_rerecord()
        overlay = self._replay_overlay
        self._replay_overlay = None
        if overlay is not None:
            overlay.destroy()

    def _release_replay_overlay(self) -> None:
        """Drop the replay overlay and the step text it was showing."""
        worker = self._worker_thread
        if worker is None or not worker.is_alive():
            self._commit_pending_replay_delete(keep_in_session=True)
        self._replay_hold_for_error = False
        self._active_recording_dir = None
        self._replay_step_instructions = []
        self._replay_event_indices = []
        self._replay_nav_index = None
        self._replay_nav_held = False
        self._replay_step_errors = {}
        self._active_replay_event_index = None
        self._destroy_replay_overlay()

    def _close_replay_editor(self) -> None:
        overlay = self._replay_overlay
        if overlay is not None and overlay.is_editing():
            overlay.end_edit()

    def _cancel_replay_rerecord(self) -> None:
        """Disarm mid-replay re-record without writing."""
        if self._step_rerecord.is_active():
            self._step_rerecord.cancel()
        overlay = self._replay_overlay
        if overlay is not None and overlay.is_rerecording():
            overlay.end_rerecord()
        self._destroy_recording_uia_status_overlay()

    def _current_replay_event_kind(self) -> str | None:
        recording_dir = self._active_recording_dir
        event_index = self._current_replay_event_index()
        if recording_dir is None or event_index is None:
            return None
        payload = read_json(
            Path(recording_dir) / "events" / f"event_{event_index:03d}.json",
            None,
        )
        if not isinstance(payload, dict):
            return None
        kind = payload.get("kind")
        return kind if isinstance(kind, str) else None

    def _on_rerecord_replay_step(self) -> None:
        """Pause and arm multi-action capture that replaces the current event."""
        self._begin_replay_gesture_capture(mode="replace")

    def _on_insert_rerecord_replay_step(self) -> None:
        """Pause and arm multi-action capture that inserts after the current event."""
        self._begin_replay_gesture_capture(mode="insert_after")
