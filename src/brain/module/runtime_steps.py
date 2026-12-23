"""Runtime (step-by-step) instructions, undo, and pending after-captures."""

from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter

from src.common.run_state import (
    step_artifact_name,
)



class RuntimeStepsMixin:
    """Runtime (step-by-step) instructions, undo, and pending after-captures."""

    async def _flush_pending_after_capture(self) -> None:
        """Capture a dedicated after-screenshot when no next-step before will seal it."""
        if not getattr(self, "_pending_after_capture", False):
            return
        self._pending_after_capture = False
        hand = getattr(self, "_hand", None)
        if hand is None:
            return
        try:
            await hand.capture_after_for_last_action()
        except Exception as exc:
            self.manager.log_error(
                f"Failed to capture deferred after-action screenshot: {exc}"
            )

    async def _seal_pending_after_with_before(
        self,
        before_screenshot: str | None,
    ) -> None:
        """Reuse this step's before shot as the previous last-tool after frame."""
        if not getattr(self, "_pending_after_capture", False):
            return
        self._pending_after_capture = False
        hand = getattr(self, "_hand", None)
        if hand is None or not before_screenshot:
            return
        try:
            await hand.assign_after_for_last_action(before_screenshot)
        except Exception as exc:
            self.manager.log_error(
                f"Failed to assign next-before as previous after-screenshot: {exc}"
            )

    def _mark_pending_after_capture(self) -> None:
        self._pending_after_capture = True

    def prepare_runtime_step(self, command: str) -> None:
        """Set a single script line for the next `process_step()` (runtime command mode)."""
        cleaned = command.strip()
        if not cleaned:
            raise ValueError("runtime step command must be non-empty")
        self.script_lines = [cleaned]
        self.script_expected_outcomes = [None]
        self.script_baseline_after_paths = [None]
        self.script_window_verifies = [{}]
        self._script_step_index = 0

    async def execute_instruction(self, instruction: str) -> bool:
        """
        Run the existing multi-tool decide/act loop against one bounded instruction.

        Used by smart mode as the Act step. Preserves surrounding script state and
        advances the step transcript counter after the actor finishes.
        """
        cleaned = instruction.strip()
        if not cleaned:
            raise ValueError("instruction must be non-empty")

        saved_lines = list(self.script_lines)
        saved_outcomes = list(self.script_expected_outcomes)
        saved_baselines = list(self.script_baseline_after_paths)
        saved_verifies = list(getattr(self, "script_window_verifies", []))
        saved_index = self._script_step_index
        transcript_counter = self._step_transcript_counter
        script_step_index = 0
        self.script_lines = [cleaned]
        self.script_expected_outcomes = [None]
        self.script_baseline_after_paths = [None]
        self.script_window_verifies = [{}]
        self._script_step_index = 0
        self.manager.set_step_log_context(transcript_counter, script_step_index)
        started_iso = datetime.now(timezone.utc).isoformat()
        started_at = perf_counter()
        try:
            step_succeeded = await self.loop()
            finished_iso = datetime.now(timezone.utc).isoformat()
            duration_seconds = round(perf_counter() - started_at, 3)
            self._update_step_metadata(
                transcript_counter,
                script_step_index,
                {
                    "started_at_utc": started_iso,
                    "finished_at_utc": finished_iso,
                    "duration_seconds": duration_seconds,
                    "status": "completed" if step_succeeded else "failed",
                    "step_index": script_step_index,
                    "goal": cleaned,
                },
            )
            self._step_transcript_counter += 1
            return step_succeeded
        finally:
            self.script_lines = saved_lines
            self.script_expected_outcomes = saved_outcomes
            self.script_baseline_after_paths = saved_baselines
            self.script_window_verifies = saved_verifies
            self._script_step_index = saved_index
            self.manager.clear_step_log_context()

    def undo_last_runtime_step(self) -> bool:
        """Remove the last completed step transcript and rewind the step counter."""
        if self._step_transcript_counter <= 0:
            return False
        tc = self._step_transcript_counter - 1
        si = 0
        steps_dir = self.manager.require_paths().root / "steps"
        for ext in (".json", ".log"):
            path = steps_dir / step_artifact_name(tc, si, suffix=ext)
            if path.exists():
                path.unlink()
        self._step_transcript_counter = tc
        self._script_step_index = 0
        return True

    def _current_goal(self) -> str:
        """Return the goal text for `_script_step_index`, or the last line if the index is past the end."""
        if not self.script_lines:
            raise RuntimeError("No script steps found")
        if self._script_step_index >= len(self.script_lines):
            return self.script_lines[-1]
        return self.script_lines[self._script_step_index]

    @staticmethod
    def _primary_decision_screenshot(image_paths: list[str]) -> str | None:
        if not image_paths:
            return None
        return image_paths[0]

    async def _flush_eye_pending_saves(self) -> None:
        """Await background eye PNG encodes so transcript paths exist on disk."""
        import inspect

        eye = getattr(self, "_eye", None)
        if eye is None:
            return
        flush = getattr(eye, "flush_pending_saves", None)
        if not callable(flush):
            return
        result = flush()
        if inspect.isawaitable(result):
            await result
