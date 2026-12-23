"""Deferred window verify after the overlay countdown."""

from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Any

from src.common.models import (
    ScriptStepVerifyResult,
)
from src.common.run_control import (
    notify_step_progress,
)
from src.common.runtime_context import (
    skip_verification_enabled,
)
from src.recorder.window_snapshot import (
    WindowInfo,
    window_verify_has_assertions,
)

from src.brain.module.helpers import (
    _reason_is_scroll_miss,
    _reason_is_combo_value_miss,
    _reason_is_expand_state_miss,
)
from src.brain.module.step_types import (
    BrainStepResult,
    DeferredWindowVerify,
)


class DeferredVerifyMixin:
    """Deferred window verify after the overlay countdown."""

    @staticmethod
    def _auto_advance_verify_result(
        *,
        window_verify_passed: bool = False,
    ) -> ScriptStepVerifyResult:
        if window_verify_passed:
            reason = (
                "Actor completed the step with all tools ok; window verify passed."
            )
        else:
            reason = (
                "Actor completed the step with all tools ok; "
                "no window verify required."
            )
        return ScriptStepVerifyResult(
            accomplished=True,
            branch="advance",
            target_step=None,
            reason=reason,
        )

    def _clear_deferred_window_verify(self) -> None:
        self._deferred_window_verify = None

    def _stash_deferred_window_verify(
        self,
        *,
        script_step_index: int,
        windows_before: list[WindowInfo] | None,
        recorded: dict[str, Any],
    ) -> None:
        """Remember a tools-ok verify miss for a one-shot check after the overlay wait."""
        if not window_verify_has_assertions(recorded):
            self._clear_deferred_window_verify()
            return
        press = self._replay_press_point_window
        self._deferred_window_verify = DeferredWindowVerify(
            script_step_index=script_step_index,
            windows_before=(
                list(windows_before) if windows_before is not None else None
            ),
            recorded=dict(recorded),
            replay_press_point_window=dict(press) if isinstance(press, dict) else None,
            step_close_windows_ok=bool(self._step_close_windows_ok),
        )

    def _take_deferred_window_verify(
        self, script_step_index: int
    ) -> DeferredWindowVerify | None:
        """Consume a matching deferred payload, if any."""
        pending = getattr(self, "_deferred_window_verify", None)
        if pending is None:
            return None
        if pending.script_step_index != script_step_index:
            return None
        self._deferred_window_verify = None
        if not window_verify_has_assertions(pending.recorded):
            return None
        return pending

    async def _try_deferred_window_verify_after_countdown(
        self,
        *,
        transcript_counter: int,
        script_step_index: int,
        started_iso: str,
        started_at: float,
    ) -> BrainStepResult | None:
        """Re-verify once after overlay pause. ``None`` falls through to a full retry."""
        if skip_verification_enabled():
            # Drop a pending check for this step; skip mode does not re-verify.
            self._take_deferred_window_verify(script_step_index)
            return None
        deferred = self._take_deferred_window_verify(script_step_index)
        if deferred is None:
            return None
        self._replay_press_point_window = deferred.replay_press_point_window
        self._step_close_windows_ok = deferred.step_close_windows_ok
        notify_step_progress("驗證中")
        miss, _windows_after = await self._window_verify_observation(
            deferred.windows_before,
            deferred.recorded,
            log_result=True,
        )
        if miss is not None and _reason_is_scroll_miss(miss.reason):
            # Mouse already ran; one UIA SetScrollPercent/SetValue before a
            # full cached-tool re-drag.
            set_ok = await self._retry_set_recorded_scroll(deferred.recorded)
            self.manager.log_info(
                f"Script step {script_step_index + 1} deferred scroll UIA set "
                f"{'ok' if set_ok else 'failed'}; re-checking verify"
            )
            miss, _windows_after = await self._window_verify_observation(
                deferred.windows_before,
                deferred.recorded,
                log_result=True,
            )
        if miss is not None and _reason_is_combo_value_miss(miss.reason):
            set_ok = await self._retry_set_recorded_combo(deferred.recorded)
            self.manager.log_info(
                f"Script step {script_step_index + 1} deferred combo UIA set "
                f"{'ok' if set_ok else 'failed'}; re-checking verify"
            )
            miss, _windows_after = await self._window_verify_observation(
                deferred.windows_before,
                deferred.recorded,
                log_result=True,
            )
        if miss is not None and _reason_is_expand_state_miss(miss.reason):
            set_ok = await self._retry_set_recorded_expand(deferred.recorded)
            self.manager.log_info(
                f"Script step {script_step_index + 1} deferred expand_state UIA set "
                f"{'ok' if set_ok else 'failed'}; re-checking verify"
            )
            miss, _windows_after = await self._window_verify_observation(
                deferred.windows_before,
                deferred.recorded,
                log_result=True,
            )
        if miss is not None:
            self.manager.log_info(
                f"Script step {script_step_index + 1} deferred verify still unmet "
                f"after overlay wait; retrying full step. {miss.reason}"
            )
            return None
        self.manager.log_info(
            f"Script step {script_step_index + 1} deferred verify passed after "
            "overlay wait; advancing without re-running tools"
        )
        verify_result = self._auto_advance_verify_result(window_verify_passed=True)
        finished_iso = datetime.now(timezone.utc).isoformat()
        duration_seconds = round(perf_counter() - started_at, 3)
        self._step_transcript_counter += 1
        step_goal = self._current_goal()
        step_expected_outcome = self._current_expected_outcome() or None
        attempt_number = self._script_step_attempt_number(
            script_step_index, exclude_transcript=transcript_counter
        )
        max_attempts = int(self.settings.script_max_step_attempts)
        verify_meta = self._verify_result_metadata(
            verify_result,
            baseline_after_path=self._current_baseline_after_path(),
        )
        run_complete = self._apply_verify_branch(verify_result)
        self._clear_deferred_window_verify()
        self._update_step_metadata(
            transcript_counter,
            script_step_index,
            {
                "started_at_utc": started_iso,
                "finished_at_utc": finished_iso,
                "duration_seconds": duration_seconds,
                "status": "completed",
                "step_index": script_step_index,
                "goal": step_goal,
                "expected_outcome": step_expected_outcome,
                "attempt_number": attempt_number,
                "max_attempts": max_attempts,
                "verify": verify_meta,
                "deferred_verify_after_countdown": True,
            },
        )
        return BrainStepResult(
            reason=f"Verify: {verify_result.reason}",
            step_finished=True,
            run_complete=run_complete,
            step_index=script_step_index,
        )
