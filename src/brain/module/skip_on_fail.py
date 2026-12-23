"""Skip-on-fail and continue-only-on-fail step handling."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from time import perf_counter

from src.common.models import (
    ScriptStepVerifyResult,
)
from src.common.run_control import (
    notify_step_progress,
)

from src.brain.module._constants import (
    _FIXED_STEP_GAP_SECONDS,
)
from src.brain.module.step_types import (
    BrainStepResult,
)


class SkipOnFailMixin:
    """Skip-on-fail and continue-only-on-fail step handling."""

    def _brain_result_after_skip_on_fail(
        self,
        *,
        transcript_counter: int,
        script_step_index: int,
        started_iso: str,
        started_at: float,
        reason: str,
    ) -> BrainStepResult:
        """Advance past a failed step when ``skip_on_fail`` is set."""
        finished_iso = datetime.now(timezone.utc).isoformat()
        duration_seconds = round(perf_counter() - started_at, 3)
        verify_result = ScriptStepVerifyResult(
            accomplished=False,
            branch="skip",
            target_step=None,
            clearly_unmet=False,
            reason=f"skip_on_fail: {reason}",
        )
        run_complete = self._apply_verify_branch(verify_result)
        step_goal = self._current_goal()
        step_expected_outcome = self._current_expected_outcome() or None
        attempt_number = self._script_step_attempt_number(
            script_step_index, exclude_transcript=transcript_counter
        )
        max_attempts = int(self.settings.script_max_step_attempts)
        self.manager.log_info(
            f"Script step {script_step_index + 1} skip_on_fail; advancing after failure: "
            f"{reason}"
        )
        self._update_step_metadata(
            transcript_counter,
            script_step_index,
            {
                "started_at_utc": started_iso,
                "finished_at_utc": finished_iso,
                "duration_seconds": duration_seconds,
                "status": "skipped",
                "step_index": script_step_index,
                "goal": step_goal,
                "expected_outcome": step_expected_outcome,
                "attempt_number": attempt_number,
                "max_attempts": max_attempts,
                "verify": self._verify_result_metadata(verify_result),
                "skip_on_fail": True,
            },
        )
        return BrainStepResult(
            reason=verify_result.reason,
            step_finished=True,
            run_complete=run_complete,
            step_index=script_step_index,
        )

    async def _process_continue_only_on_fail_step(
        self,
        *,
        transcript_counter: int,
        script_step_index: int,
        started_iso: str,
        started_at: float,
    ) -> BrainStepResult:
        """Retry the actor while it succeeds; advance when it fails (wait-until-gone)."""
        timeout_s = max(
            0.0, float(self.settings.script_continue_only_on_fail_timeout_seconds)
        )
        deadline = perf_counter() + timeout_s
        gap_s = max(float(_FIXED_STEP_GAP_SECONDS), 1.0)
        attempt = 0
        last_reason = "continue_only_on_fail: target still present"
        notify_step_progress("等待消失")
        self.manager.log_info(
            f"Script step {script_step_index + 1} continue_only_on_fail; "
            f"retrying until actor fails (timeout={timeout_s:.0f}s)"
        )
        while True:
            if timeout_s > 0 and perf_counter() >= deadline:
                finished_iso = datetime.now(timezone.utc).isoformat()
                duration_seconds = round(perf_counter() - started_at, 3)
                reason = (
                    f"Script step {script_step_index + 1} continue_only_on_fail "
                    f"timed out after {timeout_s:.0f}s"
                )
                self.manager.log_info(reason)
                self._update_step_metadata(
                    transcript_counter,
                    script_step_index,
                    {
                        "started_at_utc": started_iso,
                        "finished_at_utc": finished_iso,
                        "duration_seconds": duration_seconds,
                        "status": "failed",
                        "step_index": script_step_index,
                        "goal": self._current_goal(),
                        "expected_outcome": self._current_expected_outcome() or None,
                        "attempt_number": attempt,
                        "max_attempts": 0,
                        "verify": None,
                        "continue_only_on_fail": True,
                        "continue_only_on_fail_timeout_seconds": timeout_s,
                    },
                )
                return BrainStepResult(
                    reason=reason,
                    step_finished=False,
                    step_index=script_step_index,
                )

            attempt += 1
            notify_step_progress("等待消失")
            self._hold_step_retry_reason = None
            step_succeeded = await self.loop()
            # Hold-retry means find/click failed; that is the desired exit.
            hold_retry = self._consume_hold_step_retry()
            if hold_retry is not None:
                step_succeeded = False
                last_reason = hold_retry.reason or last_reason

            if not step_succeeded:
                finished_iso = datetime.now(timezone.utc).isoformat()
                duration_seconds = round(perf_counter() - started_at, 3)
                verify_result = ScriptStepVerifyResult(
                    accomplished=True,
                    branch="advance",
                    target_step=None,
                    clearly_unmet=False,
                    reason=(
                        "continue_only_on_fail: actor failed "
                        f"(target gone) after {attempt} attempt(s)"
                    ),
                )
                run_complete = self._apply_verify_branch(verify_result)
                self.manager.log_info(
                    f"Script step {script_step_index + 1} continue_only_on_fail; "
                    f"advancing after actor failure ({attempt} attempt(s))"
                )
                self._update_step_metadata(
                    transcript_counter,
                    script_step_index,
                    {
                        "started_at_utc": started_iso,
                        "finished_at_utc": finished_iso,
                        "duration_seconds": duration_seconds,
                        "status": "completed",
                        "step_index": script_step_index,
                        "goal": self._current_goal(),
                        "expected_outcome": self._current_expected_outcome() or None,
                        "attempt_number": attempt,
                        "max_attempts": 0,
                        "verify": self._verify_result_metadata(verify_result),
                        "continue_only_on_fail": True,
                    },
                )
                return BrainStepResult(
                    reason=verify_result.reason,
                    step_finished=True,
                    run_complete=run_complete,
                    step_index=script_step_index,
                )

            remaining = deadline - perf_counter() if timeout_s > 0 else None
            self.manager.log_info(
                f"Script step {script_step_index + 1} continue_only_on_fail; "
                f"target still present (attempt {attempt}); waiting {gap_s:.1f}s"
                + (
                    f" ({remaining:.0f}s left)"
                    if remaining is not None
                    else ""
                )
            )
            await asyncio.sleep(gap_s)
