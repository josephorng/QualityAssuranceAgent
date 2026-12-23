"""Run one script step end to end."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from time import perf_counter

from src.common.models import (
    ScriptStepVerifyResult,
)
from src.common.run_control import (
    notify_active_step,
    notify_step_progress,
    publish_script_steps,
)
from src.common.runtime_context import (
    skip_verification_enabled,
)
from src.recorder.verify_signals import (
    predicate_has_ready_assertions,
    split_window_verify_ready,
)
from src.recorder.window_snapshot import (
    WindowInfo,
    window_verify_has_assertions,
)

from src.brain.module._constants import (
    _FIXED_STEP_GAP_SECONDS,
)
from src.brain.module.helpers import (
    _scroll_host_rescue_eligible,
)
from src.brain.module.step_types import (
    BrainStepResult,
)


class ProcessStepMixin:
    """Run one script step end to end."""

    async def process_step(self) -> BrainStepResult:
        """Run one script step: tool loop, then window/signal verification and branching.

        Happy path: no recorded window/signal assert and actor success (all tools ok)
        auto-advances without a screenshot or verifier LLM. Any recording
        ``settle_after`` sleeps on this step when window-verify does not own settle.
        A recorded window diff polls continuously after actions (early-exit on match;
        fail only at 2.0x of settle, or 1.0x when settle is under 2s; ``appeared`` /
        ``disappeared`` / signal asserts floor settle so small recording gaps still
        poll). When ``close_windows`` succeeded and a disappeared window is still
        present, that wait re-closes the matching window until the check passes
        or ``max(deadline, 10s)``. A miss retries with ``clearly_unmet``.

        Report after-frames match recording: the next step's before shot seals this
        step's last-tool after. The final step (or a failed stop) captures a
        dedicated after instead.

        Screenshot/LLM vision verification is not used. Actor failure without a
        window miss fails the step with no image-based recovery. Single-script and
        queue runs can skip every check (``CUA_SKIP_VERIFICATION``): a successful
        actor advances, and a failed actor stops the step. Branch ``smart`` (if
        produced) still runs bounded nested Plan→Act→Verify recovery. Verify
        ``branch=abort`` stops the scripted run (``step_finished=False``).
        Sets ``run_complete`` when the script is exhausted.
        """
        # await self._validate_tool_functions_match_mcp()

        transcript_counter = self._step_transcript_counter
        script_step_index = self._script_step_index
        self.manager.set_step_log_context(transcript_counter, script_step_index)
        event_ids = self._script_event_indices
        event_index = (
            event_ids[script_step_index]
            if 0 <= script_step_index < len(event_ids)
            and isinstance(event_ids[script_step_index], int)
            else None
        )
        instruction = (
            self.script_lines[script_step_index]
            if 0 <= script_step_index < len(self.script_lines)
            else None
        )
        notify_active_step(
            script_step_index,
            instruction=instruction,
            event_index=event_index,
        )
        notify_step_progress("執行中")
        started_iso = datetime.now(timezone.utc).isoformat()
        started_at = perf_counter()
        # Attribute rare dirty reloads to this step's duration (not the inter-step gap).
        self.reload_pending_recording_steps()
        publish_script_steps(list(self.script_lines), list(self._script_event_indices))
        if self._script_step_index >= len(self.script_lines):
            return BrainStepResult(
                reason="All script steps complete",
                step_finished=True,
                run_complete=True,
            )

        # When True, leave last-tool after pending for the next step's before shot.
        # Otherwise finally captures a dedicated after (last step / failure).
        defer_after_capture = False
        skip_on_fail = False
        try:
            deferred_result = await self._try_deferred_window_verify_after_countdown(
                transcript_counter=transcript_counter,
                script_step_index=script_step_index,
                started_iso=started_iso,
                started_at=started_at,
            )
            if deferred_result is not None:
                defer_after_capture = not deferred_result.run_complete
                return deferred_result

            skip_on_fail, continue_only_on_fail = self._current_step_fail_policy()
            if continue_only_on_fail:
                result = await self._process_continue_only_on_fail_step(
                    transcript_counter=transcript_counter,
                    script_step_index=script_step_index,
                    started_iso=started_iso,
                    started_at=started_at,
                )
                self._step_transcript_counter += 1
                defer_after_capture = bool(
                    result.step_finished and not result.run_complete
                )
                return result

            self._replay_press_point_window = None
            self._step_close_windows_ok = False
            self._step_skipped_following_actions = False
            skip_verification = skip_verification_enabled()
            window_verify_full = (
                {} if skip_verification else self._current_window_verify()
            )
            ready_verify, window_verify = split_window_verify_ready(window_verify_full)
            ready_miss: ScriptStepVerifyResult | None = None
            if (
                not skip_verification
                and predicate_has_ready_assertions({"ready": ready_verify})
            ):
                notify_step_progress("驗證中")
                ready_miss = await self._poll_ready_verify(
                    ready_verify,
                    script_step_index=script_step_index,
                )

            windows_before: list[WindowInfo] | None = None
            step_succeeded = False
            run_window_verify = False
            if ready_miss is not None:
                # Do not type when readiness fails; no deferred post-verify.
                self._clear_deferred_window_verify()
                verify_result = ready_miss
                # Treat as verify_failed (not actor failed): tools never ran.
                step_succeeded = True
            else:
                if window_verify_has_assertions(window_verify):
                    windows_before = await self._snapshot_top_level_windows()

                notify_step_progress("執行中")
                step_succeeded = await self.loop()
                # Window verify polls continuously when present (floors only).
                # Otherwise sleep a fixed short gap before finished_at is stamped.
                run_window_verify = (
                    step_succeeded
                    and not getattr(self, "_step_skipped_following_actions", False)
                    and window_verify_has_assertions(window_verify)
                )
                window_poll_settle = (
                    self._window_verify_poll_settle(None, window_verify)
                    if run_window_verify
                    else None
                )
                window_miss: ScriptStepVerifyResult | None = None
                if run_window_verify:
                    notify_step_progress("驗證中")
                    if window_poll_settle is not None:
                        window_miss = await self._poll_window_verify(
                            windows_before,
                            window_verify,
                            settle_after=window_poll_settle,
                            script_step_index=script_step_index,
                        )
                    else:
                        window_miss = await self._window_verify_miss(
                            windows_before, window_verify
                        )
                elif step_succeeded:
                    gap = float(_FIXED_STEP_GAP_SECONDS)
                    if gap > 0:
                        self.manager.log_info(
                            f"Fixed step gap: waiting {gap:.3f}s"
                        )
                        await asyncio.sleep(gap)
                if window_miss is not None:
                    verify_result = window_miss
                    # Tools already ran; after overlay countdown, re-verify before
                    # re-acting. Stash post-act asserts only (ready is pre-act).
                    self._stash_deferred_window_verify(
                        script_step_index=script_step_index,
                        windows_before=windows_before,
                        recorded=window_verify,
                    )
                elif step_succeeded:
                    self._clear_deferred_window_verify()
                    if skip_verification:
                        self.manager.log_info(
                            f"Script step {script_step_index + 1} skipping verification"
                        )
                        verify_result = ScriptStepVerifyResult(
                            accomplished=True,
                            branch="advance",
                            target_step=None,
                            reason="Verification skipped for this queue run.",
                        )
                    else:
                        if run_window_verify:
                            self.manager.log_info(
                                f"Script step {script_step_index + 1} auto-advancing "
                                "(actor tools succeeded; window verify passed)"
                            )
                        else:
                            self.manager.log_info(
                                f"Script step {script_step_index + 1} auto-advancing "
                                "(actor tools succeeded; no window verify required)"
                            )
                        verify_result = self._auto_advance_verify_result(
                            window_verify_passed=run_window_verify
                        )
                else:
                    # Actor failure: hold for overlay retry unless skip_on_fail advances.
                    self._clear_deferred_window_verify()
                    hold_retry = self._consume_hold_step_retry()
                    rescued: ScriptStepVerifyResult | None = None
                    if _scroll_host_rescue_eligible(window_verify):
                        rescued = await self._rescue_failed_actor_by_scroll_host(
                            windows_before,
                            window_verify,
                            script_step_index=script_step_index,
                        )
                    if rescued is not None:
                        verify_result = rescued
                    elif skip_on_fail:
                        if hold_retry is not None:
                            self.manager.log_info(
                                f"Script step {script_step_index + 1} move_mouse failed; "
                                "skip_on_fail advances without overlay retry"
                            )
                        else:
                            self.manager.log_info(
                                f"Script step {script_step_index + 1} actor failed; "
                                "skip_on_fail advances without overlay retry"
                            )
                        verify_result = None
                    elif hold_retry is not None:
                        self.manager.log_info(
                            f"Script step {script_step_index + 1} move_mouse failed; "
                            "holding step for overlay retry"
                        )
                        verify_result = hold_retry
                    else:
                        if skip_verification:
                            self.manager.log_info(
                                f"Script step {script_step_index + 1} skipping "
                                "verification; actor failed, holding step for overlay retry"
                            )
                        else:
                            self.manager.log_info(
                                f"Script step {script_step_index + 1} actor failed; "
                                "holding step for overlay retry"
                            )
                        verify_result = ScriptStepVerifyResult(
                            accomplished=False,
                            branch="retry",
                            target_step=None,
                            clearly_unmet=True,
                            reason=f"Script step {script_step_index + 1} actor failed",
                        )
            finished_iso = datetime.now(timezone.utc).isoformat()
            duration_seconds = round(perf_counter() - started_at, 3)
            self._step_transcript_counter += 1
            step_baseline_after = self._current_baseline_after_path()
            if verify_result is None:
                fail_reason = f"Script step {script_step_index + 1} failed"
                if skip_on_fail:
                    defer_after_capture = False
                    return self._brain_result_after_skip_on_fail(
                        transcript_counter=transcript_counter,
                        script_step_index=script_step_index,
                        started_iso=started_iso,
                        started_at=started_at,
                        reason=fail_reason,
                    )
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
                        "verify": None,
                    },
                )
                return BrainStepResult(
                    reason=fail_reason,
                    step_finished=False,
                    step_index=script_step_index,
                )

            step_goal = self._current_goal()
            step_expected_outcome = self._current_expected_outcome() or None
            attempt_number = self._script_step_attempt_number(
                script_step_index, exclude_transcript=transcript_counter
            )
            max_attempts = int(self.settings.script_max_step_attempts)
            verify_meta = self._verify_result_metadata(
                verify_result,
                baseline_after_path=step_baseline_after,
            )
            if (
                skip_on_fail
                and not verify_result.accomplished
                and verify_result.branch == "retry"
            ):
                self._clear_deferred_window_verify()
                defer_after_capture = False
                return self._brain_result_after_skip_on_fail(
                    transcript_counter=transcript_counter,
                    script_step_index=script_step_index,
                    started_iso=started_iso,
                    started_at=started_at,
                    reason=(
                        f"Script step {script_step_index + 1} failed: "
                        f"{verify_result.reason}"
                    ),
                )
            if verify_result.branch == "smart":
                prior_smart = self._script_step_smart_recovery_count(script_step_index)
                max_smart = max(0, int(self.settings.script_smart_recovery_max_per_step))
                if max_smart > 0 and prior_smart >= max_smart:
                    reason = (
                        f"Script step {script_step_index + 1} smart recovery cap reached "
                        f"({prior_smart}/{max_smart}): {verify_result.reason}"
                    )
                    self.manager.log_info(reason)
                    if skip_on_fail:
                        defer_after_capture = False
                        return self._brain_result_after_skip_on_fail(
                            transcript_counter=transcript_counter,
                            script_step_index=script_step_index,
                            started_iso=started_iso,
                            started_at=started_at,
                            reason=reason,
                        )
                    self._update_step_metadata(
                        transcript_counter,
                        script_step_index,
                        {
                            "started_at_utc": started_iso,
                            "finished_at_utc": finished_iso,
                            "duration_seconds": duration_seconds,
                            "status": "failed",
                            "step_index": script_step_index,
                            "goal": step_goal,
                            "expected_outcome": step_expected_outcome,
                            "attempt_number": attempt_number,
                            "max_attempts": max_attempts,
                            "verify": verify_meta,
                            "smart_recovery": {
                                "ok": False,
                                "reason": reason,
                                "prior_count": prior_smart,
                                "max_per_step": max_smart,
                                "events": [],
                            },
                        },
                    )
                    return BrainStepResult(
                        reason=reason,
                        step_finished=False,
                        step_index=script_step_index,
                    )
                from src.runtime.script_smart_recovery import run_script_smart_recovery

                recovery = await run_script_smart_recovery(
                    brain=self,
                    script_goal=step_goal,
                    verify_reason=verify_result.reason,
                    max_cycles=int(self.settings.script_smart_recovery_max_cycles),
                )
                finished_iso = datetime.now(timezone.utc).isoformat()
                duration_seconds = round(perf_counter() - started_at, 3)
                smart_meta = {
                    "ok": recovery.ok,
                    "reason": recovery.reason,
                    "prior_count": prior_smart,
                    "max_per_step": max_smart,
                    "events": recovery.events,
                }
                if recovery.ok:
                    self.manager.log_info(
                        f"Script step {script_step_index + 1} smart recovery ok; "
                        "holding step for retry"
                    )
                    self._update_step_metadata(
                        transcript_counter,
                        script_step_index,
                        {
                            "started_at_utc": started_iso,
                            "finished_at_utc": finished_iso,
                            "duration_seconds": duration_seconds,
                            "status": "smart_recovered",
                            "step_index": script_step_index,
                            "goal": step_goal,
                            "expected_outcome": step_expected_outcome,
                            "attempt_number": attempt_number,
                            "max_attempts": max_attempts,
                            "verify": verify_meta,
                            "smart_recovery": smart_meta,
                        },
                    )
                    return BrainStepResult(
                        reason=f"Smart recovery: {recovery.reason}",
                        step_finished=True,
                        run_complete=False,
                        step_index=script_step_index,
                    )
                reason = (
                    f"Script step {script_step_index + 1} smart recovery failed: "
                    f"{recovery.reason}"
                )
                self.manager.log_info(reason)
                if skip_on_fail:
                    defer_after_capture = False
                    return self._brain_result_after_skip_on_fail(
                        transcript_counter=transcript_counter,
                        script_step_index=script_step_index,
                        started_iso=started_iso,
                        started_at=started_at,
                        reason=reason,
                    )
                self._update_step_metadata(
                    transcript_counter,
                    script_step_index,
                    {
                        "started_at_utc": started_iso,
                        "finished_at_utc": finished_iso,
                        "duration_seconds": duration_seconds,
                        "status": "failed",
                        "step_index": script_step_index,
                        "goal": step_goal,
                        "expected_outcome": step_expected_outcome,
                        "attempt_number": attempt_number,
                        "max_attempts": max_attempts,
                        "verify": verify_meta,
                        "smart_recovery": smart_meta,
                    },
                )
                return BrainStepResult(
                    reason=reason,
                    step_finished=False,
                    step_index=script_step_index,
                )
            if verify_result.branch == "abort":
                self._clear_deferred_window_verify()
                reason = (
                    f"Script step {script_step_index + 1} aborted: {verify_result.reason}"
                )
                self.manager.log_info(
                    f"Script step {script_step_index + 1} verify branch=abort; stopping run"
                )
                self._update_step_metadata(
                    transcript_counter,
                    script_step_index,
                    {
                        "started_at_utc": started_iso,
                        "finished_at_utc": finished_iso,
                        "duration_seconds": duration_seconds,
                        "status": "failed",
                        "step_index": script_step_index,
                        "goal": step_goal,
                        "expected_outcome": step_expected_outcome,
                        "attempt_number": attempt_number,
                        "max_attempts": max_attempts,
                        "verify": verify_meta,
                    },
                )
                return BrainStepResult(
                    reason=reason,
                    step_finished=False,
                    step_index=script_step_index,
                )
            if (
                max_attempts > 0
                and not verify_result.accomplished
                and verify_result.branch == "retry"
                and attempt_number >= max_attempts
            ):
                self._clear_deferred_window_verify()
                reason = (
                    f"Script step {script_step_index + 1} failed after "
                    f"{attempt_number}/{max_attempts} attempt(s): {verify_result.reason}"
                )
                self.manager.log_info(
                    f"Script step retry limit reached ({attempt_number}/{max_attempts}); stopping run"
                )
                if skip_on_fail:
                    defer_after_capture = False
                    return self._brain_result_after_skip_on_fail(
                        transcript_counter=transcript_counter,
                        script_step_index=script_step_index,
                        started_iso=started_iso,
                        started_at=started_at,
                        reason=reason,
                    )
                self._update_step_metadata(
                    transcript_counter,
                    script_step_index,
                    {
                        "started_at_utc": started_iso,
                        "finished_at_utc": finished_iso,
                        "duration_seconds": duration_seconds,
                        "status": "failed",
                        "step_index": script_step_index,
                        "goal": step_goal,
                        "expected_outcome": step_expected_outcome,
                        "attempt_number": attempt_number,
                        "max_attempts": max_attempts,
                        "verify": verify_meta,
                    },
                )
                return BrainStepResult(
                    reason=reason,
                    step_finished=False,
                    step_index=script_step_index,
                )
            run_complete = self._apply_verify_branch(verify_result)
            if run_complete:
                # Last step: finally captures a dedicated after.
                defer_after_capture = False
            elif verify_result.accomplished:
                # Next step's before seals this step's after (no extra capture).
                defer_after_capture = True
            else:
                defer_after_capture = False
            if verify_result.accomplished:
                status = "completed"
            elif not step_succeeded:
                status = "failed"
            else:
                status = "verify_failed"
            self._update_step_metadata(
                transcript_counter,
                script_step_index,
                {
                    "started_at_utc": started_iso,
                    "finished_at_utc": finished_iso,
                    "duration_seconds": duration_seconds,
                    "status": status,
                    "step_index": script_step_index,
                    "goal": step_goal,
                    "expected_outcome": step_expected_outcome,
                    "attempt_number": attempt_number,
                    "max_attempts": max_attempts,
                    "verify": verify_meta,
                },
            )
            return BrainStepResult(
                reason=f"Verify: {verify_result.reason}",
                step_finished=True,
                run_complete=run_complete,
                step_index=script_step_index,
            )
        except asyncio.CancelledError:
            defer_after_capture = False
            self._save_interrupted_step_record(
                transcript_counter,
                script_step_index,
                started_iso,
                started_at,
                f"Script step {script_step_index + 1} cancelled",
            )
            raise
        except Exception as exc:
            reason = f"Script step {script_step_index + 1} failed: {exc}"
            if skip_on_fail:
                if self._step_transcript_counter == transcript_counter:
                    self._step_transcript_counter += 1
                defer_after_capture = False
                return self._brain_result_after_skip_on_fail(
                    transcript_counter=transcript_counter,
                    script_step_index=script_step_index,
                    started_iso=started_iso,
                    started_at=started_at,
                    reason=reason,
                )
            defer_after_capture = False
            self._save_interrupted_step_record(
                transcript_counter,
                script_step_index,
                started_iso,
                started_at,
                reason,
            )
            return BrainStepResult(
                reason=reason,
                step_finished=False,
                step_index=script_step_index,
            )
        finally:
            try:
                await self._flush_eye_pending_saves()
            except Exception as exc:
                self.manager.log_error(f"Eye pending PNG flush failed: {exc}")
            if not defer_after_capture:
                await self._flush_pending_after_capture()
            self.manager.clear_step_log_context()
