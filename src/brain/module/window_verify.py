"""Window/signal verify polling, observations, and close retries."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from cua_mcp.hand_tools import close_hwnd
from src.common.models import (
    ExecutionResult,
    ScriptStepVerifyResult,
)
from src.recorder.verify_signals import (
    CLICK_KINDS,
    capture_replay_after_signals,
    predicate_has_signal_assertions,
    signal_assertions_satisfied,
)
from src.recorder.window_snapshot import (
    WindowInfo,
    build_window_verify_predicate,
    disappeared_windows_still_present,
    snapshot_top_level_windows,
    window_verify_satisfied,
)

from src.brain.module._constants import (
    _SETTLE_POLL_MULTI_MIN_SECONDS,
    _WINDOW_VERIFY_POLL_INTERVAL_SECONDS,
    _APPEARED_POLL_MIN_SECONDS,
    _DISAPPEARED_POLL_MIN_SECONDS,
    _DISAPPEARED_CLOSE_RETRY_MIN_SECONDS,
    _DISAPPEARED_CLOSE_RETRY_INTERVAL_SECONDS,
)
from src.brain.module.helpers import (
    _reason_is_disappeared_miss,
    _reason_is_scroll_miss,
    _reason_is_combo_value_miss,
    _reason_is_expand_state_miss,
    _predicate_has_disappeared,
    _close_retry_due,
    _SIGNAL_POLL_MIN_SECONDS,
    ROLE_TOOL,
    ROLE_ASSISTANT,
)


class WindowVerifyMixin:
    """Window/signal verify polling, observations, and close retries."""

    def _remember_replay_press_point(self, result: ExecutionResult) -> None:
        """Keep the root window read immediately before this step's click."""
        if not result.ok or result.action not in CLICK_KINDS:
            return
        point = result.args.get("point_window") if isinstance(result.args, dict) else None
        self._replay_press_point_window = point if isinstance(point, dict) and point else None

    def _remember_close_windows_success(self, result: ExecutionResult) -> None:
        """Remember a successful close so verify can re-close a window that stays up."""
        if result.ok and result.action == "close_windows":
            self._step_close_windows_ok = True

    async def _snapshot_top_level_windows(self) -> list[WindowInfo] | None:
        """Enumerate top-level windows off the event loop. None when the snapshot fails."""
        try:
            windows = await asyncio.to_thread(snapshot_top_level_windows)
        except Exception as exc:
            self.manager.log_info(f"window snapshot failed: {exc}")
            return None
        return list(windows)

    def _window_verify_poll_settle(
        self,
        settle_after: float | None,
        recorded: dict[str, Any],
    ) -> float | None:
        """Settle budget base for window-verify continuous polling.

        ``settle_after`` is unused (kept for call-site compatibility). When the
        step expects a new window (``appeared``), floor the budget at
        ``_APPEARED_POLL_MIN_SECONDS`` so a slow launch keeps a long enough
        deadline (2.0x of this base is at least 10s). When it expects a window
        to leave (``disappeared``), floor at ``_DISAPPEARED_POLL_MIN_SECONDS``
        so async closes are not judged on a single immediate after-snapshot.
        When it expects signal end-state (``foreground``, ``click_window``,
        clipboard, focused, scroll), floor at ``_SIGNAL_POLL_MIN_SECONDS``
        for the same reason. Floors combine with ``max``. Polling starts
        immediately after actions and early-exits on match.
        """
        appeared = recorded.get("appeared")
        disappeared = recorded.get("disappeared")
        has_appeared = isinstance(appeared, list) and bool(appeared)
        has_disappeared = isinstance(disappeared, list) and bool(disappeared)
        has_signals = predicate_has_signal_assertions(recorded)
        floor = 0.0
        if has_appeared:
            floor = max(floor, float(_APPEARED_POLL_MIN_SECONDS))
        if has_disappeared:
            floor = max(floor, float(_DISAPPEARED_POLL_MIN_SECONDS))
        if has_signals:
            floor = max(floor, float(_SIGNAL_POLL_MIN_SECONDS))
        _ = settle_after
        if floor > 0:
            return floor
        return None

    async def _poll_ready_verify(
        self,
        ready: dict[str, Any],
        *,
        script_step_index: int,
    ) -> ScriptStepVerifyResult | None:
        """Poll pre-type readiness signals until match or the signal floor deadline.

        Returns ``None`` when live caret/focused match ``ready``. On miss after
        the deadline, returns a clearly-unmet retry without having run tools.
        """
        settle_after = float(_SIGNAL_POLL_MIN_SECONDS)
        deadline = (
            settle_after * 2.0
            if settle_after >= _SETTLE_POLL_MULTI_MIN_SECONDS
            else settle_after
        )
        interval = float(_WINDOW_VERIFY_POLL_INTERVAL_SECONDS)
        self.manager.log_info(
            f"Script step {script_step_index + 1} ready verify polling "
            f"every {interval:.1f}s up to {deadline:.3f}s"
        )
        elapsed = 0.0
        last_reason = "window verify missed ready"
        while True:
            try:
                live = await asyncio.to_thread(capture_replay_after_signals, ready)
            except Exception as exc:
                self.manager.log_info(f"ready signal snapshot failed: {exc}")
                live = None
                last_reason = "Signal snapshot before the step failed."
                ok = False
                reason = last_reason
            else:
                ok, reason = signal_assertions_satisfied(ready, live)
                if not ok and reason:
                    # Clarify that the miss is pre-act readiness, not post-type.
                    last_reason = reason.replace(
                        "window verify missed",
                        "window verify missed ready",
                        1,
                    )
                else:
                    last_reason = reason or last_reason
            if ok:
                self.manager.log_info(
                    f"Script step {script_step_index + 1} ready verify "
                    f"matched after {elapsed:.3f}s"
                )
                return None
            if elapsed >= deadline:
                self.manager.log_info(
                    f"Script step {script_step_index + 1} ready verify "
                    f"still unmet after {elapsed:.3f}s "
                    f"(deadline {deadline:.3f}s); {last_reason}"
                )
                return ScriptStepVerifyResult(
                    accomplished=False,
                    branch="retry",
                    target_step=None,
                    clearly_unmet=True,
                    reason=last_reason,
                )
            delay = min(interval, max(0.0, deadline - elapsed))
            if delay > 0:
                await asyncio.sleep(delay)
            elapsed += delay

    async def _window_verify_miss(
        self,
        windows_before: list[WindowInfo] | None,
        recorded: dict[str, Any],
        *,
        log_result: bool = True,
    ) -> ScriptStepVerifyResult | None:
        """Return a clearly-unmet retry when the live delta misses the recorded one."""
        miss, _windows_after = await self._window_verify_observation(
            windows_before,
            recorded,
            log_result=log_result,
        )
        return miss

    async def _window_verify_observation(
        self,
        windows_before: list[WindowInfo] | None,
        recorded: dict[str, Any],
        *,
        log_result: bool = True,
    ) -> tuple[ScriptStepVerifyResult | None, list[WindowInfo] | None]:
        """Verify once. ``None`` miss means the recorded end state holds.

        The after-window list is returned with the miss so a disappeared close
        retry can target the same sample that failed the check.
        """
        if windows_before is None:
            return (
                ScriptStepVerifyResult(
                    accomplished=False,
                    branch="retry",
                    target_step=None,
                    clearly_unmet=True,
                    reason="Window snapshot before the step failed.",
                ),
                None,
            )
        windows_after = await self._snapshot_top_level_windows()
        if windows_after is None:
            return (
                ScriptStepVerifyResult(
                    accomplished=False,
                    branch="retry",
                    target_step=None,
                    clearly_unmet=True,
                    reason="Window snapshot after the step failed.",
                ),
                None,
            )
        live = build_window_verify_predicate(windows_before, windows_after)
        live_after: dict[str, Any] | None = None
        if predicate_has_signal_assertions(recorded):
            try:
                press_point = self._replay_press_point_window
                live_after = await asyncio.to_thread(
                    capture_replay_after_signals,
                    recorded,
                    press_point,
                )
            except Exception as exc:
                self.manager.log_info(f"signal snapshot failed: {exc}")
                return (
                    ScriptStepVerifyResult(
                        accomplished=False,
                        branch="retry",
                        target_step=None,
                        clearly_unmet=True,
                        reason="Signal snapshot after the step failed.",
                    ),
                    windows_after,
                )
        ok, reason = window_verify_satisfied(
            recorded,
            live,
            live_after=live_after,
            live_windows_after=windows_after,
        )
        if ok:
            if log_result:
                self.manager.log_info("Window verify matched recorded end state")
            return None, windows_after
        if log_result:
            self.manager.log_info(f"Window verify failed: {reason}")
        return (
            ScriptStepVerifyResult(
                accomplished=False,
                branch="retry",
                target_step=None,
                clearly_unmet=True,
                reason=reason,
            ),
            windows_after,
        )

    def _record_disappeared_close_retry(self, rows: list[dict[str, Any]]) -> None:
        """Write one re-close attempt into the step transcript, not the tool cache."""
        if not rows:
            return
        try:
            self._append_step_messages(
                [
                    {
                        "role": ROLE_ASSISTANT,
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "close_windows",
                                    "arguments": {
                                        "hwnd": row.get("hwnd"),
                                        "matched_title": row.get("matched_title"),
                                        "disappeared_close_retry": True,
                                    },
                                }
                            }
                            for row in rows
                        ],
                        "disappeared_close_retry": True,
                    },
                    {
                        "role": ROLE_TOOL,
                        "content": json.dumps(
                            {
                                "ok": all(row.get("status") == "closed" for row in rows),
                                "action": "close_windows",
                                "disappeared_close_retry": True,
                                "targets": rows,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                self._step_transcript_counter,
                self._script_step_index,
            )
        except Exception as exc:
            self.manager.log_info(
                f"disappeared close retry transcript append failed: {exc}"
            )

    async def _retry_close_disappeared_windows(
        self,
        windows: list[WindowInfo],
    ) -> None:
        """Close hwnds that still match the unmet disappeared entries."""
        rows: list[dict[str, Any]] = []
        for win in windows:
            try:
                row = await asyncio.to_thread(close_hwnd, int(win.hwnd))
            except Exception as exc:
                self.manager.log_info(
                    f"disappeared close retry failed hwnd={win.hwnd} "
                    f"title={win.title!r}: {exc}"
                )
                row = {
                    "hwnd": int(win.hwnd),
                    "matched_title": win.title,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            else:
                self.manager.log_info(
                    f"disappeared close retry closed hwnd={win.hwnd} "
                    f"title={win.title!r}"
                )
            rows.append(row)
        self._record_disappeared_close_retry(rows)

    async def _poll_window_verify(
        self,
        windows_before: list[WindowInfo] | None,
        recorded: dict[str, Any],
        *,
        settle_after: float,
        script_step_index: int,
    ) -> ScriptStepVerifyResult | None:
        """Poll window verify continuously until match or deadline.

        Deadline is ``2.0x`` of ``settle_after`` when settle is at least
        ``_SETTLE_POLL_MULTI_MIN_SECONDS``, otherwise ``1.0x``. Checks start
        immediately after step actions and repeat every
        ``_WINDOW_VERIFY_POLL_INTERVAL_SECONDS``. Returns ``None`` on the first
        pass; failure is only returned after the deadline.

        When this step's ``close_windows`` succeeded and the miss is a
        disappeared window, re-close the windows that still match that entry.
        That retry uses the same deadline, extended to
        ``_DISAPPEARED_CLOSE_RETRY_MIN_SECONDS`` when the settle deadline is
        shorter. Other misses keep the settle deadline and do not close again.
        """
        base_deadline = (
            settle_after * 2.0
            if settle_after >= _SETTLE_POLL_MULTI_MIN_SECONDS
            else settle_after
        )
        close_retry = bool(self._step_close_windows_ok) and _predicate_has_disappeared(
            recorded
        )
        extended_deadline = max(
            base_deadline, float(_DISAPPEARED_CLOSE_RETRY_MIN_SECONDS)
        )
        interval = float(_WINDOW_VERIFY_POLL_INTERVAL_SECONDS)
        close_interval = float(_DISAPPEARED_CLOSE_RETRY_INTERVAL_SECONDS)
        if close_retry and extended_deadline > base_deadline:
            self.manager.log_info(
                f"Script step {script_step_index + 1} window verify polling "
                f"every {interval:.1f}s up to {base_deadline:.3f}s; "
                f"disappeared close retry extends that to {extended_deadline:.3f}s"
            )
        elif close_retry:
            self.manager.log_info(
                f"Script step {script_step_index + 1} window verify polling "
                f"every {interval:.1f}s up to {base_deadline:.3f}s "
                "with disappeared close retry"
            )
        else:
            self.manager.log_info(
                f"Script step {script_step_index + 1} window verify polling "
                f"every {interval:.1f}s up to {base_deadline:.3f}s"
            )
        elapsed = 0.0
        last_close_elapsed: float | None = None
        last_miss: ScriptStepVerifyResult | None = None
        scroll_set_attempted = False
        combo_set_attempted = False
        expand_set_attempted = False
        while True:
            miss, windows_after = await self._window_verify_observation(
                windows_before,
                recorded,
                log_result=False,
            )
            if miss is None:
                self.manager.log_info(
                    f"Script step {script_step_index + 1} window verify "
                    f"matched after {elapsed:.3f}s"
                )
                return None
            last_miss = miss
            disappeared_miss = close_retry and _reason_is_disappeared_miss(miss.reason)
            deadline = extended_deadline if disappeared_miss else base_deadline
            if elapsed >= deadline:
                self.manager.log_info(
                    f"Script step {script_step_index + 1} window verify "
                    f"still unmet after {elapsed:.3f}s "
                    f"(deadline {deadline:.3f}s); {miss.reason}"
                )
                return last_miss
            if (
                disappeared_miss
                and windows_after is not None
                and _close_retry_due(elapsed, last_close_elapsed, close_interval)
            ):
                targets = disappeared_windows_still_present(recorded, windows_after)
                if targets:
                    await self._retry_close_disappeared_windows(targets)
                    last_close_elapsed = elapsed
            elif (
                not scroll_set_attempted
                and _reason_is_scroll_miss(miss.reason)
            ):
                # One SetScrollPercent/SetValue to the recorded after %, then
                # keep polling — do not extend the settle deadline.
                scroll_set_attempted = True
                set_ok = await self._retry_set_recorded_scroll(recorded)
                self.manager.log_info(
                    f"Script step {script_step_index + 1} scroll UIA set "
                    f"{'ok' if set_ok else 'failed'} after verify miss; "
                    "continuing poll"
                )
            elif (
                not combo_set_attempted
                and _reason_is_combo_value_miss(miss.reason)
            ):
                combo_set_attempted = True
                set_ok = await self._retry_set_recorded_combo(recorded)
                self.manager.log_info(
                    f"Script step {script_step_index + 1} combo UIA set "
                    f"{'ok' if set_ok else 'failed'} after verify miss; "
                    "continuing poll"
                )
            elif (
                not expand_set_attempted
                and _reason_is_expand_state_miss(miss.reason)
            ):
                expand_set_attempted = True
                set_ok = await self._retry_set_recorded_expand(recorded)
                self.manager.log_info(
                    f"Script step {script_step_index + 1} expand_state UIA set "
                    f"{'ok' if set_ok else 'failed'} after verify miss; "
                    "continuing poll"
                )
            delay = min(interval, max(0.0, deadline - elapsed))
            if delay > 0:
                await asyncio.sleep(delay)
                elapsed += delay
            else:
                return last_miss

    def _verify_result_metadata(
        self,
        verify_result: ScriptStepVerifyResult,
        *,
        baseline_after_path: str | None = None,
    ) -> dict[str, Any]:
        return {
            "accomplished": verify_result.accomplished,
            "branch": verify_result.branch,
            "target_step": verify_result.target_step,
            "clearly_unmet": verify_result.clearly_unmet,
            "reason": verify_result.reason,
            "baseline_after_path": baseline_after_path,
        }
