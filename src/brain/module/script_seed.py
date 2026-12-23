"""Script step jumps, seeded step data, and per-step analysis/fail policy."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from src.common.io_utils import read_json
from src.common.runtime_context import (
    SCRIPT_BASELINE_AFTER_ENV,
    SCRIPT_EVENT_INDICES_ENV,
    SCRIPT_LINES_ENV,
    SCRIPT_OUTCOMES_ENV,
    SCRIPT_PATH_ENV,
    SCRIPT_WINDOW_VERIFY_ENV,
)
from src.recorder.window_snapshot import (
    omit_appeared_for_next_skip_on_fail,
    omit_foreground_when_structural,
    window_verify_has_assertions,
)



class ScriptSeedMixin:
    """Script step jumps, seeded step data, and per-step analysis/fail policy."""

    def jump_to_script_step(self, index: int) -> None:
        """Run ``index`` next. The step already in progress is left to finish.

        ``index == len(script_lines)`` means past the last step (next process
        completes the run). Used after mid-replay repair when there is no
        following step.
        """
        if not self.script_lines:
            return
        # Allow len(script_lines) = "done"; still clamp above that.
        target = max(0, min(int(index), len(self.script_lines)))
        # Drop deferred verify so a prior miss cannot skip a re-recorded step.
        self._clear_deferred_window_verify()
        if target == self._script_step_index:
            return
        if target >= len(self.script_lines):
            self.manager.log_info(
                f"Replay jump: step {self._script_step_index + 1} -> past end "
                f"({len(self.script_lines)} steps)"
            )
        else:
            self.manager.log_info(
                f"Replay jump: step {self._script_step_index + 1} -> {target + 1}"
            )
        self._script_step_index = target

    def _script_seed_steps(self) -> list[str]:
        """Load non-empty script lines from `SCRIPT_LINES_ENV` (JSON array of strings)."""
        raw = os.environ.get(SCRIPT_LINES_ENV, "")
        payload: list[str] | None = None
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    payload = [item for item in parsed if isinstance(item, str)]
            except json.JSONDecodeError:
                payload = None
        if payload is None:
            raise RuntimeError("No script steps found")
        lines: list[str] = []
        for item in payload:
            cleaned = item.strip()
            if cleaned:
                lines.append(cleaned)
        return lines

    def _script_seed_outcomes(self, step_count: int) -> list[str | None]:
        """Load optional expected outcomes aligned with script steps."""
        raw = os.environ.get(SCRIPT_OUTCOMES_ENV, "")
        outcomes: list[str | None] = [None] * step_count
        if not raw:
            return outcomes
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return outcomes
        if not isinstance(parsed, list):
            return outcomes
        for index in range(min(step_count, len(parsed))):
            item = parsed[index]
            if isinstance(item, str) and item.strip():
                outcomes[index] = item.strip()
        return outcomes

    def _script_seed_baseline_after_paths(self, step_count: int) -> list[str | None]:
        """Load optional recording after-screenshot paths aligned with script steps."""
        raw = os.environ.get(SCRIPT_BASELINE_AFTER_ENV, "")
        baselines: list[str | None] = [None] * step_count
        if not raw:
            return baselines
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return baselines
        if not isinstance(parsed, list):
            return baselines
        for index in range(min(step_count, len(parsed))):
            item = parsed[index]
            if isinstance(item, str) and item.strip():
                path = Path(item.strip())
                baselines[index] = str(path) if path.is_file() else None
        return baselines

    def _script_seed_window_verifies(self, step_count: int) -> list[dict[str, Any]]:
        """Load recorded window-diff predicates aligned with script steps."""
        verifies: list[dict[str, Any]] = [{} for _ in range(step_count)]
        raw = os.environ.get(SCRIPT_WINDOW_VERIFY_ENV, "")
        if not raw:
            return verifies
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return verifies
        if not isinstance(parsed, list):
            return verifies
        for index in range(min(step_count, len(parsed))):
            item = parsed[index]
            if isinstance(item, dict) and window_verify_has_assertions(item):
                verifies[index] = omit_foreground_when_structural(item)
        return verifies

    def _script_seed_event_indices(self, step_count: int) -> list[int | None]:
        """Load recording event ids aligned with script steps."""
        indices: list[int | None] = [None] * step_count
        raw = os.environ.get(SCRIPT_EVENT_INDICES_ENV, "")
        if not raw:
            return indices
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return indices
        if not isinstance(parsed, list):
            return indices
        for index in range(min(step_count, len(parsed))):
            item = parsed[index]
            if isinstance(item, bool) or item is None:
                continue
            if isinstance(item, int):
                indices[index] = item
            elif isinstance(item, float) and item == int(item):
                indices[index] = int(item)
        return indices

    def _ensure_script_event_indices(self) -> None:
        """Fill empty event ids from env or the recording on disk."""
        if any(isinstance(item, int) for item in self._script_event_indices):
            return
        step_count = len(self.script_lines)
        if step_count <= 0:
            return
        seeded = self._script_seed_event_indices(step_count)
        if any(isinstance(item, int) for item in seeded):
            self._script_event_indices = seeded
            return
        script_path_raw = (os.environ.get(SCRIPT_PATH_ENV) or "").strip()
        if not script_path_raw:
            return
        from src.common.script_helper import (
            collect_recording_instruction_event_indices,
            recording_run_dir,
        )

        recording_dir = recording_run_dir(Path(script_path_raw))
        if recording_dir is None:
            return
        try:
            found = collect_recording_instruction_event_indices(recording_dir)
        except Exception as exc:
            self.manager.log_info(f"Event-index backfill skipped: {exc}")
            return
        if len(found) != step_count:
            self.manager.log_info(
                "Event-index backfill skipped: "
                f"count mismatch events={len(found)} steps={step_count}"
            )
            return
        self._script_event_indices = [int(item) for item in found]
        self.manager.log_info(
            f"Backfilled script event indices ({step_count} step(s)) from recording"
        )

    def _current_expected_outcome(self) -> str:
        if not self.script_expected_outcomes:
            return ""
        if self._script_step_index >= len(self.script_expected_outcomes):
            return ""
        value = self.script_expected_outcomes[self._script_step_index]
        return value.strip() if isinstance(value, str) else ""

    def _current_baseline_after_path(self) -> str | None:
        if not self.script_baseline_after_paths:
            return None
        if self._script_step_index >= len(self.script_baseline_after_paths):
            return None
        value = self.script_baseline_after_paths[self._script_step_index]
        if not isinstance(value, str) or not value.strip():
            return None
        path = Path(value.strip())
        return str(path) if path.is_file() else None

    @staticmethod
    def _analysis_target_windows(analysis: dict[str, Any] | None) -> list[dict[str, Any]]:
        """Collect recorded window descriptors targeted by an analyzed step."""
        if not isinstance(analysis, dict):
            return []
        windows: list[dict[str, Any]] = []
        tool_calls = analysis.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                args = tc.get("arguments")
                if not isinstance(args, dict):
                    continue
                for key in ("click_window", "start_click_window", "destination_click_window"):
                    win = args.get(key)
                    if isinstance(win, dict):
                        windows.append(win)
        window_verify = analysis.get("window_verify")
        if isinstance(window_verify, dict):
            click_win = window_verify.get("click_window")
            if isinstance(click_win, dict):
                windows.append(click_win)
            disappeared = window_verify.get("disappeared")
            if isinstance(disappeared, list):
                for item in disappeared:
                    if isinstance(item, dict):
                        windows.append(item)
        return windows

    def _current_window_verify(self) -> dict[str, Any]:
        verifies = getattr(self, "script_window_verifies", None)
        if not verifies:
            return {}
        if self._script_step_index >= len(verifies):
            return {}
        value = verifies[self._script_step_index]
        if isinstance(value, dict) and value.get("appeared"):
            next_index = self._script_step_index + 1
            next_skip, _next_continue_only = self._step_fail_policy(next_index)
            if next_skip:
                next_windows = self._analysis_target_windows(self._step_analysis(next_index))
                value = omit_appeared_for_next_skip_on_fail(value, next_windows)
        if isinstance(value, dict) and window_verify_has_assertions(value):
            return value
        return {}

    def _step_analysis(self, step_index: int) -> dict[str, Any] | None:
        """Load ``analysis/event_NNN.json`` for ``step_index``, if any."""
        script_path_raw = (os.environ.get(SCRIPT_PATH_ENV) or "").strip()
        if not script_path_raw:
            return None
        try:
            from src.common.script_helper import recording_run_dir

            recording_dir = recording_run_dir(Path(script_path_raw))
            event_ids = self._script_event_indices
            event_index = (
                event_ids[step_index]
                if 0 <= step_index < len(event_ids)
                and isinstance(event_ids[step_index], int)
                else None
            )
            if recording_dir is None or event_index is None:
                return None
            analysis = read_json(
                Path(recording_dir) / "analysis" / f"event_{int(event_index):03d}.json",
                None,
            )
            return analysis if isinstance(analysis, dict) else None
        except Exception:
            return None

    def _current_step_analysis(self) -> dict[str, Any] | None:
        """Load ``analysis/event_NNN.json`` for the current script step, if any."""
        return self._step_analysis(self._script_step_index)

    def _step_fail_policy(self, step_index: int) -> tuple[bool, bool]:
        """Return ``(skip_on_fail, continue_only_on_fail)`` for ``step_index``.

        Flags are mutually exclusive; ``continue_only_on_fail`` wins when both are set.
        """
        from src.recorder.analyze import (
            continue_only_on_fail_enabled,
            skip_on_fail_enabled,
        )

        analysis = self._step_analysis(step_index)
        continue_only = continue_only_on_fail_enabled(analysis)
        skip = skip_on_fail_enabled(analysis) and not continue_only
        return skip, continue_only

    def _current_step_fail_policy(self) -> tuple[bool, bool]:
        """Return ``(skip_on_fail, continue_only_on_fail)`` for the current step."""
        return self._step_fail_policy(self._script_step_index)
