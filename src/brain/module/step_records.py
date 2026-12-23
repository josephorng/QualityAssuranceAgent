"""Step transcripts, attempt counters, and saved step messages."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from src.common.io_utils import write_json
from src.common.run_control import (
    take_recording_replay_dirty,
)
from src.common.run_state import (
    parse_step_artifact_stem,
    step_artifact_name,
    step_filenames_are_one_based,
)
from src.common.runtime_context import (
    SCRIPT_PATH_ENV,
    is_runtime_command_mode,
    is_smart_mode,
)

from src.brain.module.helpers import (
    stamp_message,
)


class StepRecordsMixin:
    """Step transcripts, attempt counters, and saved step messages."""

    def _resume_step_transcript_counter(self) -> int:
        """Continue numbering runtime steps after script steps in the same run folder."""
        steps_dir = self.manager.require_paths().root / "steps"
        if not steps_dir.is_dir():
            return 0
        one_based = step_filenames_are_one_based(steps_dir)
        max_tc = -1
        for path in steps_dir.iterdir():
            if path.suffix not in (".json", ".log"):
                continue
            parsed = parse_step_artifact_stem(path.stem, one_based=one_based)
            if parsed is None:
                continue
            max_tc = max(max_tc, parsed[0])
        return max_tc + 1

    def _script_step_attempt_number(
        self,
        script_step_index: int,
        *,
        exclude_transcript: int | None = None,
    ) -> int:
        """1-based attempt number for ``script_step_index``.

        Counts existing ``steps/*_<index>.json`` transcripts. Pass
        ``exclude_transcript`` for the in-flight attempt when
        ``_save_step_messages`` already wrote that file, so it is not
        double-counted.
        """
        steps_dir = self.manager.require_paths().root / "steps"
        if not steps_dir.is_dir():
            return 1
        one_based = step_filenames_are_one_based(steps_dir)
        count = 0
        for path in steps_dir.iterdir():
            if path.suffix != ".json":
                continue
            parsed = parse_step_artifact_stem(path.stem, one_based=one_based)
            if parsed is None or parsed[1] != script_step_index:
                continue
            if exclude_transcript is not None and parsed[0] == exclude_transcript:
                continue
            count += 1
        return count + 1

    def _script_step_smart_recovery_count(self, script_step_index: int) -> int:
        """Count prior transcripts for this line whose verify branch was ``smart``."""
        steps_dir = self.manager.require_paths().root / "steps"
        if not steps_dir.is_dir():
            return 0
        one_based = step_filenames_are_one_based(steps_dir)
        count = 0
        for path in steps_dir.iterdir():
            if path.suffix != ".json":
                continue
            parsed = parse_step_artifact_stem(path.stem, one_based=one_based)
            if parsed is None or parsed[1] != script_step_index:
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            timing = payload.get("step_timing")
            if not isinstance(timing, dict):
                continue
            verify = timing.get("verify")
            if isinstance(verify, dict) and verify.get("branch") == "smart":
                count += 1
        return count

    def _script_step_retry_limit_reached(
        self,
        script_step_index: int,
        *,
        exclude_transcript: int | None = None,
    ) -> bool:
        max_attempts = int(self.settings.script_max_step_attempts)
        if max_attempts <= 0:
            return False
        return (
            self._script_step_attempt_number(
                script_step_index, exclude_transcript=exclude_transcript
            )
            >= max_attempts
        )

    def _save_step_messages(self, messages: list[dict[str, Any]]) -> None:
        """Save or update the decide-loop transcript under `steps/<tc>_<si>.json` (1-based names)."""
        steps_dir = self.manager.require_paths().root / "steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        out_path = steps_dir / step_artifact_name(
            self._step_transcript_counter, self._script_step_index
        )
        payload: dict[str, Any] = {}
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload = dict(existing)
            except (OSError, ValueError, json.JSONDecodeError):
                payload = {}
        payload["messages"] = [stamp_message(msg) for msg in messages]
        write_json(out_path, payload)

    def _update_step_metadata(
        self,
        transcript_counter: int,
        script_step_index: int,
        metadata: dict[str, Any],
    ) -> None:
        """Upsert `step_timing` metadata for one step transcript file."""
        steps_dir = self.manager.require_paths().root / "steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        out_path = steps_dir / step_artifact_name(transcript_counter, script_step_index)

        payload: dict[str, Any] = {}
        existing_metadata: dict[str, Any] = {}
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload = dict(existing)
                    existing_timing = existing.get("step_timing")
                    if isinstance(existing_timing, dict):
                        existing_metadata = dict(existing_timing)
            except (OSError, ValueError, json.JSONDecodeError):
                payload = {}
                existing_metadata = {}

        existing_metadata.update(metadata)
        payload["step_timing"] = existing_metadata
        write_json(out_path, payload)

    def _save_interrupted_step_record(
        self,
        transcript_counter: int,
        script_step_index: int,
        started_iso: str,
        started_at: float,
        reason: str,
    ) -> None:
        """Write goal and timing when a step stops before its normal metadata update."""
        finished_iso = datetime.now(timezone.utc).isoformat()
        duration_seconds = round(perf_counter() - started_at, 3)
        self.manager.log_info(reason)
        goal = ""
        try:
            goal = self._current_goal()
        except Exception:
            goal = ""
        expected = ""
        try:
            expected = self._current_expected_outcome()
        except Exception:
            expected = ""
        self._update_step_metadata(
            transcript_counter,
            script_step_index,
            {
                "started_at_utc": started_iso,
                "finished_at_utc": finished_iso,
                "duration_seconds": duration_seconds,
                "status": "failed",
                "step_index": script_step_index,
                "goal": goal,
                "expected_outcome": expected or None,
            },
        )

    def _append_step_messages(
        self,
        messages: list[dict[str, Any]],
        transcript_counter: int,
        script_step_index: int,
        attribute_name: str = "messages",
    ) -> None:
        """Append messages under `attribute_name` in a step transcript file."""
        steps_dir = self.manager.require_paths().root / "steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        out_path = steps_dir / step_artifact_name(transcript_counter, script_step_index)

        merged_messages: list[dict[str, Any]] = []
        payload: dict[str, Any] = {}
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload = dict(existing)
                    existing_messages = existing.get(attribute_name)
                    if isinstance(existing_messages, list):
                        merged_messages.extend(existing_messages)
            except (OSError, ValueError, json.JSONDecodeError):
                # If the existing transcript is malformed/unreadable, keep only new messages
                # under the requested attribute.
                merged_messages = []
                payload = {}

        merged_messages.extend([stamp_message(msg) for msg in messages])
 
        payload[attribute_name] = merged_messages
        write_json(out_path, payload)

    def _append_failed_tool_call(
        self,
        tool_name: str,
        transcript_counter: int,
        script_step_index: int,
    ) -> None:
        """Append a failed tool name to `failed_tool_calls` in a step transcript file."""
        steps_dir = self.manager.require_paths().root / "steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        out_path = steps_dir / step_artifact_name(transcript_counter, script_step_index)

        payload: dict[str, Any] = {}
        failed_tool_calls: list[str] = []
        if out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload = dict(existing)
                    existing_failed = existing.get("failed_tool_calls")
                    if isinstance(existing_failed, list):
                        failed_tool_calls.extend(
                            item for item in existing_failed if isinstance(item, str)
                        )
            except (OSError, ValueError, json.JSONDecodeError):
                payload = {}
                failed_tool_calls = []

        failed_tool_calls.append(tool_name)
        payload["failed_tool_calls"] = failed_tool_calls
        write_json(out_path, payload)

    def reload_pending_recording_steps(self) -> None:
        """Replace steps that have not started with the recording's saved settings.

        The step already inside ``process_step`` keeps the copy it started with.
        Pause is checked between steps, so edits made while paused apply to the
        next step and every step after it. Skips disk when the recording is not
        marked dirty (hub edit / run start).
        """
        if is_runtime_command_mode() or is_smart_mode():
            return
        if not take_recording_replay_dirty():
            # Dirty is process-global; a concurrent run may have consumed it.
            # Event ids are still required for UIA repair — backfill if empty.
            self._ensure_script_event_indices()
            return
        script_path_raw = (os.environ.get(SCRIPT_PATH_ENV) or "").strip()
        if not script_path_raw:
            self._ensure_script_event_indices()
            return
        from src.common.script_helper import (
            load_recording_replay_steps,
            merge_unstarted_recording_steps,
            recording_run_dir,
        )
        from src.common.run_control import mark_recording_replay_dirty

        recording_dir = recording_run_dir(Path(script_path_raw))
        if recording_dir is None:
            # Keep dirty so a later path/recording becomes visible; still try env/disk backfill.
            mark_recording_replay_dirty()
            self._ensure_script_event_indices()
            return
        try:
            fresh = load_recording_replay_steps(recording_dir)
        except Exception as exc:
            mark_recording_replay_dirty()
            self.manager.log_info(f"Recording reload skipped: {exc}")
            self._ensure_script_event_indices()
            return
        merged = merge_unstarted_recording_steps(
            step_index=self._script_step_index,
            current_lines=list(self.script_lines),
            current_outcomes=list(self.script_expected_outcomes),
            current_baselines=list(self.script_baseline_after_paths),
            current_verifies=[
                dict(item) if isinstance(item, dict) else {}
                for item in self.script_window_verifies
            ],
            current_event_indices=list(self._script_event_indices),
            fresh_lines=fresh[0],
            fresh_outcomes=fresh[1],
            fresh_baselines=fresh[2],
            fresh_verifies=fresh[3],
            fresh_event_indices=fresh[4],
        )
        content_same = (
            merged[0] == list(self.script_lines)
            and merged[1] == list(self.script_expected_outcomes)
            and merged[2] == list(self.script_baseline_after_paths)
            and merged[3] == [
                dict(item) if isinstance(item, dict) else {}
                for item in self.script_window_verifies
            ]
        )
        self._script_event_indices = list(merged[4])
        if not any(isinstance(item, int) for item in self._script_event_indices):
            self._ensure_script_event_indices()
        if content_same:
            return
        self.script_lines = list(merged[0])
        self.script_expected_outcomes = list(merged[1])
        self.script_baseline_after_paths = list(merged[2])
        self.script_window_verifies = list(merged[3])
        pending = max(0, len(self.script_lines) - self._script_step_index)
        self.manager.log_info(
            f"Applied recording edits to {pending} unstarted step(s); "
            f"next step {self._script_step_index + 1}/{max(len(self.script_lines), 1)}"
        )
