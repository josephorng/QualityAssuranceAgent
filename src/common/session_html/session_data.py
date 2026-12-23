"""Load session data: hand.csv rows, verify metadata, recording baselines and targets."""

from __future__ import annotations

import ast
import csv
import json
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.common.run_state import parse_step_artifact_stem, step_filenames_are_one_based
from src.common.session_report import (
    _resolve_script_metadata,
)
from src.common.session_html._constants import (
    _UNGROUPED_GOAL,
    _FALLBACK_GOAL,
    _HAND_CSV_FIELDS,
)
from src.common.session_html.formatting import (
    _hand_csv_path,
    _coerce_args,
    _parse_csv_bool,
)
from src.common.session_html.screenshots import (
    _resolve_run_screenshot,
    _recording_roots_for_remap,
    _parse_focus_rect,
)
from src.common.session_html.run_dirs import (
    _load_run_report,
)
from src.common.session_html.recording_data import (
    _load_recording_events,
)


def _normalize_timestamp_key(timestamp: datetime | str | None) -> str | None:
    if timestamp is None:
        return None
    if isinstance(timestamp, datetime):
        return timestamp.isoformat()
    text = str(timestamp).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return text


def _load_session_report_data(run_root: Path) -> dict[str, Any]:
    report = _load_run_report(run_root)
    if report is not None:
        return report
    from src.common.session_report import build_session_report

    return build_session_report(run_root, session_end_reason="")


def _iter_hand_csv_rows(run_root: Path) -> list[dict[str, str]]:
    hand_csv = _hand_csv_path(run_root)
    if not hand_csv.is_file() or hand_csv.stat().st_size == 0:
        return []

    rows: list[dict[str, str]] = []
    with hand_csv.open(newline="", encoding="utf-8") as handle:
        first_line = handle.readline()
        handle.seek(0)
        has_header = first_line.split(",", 1)[0].strip() == "timestamp"
        reader = (
            csv.DictReader(handle)
            if has_header
            else csv.DictReader(handle, fieldnames=_HAND_CSV_FIELDS)
        )
        for row in reader:
            rows.append({key: (value or "") for key, value in row.items()})
    return rows


def _parse_focus_rect_csv(raw: str | None) -> tuple[int, int, int, int] | None:
    """Parse ``hand.csv`` ``focus_rect_after`` JSON or legacy Python-list text."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return None
    return _parse_focus_rect(parsed)


def _hand_operation_from_row(
    *,
    run_root: Path,
    operation_number: int,
    row: dict[str, str],
) -> dict[str, Any]:
    before = _resolve_run_screenshot(
        row.get("screenshot_before_path") or row.get("screenshot_name"),
        run_root,
    )
    after = _resolve_run_screenshot(row.get("screenshot_after_path"), run_root)
    return {
        "operation_number": operation_number,
        "action": row.get("action") or "",
        "args": _coerce_args(row.get("args")),
        "ok": _parse_csv_bool(row.get("ok")),
        "message": row.get("message") or "",
        "timestamp": row.get("timestamp") or None,
        "before": before,
        "after": after,
        "focus_rect_after": _parse_focus_rect_csv(row.get("focus_rect_after")),
        "foreground_rect_after": _parse_focus_rect_csv(row.get("foreground_rect_after")),
    }


_MISSING = object()


def _step_verify_meta_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract expected outcome / verify / status from a step JSON or report step record."""
    meta: dict[str, Any] = {}
    step_timing = payload.get("step_timing")
    timing_source = step_timing if isinstance(step_timing, dict) else {}

    if "expected_outcome" in timing_source:
        expected_outcome = timing_source.get("expected_outcome")
    elif "expected_outcome" in payload:
        expected_outcome = payload.get("expected_outcome")
    else:
        expected_outcome = _MISSING
    if expected_outcome is not _MISSING:
        if isinstance(expected_outcome, str):
            meta["expected_outcome"] = expected_outcome.strip()
        else:
            meta["expected_outcome"] = None

    if "verify" in timing_source:
        verify = timing_source.get("verify")
    elif "verify" in payload:
        verify = payload.get("verify")
    else:
        verify = _MISSING
    if verify is not _MISSING:
        meta["verify"] = verify if isinstance(verify, dict) else None

    status = None
    if isinstance(timing_source.get("status"), str):
        status = timing_source.get("status")
    timing = payload.get("timing")
    if status is None and isinstance(timing, dict) and isinstance(timing.get("status"), str):
        status = timing.get("status")
    if isinstance(status, str) and status.strip():
        meta["status"] = status.strip()

    # Last baseline-match user turn attaches [live, recorded-baseline] images.
    verification = payload.get("verification")
    if isinstance(verification, list):
        for message in reversed(verification):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            images = message.get("images")
            if not isinstance(images, list) or len(images) < 2:
                continue
            live = images[0]
            baseline = images[1]
            if isinstance(live, str) and live.strip():
                meta["verify_live_path"] = live.strip()
            if isinstance(baseline, str) and baseline.strip():
                meta["verify_baseline_path"] = baseline.strip()
            break
    return meta


def _baseline_path_from_group(group: dict[str, Any]) -> str | None:
    """Prefer verify.baseline_after_path, then verification-message baseline image."""
    verify = group.get("verify")
    if isinstance(verify, dict):
        raw = verify.get("baseline_after_path")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    raw = group.get("verify_baseline_path")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _verify_live_path_from_group(group: dict[str, Any]) -> str | None:
    raw = group.get("verify_live_path")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _last_after_shot(operations: list[dict[str, Any]]) -> Path | None:
    """Screen after the step's last action that captured one."""
    for operation in reversed(operations):
        after = operation.get("after")
        if isinstance(after, Path):
            return after
    return None


def _last_live_focus_foreground(
    operations: list[dict[str, Any]] | None,
) -> tuple[
    tuple[int, int, int, int] | None,
    tuple[int, int, int, int] | None,
]:
    """Latest live focus / foreground rects captured after a hand action."""
    if not operations:
        return None, None
    for operation in reversed(operations):
        if not isinstance(operation, dict):
            continue
        focus = operation.get("focus_rect_after")
        foreground = operation.get("foreground_rect_after")
        focus_ok = isinstance(focus, tuple) and len(focus) == 4
        foreground_ok = isinstance(foreground, tuple) and len(foreground) == 4
        if focus_ok or foreground_ok:
            return (
                focus if focus_ok else None,
                foreground if foreground_ok else None,
            )
    return None, None


def _resolve_run_recording_dir(run_root: Path, report: dict[str, Any] | None) -> Path | None:
    """Find the recording folder the run replayed, tolerating relocated absolute paths."""
    from src.common.script_helper import is_recording_dir, recording_run_dir

    candidates: list[str] = []
    for payload in (report, _resolve_script_metadata(run_root)):
        if not isinstance(payload, dict):
            continue
        raw = payload.get("script_path")
        if isinstance(raw, str) and raw.strip():
            candidates.append(raw.strip())
    for raw in candidates:
        recording = recording_run_dir(Path(raw))
        if recording is not None:
            return recording
        name = Path(raw).name
        if not name:
            continue
        for recordings_root in _recording_roots_for_remap(run_root):
            mapped = recordings_root / name
            if is_recording_dir(mapped):
                return mapped
    return None


def _ordered_step_goals(groups: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """First goal seen for each script step index, in execution order (retries collapse)."""
    ordered: list[tuple[int, str]] = []
    seen: set[int] = set()
    for group in groups:
        step_index = group.get("script_step_index")
        goal = group.get("goal")
        if not isinstance(step_index, int) or step_index in seen:
            continue
        seen.add(step_index)
        ordered.append((step_index, goal.strip() if isinstance(goal, str) else ""))
    return ordered


def _recording_baselines_by_step(
    run_root: Path,
    report: dict[str, Any] | None,
    groups: list[dict[str, Any]],
) -> dict[int, str]:
    """Recorded after-screenshots per script step index, for report-only comparison.

    Independent of the per-step verification checkbox, so the report can show the recorded
    baseline next to the live screen even when vision verification was skipped. Steps are
    matched to recording lines by goal text, which keeps old runs aligned after the script
    gained or lost a step.
    """
    recording = _resolve_run_recording_dir(run_root, report)
    if recording is None:
        return {}
    from src.common.script_helper import (
        collect_recording_baseline_after_paths,
        collect_recording_instructions,
    )

    try:
        instructions, _ = collect_recording_instructions(recording)
        baselines = collect_recording_baseline_after_paths(recording, include_disabled=True)
    except (OSError, ValueError):
        return {}
    if len(instructions) != len(baselines):
        return {}
    step_goals = _ordered_step_goals(groups)
    matcher = SequenceMatcher(
        a=[goal for _, goal in step_goals],
        b=[instruction.strip() for instruction in instructions],
        autojunk=False,
    )
    resolved: dict[int, str] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            step_index = step_goals[block.a + offset][0]
            baseline = baselines[block.b + offset]
            if step_index not in resolved and isinstance(baseline, str) and baseline.strip():
                resolved[step_index] = baseline.strip()
    return resolved


def _recording_baseline_for_group(group: dict[str, Any], baselines: dict[int, str]) -> str | None:
    step_index = group.get("script_step_index")
    if not isinstance(step_index, int):
        return None
    return baselines.get(step_index)


def _recording_edit_targets_by_step(
    run_root: Path,
    report: dict[str, Any] | None,
    groups: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Recording event per script step, so a replay report can edit that event.

    Matched the same way as recorded after-screenshots: goal text against the
    recording instruction, so a shifted script does not attach the wrong event.
    Retries share one script step index and therefore the same recording event.
    """
    recording = _resolve_run_recording_dir(run_root, report)
    if recording is None:
        return {}
    from src.common.script_helper import _iter_recording_instructions

    try:
        rows = _iter_recording_instructions(recording)
        events = _load_recording_events(recording)
    except (OSError, ValueError):
        return {}
    if not rows:
        return {}
    events_by_index: dict[int, dict[str, Any]] = {}
    next_by_index: dict[int, dict[str, Any] | None] = {}
    for position, event in enumerate(events):
        raw_index = event.get("index")
        if not isinstance(raw_index, int):
            continue
        events_by_index[raw_index] = event
        next_by_index[raw_index] = events[position + 1] if position + 1 < len(events) else None
    step_goals = _ordered_step_goals(groups)
    matcher = SequenceMatcher(
        a=[goal for _, goal in step_goals],
        b=[instruction for _index, instruction, _analysis in rows],
        autojunk=False,
    )
    resolved: dict[int, dict[str, Any]] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            step_index = step_goals[block.a + offset][0]
            event_index, _instruction, analysis = rows[block.b + offset]
            if step_index in resolved or not isinstance(analysis, dict):
                continue
            event = events_by_index.get(event_index)
            if not isinstance(event, dict):
                continue
            resolved[step_index] = {
                "recording": recording,
                "event": event,
                "next_event": next_by_index.get(event_index),
                "analysis": analysis,
            }
    return resolved


def _recording_analyses_by_step(
    run_root: Path,
    report: dict[str, Any] | None,
    groups: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Recording analysis per script step, including every verify condition.

    Matched the same way as recorded after-screenshots: goal text against the
    recording instruction, so a shifted script does not attach the wrong checks.
    """
    return {
        step_index: target["analysis"]
        for step_index, target in _recording_edit_targets_by_step(
            run_root,
            report,
            groups,
        ).items()
        if isinstance(target.get("analysis"), dict)
    }


def _recording_target_for_group(
    group: dict[str, Any],
    targets: dict[int, dict[str, Any]],
) -> dict[str, Any] | None:
    step_index = group.get("script_step_index")
    if not isinstance(step_index, int):
        return None
    target = targets.get(step_index)
    return target if isinstance(target, dict) else None


def _recording_analysis_for_group(
    group: dict[str, Any],
    analyses: dict[int, dict[str, Any]],
) -> dict[str, Any] | None:
    step_index = group.get("script_step_index")
    if not isinstance(step_index, int):
        return None
    analysis = analyses.get(step_index)
    return analysis if isinstance(analysis, dict) else None


def _load_step_verify_meta(run_root: Path) -> dict[tuple[int, int], dict[str, Any]]:
    """Load verification metadata from ``steps/*.json`` (source of truth for debugging)."""
    steps_dir = run_root / "steps"
    if not steps_dir.is_dir():
        return {}
    one_based = step_filenames_are_one_based(steps_dir)
    loaded: dict[tuple[int, int], dict[str, Any]] = {}
    for path in sorted(steps_dir.glob("*.json")):
        key = parse_step_artifact_stem(path.stem, one_based=one_based)
        if key is None:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            loaded[key] = _step_verify_meta_from_payload(payload)
    return loaded


def _load_instruction_groups(run_root: Path) -> list[dict[str, Any]]:
    hand_rows = _iter_hand_csv_rows(run_root)
    if not hand_rows:
        return []

    report = _load_session_report_data(run_root)
    steps = report.get("steps") if isinstance(report.get("steps"), list) else []
    tool_results = (
        report.get("tool_results") if isinstance(report.get("tool_results"), list) else []
    )
    step_file_meta = _load_step_verify_meta(run_root)

    order: list[tuple[int, int]] = []
    goals: dict[tuple[int, int], str] = {}
    verify_meta: dict[tuple[int, int], dict[str, Any]] = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        transcript_counter = step.get("transcript_counter")
        script_step_index = step.get("script_step_index")
        if not isinstance(transcript_counter, int) or not isinstance(script_step_index, int):
            continue
        key = (transcript_counter, script_step_index)
        if key not in goals:
            order.append(key)
        goal = step.get("goal")
        if isinstance(goal, str) and goal.strip():
            goals[key] = goal.strip()
        report_meta = _step_verify_meta_from_payload(step)
        file_meta = step_file_meta.get(key, {})
        # Prefer step JSON (always current) over an older report.json.
        verify_meta[key] = {**report_meta, **file_meta} if file_meta else report_meta

    for key, file_meta in step_file_meta.items():
        if key not in verify_meta:
            verify_meta[key] = file_meta

    operations = [
        _hand_operation_from_row(run_root=run_root, operation_number=index, row=row)
        for index, row in enumerate(hand_rows, start=1)
    ]

    if not order:
        return [{"goal": _FALLBACK_GOAL, "operations": operations}]

    groups: dict[tuple[int, int], list[dict[str, Any]]] = {key: [] for key in order}
    ungrouped: list[dict[str, Any]] = []

    tool_key_by_timestamp: dict[str, tuple[int, int]] = {}
    for tool in tool_results:
        if not isinstance(tool, dict):
            continue
        transcript_counter = tool.get("transcript_counter")
        script_step_index = tool.get("script_step_index")
        timestamp_key = _normalize_timestamp_key(tool.get("timestamp_utc"))
        if (
            isinstance(transcript_counter, int)
            and isinstance(script_step_index, int)
            and timestamp_key is not None
        ):
            tool_key_by_timestamp[timestamp_key] = (transcript_counter, script_step_index)

    for operation in operations:
        timestamp_key = _normalize_timestamp_key(operation.get("timestamp"))
        key = tool_key_by_timestamp.get(timestamp_key or "")
        if key is not None and key in groups:
            groups[key].append(operation)
        else:
            ungrouped.append(operation)

    grouped: list[dict[str, Any]] = []
    for key in order:
        goal = goals.get(key) or f"指令 {key[0] + 1}"
        entry: dict[str, Any] = {"goal": goal, "operations": groups[key]}
        entry.update(verify_meta.get(key, {}))
        entry["script_step_index"] = key[1]
        grouped.append(entry)

    if ungrouped:
        grouped.append({"goal": _UNGROUPED_GOAL, "operations": ungrouped})

    return grouped
