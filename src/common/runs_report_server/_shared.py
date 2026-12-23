"""Helpers shared by the recording event edit endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.io_utils import read_json, write_json
from src.common.nearby_side import (
    NearbyHint,
    normalize_nearby_hints,
)
from src.common.run_control import mark_recording_replay_dirty
from src.common.script_helper import (
    collect_recording_instructions,
    invalidate_recording_replay_cache,
)
from src.recorder.models import (
    RecordedEvent,
    event_json_path,
)
from src.recorder.vision_context import (
    format_drag_candidate_anchor,
)


def _persist_analysis_with_tool_calls(
    run_dir: Path,
    analysis_path: Path,
    analysis: dict[str, Any],
    *,
    event: RecordedEvent | None = None,
    event_index: int | None = None,
) -> None:
    """Write analysis JSON with recompiled ``tool_calls`` and rebuild recording cache."""
    from src.recorder.compile_tool_calls import (
        rebuild_recording_instruction_tool_cache,
        set_analysis_tool_calls,
    )

    resolved_event = event
    if resolved_event is None:
        index = event_index
        if index is None:
            raw_index = analysis.get("event_index")
            index = raw_index if isinstance(raw_index, int) else None
        if isinstance(index, int):
            payload = read_json(event_json_path(run_dir, index), None)
            if isinstance(payload, dict):
                resolved_event = RecordedEvent.from_dict(payload)
    if resolved_event is not None:
        set_analysis_tool_calls(analysis, resolved_event, run_dir=run_dir)
    else:
        analysis.pop("tool_calls", None)
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)
    rebuild_recording_instruction_tool_cache(run_dir)


def _hints_from_selected_payload(raw: Any) -> list[NearbyHint]:
    if not isinstance(raw, list):
        return []
    return normalize_nearby_hints(raw)


def _drop_primary_from_hints(
    hints: list[NearbyHint],
    vision: dict[str, Any],
) -> list[NearbyHint]:
    """Omit landmarks that duplicate the primary target label."""
    candidates = vision.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return hints
    primary_label = format_drag_candidate_anchor(candidates[0])
    if not primary_label:
        return hints
    return [hint for hint in hints if hint.label != primary_label]


def _load_recording_event_kind(run_dir: Path, event_index: int) -> str:
    event_path = run_dir / "events" / f"event_{event_index:03d}.json"
    payload = read_json(event_path, {})
    if isinstance(payload, dict):
        kind = payload.get("kind")
        if isinstance(kind, str) and kind.strip():
            return kind.strip()
    return ""


def _rebuild_report_instructions(run_dir: Path, report: dict[str, Any]) -> list[str]:
    """Rebuild ``instructions`` / ``expected_outcomes`` from analysis files (preserves wait lines)."""
    instructions, expected_outcomes = collect_recording_instructions(run_dir)
    report["instructions"] = instructions
    report["expected_outcomes"] = expected_outcomes
    return instructions
