"""Insert a new recording event after an existing one."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

from src.common.io_utils import read_json, write_json
from src.common.run_control import mark_recording_replay_dirty
from src.common.script_helper import (
    invalidate_recording_replay_cache,
)
from src.common.session_html import (
    recording_event_json_paths,
    write_recording_html_from_run,
)
from src.recorder.analyze import (
    instruction_for_key,
    instruction_for_scroll,
    instruction_for_text_input,
    use_expected_outcome_enabled,
)
from src.recorder.models import (
    POINTER_EVENT_KINDS,
    RecordedEvent,
    event_json_path,
    next_recording_event_index,
    screenshot_path_for_event,
    utc_now_iso,
)
from src.common.runs_report_server._constants import (
    _EXPECTED_OUTCOME_MAX_LEN,
    _INSTRUCTION_MAX_LEN,
    _ADDABLE_EVENT_KINDS,
)
from src.common.runs_report_server._shared import (
    _persist_analysis_with_tool_calls,
    _rebuild_report_instructions,
)
from src.common.runs_report_server.run_folders import (
    resolve_deletable_run_folder,
)
from src.common.runs_report_server.event_delete import (
    _resolve_event_media_path,
    _rewrite_session_event_list,
)


def _optional_stripped_str(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    return cleaned or None


def _parse_after_event_index(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("invalid after_event_index")
    if value < 0:
        raise ValueError("invalid after_event_index")
    return value


def _parse_hotkey_keys(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [item.strip() for item in value.replace(",", "+").split("+") if item.strip()]
    elif isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError("keys must be a string or list")
    return parts or None


def _parse_scroll_delta(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("invalid scroll_delta")
    if value == 0:
        raise ValueError("scroll_delta must be non-zero")
    return value


def _parse_duration_seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("invalid duration_seconds")
    if value <= 0:
        raise ValueError("duration_seconds must be positive")
    return float(value)


def _parse_condition_presence(value: Any) -> str:
    if value is None:
        return "has"
    if not isinstance(value, str):
        raise ValueError("invalid presence")
    cleaned = value.strip().lower()
    if cleaned in {"has", "有", "visible", "exists"}:
        return "has"
    if cleaned in {"missing", "沒有", "not_visible", "absent", "none"}:
        return "missing"
    raise ValueError("presence must be has or missing")


def _instruction_for_condition(
    *,
    presence: str,
    target: str,
    then_action: str | None,
) -> str:
    prefix = "如果畫面上沒有" if presence == "missing" else "如果畫面上有"
    if then_action:
        return f"{prefix}{target}，則{then_action}"
    return f"{prefix}{target}"


def _next_recording_event_index(run_dir: Path) -> int:
    return next_recording_event_index(run_dir)


def _copy_previous_screenshot(
    run_dir: Path,
    source_event: dict[str, Any] | None,
    dest_index: int,
) -> str:
    if not isinstance(source_event, dict):
        return ""
    src = _resolve_event_media_path(run_dir, source_event.get("screenshot_path"))
    if src is None or not src.is_file():
        raw_index = source_event.get("index")
        if isinstance(raw_index, int) and raw_index > 0:
            fallback = screenshot_path_for_event(run_dir, raw_index)
            if fallback.is_file():
                src = fallback
    if src is None or not src.is_file():
        return ""
    dest = screenshot_path_for_event(run_dir, dest_index)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    try:
        return dest.relative_to(run_dir).as_posix()
    except ValueError:
        return str(dest)


def _monitor_index_from_event(source_event: dict[str, Any] | None) -> int | None:
    if not isinstance(source_event, dict):
        return None
    raw = source_event.get("monitor_index")
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw


def _monitor_offset_from_event(
    source_event: dict[str, Any] | None,
) -> tuple[int, int] | None:
    if not isinstance(source_event, dict):
        return None
    raw = source_event.get("monitor_offset")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        return int(raw[0]), int(raw[1])
    except (TypeError, ValueError):
        return None


def _candidate_center_xy(candidate: dict[str, Any]) -> tuple[int, int] | None:
    center = candidate.get("center")
    if isinstance(center, (list, tuple)) and len(center) == 2:
        try:
            return int(center[0]), int(center[1])
        except (TypeError, ValueError):
            return None
    bbox = candidate.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x, y, w, h = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        except (TypeError, ValueError):
            return None
        return x + w // 2, y + h // 2
    return None


def _clear_analysis_wait_instruction(run_dir: Path, event_index: int) -> None:
    """Drop a virtual ``wait_instruction`` so a real wait event is not duplicated."""
    if event_index < 1:
        return
    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict) or "wait_instruction" not in analysis:
        return
    analysis.pop("wait_instruction", None)
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)


def _instruction_for_added_event(
    *,
    kind: str,
    instruction: str | None,
    text: str | None,
    key: str | None,
    keys: list[str] | None,
    scroll_delta: int | None,
    duration_seconds: float | None,
    presence: str | None = None,
    then_action: str | None = None,
) -> str:
    if instruction:
        return instruction
    placeholder = RecordedEvent(index=1, timestamp_utc=utc_now_iso(), kind=kind)
    if kind == "text_input":
        generated = instruction_for_text_input(text or "")
    elif kind in {"key_press", "hotkey"}:
        placeholder.key = key
        placeholder.keys = keys
        generated = instruction_for_key(placeholder)
    elif kind == "scroll":
        placeholder.scroll_delta = scroll_delta
        generated = instruction_for_scroll(placeholder, {})
    elif kind == "wait" and duration_seconds is not None:
        generated = f"等待 {math.ceil(duration_seconds)} 秒"
    elif kind == "condition" and text:
        generated = _instruction_for_condition(
            presence=presence or "has",
            target=text,
            then_action=then_action,
        )
    else:
        generated = None
    if not generated:
        raise ValueError("instruction is empty")
    return generated


def add_recording_event(
    runs_root: Path,
    run_id: str,
    *,
    kind: Any,
    after_event_index: Any = None,
    instruction: Any = None,
    expected_outcome: Any = None,
    text: Any = None,
    key: Any = None,
    keys: Any = None,
    scroll_delta: Any = None,
    duration_seconds: Any = None,
    presence: Any = None,
    then_action: Any = None,
) -> dict[str, Any]:
    """Insert a user-authored recording event and rebuild report/HTML artifacts."""
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("kind is required")
    kind = kind.strip()
    if kind not in _ADDABLE_EVENT_KINDS:
        raise ValueError("unknown kind")

    after = _parse_after_event_index(after_event_index)
    ordered_paths = recording_event_json_paths(run_dir)
    ordered_rels = [path.relative_to(run_dir).as_posix() for path in ordered_paths]
    if after is not None and after > 0:
        after_rel = event_json_path(run_dir, after).relative_to(run_dir).as_posix()
        if after_rel not in ordered_rels:
            raise ValueError("after_event_index not found")

    typed_text = _optional_stripped_str(text, field_name="text")
    key_name = _optional_stripped_str(key, field_name="key")
    hotkey_keys = _parse_hotkey_keys(keys)
    parsed_scroll = _parse_scroll_delta(scroll_delta)
    parsed_duration = _parse_duration_seconds(duration_seconds)
    parsed_instruction = _optional_stripped_str(instruction, field_name="instruction")
    parsed_then = _optional_stripped_str(then_action, field_name="then_action")
    parsed_presence: str | None = None
    if parsed_instruction is not None and len(parsed_instruction) > _INSTRUCTION_MAX_LEN:
        raise ValueError("instruction is too long")
    if not isinstance(expected_outcome, (str, type(None))):
        raise ValueError("expected_outcome must be a string")
    if isinstance(expected_outcome, str) and len(expected_outcome) > _EXPECTED_OUTCOME_MAX_LEN:
        raise ValueError("expected_outcome is too long")
    cleaned_outcome = expected_outcome.strip() if isinstance(expected_outcome, str) else None
    cleaned_outcome = cleaned_outcome or None

    click_count: int | None = None
    button: str | None = None
    if kind == "click":
        click_count = 1
        button = "left"
        if not parsed_instruction:
            raise ValueError("instruction is empty")
    elif kind == "double_click":
        click_count = 2
        button = "left"
        if not parsed_instruction:
            raise ValueError("instruction is empty")
    elif kind == "right_click":
        button = "right"
        if not parsed_instruction:
            raise ValueError("instruction is empty")
    elif kind == "text_input":
        if not typed_text:
            raise ValueError("text is empty")
    elif kind == "key_press":
        if not key_name:
            raise ValueError("key is empty")
    elif kind == "hotkey":
        if not hotkey_keys:
            raise ValueError("keys is empty")
    elif kind == "scroll":
        if parsed_scroll is None:
            raise ValueError("scroll_delta is required")
    elif kind == "wait":
        if parsed_duration is None:
            raise ValueError("duration_seconds is required")
    elif kind == "condition":
        if not typed_text:
            raise ValueError("text is empty")
        parsed_presence = _parse_condition_presence(presence)
    elif kind == "manual":
        if not parsed_instruction:
            raise ValueError("instruction is empty")

    resolved_instruction = _instruction_for_added_event(
        kind=kind,
        instruction=parsed_instruction,
        text=typed_text,
        key=key_name,
        keys=hotkey_keys,
        scroll_delta=parsed_scroll,
        duration_seconds=parsed_duration,
        presence=parsed_presence,
        then_action=parsed_then,
    )
    if len(resolved_instruction) > _INSTRUCTION_MAX_LEN:
        raise ValueError("instruction is too long")

    new_index = _next_recording_event_index(run_dir)
    previous_event: dict[str, Any] | None = None
    if after is None and ordered_paths:
        previous_event = read_json(ordered_paths[-1], None)
        previous_event = previous_event if isinstance(previous_event, dict) else None
    elif after is not None and after > 0:
        previous_event = read_json(event_json_path(run_dir, after), None)
        previous_event = previous_event if isinstance(previous_event, dict) else None
    screenshot_rel = _copy_previous_screenshot(run_dir, previous_event, new_index)

    if kind == "wait":
        # Materializing a wait before the next step should replace any virtual wait line.
        follow_index: int | None = None
        if after is None:
            follow_index = None
        elif after == 0:
            if ordered_paths:
                first = read_json(ordered_paths[0], None)
                if isinstance(first, dict) and isinstance(first.get("index"), int):
                    follow_index = first["index"]
        else:
            after_rel = event_json_path(run_dir, after).relative_to(run_dir).as_posix()
            try:
                after_pos = ordered_rels.index(after_rel)
            except ValueError:
                after_pos = -1
            if 0 <= after_pos < len(ordered_rels) - 1:
                following = read_json(run_dir / ordered_rels[after_pos + 1], None)
                if isinstance(following, dict) and isinstance(following.get("index"), int):
                    follow_index = following["index"]
        if follow_index is not None:
            _clear_analysis_wait_instruction(run_dir, follow_index)

    event = RecordedEvent(
        index=new_index,
        timestamp_utc=utc_now_iso(),
        kind=kind,
        button=button,
        key=key_name,
        keys=hotkey_keys,
        text=typed_text,
        scroll_delta=parsed_scroll,
        duration_seconds=parsed_duration,
        click_count=click_count,
        screenshot_path=screenshot_rel,
        monitor_index=_monitor_index_from_event(previous_event) if kind in POINTER_EVENT_KINDS else None,
        monitor_offset=_monitor_offset_from_event(previous_event) if kind in POINTER_EVENT_KINDS else None,
    )
    event_payload = event.to_dict()
    if kind == "condition":
        event_payload["presence"] = parsed_presence or "has"
        if parsed_then:
            event_payload["then_action"] = parsed_then
    (run_dir / "events").mkdir(parents=True, exist_ok=True)
    (run_dir / "analysis").mkdir(parents=True, exist_ok=True)
    write_json(event_json_path(run_dir, new_index), event_payload)
    analysis_payload: dict[str, Any] = {
        "event_index": new_index,
        "instruction": resolved_instruction,
        "expected_outcome": cleaned_outcome,
        "use_expected_outcome": use_expected_outcome_enabled(
            {"expected_outcome": cleaned_outcome}
        ),
    }
    _persist_analysis_with_tool_calls(
        run_dir,
        run_dir / "analysis" / f"event_{new_index:03d}.json",
        analysis_payload,
        event=event,
        event_index=new_index,
    )

    new_rel = event_json_path(run_dir, new_index).relative_to(run_dir).as_posix()
    if after is None:
        ordered_rels.append(new_rel)
    elif after == 0:
        ordered_rels.insert(0, new_rel)
    else:
        after_rel = event_json_path(run_dir, after).relative_to(run_dir).as_posix()
        ordered_rels.insert(ordered_rels.index(after_rel) + 1, new_rel)
    remaining = _rewrite_session_event_list(
        run_dir,
        [run_dir / rel for rel in ordered_rels],
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    report["recorded"] = remaining
    if "processed" in report:
        report["processed"] = remaining
    if "cached" in report:
        analysis_dir = run_dir / "analysis"
        report["cached"] = (
            len(list(analysis_dir.glob("event_*.json"))) if analysis_dir.is_dir() else 0
        )
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)
    write_recording_html_from_run(run_dir, update_index=True)
    return {
        "event_index": new_index,
        "remaining": remaining,
        "instruction": resolved_instruction,
    }
