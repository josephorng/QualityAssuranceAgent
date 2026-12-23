"""Edit recording events: landmarks, text, instruction, verification, fail policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cua_mcp.char_target import parse_char_target_instruction
from src.common.io_utils import read_json, write_json
from src.recorder.window_snapshot import (
    normalize_window_verify_disabled,
)
from src.common.nearby_side import (
    apply_nearby_landmarks,
    extract_nearby_hints_from_instruction,
)
from src.common.run_control import mark_recording_replay_dirty
from src.common.script_helper import (
    invalidate_recording_replay_cache,
)
from src.common.session_html import (
    recording_event_json_paths,
    window_verify_check_rows,
    write_recording_html_from_run,
)
from src.recorder.analyze import (
    instruction_for_text_input,
    rebuild_pointer_instruction,
    use_char_target_enabled,
)
from src.recorder.models import (
    RecordedEvent,
    event_json_path,
)
from src.recorder.vision_context import (
    drag_end_vision,
    drag_end_yolo_suffix,
    primary_candidate_char_target,
    reorder_yolo_ocr_primary,
    vision_from_yolo_ocr,
)
from src.common.runs_report_server._constants import (
    _TYPED_TEXT_MAX_LEN,
    _EXPECTED_OUTCOME_MAX_LEN,
    _INSTRUCTION_MAX_LEN,
    _CHAR_TARGET_EVENT_KINDS,
)
from src.common.runs_report_server._shared import (
    _persist_analysis_with_tool_calls,
    _hints_from_selected_payload,
    _drop_primary_from_hints,
    _load_recording_event_kind,
    _rebuild_report_instructions,
)
from src.common.runs_report_server.run_folders import (
    resolve_deletable_run_folder,
)


def _optional_int_index(value: Any, *, field_name: str) -> int | None:
    """Parse an optional primary-target index from a JSON body field."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"invalid {field_name}")
    if value < 0:
        raise ValueError(f"invalid {field_name}")
    return value


def apply_recording_event_landmarks(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    selected: Any,
    selected_end: Any = None,
    primary_index: Any = None,
    primary_end_index: Any = None,
) -> dict[str, Any]:
    """Reformat one event instruction from selected landmarks/targets and persist.

    When ``primary_index`` / ``primary_end_index`` is provided, rebuilds the base
    instruction from the chosen YOLO/OCR candidate (reordering when the index is
    non-zero) and does not re-rank via ``ensure_click_primary_candidate``, so an
    explicit user pick is honored even when auto-ranking would prefer another
    overlapping detection. Nearby landmark checkboxes are then applied.

    Returns ``{"instruction": ..., "rebuilt": bool}``. Raises ``ValueError`` for
    invalid input.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")
    instruction = analysis.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction not found")

    kind = _load_recording_event_kind(run_dir, event_index)
    if kind not in {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "scroll",
        "drag",
        "hold",
    }:
        raise ValueError("event does not support landmarks")

    start_primary = _optional_int_index(primary_index, field_name="primary_index")
    end_primary = (
        _optional_int_index(primary_end_index, field_name="primary_end_index")
        if kind == "drag"
        else None
    )

    # Any explicit primary radio selection rebuilds from that candidate. Index 0
    # still rebuilds so a desynced instruction can catch up to the persisted
    # YOLO order. Skip ensure_click_primary_candidate so auto-ranking cannot
    # override the user's pick (e.g. icon beating single-char 「是」).
    rebuilt = False
    if start_primary is not None:
        if start_primary != 0:
            reorder_yolo_ocr_primary(run_dir, event_index, start_primary, suffix="")
        rebuilt = True

    if kind == "drag" and end_primary is not None:
        if end_primary != 0:
            reorder_yolo_ocr_primary(
                run_dir,
                event_index,
                end_primary,
                suffix=drag_end_yolo_suffix(run_dir, event_index),
            )
        rebuilt = True

    start_hints = _hints_from_selected_payload(selected)
    end_hints = _hints_from_selected_payload(selected_end) if kind == "drag" else []

    if rebuilt:
        event_path = event_json_path(run_dir, event_index)
        event_payload = read_json(event_path, None)
        if not isinstance(event_payload, dict):
            raise ValueError("event not found")
        event = RecordedEvent.from_dict(event_payload)
        vision = vision_from_yolo_ocr(run_dir, event_index, suffix="")
        destination = drag_end_vision(run_dir, event_index) if kind == "drag" else {}
        rebuilt_instruction = rebuild_pointer_instruction(
            event,
            vision,
            destination,
            include_nearby=False,
            use_char_target=use_char_target_enabled(analysis),
            promote_primary=False,
        )
        if not rebuilt_instruction:
            raise ValueError("unable to rebuild instruction for selected target")
        instruction = rebuilt_instruction
        start_hints = _drop_primary_from_hints(start_hints, vision)
        if kind == "drag":
            end_hints = _drop_primary_from_hints(end_hints, destination)
    else:
        instruction = instruction.strip()

    new_instruction = apply_nearby_landmarks(
        instruction,
        start_hints,
        kind=kind,
        end_hints=end_hints if kind == "drag" else None,
    )

    landmarks_payload: dict[str, Any] = {
        "selected": [
            {"label": hint.label, "side": hint.side.value if hint.side else None}
            for hint in start_hints
        ]
    }
    if kind == "drag":
        landmarks_payload["selected_end"] = [
            {"label": hint.label, "side": hint.side.value if hint.side else None}
            for hint in end_hints
        ]
    if start_primary is not None:
        landmarks_payload["primary_index"] = 0 if start_primary != 0 else start_primary
    if kind == "drag" and end_primary is not None:
        landmarks_payload["primary_end_index"] = (
            0 if end_primary != 0 else end_primary
        )

    analysis["instruction"] = new_instruction
    analysis["landmarks"] = landmarks_payload
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {"instruction": new_instruction, "rebuilt": rebuilt}


def _replace_ocr_choice_text(
    resolution: dict[str, Any],
    cleaned: str,
    *,
    choice_text: str | None,
) -> None:
    """Update ``ocr_text`` / ``ocr_options`` so the selected OCR choice shows ``cleaned``."""
    previous_resolved = str(resolution.get("resolved_text") or "").strip()
    old_ocr = str(resolution.get("ocr_text") or "").strip()
    target = (choice_text or "").strip() or previous_resolved or old_ocr
    resolution["ocr_text"] = cleaned
    options = resolution.get("ocr_options")
    if not isinstance(options, list):
        resolution["ocr_options"] = [cleaned]
        return
    new_options: list[str] = []
    replaced = False
    seen: set[str] = set()
    for item in options:
        text = str(item or "").strip()
        if not text:
            continue
        if not replaced and target and text == target:
            text = cleaned
            replaced = True
        if text in seen:
            continue
        seen.add(text)
        new_options.append(text)
    if not replaced and cleaned and cleaned not in seen:
        new_options.insert(0, cleaned)
    resolution["ocr_options"] = new_options


def apply_recording_event_text(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    text: Any,
    source: Any = None,
    choice_text: Any = None,
) -> dict[str, Any]:
    """Replace typed text for one ``text_input`` event and persist instruction artifacts.

    When ``source`` is ``\"ocr\"`` or ``\"recorded\"``, also update that choice so the
    HTML OCR / 鍵盤 buttons stay in sync with the applied value.

    Returns ``{"text": ..., "instruction": ..., "source": ...}``. Raises ``ValueError``
    for invalid input.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > _TYPED_TEXT_MAX_LEN:
        raise ValueError("text is too long")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text is empty")

    selected_source = ""
    if isinstance(source, str):
        selected_source = source.strip().lower()
    if selected_source and selected_source not in {"ocr", "recorded"}:
        raise ValueError("source must be ocr or recorded")
    selected_choice = choice_text.strip() if isinstance(choice_text, str) else None
    if selected_choice == "":
        selected_choice = None

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    kind = event_payload.get("kind")
    if kind != "text_input":
        raise ValueError("event does not support typed-text edits")

    previous_text = event_payload.get("text")
    event_payload["text"] = cleaned
    write_json(event_path, event_payload)

    instruction = instruction_for_text_input(cleaned)
    if instruction is None:
        raise ValueError("text is empty")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if isinstance(analysis, dict):
        analysis["instruction"] = instruction
        resolution = analysis.get("text_resolution")
        if not isinstance(resolution, dict):
            resolution = {}
            analysis["text_resolution"] = resolution
        if "recorded_text" not in resolution:
            recorded = previous_text if isinstance(previous_text, str) else cleaned
            resolution["recorded_text"] = recorded
        if selected_source == "recorded":
            resolution["recorded_text"] = cleaned
        elif selected_source == "ocr":
            _replace_ocr_choice_text(
                resolution,
                cleaned,
                choice_text=selected_choice,
            )
        resolution["resolved_text"] = cleaned
        resolution["source"] = "user"
        resolution["reason"] = "edited in recording_steps.html"
        _persist_analysis_with_tool_calls(
            run_dir,
            analysis_path,
            analysis,
            event_index=event_index,
        )

        report_path = run_dir / "report.json"
        report = read_json(report_path, {})
        if not isinstance(report, dict):
            report = {}
        _rebuild_report_instructions(run_dir, report)
        write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {
        "text": cleaned,
        "instruction": instruction,
        "source": selected_source or None,
    }


def apply_recording_event_step_fail_policy(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    skip_on_fail: Any,
    continue_only_on_fail: Any,
) -> dict[str, Any]:
    """Persist mutually exclusive fail-policy flags for one recorded event.

    Returns ``{"skip_on_fail": bool, "continue_only_on_fail": bool}``.
    Raises ``ValueError`` when both flags are true or inputs are not booleans.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(skip_on_fail, bool):
        raise ValueError("skip_on_fail must be a boolean")
    if not isinstance(continue_only_on_fail, bool):
        raise ValueError("continue_only_on_fail must be a boolean")
    if skip_on_fail and continue_only_on_fail:
        raise ValueError("skip_on_fail and continue_only_on_fail are mutually exclusive")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    analysis["skip_on_fail"] = skip_on_fail
    analysis["continue_only_on_fail"] = continue_only_on_fail
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)
    write_recording_html_from_run(run_dir, update_index=False)
    return {
        "skip_on_fail": skip_on_fail,
        "continue_only_on_fail": continue_only_on_fail,
    }


def apply_recording_event_expected_outcome(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    expected_outcome: Any,
    use_expected_outcome: Any = None,
) -> dict[str, Any]:
    """Replace verification text for one recorded event and persist artifacts.

    Empty / whitespace-only values clear ``expected_outcome`` (stored as ``null``).
    When ``use_expected_outcome`` is omitted, saving non-empty text enables verification;
    clearing text disables it. An explicit boolean toggles verification independently
    of whether outcome text is present (baseline verify still requires the flag on).
    Returns ``{"expected_outcome": str|None, "use_expected_outcome": bool}``.
    Raises ``ValueError`` for invalid input.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(expected_outcome, str):
        raise ValueError("expected_outcome must be a string")
    if len(expected_outcome) > _EXPECTED_OUTCOME_MAX_LEN:
        raise ValueError("expected_outcome is too long")
    cleaned = expected_outcome.strip() or None
    if use_expected_outcome is not None and not isinstance(use_expected_outcome, bool):
        raise ValueError("use_expected_outcome must be a boolean")
    if use_expected_outcome is None:
        enabled = bool(cleaned)
    else:
        enabled = use_expected_outcome

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    analysis["expected_outcome"] = cleaned
    analysis["use_expected_outcome"] = enabled
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {"expected_outcome": cleaned, "use_expected_outcome": enabled}


def apply_recording_event_verify_conditions(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    disabled: Any,
) -> dict[str, Any]:
    """Persist which window/signal checks are unchecked for one recorded event.

    ``disabled`` is a list of ``key`` or ``key:index`` selectors. An empty list
    checks every condition again. Replay skips the stored selectors. Synthetic
    ``click_window`` from tool args is allowed even when absent from
    ``window_verify``.
    Returns ``{"disabled": list[str]}``.
    """
    from src.recorder.window_snapshot import effective_window_verify_predicate

    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    predicate = effective_window_verify_predicate(analysis)
    normalized = normalize_window_verify_disabled(
        predicate,
        disabled,
        strict=True,
    )
    if normalized:
        analysis["window_verify_disabled"] = normalized
    else:
        analysis.pop("window_verify_disabled", None)
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)
    write_recording_html_from_run(run_dir, update_index=False)
    return {"disabled": normalized}


def _all_window_verify_selectors(analysis: dict[str, Any]) -> list[str]:
    """Selectors for every window/signal check shown on the recording page."""
    from src.recorder.window_snapshot import effective_window_verify_predicate

    raw: list[str] = []
    for key, index, _label, _value, _enabled in window_verify_check_rows(analysis):
        raw.append(key if index is None else f"{key}:{index}")
    return normalize_window_verify_disabled(
        effective_window_verify_predicate(analysis),
        raw,
        strict=False,
    )


def apply_recording_verifications(
    runs_root: Path,
    run_id: str,
    *,
    enabled: Any,
) -> dict[str, Any]:
    """Check or uncheck every verification box on every recorded step.

    ``enabled`` false clears ``use_expected_outcome`` and disables every
    window/signal condition. ``enabled`` true turns those checks back on.
    Expected-outcome text is left in place. Returns ``{"enabled": bool, "updated": int}``.
    """
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean")
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    updated = 0
    for event_path in recording_event_json_paths(run_dir):
        payload = read_json(event_path, None)
        if not isinstance(payload, dict):
            continue
        raw_index = payload.get("index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int) or raw_index < 1:
            continue
        analysis_path = run_dir / "analysis" / f"event_{raw_index:03d}.json"
        analysis = read_json(analysis_path, None)
        if not isinstance(analysis, dict):
            continue
        analysis["use_expected_outcome"] = enabled
        if enabled:
            analysis.pop("window_verify_disabled", None)
        else:
            selectors = _all_window_verify_selectors(analysis)
            if selectors:
                analysis["window_verify_disabled"] = selectors
            else:
                analysis.pop("window_verify_disabled", None)
        write_json(analysis_path, analysis)
        updated += 1

    if updated:
        mark_recording_replay_dirty()
        invalidate_recording_replay_cache(run_dir)
        report_path = run_dir / "report.json"
        report = read_json(report_path, {})
        if not isinstance(report, dict):
            report = {}
        _rebuild_report_instructions(run_dir, report)
        write_json(report_path, report)
        write_recording_html_from_run(run_dir, update_index=False)
    return {"enabled": enabled, "updated": updated}


def apply_recording_event_instruction(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    instruction: Any,
) -> dict[str, Any]:
    """Replace the hub-script instruction for one recorded event and persist artifacts."""
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(instruction, str):
        raise ValueError("instruction must be a string")
    if len(instruction) > _INSTRUCTION_MAX_LEN:
        raise ValueError("instruction is too long")
    cleaned = instruction.strip()
    if not cleaned:
        raise ValueError("instruction is empty")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        analysis = {"event_index": event_index}

    analysis["instruction"] = cleaned
    analysis["use_char_target"] = parse_char_target_instruction(cleaned) is not None
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {
        "instruction": cleaned,
        "use_char_target": analysis["use_char_target"],
    }


def apply_recording_event_char_target(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    use_char_target: Any,
) -> dict[str, Any]:
    """Rebuild one click instruction with or without the recorded character.

    Returns ``{"instruction": ..., "use_char_target": bool}``.
    Raises ``ValueError`` for invalid input.
    """
    if not isinstance(use_char_target, bool):
        raise ValueError("use_char_target must be a boolean")

    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    kind = _load_recording_event_kind(run_dir, event_index)
    if kind not in _CHAR_TARGET_EVENT_KINDS:
        raise ValueError("event does not support character targeting")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    event = RecordedEvent.from_dict(event_payload)

    vision = vision_from_yolo_ocr(run_dir, event_index, suffix="")
    if primary_candidate_char_target(vision) is None:
        raise ValueError("clicked character is not available")

    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        None,
        include_nearby=False,
        use_char_target=use_char_target,
        promote_primary=False,
    )
    if not rebuilt:
        raise ValueError("unable to rebuild instruction for character target")

    landmarks_payload = analysis.get("landmarks")
    if isinstance(landmarks_payload, dict):
        start_hints = _hints_from_selected_payload(landmarks_payload.get("selected"))
    else:
        current = analysis.get("instruction")
        start_hints = extract_nearby_hints_from_instruction(
            current if isinstance(current, str) else ""
        )

    new_instruction = apply_nearby_landmarks(rebuilt, start_hints, kind=kind)
    analysis["instruction"] = new_instruction
    analysis["use_char_target"] = use_char_target
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event=event,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {"instruction": new_instruction, "use_char_target": use_char_target}
