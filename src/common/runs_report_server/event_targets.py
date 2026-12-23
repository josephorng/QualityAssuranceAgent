"""Re-run YOLO/OCR on a recording event and pick its click target."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.io_utils import read_json, write_json
from src.common.session_html import (
    write_recording_html_from_run,
)
from src.recorder.analyze import (
    rebuild_pointer_instruction,
    use_char_target_enabled,
)
from src.recorder.models import (
    POINTER_EVENT_KINDS,
    RecordedEvent,
    event_json_path,
)
from src.recorder.vision_context import (
    candidate_bbox_key,
    local_to_global_xy,
    primary_candidate_char_target,
    reorder_yolo_ocr_primary,
    run_pointer_event_yolo_ocr,
    vision_from_yolo_ocr,
)
from src.common.runs_report_server._shared import (
    _persist_analysis_with_tool_calls,
    _rebuild_report_instructions,
)
from src.common.runs_report_server.run_folders import (
    resolve_deletable_run_folder,
)
from src.common.runs_report_server.event_add import (
    _candidate_center_xy,
)
from src.common.runs_report_server.event_edits import (
    _optional_int_index,
)


def rerun_recording_event_yolo_ocr(
    runs_root: Path,
    run_id: str,
    event_index: int,
) -> dict[str, Any]:
    """Re-run YOLO/OCR for one pointer event, rebuild the instruction, and persist.

    When the event has no ``cursor_xy``, runs a full-image detect and returns
    ``needs_pick_target=True`` without overwriting the instruction so the user
    can choose a click target next.

    Returns ``instruction``, ``detection_count``, ``candidate_count``, and
    optionally ``needs_pick_target``. Raises ``ValueError`` for invalid input
    and ``RuntimeError`` when inference fails or yields no usable targets.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    event = RecordedEvent.from_dict(event_payload)
    if event.kind not in POINTER_EVENT_KINDS:
        raise ValueError("event does not support YOLO/OCR")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        analysis = {"event_index": event_index}
    use_char_target = use_char_target_enabled(analysis)

    vision = run_pointer_event_yolo_ocr(event, run_dir=run_dir, persist_debug=True)
    yolo_error = vision.get("yolo_error")
    if yolo_error:
        raise RuntimeError(str(yolo_error))

    destination = vision.get("destination") if isinstance(vision.get("destination"), dict) else {}
    start_candidates = vision.get("candidates") if isinstance(vision.get("candidates"), list) else []
    end_candidates = (
        destination.get("candidates") if isinstance(destination.get("candidates"), list) else []
    )
    if not start_candidates and (event.kind != "drag" or not end_candidates):
        raise RuntimeError("YOLO/OCR 沒有偵測到目標。請確認 Triton 可用後再試。")

    # Manual/added pointer steps have a screenshot but no click point yet.
    if event.cursor_xy is None:
        write_recording_html_from_run(run_dir, update_index=False)
        existing = analysis.get("instruction")
        instruction = existing if isinstance(existing, str) else ""
        return {
            "instruction": instruction,
            "detection_count": int(vision.get("detection_count") or len(start_candidates)),
            "candidate_count": len(start_candidates),
            "needs_pick_target": True,
        }

    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        destination,
        include_nearby=True,
        use_char_target=use_char_target,
    )
    if not rebuilt:
        raise RuntimeError("已寫入 YOLO/OCR，但無法自動重建指令。")

    analysis["instruction"] = rebuilt
    analysis["vision"] = {
        "used_vision": vision.get("used_vision"),
        "candidate_text": vision.get("candidate_text"),
    }
    analysis.pop("landmarks", None)
    from src.recorder.uia_replay_repair import (
        apply_in_hub_twin_to_analysis,
        build_yolo_ocr_fallback_from_vision,
    )

    rebuilt_twin = build_yolo_ocr_fallback_from_vision(event, vision, run_dir=run_dir)
    if rebuilt_twin is not None:
        analysis["yolo_ocr_fallback"] = rebuilt_twin
        apply_in_hub_twin_to_analysis(analysis, event, vision, run_dir=run_dir)
    else:
        analysis.pop("yolo_ocr_fallback", None)
        analysis.pop("in_hub_twin", None)
        analysis.pop("in_hub_twin_checked", None)
    if primary_candidate_char_target(vision) is not None:
        analysis["use_char_target"] = use_char_target
    else:
        analysis.pop("use_char_target", None)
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
    return {
        "instruction": rebuilt,
        "detection_count": int(vision.get("detection_count") or len(start_candidates)),
        "candidate_count": len(start_candidates),
        "needs_pick_target": False,
    }


def pick_recording_event_target(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    primary_index: Any,
) -> dict[str, Any]:
    """Set ``cursor_xy`` from a chosen detection, re-rank YOLO near it, rebuild instruction.

    Used after a null-cursor full-image detect. ``primary_index`` indexes the
    persisted ``yolo_ocr`` candidates list (before re-ranking).
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    chosen_index = _optional_int_index(primary_index, field_name="primary_index")
    if chosen_index is None:
        raise ValueError("primary_index is required")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    event = RecordedEvent.from_dict(event_payload)
    if event.kind not in POINTER_EVENT_KINDS:
        raise ValueError("event does not support pick target")
    if event.kind == "drag":
        raise ValueError("drag pick target is not supported")

    vision_before = vision_from_yolo_ocr(run_dir, event_index, suffix="")
    candidates = vision_before.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("yolo_ocr not found")
    if chosen_index >= len(candidates):
        raise ValueError("primary index out of range")
    chosen = candidates[chosen_index]
    if not isinstance(chosen, dict):
        raise ValueError("invalid candidate")
    local_center = _candidate_center_xy(chosen)
    if local_center is None:
        raise ValueError("candidate has no center")
    chosen_bbox = candidate_bbox_key(chosen)

    event.cursor_xy = local_to_global_xy(event, local_center)
    write_json(event_path, event.to_dict())

    vision = run_pointer_event_yolo_ocr(event, run_dir=run_dir, persist_debug=True)
    yolo_error = vision.get("yolo_error")
    if yolo_error:
        raise RuntimeError(str(yolo_error))
    new_candidates = vision.get("candidates") if isinstance(vision.get("candidates"), list) else []
    if not new_candidates:
        raise RuntimeError("YOLO/OCR 沒有偵測到目標。請確認 Triton 可用後再試。")

    match_index = 0
    if chosen_bbox is not None:
        for index, candidate in enumerate(new_candidates):
            if not isinstance(candidate, dict):
                continue
            if candidate_bbox_key(candidate) == chosen_bbox:
                match_index = index
                break
    if match_index != 0:
        reorder_yolo_ocr_primary(run_dir, event_index, match_index, suffix="")
        vision = vision_from_yolo_ocr(run_dir, event_index, suffix="")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        analysis = {"event_index": event_index}
    use_char_target = use_char_target_enabled(analysis)

    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        {},
        include_nearby=True,
        use_char_target=use_char_target,
    )
    if not rebuilt:
        raise RuntimeError("已設定點擊點，但無法自動重建指令。")

    analysis["instruction"] = rebuilt
    analysis["vision"] = {
        "used_vision": vision.get("used_vision"),
        "candidate_text": vision.get("candidate_text"),
    }
    analysis.pop("landmarks", None)
    from src.recorder.uia_replay_repair import (
        apply_in_hub_twin_to_analysis,
        build_yolo_ocr_fallback_from_vision,
    )

    rebuilt_twin = build_yolo_ocr_fallback_from_vision(event, vision, run_dir=run_dir)
    if rebuilt_twin is not None:
        analysis["yolo_ocr_fallback"] = rebuilt_twin
        apply_in_hub_twin_to_analysis(analysis, event, vision, run_dir=run_dir)
    else:
        analysis.pop("yolo_ocr_fallback", None)
        analysis.pop("in_hub_twin", None)
        analysis.pop("in_hub_twin_checked", None)
    if primary_candidate_char_target(vision) is not None:
        analysis["use_char_target"] = use_char_target
    else:
        analysis.pop("use_char_target", None)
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

    return {
        "instruction": rebuilt,
        "cursor_xy": list(event.cursor_xy) if event.cursor_xy else None,
        "primary_index": 0,
        "candidate_count": len(new_candidates),
    }
