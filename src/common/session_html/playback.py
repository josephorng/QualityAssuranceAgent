"""Playback frames for session and recording pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.common.session_html._constants import (
    _FALLBACK_GOAL,
)
from src.common.session_html.screenshots import (
    _relative_img_src,
    _focus_rect_for_screenshot,
    _foreground_rect_for_screenshot,
    _display_screenshot_with_focus_rect,
    _cursor_xy_from_args,
    _LIVE_POINTER_OVERLAY_ACTIONS,
    _with_prior_live_overlay_args,
    _resolve_recording_click_overlays,
    _local_cursor_for_screenshot,
)
from src.common.session_html.session_render import (
    _session_click_overlays_for_operation,
)
from src.common.session_html.recording_data import (
    _resolve_recording_screenshot,
    _recording_kind_label,
    _load_recording_analysis,
)


def _recording_event_title(run_root: Path, event: dict[str, Any]) -> str:
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    instruction = ""
    if index:
        analysis = _load_recording_analysis(run_root, index)
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str) and raw_instruction.strip():
                instruction = raw_instruction.strip()
    if instruction:
        return instruction
    return _recording_kind_label(str(event.get("kind") or ""), event.get("click_count"))


def _recording_playback_frames(
    run_root: Path,
    events: list[dict[str, Any]],
    final_after_screenshot: str | None,
) -> list[dict[str, Any]]:
    """One frame per event screenshot, plus a distinct final-after shot."""
    frames: list[dict[str, Any]] = []
    last_resolved: Path | None = None
    for display_index, event in enumerate(events, start=1):
        shot = _resolve_recording_screenshot(str(event.get("screenshot_path") or ""), run_root)
        focus = _focus_rect_for_screenshot(event, shot, use_end=False)
        foreground = _foreground_rect_for_screenshot(
            event, shot, after=False, use_end=False, run_root=run_root
        )
        cursor = _local_cursor_for_screenshot(event, shot, use_end=False)
        raw_index = event.get("index")
        analysis = (
            _load_recording_analysis(run_root, raw_index)
            if isinstance(raw_index, int)
            else None
        )
        target, landmarks, peers = _resolve_recording_click_overlays(
            recording_root=run_root,
            event=event,
            analysis=analysis if isinstance(analysis, dict) else None,
            screenshot=shot,
            use_end=False,
        )
        display = _display_screenshot_with_focus_rect(
            shot,
            run_root,
            focus_rect=focus,
            cursor_xy=cursor,
            foreground_rect=foreground,
            target_rect=target,
            peer_rects=peers,
            landmarks=landmarks,
        )
        src = _relative_img_src(display, run_root)
        if shot is None or src is None:
            continue
        index = raw_index if isinstance(raw_index, int) else 0
        frames.append(
            {
                "src": src,
                "label": _recording_event_title(run_root, event),
                "anchor": f"event-{index}",
                "step": display_index,
            }
        )
        last_resolved = shot.resolve()
    if final_after_screenshot:
        final_shot = _resolve_recording_screenshot(final_after_screenshot, run_root)
        final_src = _relative_img_src(final_shot, run_root)
        if final_shot is not None and final_src is not None:
            resolved = final_shot.resolve()
            if last_resolved is None or resolved != last_resolved:
                frames.append(
                    {
                        "src": final_src,
                        "label": "完成",
                        "anchor": "",
                        "step": None,
                    }
                )
    return frames


def _operation_playback_shot(operation: dict[str, Any]) -> Path | None:
    """Screenshot that shows the action itself.

    Click often reuses the previous move's before image, so the before shot
    hides the move. The after shot is the screen once that action has happened.
    """
    after = operation.get("after")
    if isinstance(after, Path):
        return after
    before = operation.get("before")
    if isinstance(before, Path):
        return before
    return None


def _operation_playback_label(step_label: str, operation: dict[str, Any]) -> str:
    action = operation.get("action")
    action_text = action.strip() if isinstance(action, str) else ""
    if step_label and action_text:
        return f"{step_label} · {action_text}"
    return action_text or step_label


def _extend_operation_playback_frames(
    frames: list[dict[str, Any]],
    *,
    run_root: Path,
    operations: list[Any],
    label: str,
    anchor: str,
    step: int,
) -> None:
    """Append one frame per action, using that action's after screenshot."""
    live_ops = _with_prior_live_overlay_args(
        [op for op in operations if isinstance(op, dict)]
    )
    for operation in live_ops:
        shot = _operation_playback_shot(operation)
        if not isinstance(shot, Path):
            continue
        live_focus = operation.get("focus_rect_after")
        if not (isinstance(live_focus, tuple) and len(live_focus) == 4):
            live_focus = None
        live_foreground = operation.get("foreground_rect_after")
        if not (isinstance(live_foreground, tuple) and len(live_foreground) == 4):
            live_foreground = None
        args = operation.get("args")
        live_cursor = _cursor_xy_from_args(args)
        target = None
        landmarks: list[dict[str, Any]] = []
        peers: list[tuple[int, int, int, int]] = []
        action = str(operation.get("action") or "")
        if action in _LIVE_POINTER_OVERLAY_ACTIONS:
            target, landmarks, peers = _session_click_overlays_for_operation(
                operation=operation
            )
        display = _display_screenshot_with_focus_rect(
            shot,
            run_root,
            focus_rect=live_focus,
            cursor_xy=None if live_focus is not None else live_cursor,
            foreground_rect=live_foreground,
            target_rect=target,
            peer_rects=peers,
            landmarks=landmarks,
        )
        src = _relative_img_src(display, run_root)
        if src is None:
            continue
        frames.append(
            {
                "src": src,
                "label": _operation_playback_label(label, operation),
                "anchor": anchor,
                "step": step,
            }
        )


def _session_playback_frames(
    *,
    run_root: Path,
    instruction_groups: list[dict[str, Any]],
    smart_cycles: Any,
    smart_actor_count: int,
) -> list[dict[str, Any]]:
    """One frame per hand action, in the same order as the steps tab."""
    frames: list[dict[str, Any]] = []
    actor_group_index = 0
    shown = 0
    if isinstance(smart_cycles, list):
        for cycle in smart_cycles:
            if not isinstance(cycle, dict):
                continue
            shown += 1
            plan = cycle.get("plan") if isinstance(cycle.get("plan"), dict) else {}
            act = cycle.get("act") if isinstance(cycle.get("act"), dict) else {}
            instruction = plan.get("instruction") or act.get("instruction") or "—"
            label = str(instruction).strip() or "—"
            raw_number = cycle.get("cycle")
            step = raw_number if isinstance(raw_number, int) and raw_number > 0 else shown
            operations: list[Any] = []
            if act:
                group = (
                    instruction_groups[actor_group_index]
                    if actor_group_index < len(instruction_groups)
                    else None
                )
                actor_group_index += 1
                if isinstance(group, dict) and isinstance(group.get("operations"), list):
                    operations = group["operations"]
            _extend_operation_playback_frames(
                frames,
                run_root=run_root,
                operations=operations,
                label=label,
                anchor=f"smart-cycle-{shown}",
                step=step,
            )
    remaining = instruction_groups[min(smart_actor_count, len(instruction_groups)) :]
    for step_number, group in enumerate(remaining, start=smart_actor_count + 1):
        if not isinstance(group, dict):
            continue
        goal = group.get("goal")
        label = goal.strip() if isinstance(goal, str) and goal.strip() else _FALLBACK_GOAL
        operations = group.get("operations") if isinstance(group.get("operations"), list) else []
        _extend_operation_playback_frames(
            frames,
            run_root=run_root,
            operations=operations,
            label=label,
            anchor=f"step-{step_number}",
            step=step_number,
        )
    return frames


def _render_recording_playback_html(frames: list[dict[str, Any]]) -> str:
    if not frames:
        return '<p class="empty">尚無截圖。</p>'
    payload = json.dumps(frames, ensure_ascii=False).replace("<", "\\u003c")
    return (
        '<div class="playback" id="recording-playback">'
        '<div class="playback-frame">'
        '<img id="playback-image" alt="">'
        "</div>"
        '<p class="playback-caption" id="playback-caption"></p>'
        '<div class="playback-controls">'
        '<button type="button" id="playback-prev">上一步</button>'
        '<button type="button" id="playback-toggle">播放</button>'
        '<button type="button" id="playback-next">下一步</button>'
        '<button type="button" id="playback-goto">前往步驟</button>'
        "</div>"
        "</div>"
        f'<script type="application/json" id="recording-playback-frames">{payload}</script>'
    )
