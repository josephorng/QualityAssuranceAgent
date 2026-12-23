"""Render session steps: hand operations, verify panels, instruction groups."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from src.common.session_html._constants import (
    _HAND_OP_PREFIX,
)
from src.common.session_html.formatting import (
    _instruction_meta_pairs,
    _yolo_ocr_twin_instruction,
    _yolo_ocr_twin_summary_html,
    _args_without_instructions,
    _render_instruction_meta_html,
    _render_args_html,
    _timestamp_text,
    _status_text,
)
from src.common.session_html.screenshots import (
    _resolve_run_screenshot,
    _resolve_baseline_screenshot,
    _focus_rect_for_screenshot,
    _foreground_rect_for_screenshot,
    _target_bbox_xywh_from_args,
    _cursor_xy_from_args,
    _peer_bboxes_xywh_from_args,
    _landmarks_from_args,
    _LIVE_POINTER_OVERLAY_ACTIONS,
    _with_prior_live_overlay_args,
    _local_cursor_for_screenshot,
    _render_shot_html,
)
from src.common.session_html.session_data import (
    _last_after_shot,
    _last_live_focus_foreground,
)
from src.common.session_html.summary_badges import (
    _replay_paths_for_operation,
    _replay_vision_summary_badges,
    _vision_mode_summary_badges,
    _render_instruction_summary_html,
)
from src.common.session_html.recording_data import (
    _recording_kind_label,
)
from src.common.session_html.verify_conditions import (
    _render_session_verify_conditions_html,
)
from src.common.session_html.recording_editor import (
    _editor_for_recording_target,
)


def _session_click_overlays_for_operation(
    *,
    operation: dict[str, Any],
) -> tuple[
    tuple[int, int, int, int] | None,
    list[dict[str, Any]],
    list[tuple[int, int, int, int]],
]:
    """Resolve target / landmark / peer overlays from live hand-operation args."""
    from src.recorder.vision_context import bbox_xywh_to_ltrb

    args = operation.get("args")
    target: tuple[int, int, int, int] | None = None
    bbox = _target_bbox_xywh_from_args(args)
    if bbox is not None:
        target = bbox_xywh_to_ltrb(bbox)
    landmarks = _landmarks_from_args(args)
    peers = [
        bbox_xywh_to_ltrb(peer)
        for peer in _peer_bboxes_xywh_from_args(args)
    ]
    return target, landmarks, peers


def _render_hand_operation_html(
    *,
    run_root: Path,
    operation: dict[str, Any],
) -> str:
    action = operation["action"]
    args = operation["args"]
    ok = operation["ok"]
    message = operation["message"]
    timestamp = operation["timestamp"]
    before = operation["before"]
    after = operation["after"]
    operation_number = operation["operation_number"]

    status_class = "ok" if ok else "fail"
    status_label = escape(_status_text(ok))
    action_label = escape(f"{_HAND_OP_PREFIX}{operation_number}：{action}")
    time_text = escape(_timestamp_text(timestamp)) or "—"
    message_text = escape(message or "（無）")
    instruction_meta = _render_instruction_meta_html(_instruction_meta_pairs(args))
    replay_paths = _replay_paths_for_operation(operation)
    path_meta = (
        f"<dt>路徑</dt><dd>{escape('、'.join(replay_paths))}</dd>"
        if replay_paths
        else ""
    )

    live_after_focus = operation.get("focus_rect_after")
    if not (isinstance(live_after_focus, tuple) and len(live_after_focus) == 4):
        live_after_focus = None
    live_after_foreground = operation.get("foreground_rect_after")
    if not (isinstance(live_after_foreground, tuple) and len(live_after_foreground) == 4):
        live_after_foreground = None
    live_cursor = _cursor_xy_from_args(args)
    show_click_overlay = action in _LIVE_POINTER_OVERLAY_ACTIONS
    before_target = after_target = None
    before_landmarks: list[dict[str, Any]] = []
    after_landmarks: list[dict[str, Any]] = []
    before_peers: list[tuple[int, int, int, int]] = []
    after_peers: list[tuple[int, int, int, int]] = []
    if show_click_overlay:
        before_target, before_landmarks, before_peers = (
            _session_click_overlays_for_operation(operation=operation)
        )
        # Keep the same geometric overlay on the after frame for context.
        after_target, after_landmarks, after_peers = (
            before_target,
            before_landmarks,
            before_peers,
        )
    shots = _render_shot_html(
        "動作前截圖",
        before,
        run_root,
        cursor_xy=live_cursor,
        target_rect_local=before_target,
        peer_rects_local=before_peers,
        landmarks=before_landmarks,
    ) + _render_shot_html(
        "動作後截圖",
        after,
        run_root,
        focus_rect_local=live_after_focus,
        cursor_xy=None if live_after_focus is not None else live_cursor,
        foreground_rect_local=live_after_foreground,
        target_rect_local=after_target,
        peer_rects_local=after_peers,
        landmarks=after_landmarks,
    )

    return (
        f'<li class="hand-op">'
        f'<div class="hand-op-title">'
        f'<span class="hand-op-action">{action_label}</span>'
        f'<span class="badge {status_class}">{status_label}</span>'
        f"</div>"
        f'<div class="meta"><dl>'
        f"{instruction_meta}"
        f"{path_meta}"
        f"<dt>狀態</dt><dd><span class=\"badge {status_class}\">{status_label}</span></dd>"
        f"<dt>時間</dt><dd>{time_text}</dd>"
        f"<dt>訊息</dt><dd>{message_text}</dd>"
        f"</dl></div>"
        f"{_render_args_html(_args_without_instructions(args))}"
        f'<div class="shots">{shots}</div>'
        f"</li>"
    )


def _verify_badge_class(
    *,
    verify: dict[str, Any] | None,
    status: str | None,
    has_failure: bool,
) -> str:
    if isinstance(verify, dict):
        if verify.get("accomplished") is True or verify.get("branch") == "advance":
            return "ok"
        if verify.get("accomplished") is False or verify.get("branch") in {
            "retry",
            "goto",
            "skip",
            "abort",
            "smart",
            "stop",
            "replan",
            "backtrack",
        }:
            return "fail"
    if isinstance(status, str):
        normalized = status.strip().lower()
        if normalized in {"completed", "success", "ok"}:
            return "ok"
        if normalized in {"failed", "verify_failed", "error"}:
            return "fail"
    return "fail" if has_failure else "neutral"


def _render_verify_panel_html(
    *,
    run_root: Path,
    verify: Any = None,
    status: Any = None,
    verify_live_path: str | None = None,
    baseline_after_path: str | None = None,
    live_fallback_shot: Path | None = None,
    live_focus_rect: tuple[int, int, int, int] | None = None,
    live_foreground_rect: tuple[int, int, int, int] | None = None,
    recording_event: dict[str, Any] | None = None,
) -> str:
    """Render verifier decision for a scripted instruction group."""
    has_verify = isinstance(verify, dict)
    has_status = isinstance(status, str) and bool(status.strip())
    live_shot = _resolve_run_screenshot(verify_live_path, run_root)
    live_label = "驗證時截圖（即時）"
    baseline_shot = _resolve_baseline_screenshot(baseline_after_path, run_root)
    if live_shot is None and baseline_shot is not None and live_fallback_shot is not None:
        # Verification may be off for the step; the last action's after shot is the live screen.
        live_shot = live_fallback_shot
        live_label = "執行後截圖（即時）"
    has_shots = live_shot is not None or baseline_shot is not None
    if not has_verify and not has_status and not has_shots:
        return ""

    rows: list[str] = []
    if has_status:
        rows.append(f"<dt>Status</dt><dd>{escape(status.strip())}</dd>")

    if has_verify:
        accomplished = verify.get("accomplished")
        if accomplished is True:
            accomplished_text = "true"
        elif accomplished is False:
            accomplished_text = "false"
        else:
            accomplished_text = "—"
        rows.append(f"<dt>Accomplished</dt><dd>{escape(accomplished_text)}</dd>")
        branch = verify.get("branch")
        rows.append(f"<dt>Branch</dt><dd>{escape(str(branch) if branch is not None else '—')}</dd>")
        target_step = verify.get("target_step")
        if target_step is not None:
            rows.append(f"<dt>Target step</dt><dd>{escape(str(target_step))}</dd>")
        if "clearly_unmet" in verify:
            clearly = verify.get("clearly_unmet")
            if clearly is True:
                clearly_text = "true"
            elif clearly is False:
                clearly_text = "false"
            else:
                clearly_text = "—"
            rows.append(f"<dt>Clearly unmet</dt><dd>{escape(clearly_text)}</dd>")
        reason = verify.get("reason") or verify.get("outcome")
        rows.append(f"<dt>Reason</dt><dd>{escape(str(reason) if reason else '—')}</dd>")
        updated_state = verify.get("updated_state")
        if isinstance(updated_state, str) and updated_state.strip():
            rows.append(f"<dt>Updated state</dt><dd>{escape(updated_state.strip())}</dd>")

    meta_html = f'<div class="meta"><dl>{"".join(rows)}</dl></div>' if rows else ""
    shots_html = ""
    if has_shots:
        shot_parts: list[str] = []
        if live_shot is not None or verify_live_path:
            shot_parts.append(
                _render_shot_html(
                    live_label,
                    live_shot,
                    run_root,
                    focus_rect_local=live_focus_rect,
                    foreground_rect_local=live_foreground_rect,
                )
            )
        if baseline_shot is not None or baseline_after_path:
            baseline_focus = _focus_rect_for_screenshot(
                recording_event, baseline_shot, use_end=True
            )
            baseline_foreground = _foreground_rect_for_screenshot(
                recording_event,
                baseline_shot,
                after=True,
                use_end=True,
                run_root=run_root,
            )
            baseline_cursor = _local_cursor_for_screenshot(
                recording_event, baseline_shot, use_end=True
            )
            shot_parts.append(
                _render_shot_html(
                    "錄製基準截圖（after）",
                    baseline_shot,
                    run_root,
                    focus_rect_local=baseline_focus,
                    cursor_xy=baseline_cursor,
                    foreground_rect_local=baseline_foreground,
                )
            )
        shots_html = f'<div class="shots">{"".join(shot_parts)}</div>'

    return (
        f'<div class="session-verify">'
        f'<div class="session-verify-title">驗證結果</div>'
        f"{meta_html}"
        f"{shots_html}"
        f"</div>"
    )


def _render_instruction_group_html(
    *,
    run_root: Path,
    goal: str,
    operations: list[dict[str, Any]],
    step_number: int,
    expected_outcome: Any = None,
    verify: Any = None,
    status: Any = None,
    verify_live_path: str | None = None,
    baseline_after_path: str | None = None,
    recording_analysis: dict[str, Any] | None = None,
    recording_target: dict[str, Any] | None = None,
) -> str:
    operation_count = len(operations)
    count_label = escape(f"{operation_count} 個動作")
    has_failure = any(not operation.get("ok", False) for operation in operations)
    verify_dict = verify if isinstance(verify, dict) else None
    status_text = status.strip() if isinstance(status, str) else None
    summary_badge_class = _verify_badge_class(
        verify=verify_dict,
        status=status_text,
        has_failure=has_failure,
    )
    step_label = escape(f"{step_number}.")
    has_expected = isinstance(expected_outcome, str) and bool(expected_outcome.strip())

    if isinstance(verify_dict, dict) and verify_dict.get("branch"):
        primary_badge = escape(str(verify_dict.get("branch")))
    elif status_text:
        primary_badge = escape(status_text)
    else:
        primary_badge = count_label

    badges = f'<span class="badge {summary_badge_class}">{primary_badge}</span>'
    if primary_badge != count_label:
        badges += f'<span class="badge neutral">{count_label}</span>'

    if has_expected:
        expected_summary = (
            f'<span class="instruction-expected">'
            f"預期結果：{escape(expected_outcome.strip())}"
            f"</span>"
        )
    else:
        expected_summary = ""

    recording_event = (
        recording_target.get("event")
        if isinstance(recording_target, dict)
        and isinstance(recording_target.get("event"), dict)
        else None
    )
    if operations:
        live_ops = _with_prior_live_overlay_args(operations)
        items = "".join(
            _render_hand_operation_html(
                run_root=run_root,
                operation=operation,
            )
            for operation in live_ops
        )
        body = f'<ul class="hand-ops">{items}</ul>'
    else:
        body = '<p class="args-empty" style="padding: 1rem 1.5rem;">（無手部動作）</p>'

    if baseline_after_path is None and isinstance(verify_dict, dict):
        raw_baseline = verify_dict.get("baseline_after_path")
        if isinstance(raw_baseline, str) and raw_baseline.strip():
            baseline_after_path = raw_baseline.strip()

    live_verify_focus, live_verify_foreground = _last_live_focus_foreground(operations)
    verify_panel = _render_verify_panel_html(
        run_root=run_root,
        verify=verify,
        status=status,
        verify_live_path=verify_live_path,
        baseline_after_path=baseline_after_path,
        live_fallback_shot=_last_after_shot(operations),
        live_focus_rect=live_verify_focus,
        live_foreground_rect=live_verify_foreground,
        recording_event=recording_event,
    )
    editor = (
        _editor_for_recording_target(
            recording_target,
            verify=verify,
            status=status,
        )
        if isinstance(recording_target, dict)
        else None
    )
    if editor is not None:
        conditions_panel = ""
        verify_miss = editor.get("miss_summary") or ""
    else:
        conditions_panel, verify_miss = _render_session_verify_conditions_html(
            recording_analysis,
            verify=verify,
            status=status,
        )
    miss_summary = (
        f'<span class="instruction-verify-miss">{escape(verify_miss)}</span>'
        if verify_miss
        else ""
    )

    edit_attrs = ""
    verify_label = ""
    recording_badges = ""
    summary_actions = ""
    editor_panels = ""
    collapse_html = ""
    title_text = goal
    if editor is not None and isinstance(recording_target, dict):
        analysis = recording_target.get("analysis")
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str) and raw_instruction.strip():
                title_text = raw_instruction.strip()
        event = recording_target.get("event")
        recording = recording_target.get("recording")
        raw_index = event.get("index") if isinstance(event, dict) else None
        event_index = raw_index if isinstance(raw_index, int) else 0
        run_id = recording.name if isinstance(recording, Path) else ""
        kind = editor.get("kind") or ""
        edit_attrs = (
            f' data-run-id="{escape(run_id, quote=True)}"'
            f' data-event-index="{event_index}"'
            f' data-kind="{escape(kind, quote=True)}"'
        )
        click_count = event.get("click_count") if isinstance(event, dict) else None
        verify_label = editor["verify_label"]
        recording_badges = (
            f'<span class="badge neutral">{escape(_recording_kind_label(kind, click_count))}</span>'
            f'{editor["tool_cache_badge"]}'
        )
        summary_actions = (
            f'{editor["copy_button_html"]}'
            f'{editor["add_wait_html"]}'
            f'{editor["add_button_html"]}'
            f'{editor["delete_button_html"]}'
        )
        editor_panels = editor["panels_html"]
        collapse_html = (
            '<div class="collapse-row">'
            '<button type="button" class="collapse-instruction" '
            'title="收合" aria-label="收合">▲</button>'
            "</div>"
        )

    vision_badges = _vision_mode_summary_badges(recording_target)
    vision_badges += _replay_vision_summary_badges(operations)

    twin_summary = ""
    if editor is not None:
        twin_summary = editor.get("twin_summary") or ""
    if not twin_summary:
        twin_analysis = None
        if isinstance(recording_target, dict) and isinstance(
            recording_target.get("analysis"), dict
        ):
            twin_analysis = recording_target.get("analysis")
        elif isinstance(recording_analysis, dict):
            twin_analysis = recording_analysis
        twin_summary = _yolo_ocr_twin_summary_html(
            _yolo_ocr_twin_instruction(twin_analysis, primary=title_text)
        )

    summary = _render_instruction_summary_html(
        controls=verify_label,
        step_label=step_label,
        title=escape(title_text),
        text_extra=f"{twin_summary}{expected_summary}{miss_summary}",
        badges=f"{badges}{recording_badges}{vision_badges}",
        actions=summary_actions,
    )
    return (
        f'<details class="instruction-group" id="step-{step_number}"{edit_attrs}>'
        f"{summary}"
        f"{verify_panel}"
        f"{conditions_panel}"
        f"{editor_panels}"
        f"{body}"
        f"{collapse_html}"
        f"</details>"
    )
