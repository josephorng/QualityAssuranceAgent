"""Recording step editor and per-event rendering."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from src.common.session_html._constants import (
    _RECORDING_LAST_STEP_WAIT_SECONDS,
)
from src.common.session_html.formatting import (
    _instruction_meta_pairs,
    _yolo_ocr_twin_instruction,
    _yolo_ocr_twin_summary_html,
    _args_without_instructions,
    _render_instruction_meta_html,
    _render_args_html,
    _timestamp_text,
    _recording_step_time_badge,
)
from src.common.session_html.screenshots import (
    _focus_rect_for_screenshot,
    _foreground_rect_from_event_signals,
    _foreground_rect_for_screenshot,
    _resolve_recording_click_overlays,
    _local_cursor_for_screenshot,
    _render_shot_html,
)
from src.common.session_html.summary_badges import (
    _vision_mode_summary_badges,
    _render_instruction_summary_html,
)
from src.common.session_html.recording_data import (
    _resolve_recording_screenshot,
    _recording_kind_label,
    _format_xy,
    _load_recording_analysis,
    _recording_elapsed_wait_seconds,
)
from src.common.session_html.recording_panels import (
    _render_landmarks_panel_html,
    _recording_needs_pick_target,
    _render_yolo_retry_panel_html,
    _render_pick_target_panel_html,
    _render_typed_text_panel_html,
    _render_char_target_panel_html,
    _render_expected_outcome_panel_html,
)
from src.common.session_html.verify_conditions import (
    _render_verify_conditions_panel_html,
)


def _render_cached_tool_call_item_html(
    call: dict[str, Any],
    *,
    call_number: int,
) -> str:
    """Render one analysis ``tool_calls`` entry for recording debug HTML."""
    raw_name = call.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "（未知工具）"
    arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    instruction_meta = _render_instruction_meta_html(_instruction_meta_pairs(arguments))
    meta_html = (
        f'<div class="meta"><dl>{instruction_meta}</dl></div>' if instruction_meta else ""
    )
    return (
        f'<li class="cached-tool-call">'
        f'<div class="cached-tool-call-title">'
        f'<span class="cached-tool-call-name">'
        f"{escape(str(call_number))}. {escape(name)}"
        f"</span>"
        f"</div>"
        f"{meta_html}"
        f"{_render_args_html(_args_without_instructions(arguments))}"
        f"</li>"
    )


def _render_cached_tool_calls_panel_html(*, analysis: dict[str, Any] | None) -> str:
    """Read-only list of compiled / mirrored tool calls used on recording replay."""
    raw_calls = analysis.get("tool_calls") if isinstance(analysis, dict) else None
    calls = [call for call in raw_calls if isinstance(call, dict)] if isinstance(raw_calls, list) else []
    if not calls:
        body = (
            '<p class="cached-tool-calls-empty">'
            "尚無快取工具呼叫（重播時會改由模型決定）"
            "</p>"
        )
        count_badge = ""
    else:
        items = "".join(
            _render_cached_tool_call_item_html(call, call_number=index)
            for index, call in enumerate(calls, start=1)
        )
        body = f'<ol class="cached-tool-calls-list">{items}</ol>'
        count_badge = f'<span class="badge ok">{len(calls)}</span>'
    return (
        f'<div class="cached-tool-calls">'
        f'<div class="cached-tool-calls-title">快取工具呼叫{count_badge}</div>'
        f"{body}"
        f"</div>"
    )


def _render_step_instruction_panel_html(*, instruction: str) -> str:
    return (
        f'<div class="step-instruction">'
        f'<div class="step-instruction-title">指令</div>'
        f'<div class="step-instruction-row">'
        f'<textarea class="step-instruction-input" rows="2" '
        f'spellcheck="false" aria-label="指令">'
        f"{escape(instruction)}</textarea>"
        f'<button type="button" class="apply-step-instruction" '
        f'title="儲存修改後的指令">套用</button>'
        f'<span class="step-instruction-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )


def _recording_add_dialog_html() -> str:
    return """
<div class="add-step-dialog-backdrop" id="add-step-dialog" hidden>
  <div class="add-step-dialog" role="dialog" aria-modal="true" aria-labelledby="add-step-title">
    <h2 id="add-step-title">新增步驟</h2>
    <form>
      <div class="add-step-field">
        <label for="add-step-kind">種類</label>
        <select id="add-step-kind" name="kind">
          <option value="click">點擊</option>
          <option value="double_click">雙擊</option>
          <option value="right_click">右鍵點擊</option>
          <option value="text_input">輸入文字</option>
          <option value="key_press">按鍵</option>
          <option value="hotkey">快捷鍵</option>
          <option value="scroll">捲動</option>
          <option value="wait">等待</option>
          <option value="condition">條件</option>
          <option value="manual">自訂指令</option>
        </select>
      </div>
      <div class="add-step-field" data-kind-field="text_input" hidden>
        <label for="add-step-text">輸入文字</label>
        <input id="add-step-text" name="text" type="text" spellcheck="false" autocomplete="off">
      </div>
      <div class="add-step-field" data-kind-field="key_press" hidden>
        <label for="add-step-key">按鍵</label>
        <input id="add-step-key" name="key" type="text" spellcheck="false" autocomplete="off" placeholder="Enter">
      </div>
      <div class="add-step-field" data-kind-field="hotkey" hidden>
        <label for="add-step-keys">快捷鍵</label>
        <input id="add-step-keys" name="keys" type="text" spellcheck="false" autocomplete="off" placeholder="Ctrl+S">
      </div>
      <div class="add-step-field" data-kind-field="scroll" hidden>
        <label for="add-step-scroll">方向</label>
        <select id="add-step-scroll" name="scroll_delta">
          <option value="-1">向下</option>
          <option value="1">向上</option>
        </select>
      </div>
      <div class="add-step-field" data-kind-field="wait" hidden>
        <label for="add-step-wait">秒數</label>
        <input id="add-step-wait" name="duration_seconds" type="number" min="1" step="1" value="1">
      </div>
      <div class="add-step-field" data-kind-field="condition" hidden>
        <label for="add-step-presence">條件</label>
        <select id="add-step-presence" name="presence">
          <option value="has">畫面上有</option>
          <option value="missing">畫面上沒有</option>
        </select>
      </div>
      <div class="add-step-field" data-kind-field="condition" hidden>
        <label for="add-step-condition-target">目標</label>
        <input id="add-step-condition-target" name="condition_target" type="text" spellcheck="false" autocomplete="off" placeholder="「確定」文字">
      </div>
      <div class="add-step-field" data-kind-field="condition" hidden>
        <label for="add-step-then-action">則（選填）</label>
        <input id="add-step-then-action" name="then_action" type="text" spellcheck="false" autocomplete="off" placeholder="點擊「確定」文字">
      </div>
      <div class="add-step-field">
        <label for="add-step-instruction">指令</label>
        <textarea id="add-step-instruction" name="instruction" rows="3" spellcheck="false"></textarea>
      </div>
      <div class="add-step-field">
        <label for="add-step-outcome">預期結果（選填）</label>
        <textarea id="add-step-outcome" name="expected_outcome" rows="2" spellcheck="false"></textarea>
      </div>
      <p class="add-step-status" aria-live="polite"></p>
      <div class="add-step-actions">
        <button type="button" class="add-step-cancel">取消</button>
        <button type="submit" class="add-step-submit">新增</button>
      </div>
    </form>
  </div>
</div>
""".strip()


def _render_recording_step_editor_html(
    *,
    run_root: Path,
    event: dict[str, Any],
    next_event: dict[str, Any] | None,
    analysis: dict[str, Any] | None,
    instruction: str,
    title: str,
    expected_outcome: str,
    use_expected_outcome: bool,
    after_wait_seconds: int | None,
    verify: Any = None,
    status: Any = None,
) -> dict[str, str]:
    """Editor controls shared by ``recording_steps.html`` and replay reports."""
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    kind = str(event.get("kind") or "")

    landmarks_html = ""
    pick_target_html = ""
    needs_pick = _recording_needs_pick_target(run_root, event, index, kind)
    missing_cursor = False
    if kind in {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "scroll",
        "hold",
    }:
        cursor = event.get("cursor_xy")
        missing_cursor = not (isinstance(cursor, (list, tuple)) and len(cursor) == 2)
    if needs_pick:
        pick_target_html = _render_pick_target_panel_html(
            run_root=run_root,
            event_index=index,
        )
    else:
        landmarks_html = _render_landmarks_panel_html(
            run_root=run_root,
            event_index=index,
            kind=kind,
            instruction=instruction,
        )
    yolo_retry_html = _render_yolo_retry_panel_html(
        run_root=run_root,
        event_index=index,
        kind=kind,
        needs_pick_target=needs_pick,
        missing_cursor=missing_cursor,
    )
    typed_text_html = _render_typed_text_panel_html(
        event=event,
        analysis=analysis,
        instruction=instruction,
    )
    expected_outcome_html = _render_expected_outcome_panel_html(
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        show=bool(instruction) or bool(expected_outcome),
    )
    instruction_html = _render_step_instruction_panel_html(instruction=instruction)
    verify_conditions_html, miss_summary = _render_verify_conditions_panel_html(
        analysis=analysis,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        verify=verify,
        status=status,
    )
    cached_tool_calls_html = _render_cached_tool_calls_panel_html(analysis=analysis)
    char_target_html = _render_char_target_panel_html(
        run_root=run_root,
        event_index=index,
        kind=kind,
        analysis=analysis,
        instruction=instruction,
    )

    tool_calls_for_badge = analysis.get("tool_calls") if isinstance(analysis, dict) else None
    cached_tool_count = (
        sum(1 for call in tool_calls_for_badge if isinstance(call, dict))
        if isinstance(tool_calls_for_badge, list)
        else 0
    )
    tool_cache_badge = (
        f'<span class="badge ok" title="快取工具呼叫數">'
        f"工具×{cached_tool_count}</span>"
        if cached_tool_count
        else ""
    )

    copy_attr = escape(title, quote=True)
    outcome_attr = (
        f' data-expected-outcome="{escape(expected_outcome, quote=True)}"'
        if expected_outcome
        else ""
    )
    use_outcome_attr = (
        ' data-use-expected-outcome="1"'
        if use_expected_outcome
        else ' data-use-expected-outcome="0"'
    )
    if use_expected_outcome and expected_outcome:
        expected_summary = (
            f'<span class="instruction-expected">'
            f"預期結果：{escape(expected_outcome)}"
            f"</span>"
        )
    else:
        expected_summary = ""
    twin_instruction = _yolo_ocr_twin_instruction(analysis, primary=instruction or title)
    twin_summary = _yolo_ocr_twin_summary_html(twin_instruction)

    add_wait_html = ""
    add_wait_seconds: int | None = None
    if index >= 1:
        if next_event is None:
            add_wait_seconds = _RECORDING_LAST_STEP_WAIT_SECONDS
        elif kind != "wait":
            add_wait_seconds = after_wait_seconds
    if add_wait_seconds is not None:
        add_wait_html = (
            f'<button type="button" class="add-wait-instruction" '
            f'data-after-event-index="{index}" '
            f'data-duration-seconds="{add_wait_seconds}" '
            f'title="在此步驟後加入等待 {add_wait_seconds} 秒" '
            f'aria-label="加入等待 {add_wait_seconds} 秒">'
            f"加入等待</button>"
        )

    from src.recorder.analyze import (
        continue_only_on_fail_enabled,
        skip_on_fail_enabled,
    )

    skip_on_fail = skip_on_fail_enabled(analysis if isinstance(analysis, dict) else None)
    continue_only_on_fail = continue_only_on_fail_enabled(
        analysis if isinstance(analysis, dict) else None
    )
    if skip_on_fail and continue_only_on_fail:
        skip_on_fail = False
    verify_label = (
        f'<label class="verify-step" title="啟用此步驟的驗證" '
        f'onclick="event.stopPropagation()">'
        f"驗證"
        f'<input type="checkbox" class="use-expected-outcome"'
        f'{" checked" if use_expected_outcome else ""}>'
        f"</label>"
        f'<label class="verify-step" title="此步驟失敗時略過並繼續下一動" '
        f'onclick="event.stopPropagation()">'
        f"失敗可跳過"
        f'<input type="checkbox" class="skip-on-fail"'
        f'{" checked" if skip_on_fail else ""}>'
        f"</label>"
        f'<label class="verify-step" title="找到目標時持續重試；找不到才繼續下一動" '
        f'onclick="event.stopPropagation()">'
        f"失敗才繼續"
        f'<input type="checkbox" class="continue-only-on-fail"'
        f'{" checked" if continue_only_on_fail else ""}>'
        f"</label>"
    )
    copy_button_html = (
        f'<button type="button" class="copy-instruction" data-instruction="{copy_attr}"'
        f'{outcome_attr}{use_outcome_attr} '
        f'title="複製指令" aria-label="複製指令">複製</button>'
    )
    add_button_html = (
        '<button type="button" class="add-instruction" '
        'title="在此步驟後新增" aria-label="新增步驟">新增</button>'
    )
    delete_button_html = (
        '<button type="button" class="delete-instruction" '
        'title="刪除指令" aria-label="刪除指令">刪除</button>'
    )
    panels_html = (
        f'<div class="instruction-edit-panels">{instruction_html}{expected_outcome_html}</div>'
        f"{verify_conditions_html}"
        f"{cached_tool_calls_html}"
        f"{char_target_html}"
        f"{typed_text_html}"
        f"{yolo_retry_html}"
        f"{pick_target_html}"
        f"{landmarks_html}"
    )
    return {
        "landmarks_html": landmarks_html,
        "pick_target_html": pick_target_html,
        "yolo_retry_html": yolo_retry_html,
        "typed_text_html": typed_text_html,
        "expected_outcome_html": expected_outcome_html,
        "instruction_html": instruction_html,
        "verify_conditions_html": verify_conditions_html,
        "cached_tool_calls_html": cached_tool_calls_html,
        "char_target_html": char_target_html,
        "tool_cache_badge": tool_cache_badge,
        "expected_summary": expected_summary,
        "twin_summary": twin_summary,
        "twin_instruction": twin_instruction,
        "add_wait_html": add_wait_html,
        "copy_button_html": copy_button_html,
        "verify_label": verify_label,
        "add_button_html": add_button_html,
        "delete_button_html": delete_button_html,
        "panels_html": panels_html,
        "miss_summary": miss_summary,
        "kind": kind,
    }


def _editor_for_recording_target(
    target: dict[str, Any],
    *,
    verify: Any = None,
    status: Any = None,
) -> dict[str, str] | None:
    """Build recording-step editors for a replay group matched to one event."""
    recording = target.get("recording")
    event = target.get("event")
    if not isinstance(recording, Path) or not isinstance(event, dict):
        return None
    analysis = target.get("analysis") if isinstance(target.get("analysis"), dict) else None
    next_event = target.get("next_event") if isinstance(target.get("next_event"), dict) else None
    instruction = ""
    expected_outcome = ""
    use_expected_outcome = False
    if isinstance(analysis, dict):
        raw_instruction = analysis.get("instruction")
        if isinstance(raw_instruction, str) and raw_instruction.strip():
            instruction = raw_instruction.strip()
        raw_outcome = analysis.get("expected_outcome")
        if isinstance(raw_outcome, str) and raw_outcome.strip():
            expected_outcome = raw_outcome.strip()
        from src.recorder.analyze import use_expected_outcome_enabled

        use_expected_outcome = use_expected_outcome_enabled(analysis)
    kind = str(event.get("kind") or "")
    title = instruction or _recording_kind_label(kind, event.get("click_count"))
    after_wait_seconds: int | None = None
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    if kind != "wait" and next_event is not None:
        next_raw = next_event.get("index")
        next_index = next_raw if isinstance(next_raw, int) else None
        next_analysis = (
            _load_recording_analysis(recording, next_index) if next_index else None
        )
        after_wait_seconds = _recording_elapsed_wait_seconds(
            event,
            next_event,
            next_analysis if isinstance(next_analysis, dict) else None,
        )
    return _render_recording_step_editor_html(
        run_root=recording,
        event=event,
        next_event=next_event,
        analysis=analysis,
        instruction=instruction,
        title=title,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        after_wait_seconds=after_wait_seconds,
        verify=verify,
        status=status,
    )


def _render_recording_event_html(
    *,
    run_root: Path,
    event: dict[str, Any],
    next_event: dict[str, Any] | None = None,
    display_index: int | None = None,
    final_after_screenshot: str | None = None,
    stopped_at_utc: str | None = None,
) -> str:
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    kind = str(event.get("kind") or "")
    kind_label = _recording_kind_label(kind, event.get("click_count"))
    analysis = _load_recording_analysis(run_root, index) if index else None
    instruction = ""
    if isinstance(analysis, dict):
        raw_instruction = analysis.get("instruction")
        if isinstance(raw_instruction, str) and raw_instruction.strip():
            instruction = raw_instruction.strip()

    title = instruction or kind_label
    shown_index = display_index if isinstance(display_index, int) and display_index > 0 else index
    step_label = escape(f"{shown_index}.")
    kind_badge = escape(kind_label)
    time_text = escape(_timestamp_text(event.get("timestamp_utc"))) or "—"
    run_id = escape(run_root.name, quote=True)

    expected_outcome = ""
    use_expected_outcome = False
    if isinstance(analysis, dict):
        raw_outcome = analysis.get("expected_outcome")
        if isinstance(raw_outcome, str) and raw_outcome.strip():
            expected_outcome = raw_outcome.strip()
        from src.recorder.analyze import use_expected_outcome_enabled

        use_expected_outcome = use_expected_outcome_enabled(analysis)

    meta_rows: list[tuple[str, str]] = [("時間", time_text)]
    cursor = _format_xy(event.get("cursor_xy"))
    if cursor:
        meta_rows.append(("游標", escape(cursor)))
    end_xy = _format_xy(event.get("end_xy"))
    if end_xy:
        meta_rows.append(("終點", escape(end_xy)))
    focus_rect = event.get("focus_rect")
    if isinstance(focus_rect, (list, tuple)) and len(focus_rect) == 4:
        try:
            focus_text = (
                f"({int(focus_rect[0])}, {int(focus_rect[1])})–"
                f"({int(focus_rect[2])}, {int(focus_rect[3])})"
            )
        except (TypeError, ValueError):
            focus_text = str(list(focus_rect))
        meta_rows.append(("Focus rect", escape(focus_text)))
    foreground_rect = _foreground_rect_from_event_signals(
        event, after=True, run_root=run_root
    ) or (
        _foreground_rect_from_event_signals(event, after=False, run_root=run_root)
    )
    if foreground_rect is not None:
        meta_rows.append(
            (
                "Foreground rect",
                escape(
                    f"({foreground_rect[0]}, {foreground_rect[1]})–"
                    f"({foreground_rect[2]}, {foreground_rect[3]})"
                ),
            )
        )
    preview_target, preview_landmarks, preview_peers = (
        _resolve_recording_click_overlays(
            recording_root=run_root,
            event=event,
            analysis=analysis if isinstance(analysis, dict) else None,
            screenshot=None,
            use_end=False,
        )
    )
    if preview_target is not None:
        meta_rows.append(
            (
                "Target rect",
                escape(
                    f"({preview_target[0]}, {preview_target[1]})–"
                    f"({preview_target[2]}, {preview_target[3]})"
                ),
            )
        )
    if preview_peers:
        meta_rows.append(("Same-class peers", escape(str(len(preview_peers)))))
    if preview_landmarks:
        landmark_text = "、".join(
            str(item.get("label") or "")
            for item in preview_landmarks
            if isinstance(item, dict) and item.get("label")
        )
        if landmark_text:
            meta_rows.append(("Landmarks", escape(landmark_text)))
    text = event.get("text")
    if kind == "condition":
        presence = event.get("presence")
        if presence == "missing":
            meta_rows.append(("條件", "畫面上沒有"))
        elif presence == "has" or (isinstance(text, str) and text):
            meta_rows.append(("條件", "畫面上有"))
        if isinstance(text, str) and text:
            meta_rows.append(("目標", escape(text)))
        then_action = event.get("then_action")
        if isinstance(then_action, str) and then_action.strip():
            meta_rows.append(("則", escape(then_action.strip())))
    elif kind != "text_input" and isinstance(text, str) and text:
        meta_rows.append(("文字", escape(text)))
    key = event.get("key")
    if kind != "condition" and isinstance(key, str) and key:
        meta_rows.append(("按鍵", escape(key)))
    keys = event.get("keys")
    if isinstance(keys, list) and keys:
        meta_rows.append(("快捷鍵", escape("+".join(str(item) for item in keys))))
    scroll_delta = event.get("scroll_delta")
    if isinstance(scroll_delta, int):
        meta_rows.append(("捲動", escape(str(scroll_delta))))
    duration_seconds = event.get("duration_seconds")
    if isinstance(duration_seconds, (int, float)):
        meta_rows.append(("等待", escape(f"{duration_seconds} 秒")))
    window_title = event.get("target_window_title")
    if isinstance(window_title, str) and window_title.strip():
        meta_rows.append(("視窗", escape(window_title.strip())))

    # Gap after this step (from next event's elapsed / timestamps), used for
    # 「加入等待」 which inserts a wait after the current step.
    after_wait_seconds: int | None = None
    if kind != "wait" and next_event is not None:
        next_raw = next_event.get("index")
        next_index = next_raw if isinstance(next_raw, int) else None
        next_analysis = (
            _load_recording_analysis(run_root, next_index) if next_index else None
        )
        after_wait_seconds = _recording_elapsed_wait_seconds(
            event,
            next_event,
            next_analysis if isinstance(next_analysis, dict) else None,
        )
    if after_wait_seconds is not None:
        meta_rows.append(("等待", escape(f"{after_wait_seconds} 秒")))

    twin_instruction = _yolo_ocr_twin_instruction(analysis, primary=instruction)
    if twin_instruction:
        meta_rows.append(("YOLO+OCR 備援", escape(twin_instruction)))

    meta_html = "".join(f"<dt>{escape(label)}</dt><dd>{value}</dd>" for label, value in meta_rows)

    before = _resolve_recording_screenshot(str(event.get("screenshot_path") or ""), run_root)
    after: Path | None = None
    after_is_own_shot = False
    # Prefer the next event's before-shot (replay/after model). Drag keeps its
    # own release end frame for display. Typing no longer prefers a dedicated
    # OCR end JPEG over the next before.
    if kind == "drag":
        end_shot = _resolve_recording_screenshot(
            str(event.get("end_screenshot_path") or ""),
            run_root,
        )
        if end_shot is not None:
            after = end_shot
            after_is_own_shot = True
    if after is None and next_event is not None:
        after = _resolve_recording_screenshot(
            str(next_event.get("screenshot_path") or ""),
            run_root,
        )
    if after is None and next_event is None:
        # Last step: drag end already handled above; typing/other may use a
        # settle-derived end path, else the run final-after frame.
        if kind != "drag":
            end_shot = _resolve_recording_screenshot(
                str(event.get("end_screenshot_path") or ""),
                run_root,
            )
            if end_shot is not None:
                after = end_shot
                after_is_own_shot = True
        if after is None:
            after = _resolve_recording_screenshot(
                str(final_after_screenshot or ""),
                run_root,
            )
    before_focus = _focus_rect_for_screenshot(event, before, use_end=False)
    # Only bake onto this event's own end frame — never onto the next step's before.
    after_focus = (
        _focus_rect_for_screenshot(event, after, use_end=True)
        if after_is_own_shot
        else None
    )
    before_foreground = _foreground_rect_for_screenshot(
        event, before, after=False, use_end=False, run_root=run_root
    )
    # signals_after is sealed from the next gesture's before-cache when that is
    # the after image, so the after-foreground rect still matches that frame.
    after_foreground = _foreground_rect_for_screenshot(
        event,
        after,
        after=True,
        use_end=after_is_own_shot,
        run_root=run_root,
    )
    before_cursor = _local_cursor_for_screenshot(event, before, use_end=False)
    after_cursor = (
        _local_cursor_for_screenshot(event, after, use_end=True)
        if after_is_own_shot
        else None
    )
    analysis_dict = analysis if isinstance(analysis, dict) else None
    before_target, before_landmarks, before_peers = _resolve_recording_click_overlays(
        recording_root=run_root,
        event=event,
        analysis=analysis_dict,
        screenshot=before,
        use_end=False,
    )
    after_target: tuple[int, int, int, int] | None = None
    after_landmarks: list[dict[str, Any]] = []
    after_peers: list[tuple[int, int, int, int]] = []
    if after_is_own_shot and str(event.get("kind") or "") == "drag":
        after_target, after_landmarks, after_peers = (
            _resolve_recording_click_overlays(
                recording_root=run_root,
                event=event,
                analysis=analysis_dict,
                screenshot=after,
                use_end=True,
            )
        )
    shots = _render_shot_html(
        "動作前截圖",
        before,
        run_root,
        focus_rect_local=before_focus,
        cursor_xy=before_cursor,
        foreground_rect_local=before_foreground,
        target_rect_local=before_target,
        peer_rects_local=before_peers,
        landmarks=before_landmarks,
    ) + _render_shot_html(
        "動作後截圖",
        after,
        run_root,
        focus_rect_local=after_focus,
        cursor_xy=after_cursor,
        foreground_rect_local=after_foreground,
        target_rect_local=after_target,
        peer_rects_local=after_peers,
        landmarks=after_landmarks,
    )

    editor = _render_recording_step_editor_html(
        run_root=run_root,
        event=event,
        next_event=next_event,
        analysis=analysis_dict,
        instruction=instruction,
        title=title,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        after_wait_seconds=after_wait_seconds,
    )
    landmarks_html = editor["landmarks_html"]
    pick_target_html = editor["pick_target_html"]
    yolo_retry_html = editor["yolo_retry_html"]
    typed_text_html = editor["typed_text_html"]
    expected_outcome_html = editor["expected_outcome_html"]
    instruction_html = editor["instruction_html"]
    verify_conditions_html = editor["verify_conditions_html"]
    cached_tool_calls_html = editor["cached_tool_calls_html"]
    char_target_html = editor["char_target_html"]
    tool_cache_badge = editor["tool_cache_badge"]
    expected_summary = editor["expected_summary"]
    twin_summary = editor.get("twin_summary") or ""
    add_wait_html = editor["add_wait_html"]
    copy_button_html = editor["copy_button_html"]

    select_html = (
        f'<input type="checkbox" class="select-step" '
        f'aria-label="選取步驟 {step_label}" title="選取步驟">'
    )
    summary = _render_instruction_summary_html(
        controls=f"{select_html}{editor['verify_label']}",
        step_label=step_label,
        title=escape(title),
        text_extra=f"{twin_summary}{expected_summary}",
        badges=(
            f"{_recording_step_time_badge(event, next_event, stopped_at_utc)}"
            f'<span class="badge neutral">{kind_badge}</span>'
            f"{_vision_mode_summary_badges({'recording': run_root, 'event': event})}"
            f"{tool_cache_badge}"
        ),
        actions=(
            f"{copy_button_html}{add_wait_html}"
            f'<button type="button" class="add-instruction" '
            f'title="在此步驟後新增" aria-label="新增步驟">新增</button>'
            f'<button type="button" class="delete-instruction" '
            f'title="刪除指令" aria-label="刪除指令">刪除</button>'
        ),
    )
    return (
        f'<details class="instruction-group" id="event-{index}" data-run-id="{run_id}" '
        f'data-event-index="{index}" data-kind="{escape(kind, quote=True)}">'
        f"{summary}"
        f'<div class="meta" style="padding: 1rem 1.5rem 0;"><dl>{meta_html}</dl></div>'
        f'<div class="instruction-edit-panels">{instruction_html}{expected_outcome_html}</div>'
        f"{verify_conditions_html}"
        f"{cached_tool_calls_html}"
        f"{char_target_html}"
        f"{typed_text_html}"
        f"{yolo_retry_html}"
        f"{pick_target_html}"
        f"{landmarks_html}"
        f'<div class="shots" style="padding: 0 1.5rem 1rem;">{shots}</div>'
        f'<div class="collapse-row">'
        f'<button type="button" class="collapse-instruction" '
        f'title="收合" aria-label="收合">▲</button>'
        f"</div>"
        f"</details>"
    )
