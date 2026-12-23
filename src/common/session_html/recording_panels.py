"""Recording editor panels: landmarks, YOLO retry, pick target, typed text, outcomes."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any



def _selected_landmark_labels(instruction: str, location: str) -> set[str]:
    from src.common.nearby_side import extract_nearby_hints_by_location

    buckets = extract_nearby_hints_by_location(instruction)
    return {hint.label for hint in buckets.get(location, [])}


_LANDMARK_SIDE_GROUP_ORDER: tuple[str | None, ...] = (
    "left",
    "right",
    "above",
    "below",
    "upper_left",
    "upper_right",
    "lower_left",
    "lower_right",
    "inside",
    None,
)

_LANDMARK_SIDE_GROUP_TITLES: dict[str | None, str] = {
    "left": "點擊位置的的右邊",
    "right": "點擊位置的的左邊",
    "above": "點擊位置的的下面",
    "below": "點擊位置的的上面",
    "upper_left": "點擊位置的的右下方",
    "upper_right": "點擊位置的的左下方",
    "lower_left": "點擊位置的的右上方",
    "lower_right": "點擊位置的的左上方",
    "inside": "點擊位置的的裡面",
    None: "其他",
}


def _landmark_option_side_key(option: dict[str, Any]) -> str | None:
    side = option.get("side")
    if side is None or side == "":
        return None
    return str(side)


def _render_landmark_checkbox_items(
    *,
    group_key: str,
    options: list[dict[str, Any]],
    selected_labels: set[str],
) -> list[str]:
    items: list[str] = []
    for option in options:
        label = str(option.get("label") or "")
        if not label:
            continue
        display = str(option.get("display") or label)
        side = option.get("side")
        side_attr = "" if side is None else str(side)
        checked = " checked" if label in selected_labels else ""
        items.append(
            "<li>"
            f'<label><input type="checkbox" data-landmark-group="{escape(group_key, quote=True)}" '
            f'data-label="{escape(label, quote=True)}" '
            f'data-side="{escape(side_attr, quote=True)}"{checked}>'
            f"<span>{escape(display)}</span></label>"
            "</li>"
        )
    return items


def _render_landmark_group_html(
    *,
    title: str,
    group_key: str,
    options: list[dict[str, Any]],
    selected_labels: set[str],
) -> str:
    if not options:
        return ""

    buckets: dict[str | None, list[dict[str, Any]]] = {}
    for option in options:
        if not str(option.get("label") or ""):
            continue
        buckets.setdefault(_landmark_option_side_key(option), []).append(option)

    side_sections: list[str] = []
    for side_key in _LANDMARK_SIDE_GROUP_ORDER:
        side_options = buckets.get(side_key) or []
        if not side_options:
            continue
        items = _render_landmark_checkbox_items(
            group_key=group_key,
            options=side_options,
            selected_labels=selected_labels,
        )
        if not items:
            continue
        side_title = _LANDMARK_SIDE_GROUP_TITLES[side_key]
        selected_count = sum(
            1
            for option in side_options
            if str(option.get("label") or "") in selected_labels
        )
        count_class = "landmarks-side-count"
        if selected_count:
            count_class += " has-selected"
            count_text = f"{selected_count}/{len(items)}"
        else:
            count_text = str(len(items))
        side_sections.append(
            f'<details class="landmarks-side-group" '
            f'data-side-group="{escape(side_key or "", quote=True)}">'
            f"<summary>"
            f"<span>{escape(side_title)}</span>"
            f'<span class="{count_class}">{escape(count_text)}</span>'
            f"</summary>"
            f'<ul class="landmarks-list">{"".join(items)}</ul>'
            f"</details>"
        )
    if not side_sections:
        return ""
    return (
        f'<div class="landmarks-group">'
        f'<div class="landmarks-group-label">{escape(title)}</div>'
        f'<div class="landmarks-side-groups">{"".join(side_sections)}</div>'
        f"</div>"
    )


def _render_primary_target_group_html(
    *,
    title: str,
    group_key: str,
    event_index: int,
    options: list[dict[str, Any]],
) -> str:
    """Radio list for swapping the primary click/drag target (needs ≥2 options)."""
    if len(options) < 2:
        return ""
    name = f"primary-{group_key}-{event_index}"
    items: list[str] = []
    for option in options:
        try:
            index = int(option.get("index"))
        except (TypeError, ValueError):
            continue
        label = str(option.get("label") or "")
        if not label:
            continue
        display = str(option.get("display") or label)
        checked = " checked" if index == 0 else ""
        items.append(
            "<li>"
            f'<label><input type="radio" name="{escape(name, quote=True)}" '
            f'data-primary-group="{escape(group_key, quote=True)}" '
            f'data-primary-index="{index}" '
            f'data-label="{escape(label, quote=True)}"{checked}>'
            f"<span>{escape(display)}</span></label>"
            "</li>"
        )
    if len(items) < 2:
        return ""
    return (
        f'<div class="landmarks-group">'
        f'<div class="landmarks-group-label">{escape(title)}</div>'
        f'<ul class="landmarks-list">{"".join(items)}</ul>'
        f"</div>"
    )


def _render_landmarks_panel_html(
    *,
    run_root: Path,
    event_index: int,
    kind: str,
    instruction: str,
) -> str:
    if kind not in {"click", "double_click", "triple_click", "right_click", "middle_click", "scroll", "drag", "hold"}:
        return ""
    if not instruction.strip():
        return ""
    from src.recorder.vision_context import (
        load_recording_landmark_options,
        load_recording_primary_target_options,
    )

    primary_groups = load_recording_primary_target_options(
        run_root,
        event_index,
        kind=kind,
    )
    landmark_groups = load_recording_landmark_options(
        run_root,
        event_index,
        kind=kind,
        instruction=instruction,
    )
    start_primary = primary_groups.get("start") or []
    end_primary = primary_groups.get("end") or []
    start_options = landmark_groups.get("start") or []
    end_options = landmark_groups.get("end") or []

    groups_html = ""
    if kind == "drag":
        groups_html += _render_primary_target_group_html(
            title="起點目標",
            group_key="start",
            event_index=event_index,
            options=start_primary,
        )
        groups_html += _render_landmark_group_html(
            title="起點地標",
            group_key="start",
            options=start_options,
            selected_labels=_selected_landmark_labels(instruction, "起點"),
        )
        groups_html += _render_primary_target_group_html(
            title="終點目標",
            group_key="end",
            event_index=event_index,
            options=end_primary,
        )
        groups_html += _render_landmark_group_html(
            title="終點地標",
            group_key="end",
            options=end_options,
            selected_labels=_selected_landmark_labels(instruction, "終點"),
        )
    else:
        groups_html += _render_primary_target_group_html(
            title="點擊目標",
            group_key="start",
            event_index=event_index,
            options=start_primary,
        )
        groups_html += _render_landmark_group_html(
            title="附近地標",
            group_key="start",
            options=start_options,
            selected_labels=_selected_landmark_labels(instruction, "附近"),
        )

    if not groups_html:
        return ""

    has_primary = (
        len(start_primary) >= 2
        or (kind == "drag" and len(end_primary) >= 2)
    )
    panel_title = "目標與地標" if has_primary else "附近地標"
    button_title = (
        "依選取目標與地標重新產生指令（Ctrl+Enter）"
        if has_primary
        else "依勾選地標重新產生指令（Ctrl+Enter）"
    )
    return (
        f'<div class="landmarks">'
        f'<div class="landmarks-title">{escape(panel_title)}</div>'
        f'<div class="landmarks-groups">{groups_html}</div>'
        f'<button type="button" class="apply-landmarks" disabled '
        f'title="{escape(button_title, quote=True)}">'
        f"套用</button>"
        f'<span class="landmarks-status" aria-live="polite"></span>'
        f"</div>"
    )


def _yolo_ocr_payload_has_candidates(payload: dict[str, Any] | None) -> bool:
    from src.recorder.vision_context import yolo_ocr_payload_has_candidates

    return yolo_ocr_payload_has_candidates(payload)


def _recording_yolo_ocr_failed(run_root: Path, event_index: int, kind: str) -> bool:
    from src.recorder.vision_context import recording_pointer_yolo_ocr_failed

    return recording_pointer_yolo_ocr_failed(run_root, event_index, kind)


def _recording_needs_pick_target(
    run_root: Path,
    event: dict[str, Any],
    event_index: int,
    kind: str,
) -> bool:
    from src.recorder.models import POINTER_EVENT_KINDS
    from src.recorder.vision_context import load_yolo_ocr_payload

    if kind not in POINTER_EVENT_KINDS or kind == "drag":
        return False
    cursor = event.get("cursor_xy")
    if isinstance(cursor, (list, tuple)) and len(cursor) == 2:
        return False
    return _yolo_ocr_payload_has_candidates(
        load_yolo_ocr_payload(run_root, event_index, suffix="")
    )


def _render_yolo_retry_panel_html(
    *,
    run_root: Path,
    event_index: int,
    kind: str,
    needs_pick_target: bool = False,
    missing_cursor: bool = False,
) -> str:
    from src.recorder.models import POINTER_EVENT_KINDS
    from src.recorder.vision_context import load_yolo_ocr_payload

    if kind not in POINTER_EVENT_KINDS:
        return ""
    failed = _recording_yolo_ocr_failed(run_root, event_index, kind)
    payload = load_yolo_ocr_payload(run_root, event_index, suffix="")
    error_text = ""
    if isinstance(payload, dict):
        raw_error = payload.get("yolo_error")
        if isinstance(raw_error, str) and raw_error.strip():
            error_text = raw_error.strip()
    if needs_pick_target:
        note = "已偵測到畫面目標。請在下方選取要點擊的項目；也可重新偵測。"
        title = "請選取點擊目標"
        failed_class = ""
    elif failed:
        if missing_cursor:
            note = "此步驟尚無點擊位置。請先重新偵測 YOLO/OCR，再從偵測結果選取目標。"
        else:
            note = "分析時 YOLO/OCR 沒有偵測到目標（常為 Triton 逾時）。可重新偵測後重建指令。"
        if error_text:
            note = f"分析時 YOLO/OCR 失敗：{error_text}"
        title = "YOLO/OCR 未偵測到目標"
        failed_class = " failed"
    else:
        note = "用此步驟的動作前截圖再跑一次 YOLO/OCR，並依新結果重建指令。"
        title = "YOLO/OCR"
        failed_class = ""
    return (
        f'<div class="vision-retry{failed_class}">'
        f'<div class="vision-retry-title">{escape(title)}</div>'
        f'<p class="vision-retry-note">{escape(note)}</p>'
        f'<button type="button" class="rerun-yolo-ocr" title="重新偵測 YOLO/OCR">'
        f"重新偵測 YOLO/OCR</button>"
        f'<span class="vision-retry-status" aria-live="polite"></span>'
        f"</div>"
    )


def _render_pick_target_panel_html(
    *,
    run_root: Path,
    event_index: int,
) -> str:
    from src.recorder.vision_context import load_recording_pick_target_options

    options = load_recording_pick_target_options(run_root, event_index)
    if not options:
        return ""
    name = f"pick-target-{event_index}"
    items: list[str] = []
    for option in options:
        try:
            index = int(option.get("index"))
        except (TypeError, ValueError):
            continue
        label = str(option.get("label") or "")
        if not label:
            continue
        display = str(option.get("display") or label)
        items.append(
            f'<li data-filter="{escape(label, quote=True)}">'
            f'<label><input type="radio" name="{escape(name, quote=True)}" '
            f'data-primary-index="{index}" '
            f'data-label="{escape(label, quote=True)}">'
            f"<span>{escape(display)}</span></label>"
            f"</li>"
        )
    if not items:
        return ""
    return (
        f'<div class="pick-target">'
        f'<div class="pick-target-title">選取點擊目標</div>'
        f'<p class="pick-target-note">'
        f"從偵測結果選擇此步驟要點的目標；會以該目標中心設為點擊位置並重建指令。"
        f"</p>"
        f'<input type="search" class="pick-target-filter" '
        f'placeholder="篩選目標…" autocomplete="off" spellcheck="false">'
        f'<ul class="pick-target-list">{"".join(items)}</ul>'
        f'<button type="button" class="apply-pick-target" disabled '
        f'title="將選取目標設為點擊位置">'
        f"設為點擊目標</button>"
        f'<span class="pick-target-status" aria-live="polite"></span>'
        f"</div>"
    )


def _typed_text_candidates(
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    instruction: str,
) -> tuple[str, list[str], str, str]:
    """Return ``(recorded, ocr_options, active, active_source)`` for the typed-text editor."""
    from src.recorder.analyze import typed_text_from_instruction
    from src.recorder.text_resolve import _strip_ocr_caret

    recorded = ""
    ocr_options: list[str] = []
    active = ""
    active_source = "recorded"

    resolution: dict[str, Any] | None = None
    if isinstance(analysis, dict):
        raw_resolution = analysis.get("text_resolution")
        if isinstance(raw_resolution, dict):
            resolution = raw_resolution

    if resolution is not None:
        recorded = str(resolution.get("recorded_text") or "").strip()
        raw_options = resolution.get("ocr_options")
        if isinstance(raw_options, list):
            for item in raw_options:
                text = _strip_ocr_caret(str(item or "").strip())
                if text and text not in ocr_options:
                    ocr_options.append(text)
        ocr = str(resolution.get("ocr_text") or "").strip()
        if not ocr and resolution.get("source") == "ocr":
            ocr = str(resolution.get("resolved_text") or "").strip()
        ocr = _strip_ocr_caret(ocr)
        if ocr and ocr not in ocr_options:
            ocr_options.insert(0, ocr)
        resolved = str(resolution.get("resolved_text") or "").strip()
        source = str(resolution.get("source") or "")
        if source != "user":
            resolved = _strip_ocr_caret(resolved)
        if source == "user" and resolved:
            active = resolved
            if resolved in ocr_options:
                active_source = "ocr"
            elif resolved == recorded:
                active_source = "recorded"
            else:
                active_source = "custom"
        elif source in {"ocr", "llm", "zhuyin"} and resolved:
            active = resolved
            if resolved == recorded:
                active_source = "recorded"
            elif resolved in ocr_options:
                active_source = "ocr"
            else:
                active_source = "custom"
        elif recorded:
            active = recorded
            active_source = "recorded"
        elif ocr_options:
            active = ocr_options[0]
            active_source = "ocr"

    if not recorded:
        text = event.get("text")
        if isinstance(text, str):
            recorded = text.strip()

    if not active:
        extracted = typed_text_from_instruction(instruction) if instruction else None
        if extracted:
            active = extracted
            if extracted == recorded:
                active_source = "recorded"
            elif extracted in ocr_options:
                active_source = "ocr"
            else:
                active_source = "custom"
        elif recorded:
            active = recorded
            active_source = "recorded"
        elif ocr_options:
            active = ocr_options[0]
            active_source = "ocr"

    return recorded, ocr_options, active, active_source


def _typed_text_for_editor(
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    instruction: str,
) -> str:
    _recorded, _ocr_options, active, _active_source = _typed_text_candidates(
        event,
        analysis,
        instruction,
    )
    return active


def _render_typed_text_choice_button(
    *,
    label: str,
    text: str,
    source: str,
    selected: bool,
) -> str:
    if not text:
        return ""
    selected_class = " selected" if selected else ""
    return (
        f'<button type="button" class="typed-text-choice{selected_class}" '
        f'data-source="{escape(source)}" data-text="{escape(text, quote=True)}" '
        f'title="使用{escape(label)}">'
        f"{escape(label)}：{escape(text)}</button>"
    )


def _render_typed_text_panel_html(
    *,
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    instruction: str,
) -> str:
    kind = str(event.get("kind") or "")
    if kind != "text_input":
        return ""
    recorded, ocr_options, value, active_source = _typed_text_candidates(
        event,
        analysis,
        instruction,
    )
    choice_parts: list[str] = []
    for ocr_text in ocr_options:
        choice_parts.append(
            _render_typed_text_choice_button(
                label="OCR",
                text=ocr_text,
                source="ocr",
                selected=active_source == "ocr" and value == ocr_text,
            )
        )
    choice_parts.append(
        _render_typed_text_choice_button(
            label="鍵盤",
            text=recorded,
            source="recorded",
            selected=active_source == "recorded",
        )
    )
    choices = "".join(choice_parts)
    choices_html = (
        f'<div class="typed-text-choices">{choices}</div>' if choices else ""
    )
    selected_source = active_source if active_source in {"ocr", "recorded"} else ""
    return (
        f'<div class="typed-text" data-selected-source="{escape(selected_source, quote=True)}">'
        f'<div class="typed-text-title">輸入文字</div>'
        f"{choices_html}"
        f'<div class="typed-text-row">'
        f'<input type="text" class="typed-text-input" value="{escape(value, quote=True)}" '
        f'spellcheck="false" autocomplete="off" aria-label="輸入文字">'
        f'<button type="button" class="apply-typed-text" title="儲存修改後的輸入文字">'
        f"套用</button>"
        f'<span class="typed-text-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )


def _render_char_target_panel_html(
    *,
    run_root: Path,
    event_index: int,
    kind: str,
    analysis: dict[str, Any] | None,
    instruction: str,
) -> str:
    if kind not in {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "hold",
    }:
        return ""
    if not instruction.strip():
        return ""
    from cua_mcp.char_target import format_char_target_anchor
    from src.recorder.analyze import use_char_target_enabled
    from src.recorder.vision_context import recording_primary_char_target

    option = recording_primary_char_target(run_root, event_index)
    if option is None:
        return ""
    visible, clicked_char, occurrence = option
    phrase = format_char_target_anchor(visible, clicked_char, occurrence=occurrence)
    checked = use_char_target_enabled(analysis, instruction=instruction)
    checked_attr = " checked" if checked else ""
    return (
        f'<div class="char-target">'
        f'<div class="char-target-title">點擊字元</div>'
        f'<div class="char-target-row">'
        f'<label>'
        f'<input type="checkbox" class="use-char-target"{checked_attr}>'
        f'指定點擊字元：{escape(phrase)}'
        f"</label>"
        f'<button type="button" class="apply-char-target" title="依勾選重新產生指令">'
        f"套用</button>"
        f'<span class="char-target-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )


def _render_expected_outcome_panel_html(
    *,
    expected_outcome: str,
    use_expected_outcome: bool,
    show: bool,
) -> str:
    if not show:
        return ""
    _ = use_expected_outcome  # toggled from the step summary checkbox
    return (
        f'<div class="expected-outcome">'
        f'<div class="expected-outcome-title">預期結果</div>'
        f'<div class="expected-outcome-row">'
        f'<textarea class="expected-outcome-input" rows="2" '
        f'spellcheck="false" aria-label="預期結果">'
        f"{escape(expected_outcome)}</textarea>"
        f'<button type="button" class="apply-expected-outcome" '
        f'title="儲存修改後的預期結果">套用</button>'
        f'<span class="expected-outcome-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )
