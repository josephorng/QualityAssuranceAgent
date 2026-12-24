from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from cua_mcp.selection_engine import request_json_with_retry
from src.common.prompting import get_prompt
from src.recorder.models import POINTER_EVENT_KINDS, RecordedEvent
from src.recorder.to_cache import event_summary_for_llm
from src.recorder.vision_context import (
    append_drag_nearby_context_comments,
    append_nearby_context_comment,
    build_vision_context,
    candidate_anchor_name,
    candidate_offset_for_instruction,
    ensure_click_primary_candidate,
    ensure_scroll_primary_candidate,
    format_drag_candidate_anchor,
    format_drag_destination_offset_hints,
    format_field_context_hint,
    format_input_context_hint,
    primary_candidate_char_target,
    primary_candidate_offset,
    scrollbar_track_percent_phrase,
)
from src.recorder.vision_context.detections import (
    _candidate_text_from_dicts,
    _visible_text,
)
from src.recorder.vision_context.fallback import _promote_scrollbar_track_candidate
from cua_mcp.char_target import format_char_target_anchor, parse_char_target_instruction
from src.recorder.window_snapshot import (
    WindowInfo,
    caption_button_role_at_point,
    close_click_is_title_bar,
    format_window_change_hint,
    instruction_for_window_change,
)

_INSTRUCTION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "instruction": {"type": "string"},
    },
    "required": ["instruction"],
}

_EXPECTED_OUTCOME_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "expected_outcome": {"type": ["string", "null"]},
    },
    "required": ["expected_outcome"],
}

# Longer suffixes before shorter ones (標頭項目 before 標頭).
_UIA_CLASS_SUFFIX = (
    "清單項目|功能表項目|樹狀項目|資料項目|超連結|"
    "索引標籤|核取方塊|選項按鈕|分割按鈕|標頭項目|標頭|自訂"
)
_DRAG_ANCHOR_RE = re.compile(r"拖到「([^」]+)」")
_DRAG_SOURCE_RE = re.compile(
    rf"^從「[^」]+」(?:{_UIA_CLASS_SUFFIX}|文字|圖示|檔案|資料夾|按鈕|元素)*"
    r"(?:(?:左方|右方|上方|下方)\d+個像素"
    r"(?:、(?:左方|右方|上方|下方)\d+個像素)*)?"
    r"(?:的位置)?"
    r"(?=拖到)"
)
_DRAG_DESTINATION_SUFFIX_RE = re.compile(
    rf"({_UIA_CLASS_SUFFIX}|文字|圖示|檔案|資料夾|按鈕|元素)*"
)
_CLICK_TARGET_SUFFIX_RE = re.compile(
    rf"({_UIA_CLASS_SUFFIX}|文字|圖示|檔案|資料夾|按鈕|元素|未知|輸入欄)*"
)
_DRAG_OFFSET_PHRASE_RE = re.compile(
    r"(?:(?:左方|右方|上方|下方)\d+個像素)(?:、(?:(?:左方|右方|上方|下方)\d+個像素))*"
)
_CLICK_POINTER_KINDS = frozenset(
    {"click", "double_click", "triple_click", "right_click", "middle_click", "hold"}
)
# Caption chrome clicks are left-button only (right-click opens the system menu).
_CAPTION_CLICK_KINDS = frozenset({"click", "double_click", "triple_click", "hold"})
_CAPTION_ROLES = frozenset({"最小化視窗", "最大化視窗", "縮小視窗", "關閉視窗"})
# EFP content controls under a short title bar must not keep a false caption role.
_CAPTION_EFP_CONTENT_CONTROL_TYPES = frozenset({"input", "edit"})
_CLICK_MOVE_PREFIX = "將滑鼠移到"
_POINTER_CLICK_ACTION_SUFFIX_BY_KIND = {
    "click": "，並點擊滑鼠一下。",
    "double_click": "，並連按2下。",
    "triple_click": "，並連按3下。",
    "right_click": "，用右鍵點選。",
    "middle_click": "，並按中鍵一下。",
}
_POINTER_CLICK_MODIFIER_ACTION_BY_KIND = {
    "click": "點擊",
    "double_click": "連按2下",
    "triple_click": "連按3下",
    "right_click": "右鍵點選",
    "middle_click": "中鍵點擊",
}
_GENERIC_CLICK_ANCHORS = frozenset(
    {"文字", "元素", "未知", "輸入欄", "按鈕", "滾動條"}
)
_KEY_DISPLAY_NAMES = {
    "enter": "Enter",
    "return": "Enter",
    "tab": "Tab",
    "backspace": "Backspace",
    "delete": "Delete",
    "esc": "Esc",
    "escape": "Esc",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "home": "Home",
    "end": "End",
    "page_up": "PageUp",
    "page_down": "PageDown",
    "insert": "Insert",
    "space": "Space",
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "alt": "Alt",
    "shift": "Shift",
    "win": "Win",
    "cmd": "Win",
    "command": "Win",
    "windows": "Win",
}
_MODIFIER_DISPLAY_ORDER = ("Ctrl", "Alt", "Shift", "Win")


def _parse_instruction_reply(raw: str) -> dict[str, Any]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("response is not an object")
    instruction = data.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction missing or empty")
    return {"instruction": instruction.strip()}


def enrich_drag_instruction_source(
    instruction: str,
    vision: dict[str, Any],
) -> str:
    """Replace the drag source with the nearest OCR/YOLO candidate."""
    if "拖到" not in instruction:
        return instruction

    candidates = vision.get("candidates") or []
    if not candidates:
        return instruction

    anchor = format_drag_candidate_anchor(candidates[0])
    if not anchor:
        return instruction

    match = _DRAG_SOURCE_RE.match(instruction)
    if not match:
        return instruction

    return f"從{anchor}{instruction[match.end():]}"


def enrich_drag_instruction_destination(
    instruction: str,
    destination: dict[str, Any],
) -> str:
    """Replace the drag destination anchor with the nearest OCR/YOLO candidate."""
    if "拖到" not in instruction:
        return instruction

    candidates = destination.get("candidates") or []
    if not candidates:
        return instruction

    anchor = format_drag_candidate_anchor(candidates[0])
    if not anchor:
        return instruction

    match = _DRAG_ANCHOR_RE.search(instruction)
    if not match:
        return instruction

    anchor_end = match.end()
    suffix_match = _DRAG_DESTINATION_SUFFIX_RE.match(instruction[anchor_end:])
    insert_at = anchor_end + (suffix_match.end() if suffix_match else 0)
    remainder = instruction[insert_at:]
    remainder = _DRAG_OFFSET_PHRASE_RE.sub("", remainder, count=1)
    if remainder.startswith("的位置"):
        remainder = remainder[len("的位置") :]
    return instruction[: match.start()] + f"拖到{anchor}" + remainder


def _anchor_with_drag_offset(anchor: str, offset_phrase: str | None) -> str:
    if offset_phrase:
        return f"{anchor}{offset_phrase}的位置"
    return anchor


def enrich_drag_instruction_source_offset(
    instruction: str,
    vision: dict[str, Any],
) -> str:
    """Insert the press offset before 拖到, including when the press is inside the anchor."""
    if "拖到" not in instruction:
        return instruction
    if scrollbar_track_percent_phrase(vision):
        return instruction

    candidates = vision.get("candidates") or []
    if not candidates:
        return instruction
    anchor_name = candidate_anchor_name(candidates[0])
    if not anchor_name:
        return instruction
    offset_phrase = candidate_offset_for_instruction(
        vision,
        anchor_name,
        omit_when_inside=False,
    )
    if not offset_phrase:
        return instruction

    drag_at = instruction.index("拖到")
    head = instruction[:drag_at]
    head = re.sub(
        rf"(?:{_DRAG_OFFSET_PHRASE_RE.pattern})(?:的位置)?$",
        "",
        head,
    )
    return head + offset_phrase + "的位置" + instruction[drag_at:]


def enrich_drag_instruction_offset(
    instruction: str,
    destination: dict[str, Any],
) -> str:
    """Normalize drag instructions to the exact OCR-derived relative pixel offset."""
    if "拖到" not in instruction:
        return instruction
    if scrollbar_track_percent_phrase(destination):
        return instruction

    match = _DRAG_ANCHOR_RE.search(instruction)
    if not match:
        return instruction

    offset_phrase = candidate_offset_for_instruction(
        destination,
        match.group(1),
        omit_when_inside=False,
    )
    if not offset_phrase:
        return instruction

    anchor_end = match.end()
    suffix_match = _DRAG_DESTINATION_SUFFIX_RE.match(instruction[anchor_end:])
    insert_at = anchor_end + (suffix_match.end() if suffix_match else 0)
    remainder = instruction[insert_at:]
    remainder = _DRAG_OFFSET_PHRASE_RE.sub("", remainder, count=1)
    if remainder.startswith("的位置"):
        remainder = remainder[len("的位置") :]
    return instruction[:insert_at] + offset_phrase + "的位置" + remainder


def enrich_drag_instruction(
    instruction: str,
    *,
    vision: dict[str, Any],
    destination: dict[str, Any],
) -> str:
    """Normalize drag source, destination, and relative pixel offset from vision."""
    if scrollbar_track_percent_phrase(vision) and scrollbar_track_percent_phrase(
        destination
    ):
        # Track-% drag instructions are already fully specified; do not rewrite.
        return instruction
    instruction = enrich_drag_instruction_source(instruction, vision)
    instruction = enrich_drag_instruction_source_offset(instruction, vision)
    instruction = enrich_drag_instruction_destination(instruction, destination)
    return enrich_drag_instruction_offset(instruction, destination)


def enrich_click_instruction_offset(
    instruction: str,
    vision: dict[str, Any],
) -> str:
    """Replace vague 附近 with OCR-derived relative pixel offset when click is off-target."""
    if scrollbar_track_percent_phrase(vision):
        return instruction
    candidates = vision.get("candidates") or []
    if not candidates:
        return instruction

    anchor_name = candidate_anchor_name(candidates[0])
    if not anchor_name:
        return instruction

    offset_phrase = candidate_offset_for_instruction(vision, anchor_name)
    if not offset_phrase:
        return instruction

    pattern = re.compile(rf"「{re.escape(anchor_name)}」")
    best: tuple[re.Match[str], int] | None = None
    for match in pattern.finditer(instruction):
        after = instruction[match.end() :]
        suffix_match = _CLICK_TARGET_SUFFIX_RE.match(after)
        insert_at = match.end() + (suffix_match.end() if suffix_match else 0)
        remainder = instruction[insert_at:]
        if remainder.startswith("附近") and not remainder.startswith("附近有"):
            best = (match, insert_at)
            break
        if best is None:
            best = (match, insert_at)

    if best is None:
        return instruction

    _, insert_at = best
    remainder = instruction[insert_at:]
    if remainder.startswith("附近") and not remainder.startswith("附近有"):
        remainder = remainder[len("附近") :]
    remainder = _DRAG_OFFSET_PHRASE_RE.sub("", remainder, count=1)
    if remainder.startswith("的位置"):
        remainder = remainder[len("的位置") :]
    return instruction[:insert_at] + offset_phrase + "的位置" + remainder


_TEXT_INPUT_INSTRUCTION_PREFIX = "輸入「"
_TEXT_INPUT_INSTRUCTION_SUFFIX = "」"


def instruction_for_text_input(text: str) -> str | None:
    """Build a hub-script line for a typing-only recorded event."""
    cleaned = text.strip()
    if not cleaned:
        return None
    return f"{_TEXT_INPUT_INSTRUCTION_PREFIX}{cleaned}{_TEXT_INPUT_INSTRUCTION_SUFFIX}"


def typed_text_from_instruction(instruction: str) -> str | None:
    """Extract the typed payload from ``輸入「...」``, or None if the shape does not match."""
    text = instruction.strip()
    if not text.startswith(_TEXT_INPUT_INSTRUCTION_PREFIX):
        return None
    if not text.endswith(_TEXT_INPUT_INSTRUCTION_SUFFIX):
        return None
    inner = text[len(_TEXT_INPUT_INSTRUCTION_PREFIX) : -len(_TEXT_INPUT_INSTRUCTION_SUFFIX)]
    return inner if inner else None


def _visible_input_field_text(vision: dict[str, Any]) -> str | None:
    """Return OCR text shown inside the nearest input, if available."""
    hint = format_input_context_hint(vision)
    prefix = "輸入欄內可見文字: 「"
    if hint and hint.startswith(prefix) and hint.endswith("」"):
        return hint[len(prefix) : -1] or None
    return None


def _click_target_anchor(vision: dict[str, Any]) -> str | None:
    """Return a named click target from the nearest candidate, or None if too generic."""
    candidates = vision.get("candidates") or []
    if not candidates:
        return None

    primary = candidates[0]
    if primary.get("class_name") == "input":
        # EFP/repair may put the field Name on the input candidate itself.
        named = format_drag_candidate_anchor(primary)
        if named and named != "輸入欄":
            return named
        visible = _visible_input_field_text(vision)
        if visible:
            return f"「{visible}」文字所在的輸入欄"
        return "輸入欄"

    if primary.get("class_name") == "scrollbar":
        # Adjacent content (e.g. 「登入」) is forced into nearby landmarks instead
        # of a 「X」文字區域的滾動條 prefix, so replay matches class 滾動條.
        return "滾動條"

    anchor = format_drag_candidate_anchor(primary)
    if anchor is None or anchor in _GENERIC_CLICK_ANCHORS:
        return None
    return anchor


def use_expected_outcome_enabled(analysis: dict[str, Any] | None) -> bool:
    """Whether a step's verification opt-in is on (window checks / outcome text).

    An explicit ``use_expected_outcome`` field wins. Otherwise older recordings
    with non-empty ``expected_outcome`` text keep verification enabled.
    New analysis defaults to False for every instruction step
    (opt-in via recording_steps.html). Screenshot/LLM vision verify is not used
    at playback; window/signal asserts remain the post-step check.
    """
    if isinstance(analysis, dict) and "use_expected_outcome" in analysis:
        return bool(analysis.get("use_expected_outcome"))
    if isinstance(analysis, dict):
        raw = analysis.get("expected_outcome")
        if isinstance(raw, str) and raw.strip():
            return True
    return False


def skip_on_fail_enabled(analysis: dict[str, Any] | None) -> bool:
    """Whether a failed step should advance instead of stopping the run."""
    if not isinstance(analysis, dict):
        return False
    return bool(analysis.get("skip_on_fail"))


def continue_only_on_fail_enabled(analysis: dict[str, Any] | None) -> bool:
    """Whether the step advances only when the actor fails (e.g. wait until gone)."""
    if not isinstance(analysis, dict):
        return False
    return bool(analysis.get("continue_only_on_fail"))


def use_char_target_enabled(
    analysis: dict[str, Any] | None,
    *,
    instruction: str | None = None,
) -> bool:
    """Whether a click instruction should pin to the recorded character.

    An explicit ``use_char_target`` field wins. Otherwise infer from an existing
    ``「X」的「Y」字上`` phrase so older recordings keep their current wording.
    New analysis defaults to False (parent text only).
    """
    if isinstance(analysis, dict) and "use_char_target" in analysis:
        return bool(analysis.get("use_char_target"))
    text = instruction
    if not isinstance(text, str):
        raw = analysis.get("instruction") if isinstance(analysis, dict) else None
        text = raw if isinstance(raw, str) else ""
    return parse_char_target_instruction(text) is not None


def _is_left_caption_click(event: RecordedEvent) -> bool:
    if event.kind not in _CAPTION_CLICK_KINDS:
        return False
    if event.kind == "hold" and event.button not in (None, "left"):
        return False
    return True


def _normalize_caption_role(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    role = value.strip()
    return role if role in _CAPTION_ROLES else None


def _live_caption_role_from_event(event: RecordedEvent) -> str | None:
    """WM_NCHITTEST / strip-cell role using windows_before from the event debug."""
    click_xy = event.cursor_xy or event.anchor_click_xy
    if click_xy is None:
        return None
    debug = event.window_snapshot_debug
    if not isinstance(debug, dict):
        return None
    windows_raw = debug.get("windows_before")
    if not isinstance(windows_raw, list):
        return None
    windows: list[WindowInfo] = []
    for raw in windows_raw:
        if isinstance(raw, dict) and raw.get("hwnd") is not None:
            try:
                windows.append(WindowInfo.from_dict(raw))
            except (TypeError, ValueError, KeyError):
                continue
    if not windows:
        return None
    target_hwnd = debug.get("target_hwnd")
    if target_hwnd is not None:
        for win in windows:
            if int(win.hwnd) == int(target_hwnd):
                return caption_button_role_at_point(click_xy, win)
    x, y = int(click_xy[0]), int(click_xy[1])
    containing = [w for w in windows if w.contains_point(x, y)]
    if not containing:
        return None
    win = min(containing, key=lambda w: w.area())
    return caption_button_role_at_point(click_xy, win)


def _efp_blocks_caption_role(event: RecordedEvent) -> bool:
    """True when ElementFromPoint is clearly client content, not caption chrome."""
    efp = event.element_from_point
    if not isinstance(efp, dict):
        return False
    control_type = str(efp.get("control_type") or "").strip().lower()
    return control_type in _CAPTION_EFP_CONTENT_CONTROL_TYPES


def caption_role_from_recorded_event(event: RecordedEvent) -> str | None:
    """Caption chrome role for a left-button click, or None to keep the vision path.

    Prefers ``window_snapshot_debug["caption_button_role"]`` stored at capture.
    Falls back to a live hit-test against ``windows_before`` for older recordings.
    An EFP content control (``input`` / ``edit``) vetoes both paths so a false
    caption tag from slack/strip-cell cannot short-circuit vision on re-analyze.
    """
    if not _is_left_caption_click(event):
        return None
    if _efp_blocks_caption_role(event):
        return None
    debug = event.window_snapshot_debug
    if isinstance(debug, dict):
        stored = _normalize_caption_role(debug.get("caption_button_role"))
        if stored is not None:
            return stored
    return _live_caption_role_from_event(event)


def instruction_for_caption_button_click(event: RecordedEvent, role: str) -> str:
    """Build ``將滑鼠移到「關閉視窗」圖示，並點擊滑鼠一下。`` (no nearby landmarks)."""
    base = f"{_CLICK_MOVE_PREFIX}「{role}」圖示"
    suffix = _pointer_click_action_suffix(
        event.kind,
        event.modifiers,
        button=event.button,
        duration_seconds=event.duration_seconds,
        click_count=event.click_count,
    )
    return base + suffix if suffix else base


def instruction_for_click(
    event: RecordedEvent,
    vision: dict[str, Any],
    *,
    use_char_target: bool = False,
    promote_primary: bool = True,
) -> str | None:
    """Build a hub-script click line from the nearest OCR/YOLO candidate.

    Character-level phrases (``「搜尋」的「搜」字上``) are opt-in via
    ``use_char_target``. The default is the parent OCR/YOLO label.

    When ``promote_primary`` is False, keep ``candidates[0]`` as-is (used after
    the user explicitly picks a click target in recording_steps.html).
    """
    if event.kind not in _CLICK_POINTER_KINDS:
        return None

    if promote_primary:
        ensure_click_primary_candidate(vision)

    if use_char_target:
        char_target = primary_candidate_char_target(vision)
        if char_target is not None:
            candidates = vision.get("candidates") or []
            visible = _visible_text(candidates[0].get("text")) if candidates else ""
            if visible:
                clicked_char, occurrence = char_target
                anchor = format_char_target_anchor(visible, clicked_char, occurrence=occurrence)
                return f"{_CLICK_MOVE_PREFIX}{anchor}"

    anchor = _click_target_anchor(vision)
    if not anchor:
        return None

    track_phrase = scrollbar_track_percent_phrase(vision)
    if track_phrase:
        return f"{_CLICK_MOVE_PREFIX}{anchor}{track_phrase}"

    offset_phrase = primary_candidate_offset(vision)
    if offset_phrase:
        return f"{_CLICK_MOVE_PREFIX}{anchor}{offset_phrase}的位置"
    return f"{_CLICK_MOVE_PREFIX}{anchor}"


def _key_display_name(token: str) -> str | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    # Older recordings stored Windows Ctrl+letter as ASCII control chars
    # (Ctrl+A → \\u0001). Map those back so display is Ctrl+A, not Ctrl+.
    if len(cleaned) == 1 and not cleaned.isprintable():
        code = ord(cleaned)
        if 1 <= code <= 26:
            return chr(ord("A") + code - 1)
    lower = cleaned.lower()
    if lower in _KEY_DISPLAY_NAMES:
        return _KEY_DISPLAY_NAMES[lower]
    if len(lower) >= 2 and lower[0] == "f" and lower[1:].isdigit():
        return f"F{lower[1:]}"
    if lower.startswith("vk_"):
        return None
    if len(cleaned) == 1 and cleaned.isprintable():
        return cleaned.upper() if cleaned.isalpha() else cleaned
    if cleaned.isalnum():
        return cleaned.capitalize()
    return None


def _hotkey_display_combo(keys: list[str]) -> str | None:
    if not keys:
        return None
    displays: list[str] = []
    for token in keys:
        name = _key_display_name(token)
        if name is None:
            return None
        displays.append(name)

    modifiers = [name for name in _MODIFIER_DISPLAY_ORDER if name in displays]
    others = [name for name in displays if name not in _MODIFIER_DISPLAY_ORDER]
    ordered = modifiers + others
    if not ordered:
        return None
    return "+".join(ordered)


def instruction_for_key(event: RecordedEvent) -> str | None:
    """Build a hub-script key/hotkey line from recorded key tokens."""
    if event.kind == "key_press":
        name = _key_display_name(event.key or "")
        if name is None:
            return None
        return f"按下 {name} 鍵"

    if event.kind == "hotkey":
        keys = event.keys or []
        combo = _hotkey_display_combo([str(k) for k in keys])
        if combo is None:
            return None
        return f"按下 {combo}"

    return None


def instruction_for_scroll(
    event: RecordedEvent,
    vision: dict[str, Any],
) -> str | None:
    """Build a hub-script scroll line from scroll_delta and nearest candidate.

    Owning-scrollbar hubs (on-bar or content-area) stay bare
    ``在滾動條附近{dir}捲動{n}格``; viewport hover uses ``scroll_hover_local``
    at compile time. Empty whitespace without an owning bar uses the same
    offset shape as empty clicks: ``在{anchor}{offset}的位置附近…``.
    ``n`` is ``abs(scroll_delta)`` (wheel notches) so the UI shows the amount.
    """
    if event.kind != "scroll":
        return None
    delta = event.scroll_delta
    if delta is None or delta == 0:
        return None

    direction = "向上" if delta > 0 else "向下"
    amount = abs(int(delta))
    action = f"{direction}捲動{amount}格"
    anchor = _click_target_anchor(vision)
    if not anchor:
        return action
    # Scrollbar hubs hover via scroll_hover_local / bar center — never encode
    # viewport pixels into the Chinese instruction.
    if anchor == "滾動條":
        return f"在{anchor}附近{action}"
    offset_phrase = primary_candidate_offset(vision)
    if offset_phrase:
        return f"在{anchor}{offset_phrase}的位置附近{action}"
    return f"在{anchor}附近{action}"


def scroll_host_instruction_from_signals(
    signals_before: dict[str, Any] | None,
    signals_after: dict[str, Any] | None,
) -> str | None:
    """Build ``在「…元件」滾動到…位置`` when signals have a ``scroll_host`` and scroll change."""
    from src.recorder.scroll_host import (
        normalize_scroll_host,
        scroll_host_display_label,
    )
    from src.recorder.verify_signals import (
        recorded_scroll_axis_targets,
        scroll_source_uses_absolute_value,
    )
    from src.recorder.verify_signals.verify_fields import _scroll_changed_field

    changed = _scroll_changed_field(signals_before, signals_after)
    if changed is None:
        return None
    targets = recorded_scroll_axis_targets(changed)
    if not targets:
        return None
    raw_host = None
    if isinstance(signals_after, dict) and isinstance(signals_after.get("scroll_host"), dict):
        raw_host = signals_after.get("scroll_host")
    elif isinstance(signals_before, dict) and isinstance(signals_before.get("scroll_host"), dict):
        raw_host = signals_before.get("scroll_host")
    host = normalize_scroll_host(raw_host)
    if host is None:
        return None
    source = None
    if isinstance(signals_after, dict) and isinstance(signals_after.get("scroll_source"), str):
        source = signals_after.get("scroll_source")
    elif isinstance(signals_before, dict) and isinstance(signals_before.get("scroll_source"), str):
        source = signals_before.get("scroll_source")
    absolute = scroll_source_uses_absolute_value(source)
    parts: list[str] = []
    for axis, axis_zh in (("vertical", "垂直"), ("horizontal", "水平")):
        if axis not in targets:
            continue
        val = float(targets[axis])
        num = f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"
        parts.append(f"{axis_zh}值 {num}" if absolute else f"{axis_zh} {num}%")
    if not parts:
        return None
    label = scroll_host_display_label(host)
    return f"在「{label}」元件滾動到{'、'.join(parts)}位置"


def _middle_click_autoscroll_instruction(
    event: RecordedEvent,
    signals_before: dict[str, Any] | None,
    signals_after: dict[str, Any] | None,
) -> str | None:
    """``在「…」元件滾動到…位置`` when a middle-click (autoscroll) moved a scroll host."""
    if event.kind != "middle_click":
        return None
    return scroll_host_instruction_from_signals(signals_before, signals_after)


def is_scroll_host_instruction(instruction: str) -> bool:
    """True for ``在「…」元件滾動到…位置`` after stripping vision mode and comments."""
    from cua_mcp.instruction_offset import split_vision_mode
    from src.common.nearby_side import strip_nearby_context_comments

    _mode, body = split_vision_mode(str(instruction or "").strip())
    cleaned = strip_nearby_context_comments(body).strip()
    return bool(re.match(r"^在「.+?」元件滾動到.+?位置$", cleaned))


def instruction_for_drag(
    vision: dict[str, Any],
    destination: dict[str, Any],
    *,
    signals_before: dict[str, Any] | None = None,
    signals_after: dict[str, Any] | None = None,
) -> str | None:
    """Build a hub-script drag line from nearest OCR/YOLO candidates.

    When both ends are scrollbar track hits and UIA before/after scroll
    signals changed, the Chinese tokens are RangeValue raw ``值N`` or
    ScrollPattern ``%`` (same metric as ``window_verify``), not track-geometry
    percents.

    When no scrollbar track was detected in vision, but UIA signals recorded a
    ``scroll_host`` and a scroll change, emit a direct ``在「…」元件滾動到…位置``
    instruction instead of a brittle pixel-offset drag.
    """
    start_track = scrollbar_track_percent_phrase(vision)
    end_track = scrollbar_track_percent_phrase(destination)
    if start_track and end_track:
        from src.recorder.verify_signals import (
            scrollbar_drag_scroll_percent_instruction,
        )

        scroll_phrase = scrollbar_drag_scroll_percent_instruction(
            signals_before,
            signals_after,
        )
        if scroll_phrase:
            return scroll_phrase
        # Bare 滾動條 + 的N%處 → M%處; content labels go in nearby (...).
        end_percent = end_track[1:] if end_track.startswith("的") else end_track
        return f"從滾動條{start_track}拖到{end_percent}"

    host_phrase = scroll_host_instruction_from_signals(
        signals_before,
        signals_after,
    )
    if host_phrase:
        return host_phrase

    source_candidates = vision.get("candidates") or []
    dest_candidates = destination.get("candidates") or []
    if not source_candidates or not dest_candidates:
        return None

    source_anchor = format_drag_candidate_anchor(source_candidates[0])
    dest_anchor = format_drag_candidate_anchor(dest_candidates[0])
    if not source_anchor or not dest_anchor:
        return None

    source_name = candidate_anchor_name(source_candidates[0])
    source_offset = (
        candidate_offset_for_instruction(
            vision,
            source_name,
            omit_when_inside=False,
        )
        if source_name
        else None
    )
    dest_name = candidate_anchor_name(dest_candidates[0])
    dest_offset = (
        candidate_offset_for_instruction(
            destination,
            dest_name,
            omit_when_inside=False,
        )
        if dest_name
        else None
    )
    return (
        f"從{_anchor_with_drag_offset(source_anchor, source_offset)}"
        f"拖到{_anchor_with_drag_offset(dest_anchor, dest_offset)}"
    )


def _event_signal_samples(
    run_dir: Path | None,
    event: RecordedEvent,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load before/after signal dicts from the event or ``signals/`` sidecars."""
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    debug = event.window_snapshot_debug
    if isinstance(debug, dict):
        raw_b = debug.get("signals_before")
        raw_a = debug.get("signals_after")
        if isinstance(raw_b, dict):
            before = raw_b
        if isinstance(raw_a, dict):
            after = raw_a
    if run_dir is not None and (before is None or after is None):
        from src.recorder.models import hydrate_window_snapshot_debug

        hydrated = hydrate_window_snapshot_debug(
            Path(run_dir),
            int(event.index),
            debug if isinstance(debug, dict) else {},
        )
        if isinstance(hydrated, dict):
            if before is None and isinstance(hydrated.get("signals_before"), dict):
                before = hydrated["signals_before"]
            if after is None and isinstance(hydrated.get("signals_after"), dict):
                after = hydrated["signals_after"]
    return before, after


def _format_hold_duration_label(duration_seconds: float | None) -> str:
    seconds = 1.0 if duration_seconds is None else max(float(duration_seconds), 0.1)
    rounded = round(seconds, 1)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.1f}"


def _hold_action_phrase(button: str | None, duration_seconds: float | None) -> str:
    duration_label = _format_hold_duration_label(duration_seconds)
    if button == "right":
        return f"用右鍵按住約{duration_label}秒"
    return f"按住約{duration_label}秒"


def _effective_left_click_count(kind: str, click_count: int | None) -> int | None:
    if click_count is not None and int(click_count) > 0:
        return int(click_count)
    if kind == "click":
        return 1
    if kind == "double_click":
        return 2
    if kind == "triple_click":
        return 3
    return None


def _left_multi_click_action_phrase(count: int) -> str:
    if count <= 1:
        return "點擊滑鼠一下"
    return f"連按{count}下"


def _left_multi_click_modifier_action(count: int) -> str:
    if count <= 1:
        return "點擊"
    return f"連按{count}下"


def _pointer_click_action_suffix(
    kind: str,
    modifiers: list[str] | None,
    *,
    button: str | None = None,
    duration_seconds: float | None = None,
    click_count: int | None = None,
) -> str | None:
    if kind == "hold":
        action = _hold_action_phrase(button, duration_seconds)
        if modifiers:
            combo = _hotkey_display_combo([str(m) for m in modifiers])
            if combo:
                return f"，並{combo}+{action}。"
        return f"，並{action}。"
    left_count = _effective_left_click_count(kind, click_count)
    if left_count is not None:
        if modifiers:
            action = _left_multi_click_modifier_action(left_count)
            combo = _hotkey_display_combo([str(m) for m in modifiers])
            if combo:
                return f"，並{combo}+{action}。"
        if left_count <= 1:
            return _POINTER_CLICK_ACTION_SUFFIX_BY_KIND["click"]
        return f"，並{_left_multi_click_action_phrase(left_count)}。"
    if modifiers:
        action = _POINTER_CLICK_MODIFIER_ACTION_BY_KIND.get(kind)
        combo = _hotkey_display_combo([str(m) for m in modifiers])
        if action and combo:
            return f"，並{combo}+{action}。"
    return _POINTER_CLICK_ACTION_SUFFIX_BY_KIND.get(kind)


def _recorded_vision_mode(
    vision: dict[str, Any] | None,
    destination: dict[str, Any] | None = None,
    *,
    drag: bool = False,
) -> str | None:
    """``uia`` or ``yolo_ocr`` for a pointer instruction, or ``None`` when unknown."""
    start = vision.get("vision_path") if isinstance(vision, dict) else None
    end = destination.get("vision_path") if isinstance(destination, dict) else None
    if drag:
        if start == "yolo_ocr" or end == "yolo_ocr":
            return "yolo_ocr"
        if start == "uia" and end == "uia":
            return "uia"
        return None
    if start == "yolo_ocr":
        return "yolo_ocr"
    if start == "uia":
        return "uia"
    return None


def _prefix_instruction_vision_mode(
    instruction: str,
    vision: dict[str, Any] | None,
    destination: dict[str, Any] | None = None,
    *,
    drag: bool = False,
) -> str:
    """Prefix ``（UIA）`` or ``（YOLO+OCR）`` when the recording path is known."""
    from cua_mcp.instruction_offset import split_vision_mode, vision_mode_prefix

    prefix = vision_mode_prefix(
        _recorded_vision_mode(vision, destination, drag=drag)
    )
    if not prefix:
        return instruction
    _existing, body = split_vision_mode(instruction)
    return prefix + body.lstrip()


def is_scrollbar_metric_drag_instruction(instruction: str) -> bool:
    """True for ``從滾動條…拖到…`` after stripping vision mode and nearby comments."""
    from cua_mcp.instruction_offset import split_vision_mode
    from src.common.nearby_side import strip_nearby_context_comments

    _mode, body = split_vision_mode(str(instruction or "").strip())
    cleaned = strip_nearby_context_comments(body).strip()
    match = re.match(r"^從(.+?)拖到(.+)$", cleaned)
    if not match:
        return False
    start = match.group(1).strip()
    return bool(start.startswith("滾動條") and match.group(2).strip())


def restored_scrollbar_metric_drag_instruction(
    stored: str,
    vision: dict[str, Any],
) -> str | None:
    """Keep a metric drag phrase and refresh its nearby comment from ``vision``.

    UIA repair of a track click must not turn ``從滾動條…拖到…`` back into
    ``滾動條的N%處`` when scroll signals are unavailable.
    """
    if not is_scrollbar_metric_drag_instruction(stored):
        return None
    from cua_mcp.instruction_offset import split_vision_mode
    from src.common.nearby_side import strip_nearby_context_comments

    _mode, body = split_vision_mode(stored.strip())
    cleaned = strip_nearby_context_comments(body).strip()
    base = append_nearby_context_comment(cleaned, vision)
    return _prefix_instruction_vision_mode(base, vision, None)


def _is_plain_single_left_click(event: RecordedEvent) -> bool:
    """True for one unmodified left click. Arrow, double, and right clicks are not."""
    if event.kind != "click":
        return False
    if event.modifiers:
        return False
    if event.button not in (None, "left"):
        return False
    count = event.click_count
    if count is not None and int(count) != 1:
        return False
    return True


def scrollbar_track_click_drag_phrase(
    event: RecordedEvent,
    vision: dict[str, Any],
    *,
    signals_before: dict[str, Any] | None,
    signals_after: dict[str, Any] | None,
) -> str | None:
    """``從滾動條的…拖到…`` when a track click changed scroll.

    The end token is the verified after value (RangeValue ``值N`` or
    ScrollPercent), not the geometric click percent. ``None`` keeps the step
    a click: no track primary, no scroll assertion, or not a plain left click.
    """
    if not _is_plain_single_left_click(event):
        return None
    if not scrollbar_track_percent_phrase(vision):
        return None
    from src.recorder.verify_signals import scrollbar_drag_scroll_percent_instruction
    from src.recorder.verify_signals.verify_fields import _scroll_verify_field

    if _scroll_verify_field(signals_before, signals_after) is None:
        return None
    return scrollbar_drag_scroll_percent_instruction(signals_before, signals_after)


def _finish_scrollbar_track_click_drag(
    event: RecordedEvent,
    vision: dict[str, Any],
    *,
    signals_before: dict[str, Any] | None,
    signals_after: dict[str, Any] | None,
    include_nearby: bool,
) -> str | None:
    """Drag instruction for a track click, with the click's nearby comment and no click suffix."""
    effective = vision
    uia_leaf_outranked_bar = False
    phrase = scrollbar_track_click_drag_phrase(
        event,
        vision,
        signals_before=signals_before,
        signals_after=signals_after,
    )
    if not phrase and _is_plain_single_left_click(event):
        promoted = _vision_with_track_scrollbar_primary(
            vision,
            signals_before=signals_before,
            signals_after=signals_after,
        )
        if promoted is not None:
            phrase = scrollbar_track_click_drag_phrase(
                event,
                promoted,
                signals_before=signals_before,
                signals_after=signals_after,
            )
            if phrase:
                effective = promoted
                uia_leaf_outranked_bar = True
    if not phrase:
        return None
    base = phrase
    if include_nearby:
        base = append_nearby_context_comment(base, effective)
    mode_vision = effective
    if uia_leaf_outranked_bar:
        # UIA hit a content leaf under the press, so it does not expose this
        # bar (Explorer's overlay scrollbar). Replay must find it by YOLO+OCR.
        mode_vision = {**effective, "vision_path": "yolo_ocr"}
    return _prefix_instruction_vision_mode(base, mode_vision, None)


def _vision_with_track_scrollbar_primary(
    vision: dict[str, Any],
    *,
    signals_before: dict[str, Any] | None,
    signals_after: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Copy of ``vision`` with the track scrollbar promoted over a UIA leaf primary.

    ``ensure_click_primary_candidate`` ranks a UIA EFP leaf (for example a
    list item) above a YOLO scrollbar even when the press was on the bar, so
    ``scrollbar_track_percent_phrase`` never sees a scrollbar primary. The bar
    wins only when ``scrollbar_track`` holds a bar containing the click and the
    scroll moved without a click side effect (focus or window change). A real
    item click that merely scrolls the item into view stays a click.
    Returns ``None`` when the override does not apply.
    """
    track = vision.get("scrollbar_track")
    candidates = vision.get("candidates")
    local = vision.get("local_cursor")
    if not isinstance(track, dict):
        return None
    if not isinstance(candidates, list) or not candidates:
        return None
    if not isinstance(local, (list, tuple)) or len(local) != 2:
        return None
    primary = candidates[0]
    if not isinstance(primary, dict):
        return None
    if str(primary.get("class_name") or "").strip() == "scrollbar":
        return None
    promoted = _promote_scrollbar_track_candidate(candidates, track)
    if promoted is candidates:
        return None
    bar = promoted[0]
    if not isinstance(bar, dict) or str(bar.get("class_name") or "").strip() != "scrollbar":
        return None
    bbox = bar.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) >= 4):
        return None
    try:
        bx, by, bw, bh = (int(v) for v in bbox[:4])
        lx, ly = int(local[0]), int(local[1])
    except (TypeError, ValueError):
        return None
    if not (bx <= lx < bx + bw and by <= ly < by + bh):
        return None

    from src.recorder.verify_signals import signal_verify_fields

    asserted = signal_verify_fields(signals_before, signals_after, kind="click")
    if "scroll" not in asserted:
        return None

    out = dict(vision)
    out["candidates"] = promoted
    out["candidate_text"] = _candidate_text_from_dicts(promoted)
    return out


def _finalize_instruction(
    instruction: str,
    event: RecordedEvent,
    vision: dict[str, Any] | None,
    destination: dict[str, Any] | None = None,
) -> str:
    if event.kind not in POINTER_EVENT_KINDS or vision is None:
        return instruction
    drag = event.kind == "drag"
    if drag:
        dest = destination if isinstance(destination, dict) else {}
        built = append_drag_nearby_context_comments(instruction, vision, dest)
    else:
        built = append_nearby_context_comment(instruction, vision)
        suffix = _pointer_click_action_suffix(
            event.kind,
            event.modifiers,
            button=event.button,
            duration_seconds=event.duration_seconds,
            click_count=event.click_count,
        )
        if suffix:
            built = built + suffix
    return _prefix_instruction_vision_mode(
        built, vision, destination, drag=drag
    )


def rebuild_pointer_instruction(
    event: RecordedEvent,
    vision: dict[str, Any],
    destination: dict[str, Any] | None = None,
    *,
    include_nearby: bool = True,
    use_char_target: bool = False,
    promote_primary: bool = True,
    run_dir: Path | None = None,
    signals_before: dict[str, Any] | None = None,
    signals_after: dict[str, Any] | None = None,
) -> str | None:
    """Rebuild a hub-script pointer instruction from ranked vision candidates.

    When ``include_nearby`` is False, omits nearby-context parentheticals so
    callers can apply user-selected landmarks afterward. Click/hold kinds still
    receive their action suffix (e.g. 「，並點擊滑鼠一下。」).

    When ``promote_primary`` is False, do not re-rank ``candidates[0]`` via
    ``ensure_click_primary_candidate`` / ``ensure_scroll_primary_candidate``
    (honors an explicit user target pick).
    """
    dest = destination if isinstance(destination, dict) else {}

    if event.kind == "drag":
        before = signals_before
        after = signals_after
        if before is None and after is None:
            before, after = _event_signal_samples(run_dir, event)
        base = instruction_for_drag(
            vision,
            dest,
            signals_before=before,
            signals_after=after,
        )
        if base is None:
            return None
        if is_scroll_host_instruction(base):
            return base
        if include_nearby:
            base = append_drag_nearby_context_comments(base, vision, dest)
        return _prefix_instruction_vision_mode(base, vision, dest, drag=True)

    if event.kind in _CLICK_POINTER_KINDS:
        if promote_primary:
            ensure_click_primary_candidate(vision)
        before = signals_before
        after = signals_after
        if before is None and after is None:
            before, after = _event_signal_samples(run_dir, event)
        autoscroll = _middle_click_autoscroll_instruction(event, before, after)
        if autoscroll:
            return autoscroll
        drag_phrase = _finish_scrollbar_track_click_drag(
            event,
            vision,
            signals_before=before,
            signals_after=after,
            include_nearby=include_nearby,
        )
        if drag_phrase:
            return drag_phrase
        base = instruction_for_click(
            event,
            vision,
            use_char_target=use_char_target,
            promote_primary=False,
        )
        if base is None:
            return None
        if include_nearby:
            base = append_nearby_context_comment(base, vision)
        suffix = _pointer_click_action_suffix(
            event.kind,
            event.modifiers,
            button=event.button,
            duration_seconds=event.duration_seconds,
            click_count=event.click_count,
        )
        if suffix:
            base = base + suffix
        return _prefix_instruction_vision_mode(base, vision, dest)

    if event.kind == "scroll":
        if promote_primary:
            ensure_scroll_primary_candidate(vision)
        base = instruction_for_scroll(event, vision)
        if base is None:
            return None
        if include_nearby:
            base = append_nearby_context_comment(base, vision)
        return _prefix_instruction_vision_mode(base, vision, dest)

    return None


def _instruction_result(
    instruction: str,
    event: RecordedEvent,
    vision: dict[str, Any] | None,
    destination: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "instruction": _finalize_instruction(
            instruction,
            event,
            vision,
            destination,
        )
    }


def _vision_has_candidates(vision: dict[str, Any] | None) -> bool:
    """True when a vision dict carries a non-empty candidates list."""
    if not isinstance(vision, dict):
        return False
    candidates = vision.get("candidates")
    return isinstance(candidates, list) and bool(candidates)


def _pointer_vision_failed_for_llm_skip(
    event: RecordedEvent,
    vision: dict[str, Any],
    destination: dict[str, Any],
) -> bool:
    """True when pointer YOLO/OCR failed and LLM should not run.

    Empty / errored vision is recovered by ``yolo_ocr_retry`` with a
    deterministic rebuild; calling the instruction LLM here only burns time.
    Unlabeled-but-present candidates still fall through to the LLM.
    """
    if event.kind not in POINTER_EVENT_KINDS:
        return False
    if vision.get("yolo_error") or destination.get("yolo_error"):
        return True
    has_start = _vision_has_candidates(vision)
    if event.kind == "drag":
        return not has_start and not _vision_has_candidates(destination)
    return not has_start


async def analyze_event_to_cache(
    event: RecordedEvent,
    *,
    run_dir: Path,
    vision: dict[str, Any] | None = None,
    log_info: Any = None,
) -> dict[str, Any] | None:
    """Return a hub-script instruction for one recorded event, or None on failure."""
    from src.recorder.combo_pick import combo_pick_marker, instruction_for_combo_pick

    combo_pick = combo_pick_marker(event)
    if combo_pick is not None:
        return {"instruction": instruction_for_combo_pick(combo_pick)}

    if event.kind == "text_input":
        instruction = instruction_for_text_input(event.text or "")
        if instruction is not None:
            return {"instruction": instruction}

    if event.kind in {"key_press", "hotkey"}:
        key_instruction = instruction_for_key(event)
        if key_instruction is not None:
            return {"instruction": key_instruction}

    if event.window_change:
        change_for_instruction = event.window_change
        if isinstance(event.window_change, dict):
            debug = (
                event.window_snapshot_debug
                if isinstance(event.window_snapshot_debug, dict)
                else {}
            )
            recovered = close_click_is_title_bar(
                event.window_change,
                click_xy=event.cursor_xy or event.anchor_click_xy,
                element_from_point=(
                    event.element_from_point
                    if isinstance(event.element_from_point, dict)
                    else None
                ),
                windows_before=debug.get("windows_before"),
                target_hwnd=debug.get("target_hwnd"),
            )
            if recovered and not event.window_change.get("from_title_bar_close"):
                change_for_instruction = dict(event.window_change)
                change_for_instruction["from_title_bar_close"] = True
        deterministic = instruction_for_window_change(change_for_instruction)
        if deterministic is not None:
            return {"instruction": deterministic}

    caption_role = caption_role_from_recorded_event(event)
    if caption_role is not None:
        return {
            "instruction": instruction_for_caption_button_click(event, caption_role)
        }

    if vision is None:
        vision = await build_vision_context(event, run_dir=run_dir, log_info=log_info)

    destination = vision.get("destination") if isinstance(vision.get("destination"), dict) else {}
    if event.kind == "drag":
        signals_before, signals_after = _event_signal_samples(run_dir, event)
        drag_instruction = instruction_for_drag(
            vision,
            destination,
            signals_before=signals_before,
            signals_after=signals_after,
        )
        if drag_instruction is not None:
            if is_scroll_host_instruction(drag_instruction):
                return {"instruction": drag_instruction}
            return _instruction_result(drag_instruction, event, vision, destination)

    if event.kind in _CLICK_POINTER_KINDS:
        ensure_click_primary_candidate(vision)
        signals_before, signals_after = _event_signal_samples(run_dir, event)
        autoscroll = _middle_click_autoscroll_instruction(
            event, signals_before, signals_after
        )
        if autoscroll:
            return {"instruction": autoscroll}
        drag_phrase = _finish_scrollbar_track_click_drag(
            event,
            vision,
            signals_before=signals_before,
            signals_after=signals_after,
            include_nearby=True,
        )
        if drag_phrase:
            return {"instruction": drag_phrase}
        click_instruction = instruction_for_click(
            event, vision, promote_primary=False
        )
        if click_instruction is not None:
            payload = _instruction_result(
                click_instruction, event, vision, destination
            )
            if primary_candidate_char_target(vision) is not None:
                payload["use_char_target"] = False
            return payload

    if event.kind == "scroll":
        ensure_scroll_primary_candidate(vision)
        scroll_instruction = instruction_for_scroll(event, vision)
        if scroll_instruction is not None:
            return _instruction_result(
                scroll_instruction, event, vision, destination
            )

    if _pointer_vision_failed_for_llm_skip(event, vision, destination):
        if log_info is not None:
            log_info(
                f"analyze_event_to_cache skip LLM event={event.index} "
                f"kind={event.kind}: pointer YOLO/OCR failed; awaiting retry"
            )
        return None

    # Prefer deterministic rebuild (including YOLO twin) over burning LLM time.
    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        destination if destination else None,
        include_nearby=True,
        run_dir=run_dir,
    )
    if isinstance(rebuilt, str) and rebuilt.strip():
        if log_info is not None:
            log_info(
                f"analyze_event_to_cache skip LLM event={event.index} "
                f"kind={event.kind}: deterministic rebuild"
            )
        return _instruction_result(rebuilt.strip(), event, vision, destination)
    twin = vision.get("yolo_ocr_fallback_vision")
    if isinstance(twin, dict) and isinstance(twin.get("candidates"), list) and twin["candidates"]:
        twin_vision = {**twin, "vision_path": "yolo_ocr"}
        twin_dest = None
        if isinstance(destination, dict):
            dest_twin = destination.get("yolo_ocr_fallback_vision")
            if (
                isinstance(dest_twin, dict)
                and isinstance(dest_twin.get("candidates"), list)
                and dest_twin["candidates"]
            ):
                twin_dest = {**dest_twin, "vision_path": "yolo_ocr"}
        twin_rebuilt = rebuild_pointer_instruction(
            event,
            twin_vision,
            twin_dest,
            include_nearby=True,
        )
        if isinstance(twin_rebuilt, str) and twin_rebuilt.strip():
            if log_info is not None:
                log_info(
                    f"analyze_event_to_cache skip LLM event={event.index} "
                    f"kind={event.kind}: deterministic YOLO twin rebuild"
                )
            return _instruction_result(
                twin_rebuilt.strip(), event, twin_vision, twin_dest or {}
            )

    local = vision.get("local_cursor")
    if isinstance(local, (list, tuple)) and len(local) == 2:
        cursor_x, cursor_y = local[0], local[1]
    else:
        cursor_x, cursor_y = "", ""

    dest_local = destination.get("local_cursor")
    if isinstance(dest_local, (list, tuple)) and len(dest_local) == 2:
        destination_x, destination_y = dest_local[0], dest_local[1]
    else:
        destination_x, destination_y = "", ""

    field_context = format_field_context_hint(
        vision,
        typed_text=event.text if event.kind == "text_input" else None,
    )
    destination_field_context = destination.get("field_context") or "(none)"
    destination_candidate_text = destination.get("candidate_text") or "(none)"
    if event.kind == "drag":
        destination_offset_hints = format_drag_destination_offset_hints(
            destination,
            omit_when_inside=False,
        )
    elif event.kind in _CLICK_POINTER_KINDS:
        destination_offset_hints = format_drag_destination_offset_hints(vision)
    else:
        destination_offset_hints = "(not applicable)"

    prompt = get_prompt("recording_action_to_cache").format(
        event_json=event_summary_for_llm(event),
        cursor_x=cursor_x,
        cursor_y=cursor_y,
        candidate_text=vision.get("candidate_text") or "(none)",
        field_context=field_context,
        destination_x=destination_x,
        destination_y=destination_y,
        destination_candidate_text=destination_candidate_text,
        destination_field_context=destination_field_context,
        destination_offset_hints=destination_offset_hints,
        window_change_hint=format_window_change_hint(event.window_change),
    )

    user_content = prompt
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]
    shot = event.screenshot_path
    if shot and Path(shot).is_file() and event.kind in {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "hold",
        "scroll",
        "drag",
    }:
        images = [shot]
        if event.kind == "drag":
            end_shot = event.end_screenshot_path
            if end_shot and Path(end_shot).is_file() and end_shot != shot:
                images.append(end_shot)
        messages[0]["images"] = images

    try:
        result = await request_json_with_retry(
            messages=messages,
            response_schema=_INSTRUCTION_RESPONSE_SCHEMA,
            parse_reply=_parse_instruction_reply,
            retry_instruction=get_prompt("recording_action_to_cache_retry"),
            log_info=log_info,
            append_image_sizes=True,
        )
        if event.kind == "drag":
            instruction = enrich_drag_instruction(
                result["instruction"],
                vision=vision,
                destination=destination,
            )
            return _instruction_result(instruction, event, vision, destination)
        if event.kind in _CLICK_POINTER_KINDS:
            instruction = enrich_click_instruction_offset(
                result["instruction"],
                vision,
            )
            return _instruction_result(instruction, event, vision, destination)
        return _instruction_result(
            result["instruction"], event, vision, destination
        )
    except Exception as exc:
        # Soft-fail: timeouts/HTTP errors must not abort the whole analyze run.
        # asyncio.CancelledError is BaseException and still propagates.
        if log_info is not None:
            log_info(
                f"analyze_event_to_cache failed event={event.index}: "
                f"{type(exc).__name__}: {exc}"
            )
        return None


def _existing_screenshot_path(raw: str | None) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    path = Path(raw.strip())
    return str(path) if path.is_file() else None


def before_screenshot_for_outcome(event: RecordedEvent) -> str | None:
    """Return the pre-action screenshot path used as the before frame for verification."""
    return _existing_screenshot_path(event.screenshot_path)


def after_screenshot_for_outcome(
    event: RecordedEvent,
    next_event: RecordedEvent | None,
    *,
    final_after_screenshot: str | None = None,
) -> str | None:
    """Return the after frame for verification.

    Prefer the next event's before-shot, then a drag/typing end shot (typing end
    is settle-derived OCR only when there is no next / cross-monitor), then the
    session-level final screenshot taken before the hub window is restored.
    """
    if next_event is not None:
        next_before = _existing_screenshot_path(next_event.screenshot_path)
        if next_before is not None:
            return next_before
    if event.kind in ("text_input", "drag"):
        end_shot = _existing_screenshot_path(event.end_screenshot_path)
        if end_shot is not None:
            return end_shot
    return _existing_screenshot_path(final_after_screenshot)


def _parse_expected_outcome_reply(raw: str) -> dict[str, Any]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("expected_outcome reply must be an object")
    if "expected_outcome" not in data:
        raise ValueError("expected_outcome missing")
    value = data.get("expected_outcome")
    if value is None:
        return {"expected_outcome": None}
    if not isinstance(value, str):
        raise ValueError("expected_outcome must be string or null")
    cleaned = value.strip()
    return {"expected_outcome": cleaned or None}


async def infer_expected_outcome(
    *,
    instruction: str,
    before_screenshot: str,
    after_screenshot: str,
    window_change_hint: str = "(none)",
    log_info: Any = None,
) -> str | None:
    """Ask the LLM for a checkable success criterion from before/after screenshots."""
    instruction = instruction.strip()
    if not instruction:
        return None
    before_path = Path(before_screenshot)
    after_path = Path(after_screenshot)
    if not before_path.is_file() or not after_path.is_file():
        return None
    if before_path.resolve() == after_path.resolve():
        return None

    hint = window_change_hint.strip() if isinstance(window_change_hint, str) else ""
    prompt = get_prompt("recording_expected_outcome").format(
        instruction=instruction,
        window_change_hint=hint or "(none)",
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": prompt,
            "images": [str(before_path), str(after_path)],
        }
    ]
    try:
        result = await request_json_with_retry(
            messages=messages,
            response_schema=_EXPECTED_OUTCOME_RESPONSE_SCHEMA,
            parse_reply=_parse_expected_outcome_reply,
            retry_instruction=get_prompt("recording_expected_outcome_retry"),
            log_info=log_info,
            append_image_sizes=True,
        )
    except Exception as exc:
        # Soft-fail: one hung/timed-out vLLM call must not abort Analyze.
        # asyncio.CancelledError is BaseException and still propagates.
        if log_info is not None:
            log_info(f"infer_expected_outcome failed: {type(exc).__name__}: {exc}")
        return None
    outcome = result.get("expected_outcome")
    return outcome if isinstance(outcome, str) and outcome.strip() else None
