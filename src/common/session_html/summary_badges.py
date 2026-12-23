"""Replay/vision-mode badges and the instruction summary line."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any



_REPLAY_VISION_LABELS = {"uia": "UIA", "yolo_ocr": "YOLO+OCR"}


def _replay_vision_label(timing: Any) -> str | None:
    """Label for a live pointer resolve. ``None`` when the tool did not record one.

    ``uia_*`` variants (subtarget / constellation) count as UIA — same rule as
    the amber replay badge.
    """
    if not isinstance(timing, dict):
        return None
    key = str(timing.get("vision_path") or "").strip().lower()
    if key == "yolo_ocr":
        return "YOLO+OCR"
    if key == "uia" or key.startswith("uia_"):
        return "UIA"
    return _REPLAY_VISION_LABELS.get(key) or None


def _replay_paths_for_operation(operation: dict[str, Any]) -> list[str]:
    """Vision path that actually resolved a successful move or drag."""
    if not operation.get("ok"):
        return []
    args = operation.get("args")
    if not isinstance(args, dict):
        return []
    direct = _replay_vision_label(args.get("timing"))
    if direct:
        return [direct]
    labels: list[str] = []
    for key, prefix in (("start_target", "起點 "), ("destination_target", "終點 ")):
        target = args.get(key)
        if not isinstance(target, dict):
            continue
        label = _replay_vision_label(target.get("timing"))
        if label:
            labels.append(f"{prefix}{label}")
    return labels


def _replay_vision_summary_badges(operations: list[dict[str, Any]]) -> str:
    """Step-summary badges for the path that succeeded during replay."""
    seen: list[str] = []
    for operation in operations:
        for label in _replay_paths_for_operation(operation):
            text = f"回放 {label}"
            if text not in seen:
                seen.append(text)
    return "".join(
        f'<span class="badge neutral">{escape(text)}</span>' for text in seen
    )


def _vision_mode_summary_badges(recording_target: dict[str, Any] | None) -> str:
    """Show the recording vision path, and why a side stayed YOLO+OCR."""
    if not isinstance(recording_target, dict):
        return ""
    recording = recording_target.get("recording")
    event = recording_target.get("event")
    if not isinstance(recording, Path) or not isinstance(event, dict):
        return ""
    raw_index = event.get("index")
    if not isinstance(raw_index, int):
        return ""
    from src.recorder.vision_context import load_yolo_ocr_payload

    def one(suffix: str, prefix: str) -> str:
        payload = load_yolo_ocr_payload(recording, raw_index, suffix=suffix)
        if not isinstance(payload, dict):
            return ""
        path = payload.get("vision_path")
        if path == "uia":
            mode = "UIA"
        elif path == "yolo_ocr":
            mode = "YOLO+OCR"
        else:
            return ""
        text = f"{prefix}{mode}"
        reason = payload.get("vision_path_reason")
        if isinstance(reason, str) and reason.strip():
            text = f"{text}：{reason.strip()}"
        return f'<span class="badge neutral">{escape(text)}</span>'

    if event.get("kind") == "drag":
        return one("", "起點 ") + one("_end", "終點 ")
    return one("", "")


def _render_instruction_summary_html(
    *,
    controls: str,
    step_label: str,
    title: str,
    text_extra: str = "",
    badges: str = "",
    actions: str = "",
) -> str:
    """Collapsed-step header: controls/badges on row 1, instruction text below."""
    badges_html = (
        f'<span class="instruction-badges">{badges}</span>' if badges else ""
    )
    actions_html = (
        f'<span class="instruction-summary-actions">{actions}</span>' if actions else ""
    )
    return (
        "<summary>"
        '<div class="instruction-summary-main">'
        '<div class="instruction-summary-top">'
        f"{controls}"
        f"{badges_html}"
        f"{actions_html}"
        "</div>"
        '<span class="instruction-summary-text">'
        '<span class="instruction-summary-line">'
        f'<span class="instruction-number">{step_label}</span>'
        f'<span class="instruction-title">{title}</span>'
        "</span>"
        f"{text_extra}"
        "</span>"
        "</div>"
        "</summary>"
    )
