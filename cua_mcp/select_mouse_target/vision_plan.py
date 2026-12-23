"""Per-call mouse vision plan and live UIA scan settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cua_mcp.instruction_offset import (
    split_vision_mode,
)
from src.common.nearby_side import (
    extract_nearby_hints_from_instruction,
    normalize_nearby_hints,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_NAMES,
    YOLO_CLASS_TEXT,
)


@dataclass(frozen=True)
class _MouseVisionPlan:
    """Instruction-guided shortcuts for capture-time YOLO/OCR work."""

    ocr_class_ids: frozenset[int]
    refine_with_uia: bool

    def describe(self) -> str:
        if not self.ocr_class_ids:
            ocr = "none"
        else:
            names = []
            for cls_id in sorted(self.ocr_class_ids):
                names.append(YOLO_CLASS_NAMES.get(cls_id, str(cls_id)))
            ocr = ",".join(names)
        return f"ocr_classes={ocr} refine_with_uia={self.refine_with_uia}"


def _mouse_vision_plan(
    instruction: str,
    nearby_objects: list[str] | None = None,
) -> _MouseVisionPlan:
    """Derive OCR plan from raw instruction text (no LLM wait).

    Hub scripts mark targets as ``…文字`` / ``…圖示`` / ``輸入欄`` / ``滾動條``.
    Ambiguous phrases (no class cue) keep both OCR streams. Class-only input /
    scrollbar targets skip OCR. UIA refine (inputs/scrollbars/text assist) is
    always on when a live hwnd is available.

    Directed nearby landmarks force both text and element OCR even when every
    phrase says only ``文字`` or only ``圖示``: the real control may be the
    other class at the same place (e.g. 「此」文字 vs 網格檢視).
    """
    phrases: list[str] = []
    _mode, raw = split_vision_mode((instruction or "").strip())
    raw = raw.strip()
    if raw:
        phrases.append(raw)
    if nearby_objects:
        phrases.extend(
            p.strip() for p in nearby_objects if isinstance(p, str) and p.strip()
        )
    nearby_hints = list(extract_nearby_hints_from_instruction(raw))
    if nearby_objects:
        nearby_hints.extend(normalize_nearby_hints(nearby_objects))
    for hint in nearby_hints:
        label = (hint.label or "").strip()
        if label:
            phrases.append(label)

    need_text = False
    need_icon = False
    ambiguous = False
    for phrase in phrases:
        if "文字" in phrase:
            need_text = True
        elif "圖示" in phrase or "元素" in phrase:
            need_icon = True
        elif "輸入欄" in phrase or "滾動條" in phrase:
            continue
        else:
            # No class cue in this phrase — may need either OCR stream.
            ambiguous = True

    if ambiguous or (need_text and need_icon):
        ocr_ids: frozenset[int] = frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    elif need_text:
        ocr_ids = frozenset({YOLO_CLASS_TEXT})
    elif need_icon:
        ocr_ids = frozenset({YOLO_CLASS_ELEMENT})
    else:
        ocr_ids = frozenset()

    directed_nearby = any(hint.side is not None for hint in nearby_hints)
    if directed_nearby and ocr_ids in (
        frozenset({YOLO_CLASS_TEXT}),
        frozenset({YOLO_CLASS_ELEMENT}),
    ):
        ocr_ids = frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})

    return _MouseVisionPlan(ocr_class_ids=ocr_ids, refine_with_uia=True)


# Control types whose UIA box replaces / refines YOLO ``input`` / ``scrollbar`` boxes.
_LIVE_UIA_SCAN_CONTROL_TYPES: frozenset[str] = frozenset(
    {"input", "combo_box", "scrollbar", "edit", "document", "spinner", "slider"}
)


def _live_uia_scan_needed(
    instruction: str,
    nearby_objects: list[str] | None,
    control_type_token: str | None,
    *,
    track_percent: Any | None = None,
) -> tuple[bool, str]:
    """Whether the live UIA input/scrollbar FindAll can change this move's result.

    The scan (``list_uia_input_and_scrollbar_boxes_image_local``) only prefer-replaces
    YOLO ``input`` / ``scrollbar`` boxes. Text / icon / button targets never read it,
    yet it costs seconds on large WinForms trees. Returns ``(needed, reason)``.
    """
    token = str(control_type_token or "").strip().lower()
    if track_percent is not None:
        return True, "track_percent"
    if token in _LIVE_UIA_SCAN_CONTROL_TYPES:
        return True, f"control_type={token}"
    _mode, raw = split_vision_mode((instruction or "").strip())
    phrases = [raw.strip()] + [
        p.strip() for p in (nearby_objects or []) if isinstance(p, str) and p.strip()
    ]
    for phrase in phrases:
        if "輸入欄" in phrase or "輸入框" in phrase or "滾動條" in phrase:
            return True, "input_or_scrollbar_phrase"
    if token:
        return False, f"control_type={token}"
    # No control type: only skip when the target phrase names a text / icon class.
    if any(cue in raw for cue in ("文字", "圖示", "元素")):
        return False, "text_or_icon_target"
    return True, "ambiguous_target"


def _live_uia_scan_kwargs(needed: bool) -> dict[str, Any]:
    """Only pass ``live_uia_scan`` when skipping (default stays armed)."""
    return {} if needed else {"live_uia_scan": False}
