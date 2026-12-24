"""``OcrLine`` model, display labels, icon names, dedupe, and export destinations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cua_mcp.icon_map import (
    is_pua_char,
    lookup_pua_icon,
    text_has_pua,
    text_is_pua_only,
    unknown_icon_record,
)
from cua_mcp.select_mouse_target.detections import (
    _dedupe_overlapping_detections,
    _detection_from_bbox,
)
from cua_mcp.select_ui_element import UiDetection, _format_ui_candidates_text
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_NAMES,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.ocr_viewer.config import (
    OCR_EXPORT_DEFAULT_DIR,
    OCR_EXPORT_ICONS_DIR,
)


@dataclass(frozen=True)
class OcrLine:
    box: tuple[int, int, int, int]
    text: str
    line_type: str = "ocr"  # "ocr" | "element" | "ocr_icon" | …
    class_name: str = ""
    class_id: int | None = None
    chinese_ids: tuple[str, ...] = ()


def _is_ui_object_line(line: OcrLine) -> bool:
    return line.line_type != "ocr"


def _unknown_icon_label() -> str:
    return str(unknown_icon_record().get("chinese_id", "未知圖示"))


def _icon_label_for_pua(char: str) -> str:
    mapped = lookup_pua_icon(char)
    if mapped is None:
        return _unknown_icon_label()
    chinese_id = str(mapped.get("chinese_id", "")).strip()
    if chinese_id:
        return chinese_id
    icon_id = str(mapped.get("id", "")).strip()
    if icon_id and icon_id != "unknown_icon":
        return icon_id.replace("_", " ")
    return _unknown_icon_label()


def _icon_label_for_record(record: dict[str, Any]) -> str:
    chinese_id = str(record.get("chinese_id", "")).strip()
    if chinese_id:
        return chinese_id
    pua = record.get("pua")
    if isinstance(pua, str) and pua:
        return _icon_label_for_pua(pua)
    return _unknown_icon_label()


def _icon_labels_for_text(text: str) -> list[str]:
    return [_icon_label_for_pua(ch) for ch in text or "" if is_pua_char(ch)]


def _display_text_with_icon_labels(text: str) -> str:
    if not text:
        return ""
    if not text_has_pua(text):
        return text.strip()
    labels = _icon_labels_for_text(text)
    non_icon = "".join(ch for ch in text if not is_pua_char(ch)).strip()
    if labels and non_icon:
        return f"{', '.join(labels)} + {non_icon}"
    if labels:
        return ", ".join(labels)
    return non_icon


def _resolved_ui_ids(line: OcrLine) -> list[str]:
    if line.chinese_ids:
        return list(line.chinese_ids)
    if line.text:
        return _icon_labels_for_text(line.text)
    return []


def _ui_object_label(line: OcrLine) -> str:
    ids = _resolved_ui_ids(line)
    if ids:
        name = ", ".join(ids)
    elif line.text.strip():
        name = _display_text_with_icon_labels(line.text) or line.text.strip()
    else:
        name = line.class_name or line.line_type or "ui"
        if line.class_id is not None:
            name = f"{name} (class_id={line.class_id})"
    x, y, w, h = line.box
    return f"{name} @ ({x},{y}) {w}×{h}"


def _display_label_for_line(line: OcrLine) -> str:
    if _is_ui_object_line(line):
        return _ui_object_label(line)
    mapped = _display_text_with_icon_labels(line.text)
    return mapped if mapped else "<empty>"


_CLASS_NAME_TO_ID: dict[str, int] = {name: cid for cid, name in YOLO_CLASS_NAMES.items()}


def _class_id_for_line(line: OcrLine) -> int:
    if isinstance(line.class_id, int):
        return line.class_id
    name = (line.class_name or "").strip().lower()
    if name == "scrollbar_original":
        return YOLO_CLASS_SCROLLBAR
    if name == "input_original":
        return YOLO_CLASS_INPUT
    if name in _CLASS_NAME_TO_ID:
        return _CLASS_NAME_TO_ID[name]
    if line.line_type == "ocr":
        return YOLO_CLASS_TEXT
    return YOLO_CLASS_ELEMENT


def _ocr_line_to_ui_detection(line: OcrLine) -> UiDetection:
    """Map a viewer line to ``UiDetection`` for the agent candidate formatter."""
    class_id = _class_id_for_line(line)
    icons = (
        [{"chinese_id": cid} for cid in line.chinese_ids if cid]
        if line.chinese_ids
        else None
    )
    text = (line.text or "").strip() or None
    det = _detection_from_bbox(line.box, class_id, text=text, icons=icons)
    name = (line.class_name or "").strip()
    if name and name != det.class_name:
        return UiDetection(
            bbox=det.bbox,
            cx=det.cx,
            cy=det.cy,
            class_id=det.class_id,
            class_name=name,
            text=det.text,
            icons=det.icons,
        )
    return det


def _agent_format_detection_rows(lines: list[OcrLine]) -> list[str]:
    """Same rows as the agent LLM candidate list (``_format_ui_candidates_text``)."""
    if not lines:
        return []
    detections = [_ocr_line_to_ui_detection(line) for line in lines]
    text = _format_ui_candidates_text(detections, include_geometry=True)
    return text.split("\n") if text else []


def _is_scrollbar_original_line(line: OcrLine) -> bool:
    return (line.class_name or "").strip().lower() == "scrollbar_original"


def _is_input_original_line(line: OcrLine) -> bool:
    return (line.class_name or "").strip().lower() == "input_original"


def _split_debug_original_lines(
    lines: list[OcrLine],
) -> tuple[list[OcrLine], list[OcrLine], list[OcrLine]]:
    main: list[OcrLine] = []
    scrollbar_originals: list[OcrLine] = []
    input_originals: list[OcrLine] = []
    for line in lines:
        if _is_scrollbar_original_line(line):
            scrollbar_originals.append(line)
        elif _is_input_original_line(line):
            input_originals.append(line)
        else:
            main.append(line)
    return main, scrollbar_originals, input_originals


def _dedupe_ocr_lines(lines: list[OcrLine]) -> list[OcrLine]:
    """Drop heavily overlapping same-content boxes (agent ``_dedupe_overlapping_detections``).

    ``scrollbar_original`` / ``input_original`` / live UIA debug boxes are kept
    aside and appended unchanged so they are not removed as duplicates.
    """
    main, scrollbar_originals, input_originals = _split_debug_original_lines(lines)
    uia_debug = [line for line in main if _is_uia_debug_line(line)]
    main = [line for line in main if not _is_uia_debug_line(line)]
    if len(main) < 2:
        return [*main, *uia_debug, *scrollbar_originals, *input_originals]
    detections = [_ocr_line_to_ui_detection(line) for line in main]
    kept = _dedupe_overlapping_detections(detections)
    by_id = {id(det): idx for idx, det in enumerate(detections)}
    deduped = [main[by_id[id(det)]] for det in kept]
    return [*deduped, *uia_debug, *scrollbar_originals, *input_originals]


def _is_icon_ocr_line(line: OcrLine) -> bool:
    return line.line_type == "ocr" and text_has_pua(line.text)


def _is_pua_icon_identity_text(text: str) -> bool:
    """True when ``text`` is PUA-only (one or more icons, no other characters)."""
    return text_is_pua_only(text)


def _export_dest_for_icon_identity(is_icon: bool) -> Path:
    """Train export folder for explicit icon vs text identity."""
    return OCR_EXPORT_ICONS_DIR if is_icon else OCR_EXPORT_DEFAULT_DIR


def _export_dest_for_text(text: str) -> Path:
    """Train export folder: PUA-only icons → ``icons``; pure text or mixed PUA+text → ``cua_data``."""
    return _export_dest_for_icon_identity(_is_pua_icon_identity_text(text))


def _undo_export_files(paths: list[Path]) -> int:
    """Delete files from a prior export. Returns the number of files removed."""
    removed = 0
    for path in paths:
        if path.is_file():
            path.unlink()
            removed += 1
    return removed


_UIA_DEBUG_CLASS_NAMES = frozenset({"uia_text", "uia_input", "uia_scrollbar"})


def _yolo_class_key(line: OcrLine) -> str:
    """Resolve a display class key from ``class_name``, ``class_id``, or ``line_type``."""
    name = (line.class_name or "").strip().lower()
    if name:
        return name
    if line.class_id is not None:
        mapped = YOLO_CLASS_NAMES.get(line.class_id)
        if mapped:
            return mapped
    if line.line_type == "ocr":
        return "text"
    if line.line_type == "element":
        return "element"
    return ""


def _is_uia_debug_line(line: OcrLine) -> bool:
    return _yolo_class_key(line) in _UIA_DEBUG_CLASS_NAMES
