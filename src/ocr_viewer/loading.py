"""Parse OCR/YOLO JSON, run YOLO, and discover run, recording, and folder images."""

from __future__ import annotations

import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cua_mcp.color_spatial_segment import (
    _sidecar_json_path,
)
from cua_mcp.select_mouse_target.detect_bgr import _detect_mouse_targets_from_bgr
from cua_mcp.vision_backend import triton_yolo_model_name
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
)
from src.common.io_utils import imread_bgr, read_json, write_json
from src.common.settings import (
    ROOT_DIR,
)
from src.ocr_viewer.config import (
    _apply_yolo_triton_model,
    _IMAGE_SUFFIXES,
)
from src.ocr_viewer.lines import (
    OcrLine,
    _icon_label_for_record,
    _icon_labels_for_text,
)


_STRING_LINE_RE = re.compile(r"^\[(\d+),(\d+),(\d+),(\d+)\]\s*(.*)$")
_STRING_CENTER_RE = re.compile(r"^\[(\d+),(\d+)\]\s*(.*)$")


def _parse_conf_0_to_1(raw: str) -> tuple[float | None, str | None]:
    """Parse confidence in ``[0, 1]``; returns ``(value, None)`` or ``(None, error_message)``."""
    s = raw.strip()
    if not s:
        return None, "confidence is empty"
    try:
        v = float(s)
    except ValueError:
        return None, "confidence must be a number (e.g. 0.25)"
    if not (0.0 <= v <= 1.0):
        return None, "confidence must be between 0 and 1"
    return v, None


def _parse_string_line(line: str) -> OcrLine | None:
    raw = line.strip()
    match = _STRING_LINE_RE.match(raw)
    if match:
        x, y, w, h = (int(match.group(i)) for i in range(1, 5))
        return OcrLine(box=(x, y, w, h), text=match.group(5).strip())
    center_match = _STRING_CENTER_RE.match(raw)
    if center_match:
        cx, cy = (int(center_match.group(i)) for i in range(1, 3))
        # format_coordinate_text_from_regions() uses center points; render with a tiny marker box.
        x = max(0, cx - 2)
        y = max(0, cy - 2)
        return OcrLine(box=(x, y, 4, 4), text=center_match.group(3).strip())
    return None


def _normalize_lines(raw_lines: Any) -> list[OcrLine]:
    if not isinstance(raw_lines, list):
        return []
    parsed: list[OcrLine] = []
    for item in raw_lines:
        if isinstance(item, str):
            line = _parse_string_line(item)
            if line is not None:
                parsed.append(line)
            continue
        if (
            isinstance(item, (list, tuple))
            and len(item) == 3
            and isinstance(item[0], (list, tuple))
            and len(item[0]) == 4
            and isinstance(item[1], (list, tuple))
            and len(item[1]) == 2
        ):
            try:
                x, y, w, h = (int(v) for v in item[0])
            except (TypeError, ValueError):
                continue
            preds = item[2]
            if isinstance(preds, list):
                text = "".join(str(p) for p in preds).strip()
            else:
                text = str(preds).strip()
            parsed.append(OcrLine(box=(x, y, w, h), text=text))
            continue
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], (list, tuple))
            and len(item[0]) == 4
        ):
            try:
                x, y, w, h = (int(v) for v in item[0])
            except (TypeError, ValueError):
                continue
            text = str(item[1]).strip()
            parsed.append(OcrLine(box=(x, y, w, h), text=text))
            continue
        if isinstance(item, dict):
            box = item.get("box") or item.get("bbox") or item.get("rect")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                try:
                    x, y, w, h = (int(v) for v in box)
                except (TypeError, ValueError):
                    continue
                class_name = str(item.get("class_name", "")).strip()
                class_id = item.get("class_id")
                line_type = (
                    str(item.get("line_type", "")).strip()
                    or ("ocr" if class_name == "text" else "element" if class_name else "ocr")
                )
                parsed.append(
                    OcrLine(
                        box=(x, y, w, h),
                        text=str(item.get("text", "")).strip(),
                        line_type=line_type,
                        class_name=class_name,
                        class_id=int(class_id) if isinstance(class_id, int) else None,
                    )
                )
    return parsed


def copy_image_and_ocr_json_to_dir(
    image_path: Path,
    lines: list[OcrLine],
    dest_dir: Path,
) -> tuple[Path, Path]:
    """Copy ``image_path`` and a sidecar OCR JSON (from ``lines``) into ``dest_dir``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_img = dest_dir / image_path.name
    shutil.copy2(image_path, dest_img)
    dest_json = dest_dir / image_path.with_suffix(".json").name

    existing: dict[str, Any] = {}
    json_src = image_path.with_suffix(".json")
    if json_src.exists():
        raw = read_json(json_src, default={})
        if isinstance(raw, dict):
            existing = raw

    line_pairs = [[list(line.box), line.text] for line in lines]
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "image_path": str(dest_img),
        "image_name": dest_img.name,
        "line_height": existing.get("line_height", 32),
        "lines": line_pairs,
        "text": "\n".join(line.text for line in lines),
    }
    for key in ("yolo_elapsed_ms", "ocr_elapsed_ms", "source"):
        if key in existing:
            payload[key] = existing[key]
    write_json(dest_json, payload)
    return dest_img, dest_json


def _resolve_run_image_path(run_dir: Path, raw_path: str) -> Path | None:
    """Resolve a screenshot path from a run manifest or yolo_ocr JSON field."""
    if not raw_path.strip():
        return None
    direct = Path(raw_path)
    if direct.is_file():
        return direct
    by_name = run_dir / "screenshots" / direct.name
    if by_name.is_file():
        return by_name
    from_root = ROOT_DIR / raw_path
    if from_root.is_file():
        return from_root
    return None


def _load_candidate_lines(candidates: Any) -> list[OcrLine]:
    if not isinstance(candidates, list):
        return []
    lines: list[OcrLine] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        try:
            x, y, w, h = (int(v) for v in bbox)
        except (TypeError, ValueError):
            continue
        class_name = str(item.get("class_name", ""))
        text = str(item.get("text") or "").strip()
        icons = item.get("icons")
        icon_labels: tuple[str, ...] = ()
        if isinstance(icons, list):
            icon_labels = tuple(
                str(icon.get("chinese_id", "")).strip()
                for icon in icons
                if isinstance(icon, dict) and str(icon.get("chinese_id", "")).strip()
            )
        class_id = item.get("class_id")
        lines.append(
            OcrLine(
                box=(x, y, w, h),
                text=text,
                line_type="ocr" if class_name == "text" else "element",
                class_name=class_name,
                class_id=int(class_id) if isinstance(class_id, int) else None,
                chinese_ids=icon_labels,
            )
        )
    return lines


def load_ocr_lines(json_path: Path) -> tuple[list[OcrLine], str]:
    if not json_path.exists():
        return [], "Missing OCR JSON"
    try:
        data = read_json(json_path, default={})
    except Exception as exc:
        return [], f"JSON parse error: {exc}"
    if not isinstance(data, dict):
        return [], "Invalid JSON root"
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        lines = _load_candidate_lines(candidates)
        return lines, f"Loaded {len(lines)} vision candidates"
    lines = _normalize_lines(data.get("lines", []))
    return lines, f"Loaded {len(lines)} OCR lines"


def load_recorded_yolo_uia_lines(
    json_path: Path,
) -> tuple[list[OcrLine], str]:
    """Load final accepted vision ``candidates`` from a run/recording sidecar."""
    if not json_path.is_file():
        return [], (
            f"Missing sidecar JSON: {json_path.name}. "
            "Re-run move_mouse / recording analyze after the persist fix "
            "(multi-monitor captures write one JSON per detected monitor)."
        )
    try:
        data = read_json(json_path, default={})
    except Exception as exc:
        return [], f"JSON parse error: {exc}"
    if not isinstance(data, dict):
        return [], "Invalid JSON root"
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return [], (
            f"{json_path.name} has no candidates "
            "(re-run move_mouse / recording analyze to persist vision output)"
        )
    lines = _load_candidate_lines(candidates)
    if not lines:
        return [], f"{json_path.name} candidates empty"
    return (
        lines,
        f"Recorded candidates from {json_path.name}: {len(lines)}",
    )


def load_yolo_lines(image_path: Path, *, yolo_conf_threshold: float) -> tuple[list[OcrLine], str]:
    bgr = imread_bgr(image_path)
    if bgr is None:
        return [], "Could not read image for YOLO"
    try:
        original_scrollbars: list[tuple[int, int, int, int]] = []
        original_inputs: list[tuple[int, int, int, int]] = []
        candidates = _detect_mouse_targets_from_bgr(
            bgr,
            yolo_conf_threshold=yolo_conf_threshold,
            original_scrollbar_bboxes_out=original_scrollbars,
            original_input_bboxes_out=original_inputs,
        )
    except Exception as exc:
        return [], f"YOLO detect failed: {type(exc).__name__}: {exc}"
    lines: list[OcrLine] = []
    for det in candidates:
        text = det.text or ""
        if det.icons:
            icon_labels = tuple(_icon_label_for_record(i) for i in det.icons)
        else:
            icon_labels = tuple(_icon_labels_for_text(text))
        lines.append(
            OcrLine(
                box=det.bbox,
                text=text,
                line_type="ocr" if det.class_name == "text" else "element",
                class_name=det.class_name,
                class_id=det.class_id,
                chinese_ids=icon_labels,
            )
        )
    # Pre-fit YOLO scrollbar boxes (all of them) for "Original scrollbar" debug.
    for bbox in original_scrollbars:
        lines.append(
            OcrLine(
                box=bbox,
                text="",
                line_type="element",
                class_name="scrollbar_original",
                class_id=YOLO_CLASS_SCROLLBAR,
                chinese_ids=("scrollbar (original)",),
            )
        )
    for bbox in original_inputs:
        lines.append(
            OcrLine(
                box=bbox,
                text="",
                line_type="element",
                class_name="input_original",
                class_id=YOLO_CLASS_INPUT,
                chinese_ids=("input (original)",),
            )
        )
    return lines, f"Loaded {len(lines)} YOLO detections"


YoloLinesCache = dict[tuple[str, float, str], tuple[list[OcrLine], str]]


def resolve_image_lines(
    image_path: Path,
    *,
    yolo_conf_threshold: float,
    allow_yolo: bool,
    yolo_cache: YoloLinesCache | None = None,
    force_yolo: bool = False,
    run_dir: Path | None = None,
    yolo_model: str | None = None,
) -> tuple[list[OcrLine], str]:
    """Load detections from sidecar JSON, else cache or optional live YOLO."""
    if not force_yolo:
        json_path = _sidecar_json_path(image_path, run_dir)
        if json_path.is_file():
            return load_ocr_lines(json_path)

    model_name = _apply_yolo_triton_model(yolo_model or triton_yolo_model_name())
    cache_key = (str(image_path.resolve()), yolo_conf_threshold, model_name)
    if not force_yolo and yolo_cache is not None and cache_key in yolo_cache:
        return yolo_cache[cache_key]

    if not allow_yolo:
        return [], "No OCR JSON — click Reload YOLO detections"

    lines, status = load_yolo_lines(image_path, yolo_conf_threshold=yolo_conf_threshold)
    status = f"{status} [{model_name}]"
    if yolo_cache is not None:
        yolo_cache[cache_key] = (lines, status)
    return lines, status


def _discover_runs(runs_root: Path) -> list[Path]:
    if not runs_root.exists():
        return []
    return sorted([p for p in runs_root.iterdir() if p.is_dir()], reverse=True)


def _discover_run_images(run_dir: Path) -> list[Path]:
    """Images for a run: yolo_ocr/*.png|jpg, screenshots/, or paths from yolo_ocr JSON."""
    found: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        if not path.is_file():
            return
        key = str(path.resolve())
        if key in seen:
            return
        seen.add(key)
        found.append(path)

    yolo_dir = run_dir / "yolo_ocr"
    if yolo_dir.is_dir():
        for entry in sorted(yolo_dir.iterdir()):
            if not entry.is_file():
                continue
            suffix = entry.suffix.lower()
            if suffix in {".png", ".jpg", ".jpeg"}:
                add(entry)
            elif suffix == ".json":
                raw = read_json(entry, default={})
                if isinstance(raw, dict):
                    image_raw = raw.get("image_path")
                    if isinstance(image_raw, str):
                        resolved = _resolve_run_image_path(run_dir, image_raw)
                        if resolved is not None:
                            add(resolved)

    shots_dir = run_dir / "screenshots"
    if shots_dir.is_dir():
        for entry in sorted(shots_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                add(entry)

    return sorted(found, key=lambda p: p.name)


def _yolo_ocr_paired_images(run_dir: Path) -> list[Path]:
    return _discover_run_images(run_dir)


def _discover_folder_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    out: list[Path] = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES:
            out.append(p)
    return out


def _regions_to_ocr_lines(
    regions: list[tuple[tuple[int, int, int, int], tuple[int, int], list[str]]],
) -> list[OcrLine]:
    lines: list[OcrLine] = []
    for box, _center, preds in regions:
        text = "".join(str(p) for p in preds).strip()
        lines.append(OcrLine(box=tuple(int(v) for v in box), text=text))
    return lines


def _save_test_image_ocr_json(
    image_path: Path,
    lines: list[OcrLine],
    *,
    yolo_elapsed_ms: float | None = None,
    ocr_elapsed_ms: float | None = None,
    source: str,
) -> Path:
    out_path = image_path.with_suffix(".json")
    line_pairs = [[list(line.box), line.text] for line in lines]
    write_json(
        out_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image_path": str(image_path),
            "image_name": image_path.name,
            "line_height": 32,
            "yolo_elapsed_ms": yolo_elapsed_ms,
            "ocr_elapsed_ms": ocr_elapsed_ms,
            "source": source,
            "lines": line_pairs,
            "text": "\n".join(line.text for line in lines),
        },
    )
    return out_path
