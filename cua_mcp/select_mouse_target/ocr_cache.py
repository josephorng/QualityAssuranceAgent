"""OCR frame cache, reuse of unchanged OCR boxes, and OCR recognition."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any

import numpy as np

from cua_mcp.geometry import (
    iou_xywh,
)
from cua_mcp.read_screen_text.ocr_image import (
    _expand_box,
    _ocr_boxes_on_bgr,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from cua_mcp.select_mouse_target._shared import (
    OCR_REUSE_MIN_IOU,
)


@dataclass(frozen=True)
class _OcrFrameEntry:
    """One OCR box kept until its pixels change or a new read replaces it."""

    bbox: tuple[int, int, int, int]
    mode: str
    text: tuple[str, ...]


@dataclass(frozen=True)
class _OcrFrameSlot:
    """Latest screenshot and still-valid OCR results for one monitor.

    Entries survive later captures whose ROI does not include them. A capture
    drops an entry when the expanded box pixels differ, and replaces it when a
    new box of the same mode overlaps it and is read again.
    """

    shape: tuple[int, ...]
    bgr: np.ndarray
    entries: tuple[_OcrFrameEntry, ...]


_OCR_FRAME_CACHE: dict[int, _OcrFrameSlot] = {}
_OCR_FRAME_CACHE_LOCK = threading.Lock()


def clear_ocr_frame_cache() -> None:
    """Drop remembered monitor screenshots. Tests use this for isolation."""
    with _OCR_FRAME_CACHE_LOCK:
        _OCR_FRAME_CACHE.clear()


def _store_ocr_frame_cache(
    cache_key: int,
    bgr: np.ndarray,
    entries: list[_OcrFrameEntry],
) -> None:
    slot = _OcrFrameSlot(
        shape=tuple(int(v) for v in bgr.shape),
        bgr=np.array(bgr, copy=True),
        entries=tuple(entries),
    )
    with _OCR_FRAME_CACHE_LOCK:
        _OCR_FRAME_CACHE[cache_key] = slot


def _take_ocr_frame_cache(cache_key: int, shape: tuple[int, ...]) -> _OcrFrameSlot | None:
    """Return the previous slot when its image shape matches, else drop it."""
    with _OCR_FRAME_CACHE_LOCK:
        slot = _OCR_FRAME_CACHE.get(cache_key)
        if slot is None:
            return None
        if slot.shape != shape:
            _OCR_FRAME_CACHE.pop(cache_key, None)
            return None
        return slot


def _ocr_overlap_pixels_equal(
    prev_bgr: np.ndarray,
    prev_box: tuple[int, int, int, int],
    new_bgr: np.ndarray,
    new_box: tuple[int, int, int, int],
) -> bool:
    """True when the expanded boxes share identical pixels at the same coordinates.

    Expansion matches the margin ``_ocr_boxes_on_bgr`` adds before CRNN. A 1-pixel
    box shift on a still screen still matches; a changed glyph does not.
    """
    img_h, img_w = int(new_bgr.shape[0]), int(new_bgr.shape[1])
    if prev_bgr.shape[:2] != (img_h, img_w):
        return False
    px, py, pw, ph = _expand_box(*prev_box, img_w, img_h)
    nx, ny, nw, nh = _expand_box(*new_box, img_w, img_h)
    ix1, iy1 = max(px, nx), max(py, ny)
    ix2, iy2 = min(px + pw, nx + nw), min(py + ph, ny + nh)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    return bool(
        np.array_equal(
            prev_bgr[iy1:iy2, ix1:ix2],
            new_bgr[iy1:iy2, ix1:ix2],
        )
    )


def _retain_unchanged_ocr_entries(
    prev_bgr: np.ndarray,
    entries: tuple[_OcrFrameEntry, ...] | list[_OcrFrameEntry],
    new_bgr: np.ndarray,
) -> list[_OcrFrameEntry]:
    """Drop cached boxes whose expanded pixels differ on ``new_bgr``.

    Checked for every entry, including ones outside this capture's ROI, so a
    label that changes off-screen is not served later from the old string.
    """
    if prev_bgr.shape[:2] != new_bgr.shape[:2]:
        return []
    return [
        entry
        for entry in entries
        if _ocr_overlap_pixels_equal(prev_bgr, entry.bbox, new_bgr, entry.bbox)
    ]


def _match_reused_ocr_entries(
    prev_bgr: np.ndarray,
    prev_entries: tuple[_OcrFrameEntry, ...] | list[_OcrFrameEntry],
    new_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    modes: list[str],
) -> tuple[list[list[str] | None], set[int]]:
    """Map new boxes to cached strings and to the cache indexes those strings used.

    One previous box is given to at most one new box. Higher IoU wins. The pair
    must share a decode mode, overlap by at least :data:`OCR_REUSE_MIN_IOU`, and
    have identical pixels on the intersection of the expanded rects. The returned
    index set contains only pairs that passed the pixel check.
    """
    reused: list[list[str] | None] = [None] * len(boxes)
    used_old: set[int] = set()
    if prev_bgr.shape[:2] != new_bgr.shape[:2] or not prev_entries or not boxes:
        return reused, used_old

    pairs: list[tuple[float, int, int]] = []
    for new_i, (box, mode) in enumerate(zip(boxes, modes, strict=True)):
        for old_i, entry in enumerate(prev_entries):
            if entry.mode != mode:
                continue
            score = iou_xywh(box, entry.bbox)
            if score >= OCR_REUSE_MIN_IOU:
                pairs.append((score, new_i, old_i))
    pairs.sort(key=lambda item: item[0], reverse=True)

    used_new: set[int] = set()
    assigned: dict[int, int] = {}
    for _score, new_i, old_i in pairs:
        if new_i in used_new or old_i in used_old:
            continue
        used_new.add(new_i)
        used_old.add(old_i)
        assigned[new_i] = old_i

    confirmed: set[int] = set()
    for new_i, old_i in assigned.items():
        entry = prev_entries[old_i]
        if _ocr_overlap_pixels_equal(prev_bgr, entry.bbox, new_bgr, boxes[new_i]):
            reused[new_i] = list(entry.text)
            confirmed.add(old_i)
    return reused, confirmed


def _assign_reused_ocr_texts(
    prev_bgr: np.ndarray,
    prev_entries: tuple[_OcrFrameEntry, ...] | list[_OcrFrameEntry],
    new_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    modes: list[str],
) -> list[list[str] | None]:
    """Map each new box to a previous OCR string, or None when it must be read."""
    reused, _used_old = _match_reused_ocr_entries(
        prev_bgr,
        prev_entries,
        new_bgr,
        boxes,
        modes,
    )
    return reused


def _drop_entries_replaced_by_fresh_ocr(
    entries: list[_OcrFrameEntry],
    fresh_boxes: list[tuple[int, int, int, int]],
    fresh_modes: list[str],
) -> list[_OcrFrameEntry]:
    """Drop a cached box when a newly read box of the same mode overlaps it."""
    if not entries or not fresh_boxes:
        return entries
    kept: list[_OcrFrameEntry] = []
    for entry in entries:
        replaced = False
        for box, mode in zip(fresh_boxes, fresh_modes, strict=True):
            if entry.mode == mode and iou_xywh(entry.bbox, box) >= OCR_REUSE_MIN_IOU:
                replaced = True
                break
        if not replaced:
            kept.append(entry)
    return kept


def _recognize_ocr_boxes(
    bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    modes: list[str],
    *,
    cache_key: int | None,
) -> tuple[list[list[str]], int, int]:
    """OCR ``boxes``, reusing identical regions when ``cache_key`` is set.

    Returns ``(predictions, reused_count, fresh_count)``. A missing key never
    reads or writes the monitor cache. A set key keeps prior entries whose
    pixels still match, including boxes outside this capture, and replaces an
    entry when this capture reads an overlapping box.
    """
    if len(modes) != len(boxes):
        raise ValueError(
            f"mode length {len(modes)} does not match box count {len(boxes)}"
        )
    prev_entries: list[_OcrFrameEntry] = []
    reused: list[list[str] | None] = [None] * len(boxes)
    used_old: set[int] = set()
    if cache_key is not None:
        slot = _take_ocr_frame_cache(cache_key, tuple(int(v) for v in bgr.shape))
        if slot is not None:
            prev_entries = _retain_unchanged_ocr_entries(slot.bgr, slot.entries, bgr)
            reused, used_old = _match_reused_ocr_entries(
                slot.bgr,
                prev_entries,
                bgr,
                boxes,
                modes,
            )

    fresh_indices = [i for i, pred in enumerate(reused) if pred is None]
    fresh_boxes = [boxes[i] for i in fresh_indices]
    fresh_modes = [modes[i] for i in fresh_indices]
    fresh_preds = (
        _ocr_boxes_on_bgr(bgr, fresh_boxes, mode=fresh_modes) if fresh_boxes else []
    )
    if len(fresh_preds) != len(fresh_indices):
        raise RuntimeError(
            f"OCR returned {len(fresh_preds)} results for {len(fresh_indices)} boxes"
        )

    preds: list[list[str]] = []
    frame_entries: list[_OcrFrameEntry] = []
    fresh_cursor = 0
    for i, box in enumerate(boxes):
        cached = reused[i]
        if cached is None:
            pred = list(fresh_preds[fresh_cursor])
            fresh_cursor += 1
        else:
            pred = cached
        preds.append(pred)
        frame_entries.append(
            _OcrFrameEntry(bbox=box, mode=modes[i], text=tuple(pred))
        )

    if cache_key is not None:
        retained = [
            entry for index, entry in enumerate(prev_entries) if index not in used_old
        ]
        retained = _drop_entries_replaced_by_fresh_ocr(
            retained,
            fresh_boxes,
            fresh_modes,
        )
        _store_ocr_frame_cache(cache_key, bgr, retained + frame_entries)
    return preds, len(boxes) - len(fresh_indices), len(fresh_indices)


def _vision_debug_layers(
    yolo_boxes: list[dict[str, Any]],
    uia_labeled_texts: list[tuple[tuple[int, int, int, int], str]],
    uia_inputs: list[tuple[int, int, int, int]],
    uia_scrollbars: list[tuple[int, int, int, int]],
) -> dict[str, Any]:
    """Image-local YOLO + UIA boxes for run/recording overlay debug."""
    from src.recorder.uia_probe import unpack_uia_labeled

    uia_boxes: list[dict[str, Any]] = []
    for item in uia_labeled_texts:
        bbox, label, control_type = unpack_uia_labeled(item)
        row: dict[str, Any] = {
            "bbox": [int(v) for v in bbox],
            "class_name": "uia_text",
            "text": str(label or ""),
        }
        if control_type:
            row["control_type"] = control_type
        uia_boxes.append(row)
    uia_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "uia_input", "text": ""}
        for bbox in uia_inputs
    )
    uia_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "uia_scrollbar", "text": ""}
        for bbox in uia_scrollbars
    )
    return {"yolo": list(yolo_boxes), "uia": uia_boxes}


def _ui_detection_candidate_dict(det: UiDetection) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "bbox": [int(v) for v in det.bbox],
        "center": [int(det.cx), int(det.cy)],
        "class_id": det.class_id,
        "class_name": det.class_name,
        "text": det.text,
        "icons": det.icons,
    }
    if det.source:
        payload["source"] = det.source
    if det.uia_control_type:
        payload["uia_control_type"] = det.uia_control_type
    return payload
