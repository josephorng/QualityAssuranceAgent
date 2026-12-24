from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from cua_mcp.icon_map import is_pua_char
from cua_mcp.select_ui_element import UiDetection
from cua_mcp.yolo_onnx import YOLO_CLASS_INPUT
from src.recorder.models import RecordedEvent
from src.recorder.vision_context import (
    build_vision_context_at_point,
    extract_nearest_text,
    resolve_event_screenshot_path,
    vision_source_fingerprint,
)
from src.recorder.vision_context.detections import (
    _global_to_local,
    _global_to_local_end,
    _point_inside_bbox,
)

# System caret is typically 1–3px on one axis; real edit fields are wider/taller.
_CARET_THIN_MAX_PX = 8
# Absorb small YOLO vs caret misalignment when expanding an Input clip.
_INPUT_CLIP_PAD_PX = 8


def _vision_for_llm(vision: dict[str, Any]) -> dict[str, Any]:
    return {
        "used_vision": vision.get("used_vision"),
        "candidate_text": vision.get("candidate_text"),
        "local_cursor": vision.get("local_cursor"),
        "candidates": vision.get("candidates"),
        "detection_count": vision.get("detection_count"),
    }


def _strip_ocr_caret(text: str) -> str:
    """Remove a trailing ``|`` that OCR often reads from the text caret."""
    cleaned = text.rstrip()
    if cleaned.endswith("|"):
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def focused_uia_text_from_event(
    event: RecordedEvent,
    run_dir: Path | None = None,
) -> str | None:
    """Return non-empty ``signals_after.focused.value`` captured at record time."""
    debug = event.window_snapshot_debug
    if not isinstance(debug, dict):
        return None
    after = debug.get("signals_after")
    if not isinstance(after, dict) and run_dir is not None:
        from src.recorder.models import hydrate_window_snapshot_debug

        hydrated = hydrate_window_snapshot_debug(run_dir, event.index, debug)
        if isinstance(hydrated, dict):
            after = hydrated.get("signals_after")
    if not isinstance(after, dict):
        return None
    focused = after.get("focused")
    if not isinstance(focused, dict):
        return None
    value = _strip_ocr_caret(str(focused.get("value") or "")).strip()
    return value or None


def _is_ocr_option_text(text: str) -> bool:
    """Skip empty / icon-only OCR strings when listing focus-rect options."""
    if not text:
        return False
    if all(is_pua_char(ch) for ch in text):
        return False
    return True


def _normalize_ltrb(
    rect: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    left, top, right, bottom = rect
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    return (left, top, right, bottom)


def _expand_thin_rect_for_debug(
    local_rect: tuple[int, int, int, int],
    *,
    min_size: int = 4,
) -> tuple[int, int, int, int]:
    """Grow a caret-thin rect so a 1px strip stays visible in debug overlays."""
    left, top, right, bottom = _normalize_ltrb(local_rect)
    width = right - left
    height = bottom - top
    if width < min_size:
        pad = (min_size - width + 1) // 2
        left -= pad
        right = left + min_size
    if height < min_size:
        pad = (min_size - height + 1) // 2
        top -= pad
        bottom = top + min_size
    return (left, top, right, bottom)


# Magenta focus / caret; cyan foreground window. Both stand out on light and dark UI.
_FOCUS_RECT_BGR = (255, 0, 255)
_FOREGROUND_RECT_BGR = (0, 255, 255)
# Lime click target; yellow same-class peers (other inputs/scrollbars);
# orange nearby landmarks with small directional arrows.
_TARGET_RECT_BGR = (0, 220, 0)
_PEER_RECT_BGR = (0, 215, 255)
_LANDMARK_RECT_BGR = (0, 140, 255)
# Fixed shaft length (px) for landmark direction arrows; same size for every side.
_LANDMARK_ARROW_LENGTH_PX = 18
_LANDMARK_ARROW_GAP_PX = 4
# Schema side → unit vector pointing toward where the click target sits.
_LANDMARK_SIDE_DIRECTION: dict[str, tuple[float, float]] = {
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "above": (0.0, -1.0),
    "below": (0.0, 1.0),
    "upper_left": (-1.0, -1.0),
    "upper_right": (1.0, -1.0),
    "lower_left": (-1.0, 1.0),
    "lower_right": (1.0, 1.0),
}


def _draw_rect_bgr(
    canvas: Any,
    rect_local: tuple[int, int, int, int],
    color: tuple[int, int, int],
    *,
    expand_thin: bool = True,
) -> None:
    import cv2

    left, top, right, bottom = (
        _expand_thin_rect_for_debug(rect_local) if expand_thin else rect_local
    )
    height, width = canvas.shape[:2]
    left = max(0, min(int(left), width - 1))
    right = max(0, min(int(right), width - 1))
    top = max(0, min(int(top), height - 1))
    bottom = max(0, min(int(bottom), height - 1))
    if right <= left or bottom <= top:
        return
    cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)


def _rect_center_xy(rect: tuple[int, int, int, int]) -> tuple[int, int]:
    left, top, right, bottom = _normalize_ltrb(rect)
    return (left + right) // 2, (top + bottom) // 2


def _clamp_point(
    x: int,
    y: int,
    *,
    width: int,
    height: int,
) -> tuple[int, int]:
    return max(0, min(int(x), width - 1)), max(0, min(int(y), height - 1))


def _unit_direction(dx: float, dy: float) -> tuple[float, float] | None:
    length = (dx * dx + dy * dy) ** 0.5
    if length <= 0.0:
        return None
    return dx / length, dy / length


def _landmark_edge_anchor(
    rect: tuple[int, int, int, int],
    dx: float,
    dy: float,
) -> tuple[int, int]:
    """Point on the landmark box edge in direction ``(dx, dy)``."""
    left, top, right, bottom = _normalize_ltrb(rect)
    cx, cy = _rect_center_xy(rect)
    if dx > 0:
        x = right
    elif dx < 0:
        x = left
    else:
        x = cx
    if dy > 0:
        y = bottom
    elif dy < 0:
        y = top
    else:
        y = cy
    return int(x), int(y)


def _draw_landmark_arrow_bgr(
    canvas: Any,
    landmark_rect: tuple[int, int, int, int],
    side: str | None,
    color: tuple[int, int, int],
) -> None:
    """Draw a small fixed-size arrow pointing by landmark ``side`` (not to target)."""
    import cv2

    if not side:
        return
    direction = _LANDMARK_SIDE_DIRECTION.get(str(side))
    if direction is None:
        return
    unit = _unit_direction(direction[0], direction[1])
    if unit is None:
        return
    ux, uy = unit
    height, width = canvas.shape[:2]
    edge_x, edge_y = _landmark_edge_anchor(landmark_rect, direction[0], direction[1])
    start_x = edge_x + int(round(ux * _LANDMARK_ARROW_GAP_PX))
    start_y = edge_y + int(round(uy * _LANDMARK_ARROW_GAP_PX))
    end_x = start_x + int(round(ux * _LANDMARK_ARROW_LENGTH_PX))
    end_y = start_y + int(round(uy * _LANDMARK_ARROW_LENGTH_PX))
    x1, y1 = _clamp_point(start_x, start_y, width=width, height=height)
    x2, y2 = _clamp_point(end_x, end_y, width=width, height=height)
    if abs(x2 - x1) < 2 and abs(y2 - y1) < 2:
        return
    cv2.arrowedLine(
        canvas,
        (x1, y1),
        (x2, y2),
        color,
        thickness=2,
        tipLength=0.35,
        line_type=cv2.LINE_AA,
    )


def draw_focus_rect_bgr(
    bgr: Any,
    focus_rect_local: tuple[int, int, int, int] | None = None,
    *,
    cursor_local: tuple[int, int] | None = None,
    foreground_rect_local: tuple[int, int, int, int] | None = None,
    target_rect_local: tuple[int, int, int, int] | None = None,
    peer_rects_local: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> Any:
    """Draw focus / foreground / click-target / peer / landmark overlays for HTML."""
    import cv2
    import numpy as np

    canvas = np.ascontiguousarray(bgr.copy())
    height, width = canvas.shape[:2]
    if foreground_rect_local is not None:
        # Window chrome is already large; do not expand like a caret strip.
        _draw_rect_bgr(
            canvas,
            foreground_rect_local,
            _FOREGROUND_RECT_BGR,
            expand_thin=False,
        )
    if focus_rect_local is not None:
        _draw_rect_bgr(canvas, focus_rect_local, _FOCUS_RECT_BGR, expand_thin=True)
        if cursor_local is not None:
            cx, cy = int(cursor_local[0]), int(cursor_local[1])
            if 0 <= cx < width and 0 <= cy < height:
                cv2.drawMarker(
                    canvas,
                    (cx, cy),
                    _FOCUS_RECT_BGR,
                    markerType=cv2.MARKER_CROSS,
                    markerSize=16,
                    thickness=2,
                )
    elif cursor_local is not None:
        cx, cy = int(cursor_local[0]), int(cursor_local[1])
        if 0 <= cx < width and 0 <= cy < height:
            cv2.drawMarker(
                canvas,
                (cx, cy),
                _FOCUS_RECT_BGR,
                markerType=cv2.MARKER_CROSS,
                markerSize=16,
                thickness=2,
            )
    for peer_rect in peer_rects_local or []:
        _draw_rect_bgr(
            canvas,
            peer_rect,
            _PEER_RECT_BGR,
            expand_thin=False,
        )
    if target_rect_local is not None:
        _draw_rect_bgr(
            canvas,
            target_rect_local,
            _TARGET_RECT_BGR,
            expand_thin=False,
        )
    for landmark in landmarks or []:
        if not isinstance(landmark, dict):
            continue
        rect = landmark.get("rect")
        if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
            continue
        try:
            landmark_rect = (
                int(rect[0]),
                int(rect[1]),
                int(rect[2]),
                int(rect[3]),
            )
        except (TypeError, ValueError):
            continue
        _draw_rect_bgr(
            canvas,
            landmark_rect,
            _LANDMARK_RECT_BGR,
            expand_thin=False,
        )
        side = landmark.get("side")
        side_key = str(side).strip() if side is not None else ""
        _draw_landmark_arrow_bgr(
            canvas,
            landmark_rect,
            side_key or None,
            _LANDMARK_RECT_BGR,
        )
    return canvas


def write_focus_rect_debug_image(
    *,
    bgr: Any,
    focus_rect_local: tuple[int, int, int, int],
    dest: Path,
    cursor_local: tuple[int, int] | None = None,
    foreground_rect_local: tuple[int, int, int, int] | None = None,
    target_rect_local: tuple[int, int, int, int] | None = None,
    peer_rects_local: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> Path | None:
    """Persist magenta focus / cyan foreground overlays next to YOLO/OCR debug artifacts."""
    from src.common.io_utils import imwrite_bgr

    annotated = draw_focus_rect_bgr(
        bgr,
        focus_rect_local,
        cursor_local=cursor_local,
        foreground_rect_local=foreground_rect_local,
        target_rect_local=target_rect_local,
        peer_rects_local=peer_rects_local,
        landmarks=landmarks,
    )
    if not imwrite_bgr(dest, annotated):
        return None
    return Path(dest)


def focus_rect_debug_image_path(
    run_dir: Path,
    event_index: int,
    *,
    suffix: str = "",
) -> Path:
    return Path(run_dir) / "yolo_ocr" / f"event_{int(event_index):03d}{suffix}_focus_rect.png"


def _is_caret_thin_rect(local_rect: tuple[int, int, int, int]) -> bool:
    """True when ``local_rect`` looks like a caret strip, not an edit-field bounds."""
    left, top, right, bottom = _normalize_ltrb(local_rect)
    return min(right - left, bottom - top) <= _CARET_THIN_MAX_PX


def _focus_rect_to_local(
    event: RecordedEvent,
    focus_rect: tuple[int, int, int, int],
    *,
    use_end: bool,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = focus_rect
    if use_end:
        tl = _global_to_local_end(event, (left, top))
        br = _global_to_local_end(event, (right, bottom))
    else:
        tl = _global_to_local(event, (left, top))
        br = _global_to_local(event, (right, bottom))
    return _normalize_ltrb((int(tl[0]), int(tl[1]), int(br[0]), int(br[1])))


def _bbox_to_ltrb(
    bbox: tuple[int, int, int, int],
    *,
    pad: int = 0,
) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    return (x - pad, y - pad, x + w + pad, y + h + pad)


def _union_ltrb(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    al, at, ar, ab = _normalize_ltrb(a)
    bl, bt, br, bb = _normalize_ltrb(b)
    return (min(al, bl), min(at, bt), max(ar, br), max(ab, bb))


def _select_input_containing_caret(
    detections: list[UiDetection],
    local_x: int,
    local_y: int,
) -> UiDetection | None:
    """Return the smallest YOLO Input bbox that contains the caret, if any.

    Distant nearest-Input fallback is intentionally omitted: unioning a far
    Input with a caret-thin focus builds a giant AABB that imports UI chrome
    into ``ocr_options``.
    """
    inputs = [det for det in detections if det.class_id == YOLO_CLASS_INPUT]
    containing = [det for det in inputs if _point_inside_bbox(local_x, local_y, det.bbox)]
    if not containing:
        return None
    return min(containing, key=lambda det: int(det.bbox[2]) * int(det.bbox[3]))


def _ocr_clip_rect_for_focus(
    *,
    local_focus_rect: tuple[int, int, int, int],
    detections: list[UiDetection],
    local_x: int,
    local_y: int,
    uia_field_clip_local: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int] | None:
    """Return the OCR clip rect for a focus rect.

    Wide UIA field bounds are used as-is. Caret-thin rects are not a usable
    clip; expand via a recorded/live UIA Edit|Document|ComboBox that contains
    the caret when available, else a YOLO Input that contains the caret
    (unioned with the caret) so typed text left of the caret is included.
    Without a containing field/Input, return None and let the caller fall back
    to a single nearest-text result (no wide ``ocr_options`` list).
    """
    if not _is_caret_thin_rect(local_focus_rect):
        return local_focus_rect

    if uia_field_clip_local is not None:
        left, top, right, bottom = _normalize_ltrb(uia_field_clip_local)
        if right > left and bottom > top:
            padded = (
                left - _INPUT_CLIP_PAD_PX,
                top - _INPUT_CLIP_PAD_PX,
                right + _INPUT_CLIP_PAD_PX,
                bottom + _INPUT_CLIP_PAD_PX,
            )
            return _union_ltrb(padded, local_focus_rect)

    input_det = _select_input_containing_caret(detections, local_x, local_y)
    if input_det is None:
        return None

    input_clip = _bbox_to_ltrb(input_det.bbox, pad=_INPUT_CLIP_PAD_PX)
    return _union_ltrb(input_clip, local_focus_rect)


def ocr_texts_inside_focus_rect(
    detections: list[UiDetection],
    local_rect: tuple[int, int, int, int],
) -> list[str]:
    """Return unique OCR strings whose detection centers lie inside ``local_rect``."""
    return [text for text, _cx, _cy in _ocr_entries_inside_focus_rect(detections, local_rect)]


def _ocr_entries_inside_focus_rect(
    detections: list[UiDetection],
    local_rect: tuple[int, int, int, int],
) -> list[tuple[str, int, int]]:
    """Unique ``(text, cx, cy)`` entries whose centers lie inside ``local_rect``."""
    left, top, right, bottom = _normalize_ltrb(local_rect)

    entries: list[tuple[str, int, int]] = []
    seen: set[str] = set()
    for det in sorted(detections, key=lambda item: (item.cy, item.cx)):
        raw = (det.text or "").strip()
        if not raw:
            continue
        if not (left <= det.cx <= right and top <= det.cy <= bottom):
            continue
        cleaned = _strip_ocr_caret(raw)
        if not _is_ocr_option_text(cleaned) or cleaned in seen:
            continue
        seen.add(cleaned)
        entries.append((cleaned, int(det.cx), int(det.cy)))
    return entries


def _nearest_ocr_entry(
    entries: list[tuple[str, int, int]],
    local_x: int,
    local_y: int,
    *,
    band_top: int | None = None,
    band_bottom: int | None = None,
    prefer_left_of_caret: bool = False,
) -> str | None:
    """Return the text entry whose center is nearest to the local caret point.

    When ``band_top``/``band_bottom`` are set, prefer entries in that vertical
    band (with small slack) so a filename field does not lose to a type
    dropdown on the next row. When ``prefer_left_of_caret`` is set, prefer
    text at or left of the caret (typical typed content in LTR/CJK fields).
    """
    if not entries:
        return None
    pool = entries
    if band_top is not None and band_bottom is not None:
        top, bottom = band_top, band_bottom
        if bottom < top:
            top, bottom = bottom, top
        slack = max(4, (bottom - top) // 2)
        in_band = [
            item
            for item in entries
            if (top - slack) <= item[2] <= (bottom + slack)
        ]
        if in_band:
            pool = in_band
    if prefer_left_of_caret:
        left = [item for item in pool if item[1] <= local_x]
        if left:
            pool = left
        else:
            # Nothing left of caret (e.g. caret at field start): prefer the same
            # text line over diagonally nearer chrome above/below the caret.
            return min(
                pool,
                key=lambda item: (
                    abs(item[2] - local_y),
                    (item[1] - local_x) ** 2 + (item[2] - local_y) ** 2,
                ),
            )[0]
    return min(
        pool,
        key=lambda item: (item[1] - local_x) ** 2 + (item[2] - local_y) ** 2,
    )[0]


def _uia_ocr_clip_local_for_event(
    event: RecordedEvent,
    *,
    use_end: bool,
) -> tuple[int, int, int, int] | None:
    """Convert ``event.ocr_clip_rect`` (screen LTRB) to screenshot-local LTRB."""
    clip = event.ocr_clip_rect
    if clip is None:
        return None
    return _focus_rect_to_local(event, clip, use_end=use_end)


def _resolve_or_sample_ocr_clip_rect(
    event: RecordedEvent,
) -> tuple[int, int, int, int] | None:
    """Prefer recorded ``ocr_clip_rect``; else live-sample when focus is caret-thin."""
    if event.ocr_clip_rect is not None:
        return event.ocr_clip_rect
    from src.recorder.uia_probe import sample_uia_ocr_clip_rect

    caret_xy = event.cursor_xy or event.anchor_click_xy
    return sample_uia_ocr_clip_rect(
        caret_xy=caret_xy,
        focus_rect=event.focus_rect,
    )


def _resolve_ocr_from_detections(
    *,
    bgr: Any,
    all_detections: list[UiDetection],
    local_x: int,
    local_y: int,
    focus_rect_local: tuple[int, int, int, int] | None,
    uia_field_clip_local: tuple[int, int, int, int] | None = None,
) -> tuple[str | None, list[str]]:
    """Return ``(ocr_text, ocr_options)`` from vision detections."""
    if focus_rect_local is not None:
        clip = _ocr_clip_rect_for_focus(
            local_focus_rect=focus_rect_local,
            detections=all_detections,
            local_x=local_x,
            local_y=local_y,
            uia_field_clip_local=uia_field_clip_local,
        )
        if clip is not None:
            caret_thin = _is_caret_thin_rect(focus_rect_local)
            entries = _ocr_entries_inside_focus_rect(all_detections, clip)
            ocr_options = [text for text, _cx, _cy in entries]
            if caret_thin:
                left, top, right, bottom = focus_rect_local
                ocr_text = _nearest_ocr_entry(
                    entries,
                    local_x,
                    local_y,
                    band_top=top,
                    band_bottom=bottom,
                    prefer_left_of_caret=True,
                )
            else:
                ocr_text = _nearest_ocr_entry(entries, local_x, local_y)
            return ocr_text, ocr_options
        # Caret-thin with no Input gate: fall back to nearest-text helper.

    raw_ocr = extract_nearest_text(bgr, all_detections, local_x, local_y)
    ocr_text: str | None = None
    if raw_ocr:
        cleaned = _strip_ocr_caret(raw_ocr)
        ocr_text = cleaned or None
    ocr_options = [ocr_text] if ocr_text else []
    return ocr_text, ocr_options


async def resolve_text_input_text(
    event: RecordedEvent,
    *,
    run_dir: Path,
    log_info: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Resolve typing text: UIA focused value, then Chinese OCR / English recorded.

    OCR remains available as an alternate. Disagreement refine uses the same
    hard rules in ``text_choose`` (LLM only as a rare leftover).
    """
    # Lazy import: text_choose imports ``_strip_ocr_caret`` from this module.
    from src.recorder.text_choose import apply_text_choice_hard_rules

    recorded_text = event.text or ""
    uia_text = focused_uia_text_from_event(event, run_dir=run_dir)
    ime = event.ime if isinstance(event.ime, dict) else None
    anchor = event.cursor_xy or event.anchor_click_xy
    if anchor is None:
        finalized = apply_text_choice_hard_rules(
            {
                "recorded_text": recorded_text,
                "uia_text": uia_text,
                "ime": ime,
                "ocr_text": None,
                "ocr_options": [],
                "resolved_text": recorded_text,
                "source": "recorded",
                "reason": "vision unavailable: no cursor or anchor coordinates",
            }
        )
        out_no_anchor: dict[str, Any] = {
            "text": finalized.get("resolved_text") or "",
            "recorded_text": recorded_text,
            "uia_text": finalized.get("uia_text"),
            "ime": finalized.get("ime") if isinstance(finalized.get("ime"), dict) else ime,
            "ocr_text": None,
            "ocr_options": [],
            "source": finalized.get("source") or "recorded",
            "meaningful": None,
            "reason": finalized.get("reason")
            or "vision unavailable: no cursor or anchor coordinates",
            "vision": None,
        }
        for key in (
            "zhuyin_text",
            "zhuyin_decoded",
            "zhuyin_ocr_compatible",
            "zhuyin_syllables",
        ):
            if key in finalized:
                out_no_anchor[key] = finalized[key]
        return out_no_anchor

    # Prefer end_screenshot_path when set: shared next-before (same monitor) or
    # settle-derived typing-monitor JPEG (cross-monitor). Map anchors with the
    # end frame's monitor offset.
    roi_monitor_offset = event.monitor_offset
    end_path = resolve_event_screenshot_path(event, run_dir, debug_name="_end")
    if end_path is not None:
        local = _global_to_local_end(event, anchor)
        debug_name = "_end"
        ocr_image_path = str(end_path)
        use_end = True
        if event.end_monitor_offset is not None:
            roi_monitor_offset = event.end_monitor_offset
    else:
        local = _global_to_local(event, anchor)
        debug_name = None
        ocr_image_path = None
        use_end = False

    # Sample UIA field clip off the vision thread when the event lacks one
    # (legacy recordings / re-analyze while the app is still open).
    ocr_clip_screen = await asyncio.to_thread(_resolve_or_sample_ocr_clip_rect, event)
    if ocr_clip_screen is not None and event.ocr_clip_rect is None:
        event = replace(event, ocr_clip_rect=ocr_clip_screen)

    vision = await asyncio.to_thread(
        build_vision_context_at_point,
        event,
        local_x=local[0],
        local_y=local[1],
        run_dir=run_dir,
        persist_debug=True,
        reference_xy=anchor,
        debug_name=debug_name,
        image_path=ocr_image_path,
        source_fingerprint=vision_source_fingerprint(event),
        monitor_offset=roi_monitor_offset,
    )
    bgr = vision.pop("bgr", None)
    all_detections = vision.pop("all_detections", [])
    ocr_text: str | None = None
    ocr_options: list[str] = []
    focus_local = (
        _focus_rect_to_local(event, event.focus_rect, use_end=use_end)
        if event.focus_rect is not None
        else None
    )
    uia_clip_local = _uia_ocr_clip_local_for_event(event, use_end=use_end)
    if bgr is not None and all_detections:
        ocr_text, ocr_options = _resolve_ocr_from_detections(
            bgr=bgr,
            all_detections=all_detections,
            local_x=local[0],
            local_y=local[1],
            focus_rect_local=focus_local,
            uia_field_clip_local=uia_clip_local,
        )
    if bgr is not None and focus_local is not None:
        write_focus_rect_debug_image(
            bgr=bgr,
            focus_rect_local=focus_local,
            dest=focus_rect_debug_image_path(
                run_dir,
                event.index,
                suffix=debug_name or "",
            ),
            cursor_local=local,
        )

    vision_for_llm = _vision_for_llm(vision)
    used_after = debug_name == "_end"
    finalized = apply_text_choice_hard_rules(
        {
            "recorded_text": recorded_text,
            "uia_text": uia_text,
            "ime": ime,
            "ocr_text": ocr_text,
            "ocr_options": ocr_options,
            "resolved_text": recorded_text,
            "source": "recorded",
            "reason": "",
        }
    )
    resolved_text = str(finalized.get("resolved_text") or "")
    source = str(finalized.get("source") or "recorded")
    reason = str(finalized.get("reason") or "")
    if log_info is not None:
        shot_label = "after" if used_after else "before"
        log_info(
            f"resolve_text_input_text event={event.index} "
            f"shot={shot_label} recorded={recorded_text!r} uia={uia_text!r} "
            f"ime={ime!r} ocr={ocr_text!r} ocr_options={len(ocr_options)} "
            f"resolved={resolved_text!r} source={source}"
        )
    out: dict[str, Any] = {
        "text": resolved_text,
        "recorded_text": recorded_text,
        "uia_text": finalized.get("uia_text"),
        "ime": finalized.get("ime") if isinstance(finalized.get("ime"), dict) else ime,
        "ocr_text": ocr_text,
        "ocr_options": ocr_options,
        "source": source,
        "meaningful": None,
        "reason": reason,
        "vision": vision_for_llm,
    }
    for key in (
        "zhuyin_text",
        "zhuyin_decoded",
        "zhuyin_ocr_compatible",
        "zhuyin_syllables",
    ):
        if key in finalized:
            out[key] = finalized[key]
    return out


def event_with_resolved_text(event: RecordedEvent, resolved: dict[str, Any]) -> RecordedEvent:
    """Return a copy of ``event`` with ``text`` replaced by the resolved value."""
    return replace(event, text=resolved["text"])
