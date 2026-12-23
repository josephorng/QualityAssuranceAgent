"""Filter and merge UIA input, scrollbar, and labeled-text rects."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes

from cua_mcp.geometry import (
    intersection_area_xywh,
    point_in_rect_xywh,
)
from src.recorder.uia_probe._constants import (
    DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    DEFAULT_UIA_CONTAINMENT_FRAC,
    DEFAULT_NESTED_ELEMENT_CONTAINMENT_FRAC,
    DEFAULT_UIA_CLIP_MIN_SIDE_PX,
    DEFAULT_UIA_CLIP_KEEP_AREA_FRAC,
    RectXywh,
    ScreenXyxy,
    LabeledScreenXyxy,
    LabeledRectXywh,
)
from src.recorder.uia_probe.labels import (
    is_oversized_uia_rect,
    is_uia_input_container_rect,
    canonicalize_uia_shell_status_label,
    unpack_uia_labeled,
)


def _intersect_local_box(
    lx: int,
    ly: int,
    w: int,
    h: int,
    image_w: int,
    image_h: int,
) -> RectXywh | None:
    """True image-local intersection; ``None`` when the box misses the frame."""
    x1 = max(0, int(lx))
    y1 = max(0, int(ly))
    x2 = min(int(image_w), int(lx) + int(w))
    y2 = min(int(image_h), int(ly) + int(h))
    iw = x2 - x1
    ih = y2 - y1
    if iw <= 0 or ih <= 0:
        return None
    return (x1, y1, iw, ih)


def _is_clipped_uia_sliver(
    *,
    orig_w: int,
    orig_h: int,
    clipped_w: int,
    clipped_h: int,
    min_side_px: int = DEFAULT_UIA_CLIP_MIN_SIDE_PX,
    keep_area_frac: float = DEFAULT_UIA_CLIP_KEEP_AREA_FRAC,
) -> bool:
    """True when clip left a tiny edge remnant of a larger off-monitor box."""
    ow, oh = int(orig_w), int(orig_h)
    cw, ch = int(clipped_w), int(clipped_h)
    if cw <= 0 or ch <= 0:
        return True
    min_side = int(min_side_px)
    # Shrunk into a hairline on an edge of a larger control.
    if (ow > min_side and cw <= min_side) or (oh > min_side and ch <= min_side):
        return True
    orig_area = float(max(0, ow) * max(0, oh))
    if orig_area <= 0.0:
        return True
    clipped_area = float(cw * ch)
    if cw == ow and ch == oh:
        return False
    return clipped_area / orig_area < float(keep_area_frac)


def filter_uia_input_rects(
    screen_xyxy: list[ScreenXyxy],
    *,
    window_screen_xywh: RectXywh,
    monitor_offset: tuple[int, int],
    image_w: int,
    image_h: int,
    ocr_roi: RectXywh | None = None,
    ocr_roi_pad: int = 0,
    max_area_frac: float = DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    drop_container_inputs: bool = False,
) -> list[RectXywh]:
    """Convert screen xyxy → image-local xywh; drop empty, oversized, out-of-ROI.

    When ``drop_container_inputs`` is True, also drop tall/huge Pane/Edit
    containers (not used for scrollbars).
    """
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    out: list[RectXywh] = []
    seen: set[RectXywh] = set()
    for left, top, right, bottom in screen_xyxy:
        if int(right) <= int(left) or int(bottom) <= int(top):
            continue
        local = (
            int(left) - ox,
            int(top) - oy,
            int(right) - int(left),
            int(bottom) - int(top),
        )
        clipped = _intersect_local_box(
            local[0], local[1], local[2], local[3], image_w, image_h
        )
        if clipped is None:
            continue
        x, y, w, h = clipped
        if _is_clipped_uia_sliver(
            orig_w=local[2],
            orig_h=local[3],
            clipped_w=w,
            clipped_h=h,
        ):
            continue
        box = (x, y, w, h)
        window_local = (
            int(window_screen_xywh[0]) - ox,
            int(window_screen_xywh[1]) - oy,
            int(window_screen_xywh[2]),
            int(window_screen_xywh[3]),
        )
        if is_oversized_uia_rect(box, window_local, max_area_frac=max_area_frac):
            continue
        if drop_container_inputs and is_uia_input_container_rect(box, window_local):
            continue
        if ocr_roi is not None and not point_in_rect_xywh(
            x + w * 0.5,
            y + h * 0.5,
            ocr_roi,
            pad=int(ocr_roi_pad),
        ):
            continue
        if box in seen:
            continue
        seen.add(box)
        out.append(box)
    return out


def filter_uia_scrollbar_rects(
    screen_xyxy: list[ScreenXyxy],
    *,
    window_screen_xywh: RectXywh,
    monitor_offset: tuple[int, int],
    image_w: int,
    image_h: int,
    ocr_roi: RectXywh | None = None,
    ocr_roi_pad: int = 0,
    max_area_frac: float = DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    drop_container_inputs: bool = False,
) -> list[RectXywh]:
    """Scrollbar filter: same as inputs but never drops tall container shapes."""
    del drop_container_inputs  # scrollbars may span the full window height
    return filter_uia_input_rects(
        screen_xyxy,
        window_screen_xywh=window_screen_xywh,
        monitor_offset=monitor_offset,
        image_w=image_w,
        image_h=image_h,
        ocr_roi=ocr_roi,
        ocr_roi_pad=ocr_roi_pad,
        max_area_frac=max_area_frac,
        drop_container_inputs=False,
    )


def filter_uia_labeled_text_rects(
    screen_labeled: list[LabeledScreenXyxy],
    *,
    window_screen_xywh: RectXywh,
    monitor_offset: tuple[int, int],
    image_w: int,
    image_h: int,
    ocr_roi: RectXywh | None = None,
    ocr_roi_pad: int = 0,
    max_area_frac: float = DEFAULT_UIA_OVERSIZE_AREA_FRAC,
) -> list[LabeledRectXywh]:
    """Convert labeled screen xyxy → image-local xywh + label; drop empty labels."""
    boxes_only = [unpack_uia_labeled(item)[0] for item in screen_labeled]
    filtered = filter_uia_input_rects(
        boxes_only,
        window_screen_xywh=window_screen_xywh,
        monitor_offset=monitor_offset,
        image_w=image_w,
        image_h=image_h,
        ocr_roi=ocr_roi,
        ocr_roi_pad=ocr_roi_pad,
        max_area_frac=max_area_frac,
    )
    # Re-pair labels: filter drops/reorders by geometry; map via converted local box.
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    label_by_box: dict[RectXywh, tuple[str, str]] = {}
    for item in screen_labeled:
        (left, top, right, bottom), label, control_type = unpack_uia_labeled(item)
        text = canonicalize_uia_shell_status_label(label)
        if not text:
            continue
        if int(right) <= int(left) or int(bottom) <= int(top):
            continue
        local = (
            int(left) - ox,
            int(top) - oy,
            int(right) - int(left),
            int(bottom) - int(top),
        )
        clipped = _intersect_local_box(
            local[0], local[1], local[2], local[3], image_w, image_h
        )
        if clipped is None:
            continue
        x, y, w, h = clipped
        label_by_box[(x, y, w, h)] = (text, control_type)
    out: list[LabeledRectXywh] = []
    seen: set[RectXywh] = set()
    for box in filtered:
        paired = label_by_box.get(box)
        if paired is None or box in seen:
            continue
        text, control_type = paired
        if not text:
            continue
        seen.add(box)
        out.append((box, text, control_type))
    return out



def _yolo_mostly_inside_uia(
    yolo: RectXywh,
    uia: RectXywh,
    *,
    frac: float = DEFAULT_UIA_CONTAINMENT_FRAC,
) -> bool:
    """True when intersection covers at least ``frac`` of the YOLO box area."""
    _x, _y, w, h = (int(v) for v in yolo)
    area = float(max(0, w) * max(0, h))
    if area <= 0.0:
        return False
    return intersection_area_xywh(yolo, uia) / area >= float(frac)


def _box_area_xywh(box: RectXywh) -> int:
    return max(0, int(box[2])) * max(0, int(box[3]))


def merge_nested_element_boxes(
    boxes: list[RectXywh],
    *,
    frac: float = DEFAULT_NESTED_ELEMENT_CONTAINMENT_FRAC,
) -> list[RectXywh]:
    """Drop element boxes that are mostly contained in a larger element.

    YOLO often emits a tight crop and a loose crop for the same icon. Keeping
    both blocks UIA 1-text+1-icon sibling association. Prefer the larger box.
    """
    if len(boxes) < 2:
        return list(boxes)
    contain_frac = float(frac)
    # Largest first so a kept box is never nested inside a later candidate.
    ordered = sorted(boxes, key=_box_area_xywh, reverse=True)
    kept: list[RectXywh] = []
    for box in ordered:
        if any(
            _yolo_mostly_inside_uia(box, outer, frac=contain_frac) for outer in kept
        ):
            continue
        kept.append(box)
    # Restore roughly top-to-bottom / left-to-right reading order.
    kept.sort(key=lambda b: (int(b[1]), int(b[0])))
    return kept



def _window_screen_xywh(hwnd: int) -> RectXywh | None:
    if os.name != "nt" or not hwnd:
        return None
    rect = wintypes.RECT()
    if not ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
        return None
    w = int(rect.right) - int(rect.left)
    h = int(rect.bottom) - int(rect.top)
    if w <= 0 or h <= 0:
        return None
    return (int(rect.left), int(rect.top), w, h)
