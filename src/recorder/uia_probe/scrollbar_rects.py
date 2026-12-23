"""Scrollbar thumb geometry: match thumb centers and compose scrollbar rects."""

from __future__ import annotations

from src.recorder.uia_probe._constants import (
    _SCROLLBAR_LINE_OVERLAP_FRAC,
    _SCROLLBAR_CONTROL_CONTAIN_AREA_RATIO,
    RectXywh,
    ScreenXyxy,
)


def _xyxy_area(box: ScreenXyxy) -> int:
    return max(0, int(box[2]) - int(box[0])) * max(0, int(box[3]) - int(box[1]))


def _xyxy_intersection_area(left: ScreenXyxy, right: ScreenXyxy) -> int:
    width = min(int(left[2]), int(right[2])) - max(int(left[0]), int(right[0]))
    height = min(int(left[3]), int(right[3])) - max(int(left[1]), int(right[1]))
    if width <= 0 or height <= 0:
        return 0
    return width * height


def _union_xyxy(boxes: list[ScreenXyxy]) -> ScreenXyxy:
    return (
        min(int(box[0]) for box in boxes),
        min(int(box[1]) for box in boxes),
        max(int(box[2]) for box in boxes),
        max(int(box[3]) for box in boxes),
    )


def _thumb_is_vertical(thumb: ScreenXyxy) -> bool:
    return (int(thumb[3]) - int(thumb[1])) >= (int(thumb[2]) - int(thumb[0]))


def _cross_axis_overlap_frac(thumb: ScreenXyxy, button: ScreenXyxy) -> float:
    """Overlap of the thumb and button on the scrollbar's cross axis, over the shorter side."""
    if _thumb_is_vertical(thumb):
        overlap = min(int(thumb[2]), int(button[2])) - max(int(thumb[0]), int(button[0]))
        shorter = min(int(thumb[2]) - int(thumb[0]), int(button[2]) - int(button[0]))
    else:
        overlap = min(int(thumb[3]), int(button[3])) - max(int(thumb[1]), int(button[1]))
        shorter = min(int(thumb[3]) - int(thumb[1]), int(button[3]) - int(button[1]))
    if overlap <= 0 or shorter <= 0:
        return 0.0
    return float(overlap) / float(shorter)


def _main_axis_gap(thumb: ScreenXyxy, button: ScreenXyxy) -> int:
    """Zero when the boxes meet on the scrollbar axis; otherwise the gap in pixels."""
    if _thumb_is_vertical(thumb):
        if int(button[3]) < int(thumb[1]):
            return int(thumb[1]) - int(button[3])
        if int(thumb[3]) < int(button[1]):
            return int(button[1]) - int(thumb[3])
        return 0
    if int(button[2]) < int(thumb[0]):
        return int(thumb[0]) - int(button[2])
    if int(thumb[2]) < int(button[0]):
        return int(button[0]) - int(thumb[2])
    return 0


def _on_same_scrollbar_line(thumb: ScreenXyxy, button: ScreenXyxy) -> bool:
    """True when ``button`` lies on the thumb's scrollbar line.

    A vertical thumb shares its column (x overlap). A horizontal thumb shares
    its row (y overlap). The shared span must cover at least half of the
    shorter cross-axis side, so a neighbor that only clips the edge does not join.
    """
    return _cross_axis_overlap_frac(thumb, button) >= _SCROLLBAR_LINE_OVERLAP_FRAC


def _xywh_to_xyxy_screen(box: RectXywh) -> ScreenXyxy:
    x, y, w, h = (int(v) for v in box[:4])
    return (x, y, x + w, y + h)


def _xyxy_center(box: ScreenXyxy) -> tuple[int, int]:
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    return (x1 + x2) // 2, (y1 + y2) // 2


def match_scrollbar_thumb_center(
    scrollbar_xywh: RectXywh,
    thumb_rects_xyxy: list[ScreenXyxy],
) -> tuple[int, int] | None:
    """Pick the live thumb center aligned with ``scrollbar_xywh``, or ``None``.

    Accepts any Thumb rect on the same line that is strictly shorter than the
    full track on the main axis (name gates are not applied — inside a known
    scrollbar bbox empty-named Win32/Chromium thumbs are valid).
    """
    sx, sy, sw, sh = (int(v) for v in scrollbar_xywh[:4])
    if sw <= 0 or sh <= 0:
        return None
    bar = _xywh_to_xyxy_screen((sx, sy, sw, sh))
    vertical = sh >= sw
    bar_main = sh if vertical else sw
    best: ScreenXyxy | None = None
    best_key: tuple[float, float, int] | None = None
    for raw in thumb_rects_xyxy:
        thumb = (
            int(raw[0]),
            int(raw[1]),
            int(raw[2]),
            int(raw[3]),
        )
        tw = int(thumb[2]) - int(thumb[0])
        th = int(thumb[3]) - int(thumb[1])
        if tw <= 0 or th <= 0:
            continue
        thumb_main = th if vertical else tw
        if thumb_main >= bar_main:
            continue
        if not _on_same_scrollbar_line(bar, thumb):
            continue
        inter = _xyxy_intersection_area(bar, thumb)
        thumb_area = float(tw * th)
        if thumb_area <= 0 or inter / thumb_area < 0.5:
            continue
        key = (
            _cross_axis_overlap_frac(bar, thumb),
            inter / thumb_area,
            thumb_main,
        )
        if best_key is None or key > best_key:
            best_key = key
            best = thumb
    if best is None:
        return None
    return _xyxy_center(best)


def _scrollbar_control_already_covers(control: ScreenXyxy, part: ScreenXyxy) -> bool:
    """True when ``part`` is the thumb inside an already-found ScrollBar control."""
    part_area = _xyxy_area(part)
    if part_area <= 0:
        return True
    if _xyxy_intersection_area(control, part) / part_area < 0.8:
        return False
    control_area = _xyxy_area(control)
    return control_area <= part_area * _SCROLLBAR_CONTROL_CONTAIN_AREA_RATIO


def compose_scrollbar_screen_rects(
    scrollbar_controls: list[ScreenXyxy],
    thumbs: list[ScreenXyxy],
    line_buttons: list[ScreenXyxy],
) -> tuple[list[ScreenXyxy], list[int]]:
    """ScrollBar controls plus one rect per thumb and its line buttons.

    Each thumb is a scrollbar (WPF ``ScrollbarThumb`` or WinForms ``Position``).
    Line/page buttons on that thumb's line are unioned into the same rectangle.
    A thumb already covered by a similar-sized ScrollBar control is not added
    again.

    The second list is the indexes of ``line_buttons`` absorbed into a thumb.
    """
    grouped: list[list[ScreenXyxy]] = [[thumb] for thumb in thumbs]
    used: list[int] = []
    for index, button in enumerate(line_buttons):
        best_thumb: int | None = None
        best_key: tuple[float, int] | None = None
        for thumb_index, thumb in enumerate(thumbs):
            if not _on_same_scrollbar_line(thumb, button):
                continue
            key = (
                _cross_axis_overlap_frac(thumb, button),
                -_main_axis_gap(thumb, button),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_thumb = thumb_index
        if best_thumb is None:
            continue
        grouped[best_thumb].append(button)
        used.append(index)

    composed: list[ScreenXyxy] = []
    for parts in grouped:
        rect = _union_xyxy(parts)
        if any(
            _scrollbar_control_already_covers(control, rect)
            for control in scrollbar_controls
        ):
            continue
        composed.append(rect)
    return list(scrollbar_controls) + composed, used
