"""Scrollbar rects for a press: from EFP, snapshot, or the owning scrollbar."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import point_in_rect_xywh
from cua_mcp.scrollbar_arrows import (
    project_point_onto_scrollbar,
    scrollbar_orientation,
)
from cua_mcp.select_ui_element import UiDetection
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_SCROLLBAR,
)
from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.vision_context._constants import (
    _BBOX_HIT_TOLERANCE_PX,
)
from src.recorder.vision_context.detections import (
    _usable_uia_landmark_label,
    _point_inside_bbox,
    _candidate_bbox_tuple,
)
from src.recorder.vision_context.scrollbar_tracks import (
    _find_owning_scrollbar_for_point,
)


def _screen_xyxy_contains_point(
    x: int,
    y: int,
    xyxy: tuple[int, int, int, int] | list[int],
    *,
    pad: int = _BBOX_HIT_TOLERANCE_PX,
) -> bool:
    """True when ``(x, y)`` lies in a screen ``(left, top, right, bottom)`` box."""
    left, top, right, bottom = (int(v) for v in xyxy[:4])
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        return False
    return _point_inside_bbox(
        int(x),
        int(y),
        (left - pad, top - pad, width + 2 * pad, height + 2 * pad),
    )


def _drag_ends_share_monitor(event: RecordedEvent) -> bool:
    """True when the drag release screenshot is on the press monitor."""
    if event.monitor_index is None or event.end_monitor_index is None:
        return True
    return int(event.monitor_index) == int(event.end_monitor_index)


def _usable_snapshot_text_contains_point(
    snapshot: dict[str, Any],
    x: int,
    y: int,
) -> bool:
    """True when a usable UIA text in a screen-xyxy snapshot covers ``(x, y)``."""
    texts = snapshot.get("texts")
    if not isinstance(texts, list):
        return False
    for item in texts:
        if not isinstance(item, dict):
            continue
        if not _usable_uia_landmark_label(str(item.get("text") or "")):
            continue
        box = item.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        if _screen_xyxy_contains_point(x, y, box):
            return True
    return False


def _press_scrollbar_screen_xyxy_from_efp(
    event: RecordedEvent,
) -> tuple[int, int, int, int] | None:
    """Screen xyxy of the ScrollBar parent under a press EFP thumb/track.

    Drag recording skips FindAll, so ``uia_snapshot["scrollbars"]`` is often
    absent. The press EFP still carries the parent track bbox; use it so
    same-monitor off-track releases can arm ``forced_scrollbar_bbox`` and
    keep ``vision_path=uia`` via cross-axis snap.
    """
    if event.cursor_xy is None:
        return None
    efp = event.element_from_point
    if not isinstance(efp, dict):
        return None
    from src.recorder.uia_probe import (
        efp_payload_is_scrollbar_part,
        efp_scrollbar_parent_bbox_xywh,
        is_winforms_scrollbar_thumb_efp_name,
    )

    name = str(efp.get("name") or "").strip()
    if not (
        efp_payload_is_scrollbar_part(efp)
        or is_winforms_scrollbar_thumb_efp_name(name)
    ):
        return None
    parent = efp_scrollbar_parent_bbox_xywh(efp)
    if parent is None and str(efp.get("control_type") or "").strip() == "scrollbar":
        # Groove press: the leaf is the ScrollBar and its bbox is the track.
        from src.recorder.uia_probe import efp_payload_screen_bbox_xywh

        parent = efp_payload_screen_bbox_xywh(efp)
    if parent is None:
        return None
    sx, sy, sw, sh = (int(v) for v in parent[:4])
    if sw <= 0 or sh <= 0:
        return None
    x, y = int(event.cursor_xy[0]), int(event.cursor_xy[1])
    # Press must own the bar at mouse-down (thumb sits inside the parent track).
    if not point_in_rect_xywh(x, y, (sx, sy, sw, sh)):
        return None
    return (sx, sy, sx + sw, sy + sh)


def press_scrollbar_screen_xyxy(
    event: RecordedEvent,
) -> tuple[int, int, int, int] | None:
    """Screen xyxy of the scrollbar under the press, when no usable text is there.

    A press on usable text stays a text target, so the release is not forced
    onto a bar. The smallest containing FindAll scrollbar wins. When FindAll
    bars are missing (typical drag path), fall back to the press EFP ScrollBar
    parent so off-track releases can still snap.
    """
    if event.cursor_xy is None:
        return None
    x, y = int(event.cursor_xy[0]), int(event.cursor_xy[1])
    snapshot = event.uia_snapshot
    if isinstance(snapshot, dict):
        if _usable_snapshot_text_contains_point(snapshot, x, y):
            return None
        bars = snapshot.get("scrollbars")
        if isinstance(bars, list):
            best: tuple[int, tuple[int, int, int, int]] | None = None
            for item in bars:
                if not isinstance(item, (list, tuple)) or len(item) != 4:
                    continue
                box = (int(item[0]), int(item[1]), int(item[2]), int(item[3]))
                if not _screen_xyxy_contains_point(x, y, box):
                    continue
                area = (box[2] - box[0]) * (box[3] - box[1])
                if best is None or area < best[0]:
                    best = (area, box)
            if best is not None:
                return best[1]
    return _press_scrollbar_screen_xyxy_from_efp(event)


def owning_scrollbar_screen_xyxy(
    event: RecordedEvent,
) -> tuple[int, int, int, int] | None:
    """Screen xyxy of the scrollbar that owns the scroll at ``event.cursor_xy``.

    Uses ``uia_snapshot["scrollbars"]`` (screen xyxy) with the same owning-bar
    rules as ``_find_owning_scrollbar_for_point`` (on-bar or content-area left /
    above the track). Returns ``None`` when cursor/snapshot/bars are missing or
    no owner can be resolved — coalesce then falls back to cursor distance.
    """
    if event.cursor_xy is None:
        return None
    snapshot = event.uia_snapshot
    if not isinstance(snapshot, dict):
        return None
    bars = snapshot.get("scrollbars")
    if not isinstance(bars, list) or not bars:
        return None
    sx, sy = int(event.cursor_xy[0]), int(event.cursor_xy[1])
    # Treat screen space as the working coordinate system so we can reuse the
    # local xywh owning-bar helper without monitor_offset conversion.
    candidates: list[dict[str, Any]] = []
    xyxy_by_bbox: dict[tuple[int, int, int, int], tuple[int, int, int, int]] = {}
    for item in bars:
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            continue
        left, top, right, bottom = (int(v) for v in item[:4])
        w = right - left
        h = bottom - top
        if w <= 0 or h <= 0:
            continue
        bbox = (left, top, w, h)
        candidates.append(
            {
                "bbox": [left, top, w, h],
                "center": [left + w // 2, top + h // 2],
                "class_name": "scrollbar",
                "text": None,
            }
        )
        xyxy_by_bbox[bbox] = (left, top, right, bottom)
    if not candidates:
        return None
    owning = _find_owning_scrollbar_for_point(candidates, sx, sy)
    if not isinstance(owning, dict):
        return None
    owned = _candidate_bbox_tuple(owning)
    if owned is None:
        return None
    return xyxy_by_bbox.get(owned)


def _screen_xyxy_to_local_xywh(
    xyxy: tuple[int, int, int, int],
    monitor_offset: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Convert a screen ``(left, top, right, bottom)`` box to image-local xywh."""
    left, top, right, bottom = xyxy
    origin_x, origin_y = int(monitor_offset[0]), int(monitor_offset[1])
    return (left - origin_x, top - origin_y, right - left, bottom - top)


def _forced_scrollbar_covers_release(
    local_x: int,
    local_y: int,
    bbox: tuple[int, int, int, int],
) -> bool:
    """True when a drag release is assigned to the press scrollbar.

    The cross-axis is snapped onto the bar. The along-axis may fall outside
    the track and the release still counts as that bar.
    """
    bx, by, bw, bh = (int(v) for v in bbox[:4])
    if bw <= 0 or bh <= 0:
        return False
    snapped_x, snapped_y = project_point_onto_scrollbar(local_x, local_y, bbox)
    if scrollbar_orientation((bx, by, bw, bh)) == "vertical":
        return bx <= snapped_x < bx + bw
    return by <= snapped_y < by + bh


def _uia_forced_scrollbar_detection(
    bbox: tuple[int, int, int, int],
) -> UiDetection:
    """Synthetic UIA scrollbar for a press-bar release that missed the track."""
    bx, by, bw, bh = (int(v) for v in bbox[:4])
    return UiDetection(
        bbox=(bx, by, bw, bh),
        cx=bx + max(bw, 0) // 2,
        cy=by + max(bh, 0) // 2,
        class_id=YOLO_CLASS_SCROLLBAR,
        class_name="scrollbar",
        source="uia",
    )
