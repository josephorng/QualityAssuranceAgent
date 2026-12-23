"""Monitor geometry and indexed bbox overlay images."""

from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np

from cua_mcp.geometry import (
    clip_box,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from src.common.io_utils import imread_bgr, imwrite_bgr
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from src.eye.capture import active_monitor_offset, monitor_details


def _monitor_index_from_image_path(path: str) -> int | None:
    """Parse ``_mon{N}`` from a capture filename when present."""
    match = re.search(r"_mon(\d+)\.[^.]+$", path.replace("\\", "/"))
    if not match:
        return None
    return int(match.group(1))


def _monitor_geometry(monitor_index: int) -> tuple[int, int, int, int]:
    """Return ``(left, top, width, height)`` for ``monitor_index``."""
    for entry in monitor_details():
        if int(entry["index"]) == int(monitor_index):
            return (
                int(entry["left"]),
                int(entry["top"]),
                int(entry["width"]),
                int(entry["height"]),
            )
    left, top = active_monitor_offset(monitor_index)
    return left, top, 0, 0


def _local_bbox_on_monitor(
    bbox: tuple[int, int, int, int],
    *,
    left: int,
    top: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    """Map a virtual-desktop ``(x,y,w,h)`` into image-local coords, or None if off-screen."""
    x, y, w, h = bbox
    lx = int(x) - int(left)
    ly = int(y) - int(top)
    rx2 = lx + int(w)
    ry2 = ly + int(h)
    if rx2 <= 0 or ry2 <= 0 or lx >= img_w or ly >= img_h:
        return None
    return clip_box(lx, ly, int(w), int(h), img_w, img_h)


def _draw_indexed_bbox(
    image_bgr: np.ndarray,
    local_bbox: tuple[int, int, int, int],
    index: int,
) -> None:
    """Draw a high-contrast box and index label onto ``image_bgr`` in-place."""
    x, y, w, h = local_bbox
    color = (0, 255, 255)  # yellow in BGR
    thickness = 2
    cv2.rectangle(image_bgr, (x, y), (x + w, y + h), color, thickness)

    label = str(index)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    text_thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
    pad = 3
    label_x = x
    label_y = max(th + pad * 2, y)
    # Prefer above the box when there is room; otherwise inside the top edge.
    if y - th - pad * 2 >= 0:
        bg_y1 = y - th - pad * 2
        bg_y2 = y
        text_org = (label_x + pad, y - pad - baseline)
    else:
        bg_y1 = y
        bg_y2 = min(image_bgr.shape[0], y + th + pad * 2)
        text_org = (label_x + pad, y + th + pad)
    bg_x2 = min(image_bgr.shape[1], label_x + tw + pad * 2)
    cv2.rectangle(image_bgr, (label_x, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
    cv2.putText(
        image_bgr,
        label,
        text_org,
        font,
        font_scale,
        color,
        text_thickness,
        cv2.LINE_AA,
    )


def _write_indexed_bbox_overlay_images(
    candidates: list[UiDetection],
    image_paths: list[str],
    monitor_indices: list[int],
    output_dir: Path,
    *,
    stamp: str,
) -> list[str]:
    """
    Write per-monitor screenshots with candidate index boxes and return those paths.

    Candidate bboxes are virtual-desktop coordinates. Falls back to the original
    ``image_paths`` when no annotated image can be written.
    """
    if not candidates or not image_paths:
        return list(image_paths)

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated: list[str] = []
    drew_any = False

    for i, image_path in enumerate(image_paths):
        monitor_index = (
            monitor_indices[i]
            if i < len(monitor_indices)
            else _monitor_index_from_image_path(image_path)
        )
        if monitor_index is None:
            annotated.append(image_path)
            continue

        bgr = imread_bgr(image_path)
        if bgr is None:
            _log_info(
                "move_mouse indexed overlay could not read "
                f"path={image_path}"
            )
            annotated.append(image_path)
            continue

        left, top, _mw, _mh = _monitor_geometry(int(monitor_index))
        img_h, img_w = bgr.shape[:2]
        canvas = bgr.copy()
        drawn_here = 0
        for idx, det in enumerate(candidates):
            local = _local_bbox_on_monitor(
                det.bbox,
                left=left,
                top=top,
                img_w=img_w,
                img_h=img_h,
            )
            if local is None:
                continue
            _draw_indexed_bbox(canvas, local, idx)
            drawn_here += 1

        out_path = output_dir / f"{stamp}_indexed_mon{monitor_index}.png"
        if not imwrite_bgr(out_path, canvas):
            _log_info(
                "move_mouse indexed overlay write failed "
                f"path={out_path}"
            )
            annotated.append(image_path)
            continue

        annotated.append(str(out_path.resolve()))
        if drawn_here:
            drew_any = True
        _log_info(
            "move_mouse indexed overlay "
            f"monitor={monitor_index} boxes={drawn_here} path={out_path}"
        )

    if not drew_any:
        return list(image_paths)
    return annotated
