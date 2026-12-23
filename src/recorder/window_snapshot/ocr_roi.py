"""OCR regions of interest from the recorded or live click window."""

from __future__ import annotations

from typing import Any
from src.recorder.window_snapshot._constants import (
    RectXywh,
)
from src.recorder.window_snapshot.types import (
    ClickWindowInfo,
)
from src.recorder.window_snapshot.click_window import (
    find_matching_click_window,
)


def _clip_xywh_to_image(
    rect: RectXywh,
    *,
    image_w: int,
    image_h: int,
) -> RectXywh | None:
    x, y, w, h = (int(v) for v in rect)
    x2 = x + w
    y2 = y + h
    x = max(0, min(x, image_w))
    y = max(0, min(y, image_h))
    x2 = max(0, min(x2, image_w))
    y2 = max(0, min(y2, image_h))
    w = x2 - x
    h = y2 - y
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def _click_window_info(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> ClickWindowInfo | None:
    if click_window is None:
        return None
    if isinstance(click_window, ClickWindowInfo):
        return click_window
    if isinstance(click_window, dict):
        return ClickWindowInfo.from_dict(click_window)
    return None


def _recorded_click_window_local_xywh(
    click_window: ClickWindowInfo | dict[str, Any],
    info: ClickWindowInfo,
    *,
    monitor_offset: tuple[int, int],
) -> RectXywh:
    """Image-local xywh from the recorded payload only (no live geometry)."""
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    # Recorded payload may already be image-local (``rect``) with offset (0,0),
    # or screen-space left/top when rebuilt without going through to_local_payload.
    if isinstance(click_window, dict) and isinstance(click_window.get("rect"), (list, tuple)):
        return info.screen_rect()
    return (
        int(info.left) - ox,
        int(info.top) - oy,
        int(info.width),
        int(info.height),
    )


def resolve_recorded_ocr_roi_local(
    click_window: ClickWindowInfo | dict[str, Any] | None,
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int] = (0, 0),
) -> RectXywh | None:
    """Image-local xywh from the recorded ``click_window`` only (never live).

    Used to decide whether recorded landmark centers sit outside the window
    before cropping live YOLO. Returns ``None`` when missing or no image overlap.
    """
    if click_window is None or image_w <= 0 or image_h <= 0:
        return None
    info = _click_window_info(click_window)
    if info is None:
        return None
    local = _recorded_click_window_local_xywh(
        click_window, info, monitor_offset=monitor_offset
    )
    return _clip_xywh_to_image(local, image_w=image_w, image_h=image_h)


def resolve_live_ocr_roi_local(
    click_window: ClickWindowInfo | dict[str, Any] | None,
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int] = (0, 0),
) -> RectXywh | None:
    """Image-local xywh from a live window match only (never the recorded rect).

    Returns ``None`` when ``click_window`` is missing, no live match exists, or
    the live window does not intersect the image. Callers that must not YOLO a
    stale recorded rect should use this instead of :func:`resolve_ocr_roi_local`.
    """
    if click_window is None or image_w <= 0 or image_h <= 0:
        return None
    info = _click_window_info(click_window)
    if info is None:
        return None
    live = find_matching_click_window(info)
    if live is None:
        return None
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    local = (
        int(live.left) - ox,
        int(live.top) - oy,
        int(live.width),
        int(live.height),
    )
    return _clip_xywh_to_image(local, image_w=image_w, image_h=image_h)


def resolve_ocr_roi_local(
    click_window: ClickWindowInfo | dict[str, Any] | None,
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int] = (0, 0),
) -> RectXywh | None:
    """Image-local xywh ROI for OCR/enhance gating, or ``None`` to leave ungated.

    Prefers a live window match (screen rect → local via ``monitor_offset``).
    Falls back to the recorded local ``rect`` / screen fields. Maximized and
    near-full-screen windows still return their clipped rect. Returns ``None``
    only when ``click_window`` is missing or the window does not intersect the image.
    """
    if click_window is None or image_w <= 0 or image_h <= 0:
        return None

    info = _click_window_info(click_window)
    if info is None:
        return None

    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    live = find_matching_click_window(info)
    if live is not None:
        local = (
            int(live.left) - ox,
            int(live.top) - oy,
            int(live.width),
            int(live.height),
        )
    else:
        local = _recorded_click_window_local_xywh(
            click_window, info, monitor_offset=monitor_offset
        )

    return _clip_xywh_to_image(local, image_w=image_w, image_h=image_h)
