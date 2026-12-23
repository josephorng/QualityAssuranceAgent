"""Recent scroll reads keyed by pointer position, reused by later gestures."""

from __future__ import annotations

from __future__ import annotations

import ctypes
import threading
import time
from typing import Any



# Recent successful scroll reads, by where the pointer was. The shared UIA
# worker can be backlogged for many seconds, so a read issued at the exact
# gesture moment may time out, while idle hover probes keep completing. Any
# completed read near a gesture's press/release point is a valid sample of that
# bar, whoever asked for it.
_SCROLL_OBS_MAX = 48
SCROLL_OBS_RADIUS_PX = 48
_scroll_obs: list[
    tuple[float, tuple[int, int], dict[str, float], str | None, dict[str, Any] | None]
] = []
_scroll_obs_lock = threading.Lock()


def note_scroll_observation(
    cursor_xy: tuple[int, int] | None,
    axes: dict[str, float],
    source: str | None,
    target: dict[str, Any] | None = None,
    at: float | None = None,
) -> None:
    """Remember a completed scroll read made at ``cursor_xy``.

    ``target`` is the scrollbar part's EFP-shaped payload (name, control type,
    bbox, parents with the ScrollBar host bbox) when the read landed on one.
    ``at`` is when the value was sampled; the target climb that follows can
    take hundreds of ms, so stamping afterwards would push a read taken just
    before a press to just after it.
    """
    if cursor_xy is None or not axes:
        return
    entry = (
        time.time() if at is None else float(at),
        (int(cursor_xy[0]), int(cursor_xy[1])),
        dict(axes),
        source,
        dict(target) if isinstance(target, dict) and target else None,
    )
    with _scroll_obs_lock:
        _scroll_obs.append(entry)
        if len(_scroll_obs) > _SCROLL_OBS_MAX:
            del _scroll_obs[: len(_scroll_obs) - _SCROLL_OBS_MAX]


_SCROLL_OBS_BAR_THICKNESS_PX = 8


def _scroll_obs_near(
    xy: tuple[int, int],
    point: tuple[int, int],
    got: dict[str, float],
    radius_px: int,
) -> bool:
    dx = abs(xy[0] - int(point[0]))
    dy = abs(xy[1] - int(point[1]))
    if dx <= radius_px and dy <= radius_px:
        return True
    # A long bar: a horizontal read on the same row (or a vertical read in the
    # same column) is still the same bar, wherever along it the pointer was.
    if set(got) == {"horizontal"} and dy <= _SCROLL_OBS_BAR_THICKNESS_PX:
        return True
    if set(got) == {"vertical"} and dx <= _SCROLL_OBS_BAR_THICKNESS_PX:
        return True
    return False


def latest_scroll_observation(
    points: list[tuple[int, int]],
    *,
    not_before: float | None = None,
    not_after: float | None = None,
    axes: set[str] | None = None,
    radius_px: int = SCROLL_OBS_RADIUS_PX,
    prefer_source: str | None = None,
) -> tuple[dict[str, float], str | None, tuple[int, int], dict[str, Any] | None] | None:
    """Newest completed scroll read near any of ``points``.

    ``not_before`` / ``not_after`` bound the read time (epoch seconds).
    ``axes`` keeps only reads that share an axis.
    ``prefer_source`` first looks for a read taken with that ``scroll_source``
    (so an after value is comparable with the before value), then falls back to
    the newest read of any source.
    Returns ``(axes, source, read_xy, scrollbar_target)``.
    """
    if not points:
        return None
    with _scroll_obs_lock:
        entries = list(_scroll_obs)
    wanted_source = (
        prefer_source.strip() if isinstance(prefer_source, str) and prefer_source.strip() else None
    )
    passes: list[str | None] = [wanted_source, None] if wanted_source else [None]
    for source_filter in passes:
        for stamp, xy, got, source, target in reversed(entries):
            if not_after is not None and stamp > not_after:
                continue
            if not_before is not None and stamp < not_before:
                break
            if axes and not (axes & set(got)):
                continue
            if source_filter is not None and source != source_filter:
                continue
            if any(_scroll_obs_near(xy, p, got, radius_px) for p in points):
                return dict(got), source, xy, (dict(target) if target else None)
    return None


def _scroll_target_payload(
    automation: ctypes.c_void_p,
    element: ctypes.c_void_p,
) -> dict[str, Any] | None:
    """EFP-shaped payload for a scrollbar part under the point, else ``None``.

    Cheap gate first (type / Name), so grid cells pay no parent climb.
    """
    try:
        from src.recorder import uia_probe as probe

        control_type = probe.control_type_token_from_id(
            probe._element_control_type(element)
        )
        name = str(probe._element_current_name(element) or "").strip()
        if not (
            control_type in {"thumb", "scrollbar"}
            or probe.is_winforms_scrollbar_thumb_efp_name(name)
            or probe.is_uia_scrollbar_line_button_part(automation_id=None, name=name)
        ):
            return None
        payload: dict[str, Any] = {}
        probe._apply_efp_leaf_fields(payload, element, automation)
        if not probe.efp_payload_is_scrollbar_part(payload):
            return None
        if probe.efp_scrollbar_parent_bbox_xywh(payload) is None:
            return None
        return payload
    except Exception:
        return None
