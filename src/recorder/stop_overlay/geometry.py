"""Monitor lookup and pure geometry for overlay placement."""

from __future__ import annotations

from typing import Any

import mss

from src.recorder.stop_overlay._constants import (
    _OVERLAY_MARGIN,
    _UIA_STATUS_CURSOR_PAD_PX,
    _UIA_STATUS_SLOTS,
    _REPLAY_OVERLAY_POINTER_PAD_PX,
    _REPLAY_CONTROL_SLOTS,
    _REPLAY_BADGE_SLOTS,
    _MONITORS_CACHE_TTL_S,
    _STEP_SNIPPET_LIMIT,
    _REPLAY_FRAME_THICKNESS,
    _REPLAY_FRAME_BADGE_MARGIN,
    _REPLAY_FRAME_BADGE_MIN_WIDTH,
)


_monitors_cache: list[dict[str, int]] = []
_monitors_cache_at = 0.0


def clip_step_snippet(text: str, *, limit: int = _STEP_SNIPPET_LIMIT) -> str:
    """Collapse whitespace and shorten a step instruction for the overlay label."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    if limit <= 1:
        return "…"
    return cleaned[: limit - 1] + "…"


def _read_monitors() -> list[dict[str, int]]:
    try:
        with mss.mss() as sct:
            return [
                {
                    "left": int(mon["left"]),
                    "top": int(mon["top"]),
                    "width": int(mon["width"]),
                    "height": int(mon["height"]),
                }
                for mon in sct.monitors[1:]
            ]
    except Exception:
        return []


def _cached_monitors(*, force: bool = False) -> list[dict[str, int]]:
    import time

    global _monitors_cache, _monitors_cache_at
    now = time.monotonic()
    if force or not _monitors_cache or now - _monitors_cache_at > _MONITORS_CACHE_TTL_S:
        _monitors_cache = _read_monitors()
        _monitors_cache_at = now
    return _monitors_cache


def _monitor_for_point(
    x: int,
    y: int,
    *,
    monitors: list[dict[str, int]] | None = None,
) -> dict[str, int] | None:
    rows = monitors if monitors is not None else _cached_monitors()
    for mon in rows:
        left = int(mon["left"])
        top = int(mon["top"])
        width = int(mon["width"])
        height = int(mon["height"])
        if left <= x < left + width and top <= y < top + height:
            return mon
    return rows[0] if rows else None


def _monitor_key(mon: dict[str, int] | None) -> tuple[int, int, int, int] | None:
    if mon is None:
        return None
    return (
        int(mon["left"]),
        int(mon["top"]),
        int(mon["width"]),
        int(mon["height"]),
    )


def _top_center_geometry(
    mon: dict[str, int],
    width: int,
    height: int,
    *,
    margin: int = _OVERLAY_MARGIN,
) -> tuple[int, int, int, int]:
    """Return (width, height, x, y) for a top-centered strip on ``mon``."""
    ox = int(mon["left"]) + max(margin, (int(mon["width"]) - width) // 2)
    oy = int(mon["top"]) + margin
    return width, height, ox, oy


def _top_edge_geometry(
    mon: dict[str, int],
    width: int,
    height: int,
    slot: str = "center",
    *,
    margin: int = _OVERLAY_MARGIN,
) -> tuple[int, int, int, int]:
    """Return (width, height, x, y) for a top-edge strip slot on ``mon``."""
    key = str(slot or "center").strip().lower()
    if key not in _UIA_STATUS_SLOTS:
        key = "center"
    left = int(mon["left"])
    top = int(mon["top"])
    mon_w = int(mon["width"])
    oy = top + margin
    if key == "left":
        ox = left + margin
    elif key == "right":
        ox = left + max(margin, mon_w - width - margin)
    else:
        ox = left + max(margin, (mon_w - width) // 2)
    return width, height, ox, oy


def _rect_contains(
    x: int,
    y: int,
    ox: int,
    oy: int,
    width: int,
    height: int,
    *,
    pad: int = 0,
) -> bool:
    """True when ``(x, y)`` lies inside the rect inflated by ``pad``."""
    pad_i = max(0, int(pad))
    return (
        int(ox) - pad_i <= int(x) < int(ox) + int(width) + pad_i
        and int(oy) - pad_i <= int(y) < int(oy) + int(height) + pad_i
    )


def replay_control_geometry(
    mon: dict[str, int],
    width: int,
    height: int,
    slot: str = "center",
    *,
    margin: int = _OVERLAY_MARGIN,
) -> tuple[int, int, int, int]:
    """Return (width, height, x, y) for a top-edge replay control strip slot."""
    key = str(slot or "center").strip().lower()
    if key not in _REPLAY_CONTROL_SLOTS:
        key = "center"
    return _top_edge_geometry(mon, width, height, key, margin=margin)


def replay_control_slot_for_point(
    mon: dict[str, int],
    width: int,
    height: int,
    x: int,
    y: int,
    *,
    pad: int = _REPLAY_OVERLAY_POINTER_PAD_PX,
    margin: int = _OVERLAY_MARGIN,
) -> str:
    """Keep the replay control strip on the top edge, preferring top-middle.

    When a click would land on the centered strip, shift along the top so the
    overlay stays above the bottom border.
    """
    _w, _h, ox, oy = replay_control_geometry(
        mon, width, height, "center", margin=margin
    )
    if not _rect_contains(x, y, ox, oy, width, height, pad=pad):
        return "center"
    for slot in ("right", "left"):
        _sw, _sh, sox, soy = replay_control_geometry(
            mon, width, height, slot, margin=margin
        )
        if not _rect_contains(x, y, sox, soy, width, height, pad=pad):
            return slot
    return "center"


def replay_frame_badge_origin(
    mon: dict[str, int],
    *,
    margin: int = _REPLAY_FRAME_BADGE_MARGIN,
    slot: str = "left",
    width: int | None = None,
    height: int | None = None,
) -> tuple[int, int]:
    """Top-edge screen origin for the replay badge on ``mon``."""
    del height
    key = str(slot or "left").strip().lower()
    if key not in _REPLAY_BADGE_SLOTS:
        key = "left"
    left = int(mon["left"])
    top = int(mon["top"])
    pad = max(0, int(margin))
    oy = top + pad
    if key == "center":
        badge_w = max(0, int(width or _REPLAY_FRAME_BADGE_MIN_WIDTH))
        ox = left + max(pad, (int(mon["width"]) - badge_w) // 2)
    else:
        ox = left + pad
    return ox, oy


def replay_badge_slot_for_point(
    mon: dict[str, int],
    width: int,
    height: int,
    x: int,
    y: int,
    *,
    pad: int = _REPLAY_OVERLAY_POINTER_PAD_PX,
    margin: int = _REPLAY_FRAME_BADGE_MARGIN,
) -> str:
    """Keep the replay badge top-left unless a click would land on it."""
    ox, oy = replay_frame_badge_origin(mon, margin=margin, slot="left")
    if not _rect_contains(x, y, ox, oy, width, height, pad=pad):
        return "left"
    return "center"


def _uia_status_slot_for_cursor(
    mon: dict[str, int],
    width: int,
    height: int,
    cx: int,
    cy: int,
    *,
    pad: int = _UIA_STATUS_CURSOR_PAD_PX,
    margin: int = _OVERLAY_MARGIN,
) -> str:
    """Pick a top-edge slot that keeps the strip clear of the cursor."""
    _w, _h, ox, oy = _top_edge_geometry(
        mon, width, height, "center", margin=margin
    )
    if not _rect_contains(cx, cy, ox, oy, width, height, pad=pad):
        return "center"

    left = int(mon["left"])
    mon_w = int(mon["width"])
    center_x = left + mon_w / 2.0
    # Prefer the side farther from the cursor so the strip jumps away once.
    primary = "left" if float(cx) >= center_x else "right"
    secondary = "right" if primary == "left" else "left"
    for slot in (primary, secondary):
        _w, _h, sox, soy = _top_edge_geometry(
            mon, width, height, slot, margin=margin
        )
        if not _rect_contains(cx, cy, sox, soy, width, height, pad=pad):
            return slot
    return primary


def _fallback_monitor(win: Any | None = None) -> dict[str, int]:
    if win is not None:
        try:
            return {
                "left": 0,
                "top": 0,
                "width": int(win.winfo_screenwidth()),
                "height": int(win.winfo_screenheight()),
            }
        except Exception:
            pass
    return {"left": 0, "top": 0, "width": 1280, "height": 720}


def resolve_replay_frame_monitors(
    monitor_indices: list[int] | None,
    *,
    monitors: list[dict[str, int]] | None = None,
) -> list[dict[str, int]]:
    """Map 1-based mss indices to physical monitor rects; empty indices → all."""
    rows = list(monitors) if monitors is not None else list(_cached_monitors(force=True))
    if not rows:
        return []
    if not monitor_indices:
        return rows
    out: list[dict[str, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for raw in monitor_indices:
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            continue
        pos = idx - 1
        if pos < 0 or pos >= len(rows):
            continue
        mon = rows[pos]
        key = _monitor_key(mon)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(mon)
    return out if out else rows


def replay_frame_strip_geometries(
    mon: dict[str, int],
    *,
    thickness: int = _REPLAY_FRAME_THICKNESS,
) -> list[tuple[int, int, int, int]]:
    """Return ``(width, height, x, y)`` for top, bottom, left, right edge strips."""
    left = int(mon["left"])
    top = int(mon["top"])
    width = max(0, int(mon["width"]))
    height = max(0, int(mon["height"]))
    t = max(1, int(thickness))
    if width <= 0 or height <= 0:
        return []
    t = min(t, max(1, width // 2), max(1, height // 2))
    side_h = max(0, height - 2 * t)
    return [
        (width, t, left, top),
        (width, t, left, top + height - t),
        (t, side_h, left, top + t),
        (t, side_h, left + width - t, top + t),
    ]
