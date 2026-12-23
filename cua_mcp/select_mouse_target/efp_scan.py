"""EFP neighbor and empty-container scans and geometry EFP candidates."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import (
    point_in_rect_xywh,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_TEXT,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from cua_mcp.select_mouse_target.detections import (
    _detection_from_bbox,
)
from cua_mcp.select_mouse_target.efp_identity import (
    _efp_name_value_matches,
    _probe_efp_leaf_at,
)


# Fixed Excel DataItem neighborhood scan step (px); not derived from leaf bbox.
_DATA_ITEM_EFP_STEP_X = 24
_DATA_ITEM_EFP_STEP_Y = 20
_DATA_ITEM_EFP_NEIGHBOR_LIVE_CAP = 16
_DATA_ITEM_EFP_NEIGHBOR_MAX_RING = 4


def _chebyshev_ring_offsets(ring: int) -> list[tuple[int, int]]:
    """Integer offsets with ``max(|ix|, |iy|) == ring`` (8*ring points).

    Axis-aligned (cardinal) offsets are listed before diagonals / edge points.
    """
    r = int(ring)
    if r <= 0:
        return []
    pts: list[tuple[int, int]] = []
    for ix in range(-r, r + 1):
        for iy in range(-r, r + 1):
            if max(abs(ix), abs(iy)) != r:
                continue
            pts.append((ix, iy))
    pts.sort(
        key=lambda p: (
            0 if p[0] == 0 or p[1] == 0 else 1,
            p[1],
            p[0],
        )
    )
    return pts


def _scan_efp_neighbors_for_name(
    synth: tuple[int, int],
    recorded_name: str,
    recorded_value: str,
    *,
    point_probe_fn: Any | None = None,
    step_x: int = _DATA_ITEM_EFP_STEP_X,
    step_y: int = _DATA_ITEM_EFP_STEP_Y,
    live_cap: int = _DATA_ITEM_EFP_NEIGHBOR_LIVE_CAP,
    max_ring: int = _DATA_ITEM_EFP_NEIGHBOR_MAX_RING,
) -> tuple[int, int] | None:
    """Chebyshev-ring EFP walk around ``synth`` for a Name/Value match.

    Seeds occupancy from the synth leaf bbox, then probes ring candidates at
    fixed ``(step_x, step_y)``, skipping points already inside a probed leaf
    bbox. Returns the first matching screen point, or ``None``.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    if not rn and not rv:
        return None

    sx, sy = int(synth[0]), int(synth[1])
    occupied: list[tuple[int, int, int, int]] = []
    logs: list[str] = []

    def _occupy(bbox: tuple[int, int, int, int] | None) -> None:
        if bbox is None:
            return
        occupied.append(bbox)

    def _is_occupied(x: int, y: int) -> bool:
        return any(point_in_rect_xywh(x, y, box) for box in occupied)

    seed_name, seed_value, seed_bbox = _probe_efp_leaf_at(
        sx, sy, point_probe_fn=point_probe_fn
    )
    _occupy(seed_bbox)
    logs.append(
        f"[seed] point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
        f"bbox={seed_bbox!r}"
    )
    if _efp_name_value_matches(seed_name, seed_value, rn, rv):
        _log_info(
            "move_mouse landmark_efp_neighbor_hit "
            f"point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
            f"(seed)\n" + "\n".join(logs)
        )
        return (sx, sy)

    live = 0
    for ring in range(1, max(1, int(max_ring)) + 1):
        if live >= int(live_cap):
            break
        for ix, iy in _chebyshev_ring_offsets(ring):
            if live >= int(live_cap):
                break
            x = sx + int(ix) * int(step_x)
            y = sy + int(iy) * int(step_y)
            if _is_occupied(x, y):
                logs.append(f"[skip] point=[{x},{y}] ring={ring} occupied")
                continue
            live_name, live_value, live_bbox = _probe_efp_leaf_at(
                x, y, point_probe_fn=point_probe_fn
            )
            live += 1
            _occupy(live_bbox)
            logs.append(
                f"[live] point=[{x},{y}] ring={ring} "
                f"name={live_name!r} value={live_value!r} bbox={live_bbox!r}"
            )
            if _efp_name_value_matches(live_name, live_value, rn, rv):
                _log_info(
                    "move_mouse landmark_efp_neighbor_hit "
                    f"point=[{x},{y}] name={live_name!r} value={live_value!r} "
                    f"live={live}\n" + "\n".join(logs)
                )
                return (x, y)

    _log_info(
        "move_mouse landmark_efp_neighbor_miss "
        f"synth=[{sx},{sy}] recorded_name={rn!r} recorded_value={rv!r} "
        f"live={live} occupied={len(occupied)}\n" + "\n".join(logs)
    )
    return None


# Empty-background scan inside a child-hosting container (list/pane/…).
_CONTAINER_EMPTY_EFP_STEP_X = 32
_CONTAINER_EMPTY_EFP_STEP_Y = 28
_CONTAINER_EMPTY_EFP_LIVE_CAP = 24
_CONTAINER_EMPTY_EFP_MAX_RING = 6


def _scan_container_empty_point(
    synth: tuple[int, int],
    container_bbox: tuple[int, int, int, int],
    recorded_name: str,
    recorded_value: str,
    *,
    point_probe_fn: Any | None = None,
    step_x: int = _CONTAINER_EMPTY_EFP_STEP_X,
    step_y: int = _CONTAINER_EMPTY_EFP_STEP_Y,
    live_cap: int = _CONTAINER_EMPTY_EFP_LIVE_CAP,
    max_ring: int = _CONTAINER_EMPTY_EFP_MAX_RING,
) -> tuple[int, int] | None:
    """Find an empty host point near ``synth`` inside ``container_bbox``.

    Occupies foreign child leaf bboxes from each live probe; accepts the first
    point still inside the container where EFP Name/Value matches the recorded
    container hub. Returns ``None`` when no empty host point is found.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    if not rn and not rv:
        return None
    bx, by, bw, bh = (int(v) for v in container_bbox)
    if bw <= 0 or bh <= 0:
        return None
    sx, sy = int(synth[0]), int(synth[1])
    if not point_in_rect_xywh(sx, sy, (bx, by, bw, bh)):
        return None

    occupied: list[tuple[int, int, int, int]] = []
    logs: list[str] = []

    def _occupy(bbox: tuple[int, int, int, int] | None) -> None:
        if bbox is None:
            return
        occupied.append(bbox)

    def _is_occupied(x: int, y: int) -> bool:
        return any(point_in_rect_xywh(x, y, box) for box in occupied)

    def _in_container(x: int, y: int) -> bool:
        return point_in_rect_xywh(x, y, (bx, by, bw, bh))

    seed_name, seed_value, seed_bbox = _probe_efp_leaf_at(
        sx, sy, point_probe_fn=point_probe_fn
    )
    logs.append(
        f"[seed] point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
        f"bbox={seed_bbox!r}"
    )
    if _efp_name_value_matches(seed_name, seed_value, rn, rv):
        _log_info(
            "move_mouse landmark_container_empty_hit "
            f"point=[{sx},{sy}] name={seed_name!r} value={seed_value!r} "
            f"(seed)\n" + "\n".join(logs)
        )
        return (sx, sy)
    # Seed sits on a child (or other non-hub leaf) — skip its bbox.
    _occupy(seed_bbox)

    live = 0
    for ring in range(1, max(1, int(max_ring)) + 1):
        if live >= int(live_cap):
            break
        for ix, iy in _chebyshev_ring_offsets(ring):
            if live >= int(live_cap):
                break
            x = sx + int(ix) * int(step_x)
            y = sy + int(iy) * int(step_y)
            if not _in_container(x, y):
                logs.append(f"[skip] point=[{x},{y}] ring={ring} outside")
                continue
            if _is_occupied(x, y):
                logs.append(f"[skip] point=[{x},{y}] ring={ring} occupied")
                continue
            live_name, live_value, live_bbox = _probe_efp_leaf_at(
                x, y, point_probe_fn=point_probe_fn
            )
            live += 1
            logs.append(
                f"[live] point=[{x},{y}] ring={ring} "
                f"name={live_name!r} value={live_value!r} bbox={live_bbox!r}"
            )
            if _efp_name_value_matches(live_name, live_value, rn, rv):
                _log_info(
                    "move_mouse landmark_container_empty_hit "
                    f"point=[{x},{y}] name={live_name!r} value={live_value!r} "
                    f"live={live}\n" + "\n".join(logs)
                )
                return (x, y)
            _occupy(live_bbox)

    _log_info(
        "move_mouse landmark_container_empty_miss "
        f"synth=[{sx},{sy}] container={list(container_bbox)!r} "
        f"recorded_name={rn!r} recorded_value={rv!r} "
        f"live={live} occupied={len(occupied)}\n" + "\n".join(logs)
    )
    return None


def _order_geometry_efp_candidates(
    pool: list[UiDetection],
    synth: tuple[int, int],
    preferred: UiDetection | None,
) -> list[UiDetection]:
    """Preferred first, then remaining pool nearest to the synthesized point."""
    sx, sy = int(synth[0]), int(synth[1])

    def _dist2(det: UiDetection) -> int:
        dx = int(det.cx) - sx
        dy = int(det.cy) - sy
        return dx * dx + dy * dy

    ordered: list[UiDetection] = []
    seen: set[int] = set()
    if preferred is not None:
        ordered.append(preferred)
        seen.add(id(preferred))
    rest = [det for det in pool if id(det) not in seen]
    rest.sort(key=_dist2)
    ordered.extend(rest)
    return ordered


def _index_or_append_detection(
    detections: list[UiDetection], det: UiDetection
) -> int:
    """Return ``det``'s index in ``detections``, appending when leaf-snapped."""
    try:
        return detections.index(det)
    except ValueError:
        detections.append(det)
        return len(detections) - 1


def _detection_from_efp_leaf_bbox(
    leaf_bbox: tuple[int, int, int, int],
    *,
    live_name: str,
    live_value: str,
    pool_det: UiDetection | None = None,
) -> UiDetection:
    """Build a click hub from live EFP leaf geometry (not the FindAll pool box)."""
    from src.recorder.uia_probe import uia_label_combine_name_value

    text = uia_label_combine_name_value(
        str(live_name or ""),
        str(live_value or ""),
    ).strip() or None
    if pool_det is not None:
        class_id = int(pool_det.class_id)
        source = str(pool_det.source or "").strip() or "uia"
        uia_ct = pool_det.uia_control_type
    else:
        class_id = YOLO_CLASS_TEXT
        source = "uia"
        uia_ct = None
    return _detection_from_bbox(
        leaf_bbox,
        class_id,
        text=text,
        source=source,
        uia_control_type=uia_ct,
    )


def _leaf_bbox_contains_point(
    leaf_bbox: tuple[int, int, int, int],
    x: int,
    y: int,
) -> bool:
    """True when ``(x, y)`` lies inside leaf ``(x, y, w, h)`` (inclusive edges)."""
    lx, ly, lw, lh = (int(v) for v in leaf_bbox)
    if lw <= 0 or lh <= 0:
        return False
    return lx <= int(x) <= lx + lw and ly <= int(y) <= ly + lh


def _clamp_point_into_bbox_xywh(
    x: int,
    y: int,
    bbox: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Clamp ``(x, y)`` into ``bbox``, keeping the point on a real hub pixel.

    ``(x, y, w, h)`` covers pixels ``x .. x + w - 1``; the far edge
    ``x + w`` already belongs to the neighbouring element, so clamp to
    ``x + w - 1`` / ``y + h - 1``.
    """
    bx, by, bw, bh = (int(v) for v in bbox)
    if bw <= 0 or bh <= 0:
        return int(x), int(y)
    return (
        max(bx, min(int(x), bx + bw - 1)),
        max(by, min(int(y), by + bh - 1)),
    )
