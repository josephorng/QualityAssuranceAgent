"""Commit and verify geometry candidates with EFP; find-all pools near a synth point."""

from __future__ import annotations

import math
from typing import Any

from cua_mcp.geometry import (
    point_in_rect_xywh,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_SCROLLBAR,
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
    _parents_agree_at_point,
    _scrollbar_identity_probe,
    _probe_efp_leaf_at,
)
from cua_mcp.select_mouse_target.efp_scan import (
    _order_geometry_efp_candidates,
    _detection_from_efp_leaf_bbox,
    _leaf_bbox_contains_point,
)
from cua_mcp.select_mouse_target.twin import (
    _prefer_pool_over_efp_leaf,
)


def _commit_geometry_efp_hit(
    *,
    pool_det: UiDetection | None,
    leaf_bbox: tuple[int, int, int, int] | None,
    live_name: str,
    live_value: str,
    probe_xy: tuple[int, int],
    recorded_name: str,
    recorded_value: str,
    via: str,
    empty_container_xy: tuple[int, int] | None = None,
    container_hub: bool = False,
) -> tuple[UiDetection | None, tuple[int, int] | None, str]:
    """Commit a Name/Value EFP match.

    Prefer live EFP leaf bbox over coarse pool geometry (Excel Value cells /
    wide tree rows). Keep an ELEMENT/icon pool box when its center sits inside
    the leaf — EFP only verified the row; the glyph is the click target.

    Child-hosting container hubs (list/pane/…) keep the empty-space synth /
    probe point instead of snapping to the container BoundingRectangle center.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    if container_hub:
        for candidate in (empty_container_xy, probe_xy):
            if candidate is None:
                continue
            cx, cy = int(candidate[0]), int(candidate[1])
            if leaf_bbox is not None and not _leaf_bbox_contains_point(
                leaf_bbox, cx, cy
            ):
                continue
            _log_info(
                "move_mouse landmark_geometry_efp synth_hit "
                f"point=[{cx},{cy}] name={live_name!r} value={live_value!r} "
                f"recorded_name={rn!r} recorded_value={rv!r} "
                f"leaf_bbox={list(leaf_bbox) if leaf_bbox else None!r} "
                f"via={via}_container_empty"
            )
            return None, (cx, cy), "synth_hit"
        # No in-container empty point — do not fall through to center snap.
        _log_info(
            "move_mouse landmark_geometry_efp container_empty_miss "
            f"name={live_name!r} value={live_value!r} "
            f"probe=[{int(probe_xy[0])},{int(probe_xy[1])}] "
            f"leaf_bbox={list(leaf_bbox) if leaf_bbox else None!r} via={via}"
        )
        return None, None, "miss"
    if leaf_bbox is not None and _prefer_pool_over_efp_leaf(pool_det, leaf_bbox):
        assert pool_det is not None
        keep_via = f"{via}_keep_pool"
        _log_info(
            "move_mouse landmark_geometry_efp hit "
            f"center=[{pool_det.cx},{pool_det.cy}] "
            f"name={live_name!r} value={live_value!r} "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"leaf_bbox={list(leaf_bbox)!r} via={keep_via}"
        )
        return pool_det, (int(pool_det.cx), int(pool_det.cy)), "hit"
    if leaf_bbox is not None:
        snapped = _detection_from_efp_leaf_bbox(
            leaf_bbox,
            live_name=live_name,
            live_value=live_value,
            pool_det=pool_det,
        )
        _log_info(
            "move_mouse landmark_geometry_efp hit "
            f"center=[{snapped.cx},{snapped.cy}] "
            f"name={live_name!r} value={live_value!r} "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"leaf_bbox={list(leaf_bbox)!r} via={via}"
        )
        return snapped, (int(snapped.cx), int(snapped.cy)), "hit"
    if pool_det is not None:
        _log_info(
            "move_mouse landmark_geometry_efp hit "
            f"center=[{pool_det.cx},{pool_det.cy}] "
            f"name={live_name!r} value={live_value!r} "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"via={via}"
        )
        return pool_det, (int(pool_det.cx), int(pool_det.cy)), "hit"
    _log_info(
        "move_mouse landmark_geometry_efp synth_hit "
        f"point=[{int(probe_xy[0])},{int(probe_xy[1])}] "
        f"name={live_name!r} value={live_value!r}"
    )
    return None, (int(probe_xy[0]), int(probe_xy[1])), "synth_hit"


def _offset_synth_lands_on_glyph(
    det: UiDetection | None,
    synth: tuple[int, int],
) -> bool:
    """True when ``synth`` (hub center + offset) falls inside an ELEMENT glyph.

    Recording names a UIA field hub plus an offset when the click was on an
    OCR/YOLO icon nested in it. When the replay pool hit is that icon, the
    offset already points at it, so it must not be added to the icon center.
    Non-glyph hits (TEXT/INPUT leaf snaps) keep the offset.
    """
    if det is None or int(det.class_id) != YOLO_CLASS_ELEMENT:
        return False
    x, y, w, h = det.bbox
    sx, sy = int(synth[0]), int(synth[1])
    return x <= sx < x + w and y <= sy < y + h


def _verify_scrollbar_hub_geometry(
    pool: list[UiDetection],
    *,
    synth: tuple[int, int],
    recorded_name: str,
    recorded_value: str,
    point_probe_fn: Any | None = None,
) -> tuple[UiDetection | None, tuple[int, int] | None, str]:
    """Constellation verify for a ``scrollbar`` hub.

    The hub is the ScrollBar, not the thumb or page part under the synth point.
    EFP at the synth (and then at nearby SCROLLBAR pool boxes) climbs to the
    ScrollBar ancestor via :func:`_scrollbar_identity_probe`, and a hit commits
    a ``YOLO_CLASS_SCROLLBAR`` detection on the track bbox (never a TEXT leaf
    snap). Returns ``(det, point, "hit")`` or ``(None, None, "miss")``.
    """
    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    probe = point_probe_fn
    if probe is None:

        def probe(px: int, py: int) -> Any:
            return _scrollbar_identity_probe(px, py)

    probed: list[str] = []

    def _try_point(px: int, py: int, kind: str) -> UiDetection | None:
        live_name, live_value, bbox = _probe_efp_leaf_at(
            int(px), int(py), point_probe_fn=probe
        )
        probed.append(
            f"[{kind}] point=[{int(px)},{int(py)}] "
            f"name={live_name!r} value={live_value!r}"
        )
        if bbox is None or not _efp_name_value_matches(
            live_name, live_value, rn, rv
        ):
            return None
        return _detection_from_bbox(
            bbox,
            YOLO_CLASS_SCROLLBAR,
            text=None,
            source="uia_efp",
            uia_control_type="scrollbar",
        )

    det = _try_point(int(synth[0]), int(synth[1]), "synth")
    if det is not None:
        return det, (int(det.cx), int(det.cy)), "hit"

    scrollbar_pool = [
        d
        for d in pool
        if int(d.class_id) == YOLO_CLASS_SCROLLBAR
        or str(d.class_name or "").strip().lower() == "scrollbar"
    ]
    scrollbar_pool.sort(
        key=lambda d: (int(d.cx) - int(synth[0])) ** 2
        + (int(d.cy) - int(synth[1])) ** 2
    )
    for box in scrollbar_pool:
        det = _try_point(int(box.cx), int(box.cy), "pool")
        if det is not None:
            return det, (int(det.cx), int(det.cy)), "hit"

    _log_info(
        "move_mouse uia_first scrollbar_efp_miss "
        f"synth=[{int(synth[0])},{int(synth[1])}] "
        f"pool_scrollbars={len(scrollbar_pool)} probed={probed!r}"
    )
    return None, None, "miss"


def _verify_geometry_candidates_with_efp(
    pool: list[UiDetection],
    *,
    synth: tuple[int, int],
    geom_det: UiDetection | None,
    recorded_name: str,
    recorded_value: str,
    point_probe_fn: Any | None = None,
    prefer_synth_first: bool = False,
    control_type_token: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    parents_probe_fn: Any | None = None,
) -> tuple[UiDetection | None, tuple[int, int] | None, str]:
    """Probe EFP on geometry candidates; return first Name/Value (+ parents) match.

    Returns ``(detection_or_None, point_or_None, reason)`` where reason is
    ``hit``, ``synth_hit``, or ``miss``.

    On a Name/Value match, prefer the live EFP **leaf bbox** (when the probe
    returns one) over the FindAll/YOLO pool box whose center was probed — so a
    tree-row hub snaps to the Value cell under that center. Child-hosting
    container hubs keep the constellation synth / probe point instead.

    When ``recorded_efp_parents`` is non-empty, a Name/Value hit whose live
    parent chain disagrees is skipped so the next pool/synth candidate can
    still win (duplicate OCR text in another row).

    Default (and constellation UIA-first) is **pool-first**, then one synth
    probe last so a FindAll/YOLO box is preferred over a bare synth commit.
    ``prefer_synth_first`` remains for callers that explicitly want synth
    before centers (generally avoided when a FindAll hub label exists).
    """
    from src.recorder.uia_probe import is_child_hosting_container_control_type

    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    container_hub = is_child_hosting_container_control_type(control_type_token)
    empty_xy = (int(synth[0]), int(synth[1]))

    def _parents_ok_for_commit(
        committed: tuple[UiDetection | None, tuple[int, int] | None, str],
        *,
        probe_xy: tuple[int, int] | None = None,
    ) -> bool:
        if committed[2] == "miss":
            return False
        det, point, _reason = committed
        if point is not None:
            px, py = int(point[0]), int(point[1])
        elif det is not None:
            px, py = int(det.cx), int(det.cy)
        else:
            return False
        if _parents_agree_at_point(
            px,
            py,
            recorded_efp_parents,
            parents_probe_fn=parents_probe_fn,
            log_prefix="move_mouse landmark_geometry_efp",
        ):
            return True
        if probe_xy is not None:
            qx, qy = int(probe_xy[0]), int(probe_xy[1])
            if (qx, qy) != (px, py):
                return _parents_agree_at_point(
                    qx,
                    qy,
                    recorded_efp_parents,
                    parents_probe_fn=parents_probe_fn,
                    log_prefix="move_mouse landmark_geometry_efp",
                )
        return False

    if not rn and not rv:
        if geom_det is not None:
            committed = (geom_det, (int(geom_det.cx), int(geom_det.cy)), "hit")
            if _parents_ok_for_commit(committed):
                return committed
            return None, None, "miss"
        committed = (None, (int(synth[0]), int(synth[1])), "synth_hit")
        if _parents_ok_for_commit(committed):
            return committed
        return None, None, "miss"

    if str(control_type_token or "").strip().lower() == "scrollbar":
        return _verify_scrollbar_hub_geometry(
            pool,
            synth=synth,
            recorded_name=rn,
            recorded_value=rv,
            point_probe_fn=point_probe_fn,
        )

    # Live EFP Name/Value samples for miss diagnostics (hit path still logs itself).
    probed: list[str] = []

    def _record_probe(kind: str, x: int, y: int, name: str, value: str) -> None:
        probed.append(
            f"[{kind}] point=[{int(x)},{int(y)}] name={name!r} value={value!r}"
        )

    # Child-hosting containers: only accept EFP at the constellation synth
    # point (empty background). Pool-center matches must not commit a synth
    # that sits on a child — Case B empty-scan handles that.
    if container_hub:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(synth[0]), int(synth[1]), point_probe_fn=point_probe_fn
        )
        _record_probe("synth", int(synth[0]), int(synth[1]), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            committed = _commit_geometry_efp_hit(
                pool_det=None,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(synth[0]), int(synth[1])),
                recorded_name=rn,
                recorded_value=rv,
                via="synth",
                empty_container_xy=empty_xy,
                container_hub=True,
            )
            if committed[2] != "miss" and _parents_ok_for_commit(
                committed, probe_xy=(int(synth[0]), int(synth[1]))
            ):
                return committed
        probe_dump = "\n".join(probed) if probed else "(no probes)"
        _log_info(
            "move_mouse landmark_geometry_efp_miss "
            f"pool=0 synth=[{int(synth[0])},{int(synth[1])}] "
            f"recorded_name={rn!r} recorded_value={rv!r} "
            f"container_hub=1 probes={len(probed)}\n{probe_dump}"
        )
        return None, None, "miss"

    if prefer_synth_first:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(synth[0]), int(synth[1]), point_probe_fn=point_probe_fn
        )
        _record_probe("synth", int(synth[0]), int(synth[1]), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            # Prefer snapping to a pool det that also matches (FindAll channel
            # box) instead of returning a bare synth point — then snap that
            # match to the live EFP leaf bbox when available.
            candidates = _order_geometry_efp_candidates(pool, synth, geom_det)
            for det in candidates:
                det_name, det_value, det_bbox = _probe_efp_leaf_at(
                    int(det.cx), int(det.cy), point_probe_fn=point_probe_fn
                )
                if _efp_name_value_matches(det_name, det_value, rn, rv):
                    committed = _commit_geometry_efp_hit(
                        pool_det=det,
                        leaf_bbox=det_bbox,
                        live_name=det_name,
                        live_value=det_value,
                        probe_xy=(int(det.cx), int(det.cy)),
                        recorded_name=rn,
                        recorded_value=rv,
                        via="pool_after_synth",
                    )
                    if committed[2] != "miss" and _parents_ok_for_commit(
                        committed, probe_xy=(int(det.cx), int(det.cy))
                    ):
                        return committed
            committed = _commit_geometry_efp_hit(
                pool_det=None,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(synth[0]), int(synth[1])),
                recorded_name=rn,
                recorded_value=rv,
                via="synth",
            )
            if committed[2] != "miss" and _parents_ok_for_commit(
                committed, probe_xy=(int(synth[0]), int(synth[1]))
            ):
                return committed

    candidates = _order_geometry_efp_candidates(pool, synth, geom_det)
    for det in candidates:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(det.cx), int(det.cy), point_probe_fn=point_probe_fn
        )
        _record_probe("pool", int(det.cx), int(det.cy), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            committed = _commit_geometry_efp_hit(
                pool_det=det,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(det.cx), int(det.cy)),
                recorded_name=rn,
                recorded_value=rv,
                via="pool",
            )
            if committed[2] != "miss" and _parents_ok_for_commit(
                committed, probe_xy=(int(det.cx), int(det.cy))
            ):
                return committed

    # Synth last: pool-first constellation contract (also when pool was empty).
    if geom_det is None:
        live_name, live_value, leaf_bbox = _probe_efp_leaf_at(
            int(synth[0]), int(synth[1]), point_probe_fn=point_probe_fn
        )
        _record_probe("synth", int(synth[0]), int(synth[1]), live_name, live_value)
        if _efp_name_value_matches(live_name, live_value, rn, rv):
            committed = _commit_geometry_efp_hit(
                pool_det=None,
                leaf_bbox=leaf_bbox,
                live_name=live_name,
                live_value=live_value,
                probe_xy=(int(synth[0]), int(synth[1])),
                recorded_name=rn,
                recorded_value=rv,
                via="synth",
            )
            if committed[2] != "miss" and _parents_ok_for_commit(
                committed, probe_xy=(int(synth[0]), int(synth[1]))
            ):
                return committed

    probe_dump = "\n".join(probed) if probed else "(no probes)"
    _log_info(
        "move_mouse landmark_geometry_efp_miss "
        f"pool={len(candidates)} synth=[{int(synth[0])},{int(synth[1])}] "
        f"recorded_name={rn!r} recorded_value={rv!r} "
        f"probes={len(probed)}\n{probe_dump}"
    )
    return None, None, "miss"


_FINDALL_EFP_POOL_K = 20
_FINDALL_EFP_MIN_RADIUS_PX = 200.0


def _recorded_geometry_scale(landmark_geometry: dict[str, Any] | None) -> float | None:
    """Recorded constellation scale for FindAll-near-synth radius, if present."""
    if not isinstance(landmark_geometry, dict):
        return None
    try:
        scale = float(landmark_geometry.get("scale") or 0.0)
    except (TypeError, ValueError):
        return None
    return scale if scale > 0.0 else None


def _distance_synth_to_det_bbox(
    synth: tuple[int, int],
    det: UiDetection,
) -> float:
    """Distance from synth to detection bbox; 0 when synth lies inside the box."""
    sx, sy = int(synth[0]), int(synth[1])
    try:
        x, y, w, h = (int(v) for v in det.bbox)
    except (TypeError, ValueError):
        return math.hypot(float(sx - int(det.cx)), float(sy - int(det.cy)))
    if w > 0 and h > 0 and point_in_rect_xywh(sx, sy, (x, y, w, h)):
        return 0.0
    # Nearest point on the closed rectangle.
    right = x + max(w, 0)
    bottom = y + max(h, 0)
    nx = min(max(sx, x), right)
    ny = min(max(sy, y), bottom)
    return math.hypot(float(sx - nx), float(sy - ny))


def _filter_yolo_for_near_synth_pool(
    detections: list[UiDetection],
    *,
    preferred_yolo_class: int | None,
) -> list[UiDetection]:
    """Keep FindAll/UIA; hard-filter YOLO to ``preferred_yolo_class`` when set.

    When the hub wrapper is ``…文字`` / ``…圖示``, only matching YOLO geometry
    enters the near-synth EFP pool so a nearer sibling icon cannot beat the
    text leaf (same live EFP Name). Ambiguous hubs pass ``None`` and keep both.
    """
    if preferred_yolo_class is None:
        return list(detections)
    wanted = int(preferred_yolo_class)
    out: list[UiDetection] = []
    for det in detections:
        if str(det.source or "").strip() == "yolo" and int(det.class_id) != wanted:
            continue
        out.append(det)
    return out


def _detections_frame_xywh(
    detections: list[UiDetection],
) -> tuple[int, int, int, int] | None:
    """Axis-aligned union of detection bboxes; ``None`` when none are usable."""
    min_x: int | None = None
    min_y: int | None = None
    max_r: int | None = None
    max_b: int | None = None
    for det in detections:
        try:
            x, y, w, h = (int(v) for v in det.bbox)
        except (TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        right = x + w
        bottom = y + h
        min_x = x if min_x is None else min(min_x, x)
        min_y = y if min_y is None else min(min_y, y)
        max_r = right if max_r is None else max(max_r, right)
        max_b = bottom if max_b is None else max(max_b, bottom)
    if min_x is None or min_y is None or max_r is None or max_b is None:
        return None
    return (min_x, min_y, max_r - min_x, max_b - min_y)


def _det_swallows_sibling_centers(
    det: UiDetection,
    detections: list[UiDetection],
) -> bool:
    """True when ``det`` contains at least half of the other detection centers.

    Fullscreen overlays (NVIDIA GeForce Overlay) swallow desktop icons; a
    normal left-nav pane usually leaves toolbar siblings outside.
    """
    others = [other for other in detections if other is not det]
    if not others:
        return False
    try:
        bbox = tuple(int(v) for v in det.bbox)
    except (TypeError, ValueError):
        return False
    if len(bbox) != 4:
        return False
    contained = 0
    for other in others:
        try:
            cx, cy = int(other.cx), int(other.cy)
        except (TypeError, ValueError):
            continue
        if point_in_rect_xywh(cx, cy, bbox):
            contained += 1
    return contained * 2 >= len(others)


def _findall_pool_near_synth(
    detections: list[UiDetection],
    synth: tuple[int, int],
    *,
    scale: float | None = None,
    k: int = _FINDALL_EFP_POOL_K,
) -> list[UiDetection]:
    """Nearest UIA+YOLO items to the constellation point (budgeted).

    Ranks by distance from ``synth`` to each detection bbox (0 if contained).
    Keeps both FindAll UIA and YOLO sources. Drops boxes farther than
    ``max(2*scale, 200)`` when scale is known, then keeps the nearest ``k``.
    Full-frame overlays that swallow sibling centers (NVIDIA GeForce Overlay)
    are dropped so they cannot win at ``dist=0``.
    """
    from src.recorder.uia_probe import is_oversized_uia_rect

    radius: float | None = None
    if scale is not None and scale > 0.0:
        radius = max(2.0 * float(scale), _FINDALL_EFP_MIN_RADIUS_PX)

    frame = _detections_frame_xywh(detections)
    scored: list[tuple[float, UiDetection]] = []
    for det in detections:
        if frame is not None:
            try:
                bbox = tuple(int(v) for v in det.bbox)
            except (TypeError, ValueError):
                bbox = ()
            if (
                len(bbox) == 4
                and is_oversized_uia_rect(bbox, frame)
                and _det_swallows_sibling_centers(det, detections)
            ):
                continue
        dist = _distance_synth_to_det_bbox(synth, det)
        if radius is not None and dist > radius:
            continue
        scored.append((dist, det))
    scored.sort(key=lambda item: item[0])
    return [det for _dist, det in scored[: max(0, int(k))]]


def _synth_detection_at_point(
    point: tuple[int, int],
    *,
    text: str | None = None,
) -> UiDetection:
    """Minimal UIA-shaped detection centered on a constellation/EFP synth hit."""
    x, y = int(point[0]), int(point[1])
    return _detection_from_bbox(
        (x - 5, y - 5, 10, 10),
        YOLO_CLASS_TEXT,
        text=text,
        source="uia",
    )
