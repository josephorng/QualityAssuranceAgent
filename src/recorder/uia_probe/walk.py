"""Walk budgets, cursor ROI, and the budgeted priority walk."""

from __future__ import annotations

import heapq
import os
import time
from typing import Callable

from src.recorder.uia_probe._constants import (
    _HOVER_WALK_MAX_HITS,
    _HOVER_WALK_MAX_NODES,
    _HOVER_WALK_MAX_SECONDS,
    _HOVER_CURSOR_ROI_HALF_PX,
    _DEFAULT_WALK_MAX_CHILDREN_PER_PARENT,
    _WALK_OFFSCREEN_SCORE_BASE,
    _WALK_MISSING_BBOX_SCORE,
    _SNAPSHOT_UIA_ENRICH_TIMEOUT_S,
    ScreenXyxy,
)
from src.recorder.uia_probe._types import (
    WalkBudgets,
    WalkResult,
    _TNode,
)
from src.recorder.uia_probe.scrollbar_rects import (
    _xyxy_intersection_area,
)


def _use_legacy_findall() -> bool:
    return str(os.environ.get("CUA_UIA_FINDALL_LEGACY", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def default_walk_budgets() -> WalkBudgets:
    """Walk limits from agent settings when available; else module defaults."""
    try:
        from src.common.settings import findall_walk_settings

        cfg = findall_walk_settings()
        return WalkBudgets(
            max_hits=int(cfg["max_hits"]),
            max_nodes=int(cfg["max_nodes"]),
            max_seconds=float(cfg["max_seconds"]),
            max_children_per_parent=_DEFAULT_WALK_MAX_CHILDREN_PER_PARENT,
        )
    except Exception:
        return WalkBudgets()


def hover_walk_budgets() -> WalkBudgets:
    """Tighter caps for idle hover FindAll (never above settle settings)."""
    base = default_walk_budgets()
    hover_hits = int(_HOVER_WALK_MAX_HITS)
    hover_nodes = int(_HOVER_WALK_MAX_NODES)
    hover_seconds = float(_HOVER_WALK_MAX_SECONDS)
    try:
        from src.common.settings import findall_hover_settings

        cfg = findall_hover_settings()
        hover_hits = int(cfg["max_hits"])
        hover_nodes = int(cfg["max_nodes"])
        hover_seconds = float(cfg["max_seconds"])
    except Exception:
        pass
    return WalkBudgets(
        max_hits=min(int(base.max_hits), int(hover_hits)),
        max_nodes=min(int(base.max_nodes), int(hover_nodes)),
        max_seconds=min(float(base.max_seconds), float(hover_seconds)),
        max_children_per_parent=int(base.max_children_per_parent),
    )


def hover_cursor_roi_half_px() -> int:
    """Cursor ROI half-extent for hover FindAll (agent settings or default)."""
    try:
        from src.common.settings import findall_hover_settings

        return max(1, int(findall_hover_settings()["roi_half_px"]))
    except Exception:
        return int(_HOVER_CURSOR_ROI_HALF_PX)


def cursor_roi_clip_xyxy(
    cursor_xy: tuple[int, int],
    *,
    half_px: int = _HOVER_CURSOR_ROI_HALF_PX,
    clamp_to: ScreenXyxy | None = None,
) -> ScreenXyxy:
    """Axis-aligned ROI around ``cursor_xy``, optionally intersected with ``clamp_to``."""
    half = max(1, int(half_px))
    cx, cy = int(cursor_xy[0]), int(cursor_xy[1])
    roi: ScreenXyxy = (cx - half, cy - half, cx + half, cy + half)
    if clamp_to is None:
        return roi
    left = max(int(roi[0]), int(clamp_to[0]))
    top = max(int(roi[1]), int(clamp_to[1]))
    right = min(int(roi[2]), int(clamp_to[2]))
    bottom = min(int(roi[3]), int(clamp_to[3]))
    if right <= left or bottom <= top:
        # Degenerate intersection — keep a 1px box at the cursor clamped inside.
        x = min(max(cx, int(clamp_to[0])), max(int(clamp_to[0]), int(clamp_to[2]) - 1))
        y = min(max(cy, int(clamp_to[1])), max(int(clamp_to[1]), int(clamp_to[3]) - 1))
        return (x, y, x + 1, y + 1)
    return (left, top, right, bottom)


def snapshot_uia_timeouts_for_budgets(
    budgets: WalkBudgets | None,
    *,
    enrich: bool,
) -> float:
    """Outer ``uia_call`` wait derived from walk ``max_seconds``."""
    limits = budgets or default_walk_budgets()
    max_seconds = max(0.0, float(limits.max_seconds))
    if enrich:
        return max(max_seconds + 10.0, float(_SNAPSHOT_UIA_ENRICH_TIMEOUT_S))
    return max_seconds + 0.5


def chebyshev_distance_point_to_xyxy(
    x: int,
    y: int,
    box: ScreenXyxy,
) -> int:
    """Chebyshev distance from a point to the nearest edge of ``box`` (0 if inside)."""
    left, top, right, bottom = (int(v) for v in box)
    dx = 0
    if int(x) < left:
        dx = left - int(x)
    elif int(x) > right:
        dx = int(x) - right
    dy = 0
    if int(y) < top:
        dy = top - int(y)
    elif int(y) > bottom:
        dy = int(y) - bottom
    return max(dx, dy)


def walk_visit_score(
    box: ScreenXyxy | None,
    *,
    clip: ScreenXyxy,
    cursor_xy: tuple[int, int] | None,
) -> float:
    """Lower scores are visited first (near cursor / on-screen preferred)."""
    if box is None:
        return float(_WALK_MISSING_BBOX_SCORE)
    if _xyxy_intersection_area(box, clip) <= 0:
        cx = (int(clip[0]) + int(clip[2])) // 2
        cy = (int(clip[1]) + int(clip[3])) // 2
        if cursor_xy is not None:
            cx, cy = int(cursor_xy[0]), int(cursor_xy[1])
        return float(_WALK_OFFSCREEN_SCORE_BASE) + float(
            chebyshev_distance_point_to_xyxy(cx, cy, box)
        )
    if cursor_xy is not None:
        return float(
            chebyshev_distance_point_to_xyxy(
                int(cursor_xy[0]), int(cursor_xy[1]), box
            )
        )
    cx = (int(clip[0]) + int(clip[2])) // 2
    cy = (int(clip[1]) + int(clip[3])) // 2
    return float(chebyshev_distance_point_to_xyxy(cx, cy, box))


def run_budgeted_priority_walk(
    seed_nodes: list[_TNode],
    *,
    node_bbox: Callable[[_TNode], ScreenXyxy | None],
    node_matches: Callable[[_TNode], bool],
    on_match: Callable[[_TNode], None],
    node_children: Callable[[_TNode], list[_TNode]],
    release_node: Callable[[_TNode], None],
    clip: ScreenXyxy,
    cursor_xy: tuple[int, int] | None,
    budgets: WalkBudgets | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> WalkResult:
    """Priority walk with concurrent hit/node/time budgets (first trip wins).

    ``seed_nodes`` are typically the ControlView children of the walk root
    (TreeScope Descendants excludes the root itself). Caller owns releasing
    any nodes not passed to ``release_node`` only through this helper: every
    seeded/enqueued node is either released after visit or released when
    discarded by the sibling cap.
    """
    limits = budgets or default_walk_budgets()
    max_hits = max(0, int(limits.max_hits))
    max_nodes = max(0, int(limits.max_nodes))
    max_seconds = max(0.0, float(limits.max_seconds))
    max_children = max(0, int(limits.max_children_per_parent))
    started = float(clock())
    hits = 0
    nodes = 0
    stop_reason = "complete"
    truncated = False
    seq = 0
    heap: list[tuple[float, int, _TNode]] = []

    def _push(node: _TNode) -> None:
        nonlocal seq
        score = walk_visit_score(
            node_bbox(node), clip=clip, cursor_xy=cursor_xy
        )
        heapq.heappush(heap, (float(score), int(seq), node))
        seq += 1

    for seed in seed_nodes:
        _push(seed)

    try:
        while heap:
            elapsed = float(clock()) - started
            if max_seconds > 0.0 and elapsed >= max_seconds:
                stop_reason = "max_seconds"
                truncated = True
                break
            if max_nodes > 0 and nodes >= max_nodes:
                stop_reason = "max_nodes"
                truncated = True
                break
            if max_hits > 0 and hits >= max_hits:
                stop_reason = "max_hits"
                truncated = True
                break

            _score, _seq, node = heapq.heappop(heap)
            nodes += 1
            try:
                if node_matches(node):
                    on_match(node)
                    hits += 1
                    if max_hits > 0 and hits >= max_hits:
                        stop_reason = "max_hits"
                        truncated = True
                        break
                children = list(node_children(node) or [])
                if not children:
                    continue
                ranked: list[tuple[float, int, _TNode]] = []
                for index, child in enumerate(children):
                    child_box = node_bbox(child)
                    # Skip known boxes fully outside the walk clip (hover ROI /
                    # window). Unknown bboxes still enqueue.
                    if (
                        child_box is not None
                        and _xyxy_intersection_area(child_box, clip) <= 0
                    ):
                        release_node(child)
                        continue
                    child_score = walk_visit_score(
                        child_box, clip=clip, cursor_xy=cursor_xy
                    )
                    ranked.append((float(child_score), int(index), child))
                ranked.sort(key=lambda item: (item[0], item[1]))
                keep = ranked if max_children <= 0 else ranked[:max_children]
                drop = ranked[len(keep) :]
                for _cs, _ci, child in drop:
                    release_node(child)
                for _cs, _ci, child in keep:
                    _push(child)
            finally:
                release_node(node)
    finally:
        while heap:
            _score, _seq, node = heapq.heappop(heap)
            release_node(node)

    elapsed_s = float(clock()) - started
    return WalkResult(
        hits=int(hits),
        nodes=int(nodes),
        elapsed_s=float(elapsed_s),
        truncated=bool(truncated),
        stop_reason=str(stop_reason),
    )
