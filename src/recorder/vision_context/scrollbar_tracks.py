"""Owning scrollbars, drag track alignment, and scrollbar track percents."""

from __future__ import annotations

from typing import Any

from cua_mcp.scrollbar_arrows import (
    is_scrollbar_end_arrow_candidate,
    point_in_bbox,
    scrollbar_axis_percent,
    scrollbar_orientation,
)
from cua_mcp.select_ui_element import UiDetection
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_SCROLLBAR,
)
from src.recorder.vision_context.detections import (
    _detection_contains_click,
    _drop_point_inside_candidate,
    _candidate_text_from_dicts,
    _detection_to_dict,
    _copy_recorded_vision_mode,
    _candidate_bbox_tuple,
)
from src.recorder.vision_context.field_hints import (
    format_field_context_hint,
)


def _compact_vision_point(result: dict[str, Any]) -> dict[str, Any]:
    """Drop heavy fields (bgr/detections) and keep LLM-facing vision payload keys."""
    compact = {
        "used_vision": result.get("used_vision", False),
        "candidate_text": result.get("candidate_text", ""),
        "local_cursor": result.get("local_cursor"),
        "candidates": result.get("candidates", []),
        "detection_count": result.get("detection_count", 0),
        "field_context": format_field_context_hint(result),
    }
    if result.get("yolo_error"):
        compact["yolo_error"] = result.get("yolo_error")
    track = result.get("scrollbar_track")
    if isinstance(track, dict):
        compact["scrollbar_track"] = track
    _copy_recorded_vision_mode(result, compact)
    twin = result.get("yolo_ocr_fallback_vision")
    if isinstance(twin, dict) and isinstance(twin.get("candidates"), list) and twin["candidates"]:
        compact["yolo_ocr_fallback_vision"] = twin
    if result.get("in_hub_twin_checked"):
        compact["in_hub_twin_checked"] = True
    in_hub_twin = result.get("in_hub_twin_vision")
    if (
        isinstance(in_hub_twin, dict)
        and isinstance(in_hub_twin.get("candidates"), list)
        and in_hub_twin["candidates"]
    ):
        compact["in_hub_twin_vision"] = in_hub_twin
    return compact


def _find_containing_scrollbar(
    detections: list[UiDetection] | list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> UiDetection | dict[str, Any] | None:
    """Return the smallest scrollbar bbox containing ``(local_x, local_y)``."""
    hits: list[tuple[int, UiDetection | dict[str, Any]]] = []
    for det in detections:
        if isinstance(det, UiDetection):
            if det.class_name != "scrollbar":
                continue
            bbox = det.bbox
        else:
            if str(det.get("class_name") or "").strip() != "scrollbar":
                continue
            bbox_t = _candidate_bbox_tuple(det)
            if bbox_t is None:
                continue
            bbox = bbox_t
        if point_in_bbox(local_x, local_y, bbox):
            hits.append((int(bbox[2]) * int(bbox[3]), det))
    if not hits:
        return None
    hits.sort(key=lambda item: item[0])
    return hits[0][1]


def _collect_scrollbar_bboxes(
    candidates: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], tuple[int, int, int, int]]]:
    """Return ``(cand, bbox)`` pairs for scrollbar candidates with valid bboxes."""
    scrollbars: list[tuple[dict[str, Any], tuple[int, int, int, int]]] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        if str(cand.get("class_name") or "").strip() != "scrollbar":
            continue
        bbox = _candidate_bbox_tuple(cand)
        if bbox is None:
            continue
        scrollbars.append((cand, bbox))
    return scrollbars


def _find_owning_scrollbar_for_point(
    candidates: list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> dict[str, Any] | None:
    """Return the scrollbar that owns scroll content at ``(local_x, local_y)``.

    Prefer a scrollbar that already contains the point. Otherwise pick the
    nearest vertical bar to the right of the cursor whose track covers
    ``local_y`` (or nearest horizontal bar below whose track covers
    ``local_x``), with no intervening same-orientation scrollbar between the
    cursor and the bar. Unlike landmark ``_scrollbar_content_region``, this
    does not cap content reach at 480px.
    """
    containing = _find_containing_scrollbar(candidates, local_x, local_y)
    if isinstance(containing, dict):
        return containing

    scrollbars = _collect_scrollbar_bboxes(candidates)
    if not scrollbars:
        return None

    vertical: list[tuple[int, dict[str, Any]]] = []
    horizontal: list[tuple[int, dict[str, Any]]] = []
    for cand, (x, y, w, h) in scrollbars:
        if h >= w:
            if not (y <= local_y < y + h):
                continue
            if local_x >= x:
                continue
            intervening = False
            for _other, (ox, oy, ow, oh) in scrollbars:
                if oh < ow:
                    continue
                if not (local_x < ox < x):
                    continue
                if oy <= local_y < oy + oh:
                    intervening = True
                    break
            if intervening:
                continue
            vertical.append((x - local_x, cand))
        else:
            if not (x <= local_x < x + w):
                continue
            if local_y >= y:
                continue
            intervening = False
            for _other, (ox, oy, ow, oh) in scrollbars:
                if oh >= ow:
                    continue
                if not (local_y < oy < y):
                    continue
                if ox <= local_x < ox + ow:
                    intervening = True
                    break
            if intervening:
                continue
            horizontal.append((y - local_y, cand))

    best_v = min(vertical, key=lambda item: item[0]) if vertical else None
    best_h = min(horizontal, key=lambda item: item[0]) if horizontal else None
    if best_v is not None and best_h is not None:
        return best_v[1] if best_v[0] <= best_h[0] else best_h[1]
    if best_v is not None:
        return best_v[1]
    if best_h is not None:
        return best_h[1]
    return None


def _owning_scroll_viewport_region(
    candidates: list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> tuple[tuple[int, int, int, int], dict[str, Any]] | None:
    """Return ``(viewport_bbox, scrollbar)`` for content owned by a scrollbar.

    Viewport is the uncapped content strip beside the owning bar (left of a
    vertical track, above a horizontal track), clamped by intervening
    same-orientation scrollbars. Returns ``None`` when the point is on a bar
    (no content strip) or no owner exists.
    """
    containing = _find_containing_scrollbar(candidates, local_x, local_y)
    if isinstance(containing, dict):
        return None
    owning = _find_owning_scrollbar_for_point(candidates, local_x, local_y)
    if not isinstance(owning, dict):
        return None
    bbox = _candidate_bbox_tuple(owning)
    if bbox is None:
        return None
    x, y, w, h = bbox
    scrollbars = _collect_scrollbar_bboxes(candidates)
    if h >= w:
        left = 0
        for _other, (ox, oy, ow, oh) in scrollbars:
            if oh < ow:
                continue
            if ox + ow > x:
                continue
            if oy + oh <= y or oy >= y + h:
                continue
            left = max(left, ox + ow)
        width = x - left
        if width <= 0:
            return None
        return (left, y, width, h), owning
    top = 0
    for _other, (ox, oy, ow, oh) in scrollbars:
        if oh >= ow:
            continue
        if oy + oh > y:
            continue
        if ox + ow <= x or ox >= x + w:
            continue
        top = max(top, oy + oh)
    height = y - top
    if height <= 0:
        return None
    return (x, top, w, height), owning


def _point_hits_scrollbar_end_arrow(
    detections: list[UiDetection] | list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> bool:
    """True when the point lands inside a scrollbar end-arrow icon bbox."""
    for det in detections:
        bbox = _candidate_bbox_tuple(det)
        if bbox is None:
            continue
        if point_in_bbox(local_x, local_y, bbox) and is_scrollbar_end_arrow_candidate(det):
            return True
    return False


def _promote_scrollbar_in_candidates(
    candidates: list[dict[str, Any]],
    scrollbar: dict[str, Any],
) -> list[dict[str, Any]]:
    """Move ``scrollbar`` to index 0 (or insert it) so instructions name the track."""
    sb_bbox = _candidate_bbox_tuple(scrollbar)
    if sb_bbox is None:
        return candidates
    others: list[dict[str, Any]] = []
    matched: dict[str, Any] | None = None
    for cand in candidates:
        if _candidate_bbox_tuple(cand) == sb_bbox:
            matched = cand
            continue
        others.append(cand)
    primary = matched if matched is not None else scrollbar
    return [primary, *others]


def _force_drag_onto_press_scrollbar(
    vision: dict[str, Any] | None,
    *,
    local_xy: tuple[int, int],
    start_track: Any,
    all_detections: list[UiDetection] | None = None,
) -> dict[str, Any] | None:
    """Project a drag point onto the press scrollbar (shared by UIA + YOLO twin).

    No-ops unless ``start_track`` has a ``bbox``. Uses the same
    ``require_point_inside=False`` cast as primary drag release.
    """
    if not isinstance(vision, dict):
        return None
    if not isinstance(start_track, dict) or "bbox" not in start_track:
        return None
    return annotate_scrollbar_track(
        vision,
        local_x=int(local_xy[0]),
        local_y=int(local_xy[1]),
        all_detections=all_detections,
        require_point_inside=False,
        scrollbar_bbox=start_track["bbox"],
    )


def _align_drag_scrollbar_tracks_with_press(
    start_compact: dict[str, Any],
    end_compact: dict[str, Any],
    *,
    start_local: tuple[int, int] | None,
    end_local: tuple[int, int] | None,
    all_detections: list[UiDetection] | None = None,
    force_primary_end: bool = True,
    force_dest_twin: bool = True,
) -> None:
    """Force primary end + YOLO twins onto the press scrollbar when start has a track.

    Primary and twin share this helper so UIA and YOLO+OCR use the same cast.
    """
    start_track = start_compact.get("scrollbar_track")
    if not isinstance(start_track, dict) or "bbox" not in start_track:
        return

    if end_local is not None and (
        force_primary_end or not isinstance(end_compact.get("scrollbar_track"), dict)
    ):
        _force_drag_onto_press_scrollbar(
            end_compact,
            local_xy=end_local,
            start_track=start_track,
            all_detections=all_detections,
        )

    start_twin = start_compact.get("yolo_ocr_fallback_vision")
    if (
        isinstance(start_twin, dict)
        and start_local is not None
        and not isinstance(start_twin.get("scrollbar_track"), dict)
    ):
        _force_drag_onto_press_scrollbar(
            start_twin,
            local_xy=start_local,
            start_track=start_track,
        )

    dest_twin = end_compact.get("yolo_ocr_fallback_vision")
    if isinstance(dest_twin, dict) and end_local is not None and (
        force_dest_twin or not isinstance(dest_twin.get("scrollbar_track"), dict)
    ):
        _force_drag_onto_press_scrollbar(
            dest_twin,
            local_xy=end_local,
            start_track=start_track,
        )


def _uia_control_type_of(
    item: UiDetection | dict[str, Any],
) -> str:
    """Return stripped ``uia_control_type`` from a detection or candidate dict."""
    if isinstance(item, UiDetection):
        return str(item.uia_control_type or "").strip()
    if isinstance(item, dict):
        return str(item.get("uia_control_type") or "").strip()
    return ""


def _uia_content_leaf_owns_point(
    items: list[Any],
    local_x: int,
    local_y: int,
    *,
    scrollbar_bbox: tuple[int, int, int, int],
) -> bool:
    """True when a tighter UIA content leaf contains the click inside ``scrollbar_bbox``.

    Used to skip track-percent annotation for Excel/sheet cells (``data_item``)
    and similar leaves that sit inside a pane-sized covering scrollbar. Generic
    on-bar chrome (icon/element without a UIA leaf type) does not qualify.
    """
    from src.recorder.uia_probe import UIA_CONTROL_TYPE_SUFFIX

    sb_area = max(1, int(scrollbar_bbox[2]) * int(scrollbar_bbox[3]))
    for item in items:
        control_type = _uia_control_type_of(item)
        if not control_type or control_type not in UIA_CONTROL_TYPE_SUFFIX:
            continue
        if isinstance(item, UiDetection):
            bbox = tuple(int(v) for v in item.bbox)
            if not _detection_contains_click(item, local_x, local_y):
                continue
        elif isinstance(item, dict):
            bbox_t = _candidate_bbox_tuple(item)
            if bbox_t is None:
                continue
            bbox = bbox_t
            if not _drop_point_inside_candidate(local_x, local_y, item):
                continue
        else:
            continue
        leaf_area = max(1, int(bbox[2]) * int(bbox[3]))
        if leaf_area < sb_area:
            return True
    return False


def annotate_scrollbar_track(
    vision: dict[str, Any],
    *,
    local_x: int,
    local_y: int,
    all_detections: list[UiDetection] | None = None,
    require_point_inside: bool = True,
    scrollbar_bbox: tuple[int, int, int, int] | list[int] | None = None,
) -> dict[str, Any] | None:
    """Annotate ``vision`` with ``scrollbar_track`` when the press is on the track.

    Skips end-arrow hits and clicks owned by a tighter UIA content leaf (for
    example Excel ``data_item`` cells inside a pane-sized covering scrollbar).
    When ``require_point_inside`` is False (drag release), projects onto
    ``scrollbar_bbox`` even if the point is outside the bar.
    Promotes the scrollbar candidate to primary so thumb icons do not win wording.
    """
    pool: list[Any] = list(all_detections or [])
    if not pool:
        pool = list(vision.get("candidates") or [])

    if require_point_inside:
        if _point_hits_scrollbar_end_arrow(pool, local_x, local_y):
            vision.pop("scrollbar_track", None)
            return None
        found = _find_containing_scrollbar(pool, local_x, local_y)
        if found is None:
            vision.pop("scrollbar_track", None)
            return None
        bbox = _candidate_bbox_tuple(found)
        if bbox is None:
            vision.pop("scrollbar_track", None)
            return None
        leaf_pool: list[Any] = list(pool) + list(vision.get("candidates") or [])
        if _uia_content_leaf_owns_point(
            leaf_pool,
            local_x,
            local_y,
            scrollbar_bbox=bbox,
        ):
            vision.pop("scrollbar_track", None)
            return None
        scrollbar_dict = (
            _detection_to_dict(found) if isinstance(found, UiDetection) else dict(found)
        )
    else:
        if scrollbar_bbox is None:
            vision.pop("scrollbar_track", None)
            return None
        bbox = (int(scrollbar_bbox[0]), int(scrollbar_bbox[1]),
                int(scrollbar_bbox[2]), int(scrollbar_bbox[3]))
        scrollbar_dict = {
            "bbox": list(bbox),
            "center": [bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2],
            "class_id": YOLO_CLASS_SCROLLBAR,
            "class_name": "scrollbar",
            "text": None,
            "icons": None,
        }
        # Prefer an existing scrollbar candidate with the same bbox when present.
        for cand in vision.get("candidates") or []:
            if (
                str(cand.get("class_name") or "").strip() == "scrollbar"
                and _candidate_bbox_tuple(cand) == bbox
            ):
                scrollbar_dict = dict(cand)
                break

    percent = scrollbar_axis_percent(local_x, local_y, bbox)
    track = {
        "bbox": list(bbox),
        "axis": scrollbar_orientation(bbox),
        "percent": percent,
        "anchor_class": "scrollbar",
    }
    vision["scrollbar_track"] = track
    candidates = list(vision.get("candidates") or [])
    vision["candidates"] = _promote_scrollbar_in_candidates(candidates, scrollbar_dict)
    if vision.get("candidates"):
        vision["candidate_text"] = _candidate_text_from_dicts(vision["candidates"])
    return track


def scrollbar_track_percent_phrase(vision: dict[str, Any]) -> str | None:
    """Return ``的N%處`` when the primary candidate is a scrollbar track hit.

    Requires ``candidates[0].class_name == \"scrollbar\"`` so a covering pane
    track percent is not glued onto a leaf primary (for example ``data_item``).
    """
    track = vision.get("scrollbar_track")
    if not isinstance(track, dict):
        return None
    percent = track.get("percent")
    if not isinstance(percent, int) or isinstance(percent, bool):
        return None
    if percent < 0 or percent > 100:
        return None
    candidates = vision.get("candidates") or []
    if not candidates:
        return None
    primary = candidates[0]
    if not isinstance(primary, dict):
        return None
    if str(primary.get("class_name") or "").strip() != "scrollbar":
        return None
    return f"的{percent}%處"
