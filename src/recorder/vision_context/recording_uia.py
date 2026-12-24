"""Decide whether recording UIA detections suffice and pick the UIA primary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cua_mcp.select_mouse_target.landmarks import _detections_same_place
from cua_mcp.select_mouse_target.uia_subtargets import _detections_from_uia_prefetched
from cua_mcp.select_ui_element import UiDetection
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_SCROLLBAR,
)
from src.common.io_utils import write_json
from src.recorder.vision_context.detections import (
    _is_efp_labeled_primary,
    _is_usable_uia_text_detection,
    _is_uia_textless_control,
    _detection_contains_click,
    _nearest_detection_rank_key,
    _detection_to_dict,
)
from src.recorder.vision_context.nearby_hints import (
    _eligible_locate_landmarks,
    _closest_directed_landmarks,
    _ambiguous_primary_peers,
    _hints_uniquely_prefilter_primary,
    _grow_locating_hints_for_prefilter_uniqueness,
)
from src.recorder.vision_context.yolo_payload import (
    load_yolo_ocr_payload,
)
from src.recorder.vision_context.uia_ranking import (
    VISION_PATH_REPAIR_REASON,
    VISION_PATH_UIA_NOT_UNIQUE_REASON,
)
from src.recorder.vision_context.scrollbar_press import (
    _forced_scrollbar_covers_release,
    _uia_forced_scrollbar_detection,
)


def _pick_uia_click_primary(
    detections: list[UiDetection],
    *,
    point_x: int,
    point_y: int,
    forced_scrollbar_bbox: tuple[int, int, int, int] | None = None,
) -> UiDetection | None:
    """Best UIA detection covering the click, or the forced press scrollbar."""
    covering = [
        det
        for det in detections
        if (
            _is_usable_uia_text_detection(det) or _is_uia_textless_control(det)
        )
        and _detection_contains_click(det, point_x, point_y)
    ]
    if covering:
        return min(
            covering,
            key=lambda det: _nearest_detection_rank_key(det, point_x, point_y),
        )
    if forced_scrollbar_bbox is None or not _forced_scrollbar_covers_release(
        point_x,
        point_y,
        forced_scrollbar_bbox,
    ):
        return None
    forced = _uia_forced_scrollbar_detection(forced_scrollbar_bbox)
    for det in detections:
        if (
            _is_uia_textless_control(det)
            and det.class_id == YOLO_CLASS_SCROLLBAR
            and _detections_same_place(det, forced)
        ):
            return det
    return forced


def _pick_nearest_usable_uia_hub(
    detections: list[UiDetection],
    *,
    point_x: int,
    point_y: int,
) -> UiDetection | None:
    """Nearest usable UIA text/input/scrollbar for empty-point offset synth."""
    hubs = [
        det
        for det in detections
        if _is_usable_uia_text_detection(det) or _is_uia_textless_control(det)
    ]
    if not hubs:
        return None
    return min(
        hubs,
        key=lambda det: _nearest_detection_rank_key(det, point_x, point_y),
    )


def _uia_landmarks_uniquely_select_primary(
    primary: UiDetection,
    detections: list[UiDetection],
    *,
    click_xy: tuple[int, int],
) -> bool:
    """True when UIA nearby landmarks uniquely prefilter ``primary`` among peers."""
    working = list(detections)
    if not any(
        det is primary or _detections_same_place(primary, det) for det in working
    ):
        working = [primary, *working]
    primary_det = next(
        (
            det
            for det in working
            if det is primary or _detections_same_place(primary, det)
        ),
        primary,
    )
    peers = _ambiguous_primary_peers(primary_det, working)
    if not peers:
        return True

    candidates: list[dict[str, Any]] = [_detection_to_dict(primary_det)]
    for det in working:
        if det is primary_det or _detections_same_place(primary_det, det):
            continue
        candidates.append(_detection_to_dict(det))
    pool = _eligible_locate_landmarks(
        candidates,
        instruction="",
        primary=primary_det,
        primary_bbox=primary_det.bbox,
        click_xy=click_xy,
        reserved_labels=set(),
    )
    seed = [item.hint for item in _closest_directed_landmarks(pool)]
    if _hints_uniquely_prefilter_primary(primary_det, peers, working, seed):
        return True
    grown = _grow_locating_hints_for_prefilter_uniqueness(
        primary=primary_det,
        peers=peers,
        detections=working,
        prefix_hints=[],
        seed=seed,
        pool=pool,
    )
    return _hints_uniquely_prefilter_primary(primary_det, peers, working, grown)


def recording_uia_skip_reason(
    detections: list[UiDetection],
    *,
    local_x: int | None = None,
    local_y: int | None = None,
    forced_scrollbar_bbox: tuple[int, int, int, int] | None = None,
) -> str | None:
    """Why a UIA snapshot cannot name the click, or ``None`` when it can.

    ``None`` means UIA alone can select the click target. Recording analysis
    gates the UIA path on usable press EFP instead (EFP-miss → YOLO); this
    helper remains for LED / readiness checks over FindAll detections.

    A usable text box under the pointer wins. Otherwise a UIA input or
    scrollbar under the pointer is enough; those controls have no label.
    ``forced_scrollbar_bbox`` is the press scrollbar for a drag release: the
    release counts as that bar after the cross-axis snap, even past the track.

    When nothing covers the pointer, the nearest usable UIA hub may still win
    for empty-point offset synth (click/scroll/right-click), if landmarks
    uniquely select that hub among peers.

    When the click has ambiguous peers (same-label text/icon, or multiple
    inputs/scrollbars), nearby unique-label UIA landmarks must uniquely
    prefilter the primary the same way replay nearby matching does.
    """
    if local_x is None or local_y is None:
        if any(
            _is_usable_uia_text_detection(det) or _is_uia_textless_control(det)
            for det in detections
        ):
            return None
        return "點擊處沒有可用的 UIA 文字"

    point_x, point_y = int(local_x), int(local_y)
    primary = _pick_uia_click_primary(
        detections,
        point_x=point_x,
        point_y=point_y,
        forced_scrollbar_bbox=forced_scrollbar_bbox,
    )
    if primary is None:
        primary = _pick_nearest_usable_uia_hub(
            detections,
            point_x=point_x,
            point_y=point_y,
        )
        if primary is None:
            return "點擊處沒有可用的 UIA 文字"
    # EFP-injected labeled hubs hard-gate on Name/Value at replay; landmarks
    # are insurance only (grid cells omitted from FindAll).
    if _is_efp_labeled_primary(primary):
        return None
    if _uia_landmarks_uniquely_select_primary(
        primary,
        detections,
        click_xy=(point_x, point_y),
    ):
        return None
    return VISION_PATH_UIA_NOT_UNIQUE_REASON


def recording_uia_detections_sufficient(
    detections: list[UiDetection],
    *,
    local_x: int | None = None,
    local_y: int | None = None,
    forced_scrollbar_bbox: tuple[int, int, int, int] | None = None,
) -> bool:
    """True when deferred UIA-only candidates uniquely select the click target.

    The click may land on usable UIA text, a UIA input, or a UIA scrollbar (or
    a drag release assigned to ``forced_scrollbar_bbox``). Empty whitespace may
    still win when a nearest usable UIA hub is uniquely landmark-selected for
    offset synth. When peers make that target ambiguous, unique-label UIA
    landmarks must uniquely prefilter it. URL-like / ultra-long UIA names do
    not count as usable text.
    """
    return (
        recording_uia_skip_reason(
            detections,
            local_x=local_x,
            local_y=local_y,
            forced_scrollbar_bbox=forced_scrollbar_bbox,
        )
        is None
    )


def _recording_uia_detections_at_screen_xy(
    snapshot: dict[str, Any] | None,
    *,
    screen_xy: tuple[int, int],
    monitor_offset: tuple[int, int] | None = None,
) -> tuple[list[UiDetection], int, int] | None:
    """Build FindAll detections + image-local click for a screen point.

    Same snapshot→detection path as analysis readiness. Returns
    ``(detections, local_x, local_y)``, or ``None`` when ``snapshot`` is unusable.
    Snapshot boxes are screen xyxy (window is screen xywh). When
    ``monitor_offset`` is omitted, the snapshot window origin is used.
    """
    if not isinstance(snapshot, dict):
        return None
    window_raw = snapshot.get("window")
    if monitor_offset is None:
        if isinstance(window_raw, (list, tuple)) and len(window_raw) == 4:
            try:
                ox, oy = int(window_raw[0]), int(window_raw[1])
            except (TypeError, ValueError):
                ox, oy = 0, 0
        else:
            ox, oy = 0, 0
    else:
        ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    local_x = int(screen_xy[0]) - ox
    local_y = int(screen_xy[1]) - oy
    image_w = 1
    image_h = 1
    if isinstance(window_raw, (list, tuple)) and len(window_raw) == 4:
        try:
            ww, wh = int(window_raw[2]), int(window_raw[3])
        except (TypeError, ValueError):
            ww = wh = 0
        if ww > 0 and wh > 0:
            image_w = max(image_w, ww)
            image_h = max(image_h, wh)
    image_w = max(image_w, local_x + 1)
    image_h = max(image_h, local_y + 1)
    for key in ("texts", "inputs", "scrollbars"):
        rows = snapshot.get(key)
        if not isinstance(rows, list):
            continue
        for item in rows:
            box = item.get("bbox") if isinstance(item, dict) else item
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                continue
            try:
                x1, y1, x2, y2 = (int(v) for v in box[:4])
            except (TypeError, ValueError):
                continue
            image_w = max(image_w, x2 - ox, x1 - ox + 1)
            image_h = max(image_h, y2 - oy, y1 - oy + 1)
    prefetched = _prefetched_uia_from_snapshot(
        snapshot,
        monitor_offset=(ox, oy),
        image_w=max(1, image_w),
        image_h=max(1, image_h),
        ocr_roi=None,
        window_screen_xywh=None,
    )
    detections = _detections_from_uia_prefetched(prefetched)
    return detections, local_x, local_y


def recording_uia_snapshot_ready_at_point(
    snapshot: dict[str, Any] | None,
    *,
    screen_xy: tuple[int, int],
    monitor_offset: tuple[int, int] | None = None,
) -> bool:
    """True when this FindAll snapshot would record a UIA vision path at ``screen_xy``.

    Uses the same ``recording_uia_skip_reason`` gate as analysis. Snapshot boxes
    are screen xyxy (window is screen xywh). When ``monitor_offset`` is omitted,
    the snapshot window origin is used so idle overlay checks need no screenshot.
    """
    built = _recording_uia_detections_at_screen_xy(
        snapshot,
        screen_xy=screen_xy,
        monitor_offset=monitor_offset,
    )
    if built is None:
        return False
    detections, local_x, local_y = built
    return recording_uia_detections_sufficient(
        detections,
        local_x=local_x,
        local_y=local_y,
    )


def recording_uia_findall_hub_label_at_point(
    snapshot: dict[str, Any] | None,
    *,
    screen_xy: tuple[int, int],
    monitor_offset: tuple[int, int] | None = None,
) -> str:
    """Legacy FindAll covering-primary label at ``screen_xy``, or ``\"\"``.

    Uses the same covering primary as ``_pick_uia_click_primary`` (snapshot
    detections only — no press EFP injection). New-format analysis stamps
    ``hub_source=uia_efp`` from EFP only; this helper remains for LED/debug
    against older ``uia_snapshot`` payloads and is not a current hub source.
    """
    built = _recording_uia_detections_at_screen_xy(
        snapshot,
        screen_xy=screen_xy,
        monitor_offset=monitor_offset,
    )
    if built is None:
        return ""
    detections, local_x, local_y = built
    primary = _pick_uia_click_primary(
        detections,
        point_x=local_x,
        point_y=local_y,
    )
    if primary is None or not _is_usable_uia_text_detection(primary):
        return ""
    return str(primary.text or "").strip()


def mark_recorded_side_repaired_to_uia(
    run_root: Path,
    event_index: int,
    side: str,
) -> None:
    """Remember that replay repair named this side from UIA.

    The next cache re-analysis reads this payload, so the instruction stays
    ``（UIA）`` for the repaired side instead of restoring ``（YOLO+OCR）``.
    """
    suffix = "_end" if side == "end" else ""
    payload = load_yolo_ocr_payload(run_root, event_index, suffix=suffix)
    if not isinstance(payload, dict):
        return
    payload["vision_path"] = "uia"
    payload["vision_path_reason"] = VISION_PATH_REPAIR_REASON
    path = Path(run_root) / "yolo_ocr" / f"event_{int(event_index):03d}{suffix}.json"
    write_json(path, payload)


def _prefetched_uia_from_snapshot(
    snapshot: dict[str, Any] | None,
    *,
    monitor_offset: tuple[int, int],
    image_w: int,
    image_h: int,
    ocr_roi: tuple[int, int, int, int] | None,
    window_screen_xywh: tuple[int, int, int, int] | None,
) -> tuple[
    list[tuple[int, int, int, int]] | None,
    list[tuple[int, int, int, int]] | None,
    list[tuple[tuple[int, int, int, int], str]],
] | None:
    """Image-local UIA boxes from a click-time snapshot. ``None`` means query live."""
    if not isinstance(snapshot, dict):
        return None
    from src.recorder.uia_probe import uia_snapshot_image_local

    return uia_snapshot_image_local(
        snapshot,
        monitor_offset=monitor_offset,
        image_w=image_w,
        image_h=image_h,
        ocr_roi=ocr_roi,
        window_screen_xywh=window_screen_xywh,
    )


def _attach_unused_uia_debug(
    vision_timing: dict[str, Any],
    uia_prefetched: tuple[
        list[tuple[int, int, int, int]] | None,
        list[tuple[int, int, int, int]] | None,
        list[tuple[tuple[int, int, int, int], str]],
    ]
    | None,
) -> None:
    """Keep the unused snapshot beside YOLO boxes in the debug overlay."""
    if uia_prefetched is None:
        return
    layers = vision_timing.get("debug_layers")
    if not isinstance(layers, dict):
        return
    from src.recorder.uia_probe import unpack_uia_labeled

    inputs, scrollbars, labeled = uia_prefetched
    uia_boxes: list[dict[str, Any]] = []
    for item in labeled or []:
        bbox, label, control_type = unpack_uia_labeled(item)
        row: dict[str, Any] = {
            "bbox": [int(v) for v in bbox],
            "class_name": "uia_text",
            "text": str(label or ""),
        }
        if control_type:
            row["control_type"] = control_type
        uia_boxes.append(row)
    uia_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "uia_input", "text": ""}
        for bbox in (inputs or [])
    )
    uia_boxes.extend(
        {"bbox": [int(v) for v in bbox], "class_name": "uia_scrollbar", "text": ""}
        for bbox in (scrollbars or [])
    )
    layers["uia"] = uia_boxes
