"""Coordinate helpers and detection predicates, sources, and rank keys."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import point_in_rect_xywh
from cua_mcp.icon_map import is_pua_char
from cua_mcp.select_ui_element import UiDetection, _format_ui_candidates_text
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.common.nearby_side import (
    LandmarkCell,
    landmark_cell_from_anchor_bbox,
)
from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.vision_context._constants import (
    _MIN_NEARBY_TEXT_CANDIDATES,
    _BBOX_HIT_TOLERANCE_PX,
    _CONTROL_CHROME_ICON_IDS,
    _DECORATIVE_ICON_IDS,
    _DIRECTIONAL_LANDMARK_CELLS,
    _VISION_PATHS,
)


def _local_cursor(event: RecordedEvent) -> tuple[int, int] | None:
    """Convert the event cursor from global desktop coords to screenshot-local coords."""
    if event.cursor_xy is None:
        return None
    return _global_to_local(event, event.cursor_xy)


def _local_end_cursor(event: RecordedEvent) -> tuple[int, int] | None:
    """Convert the drag end point from global desktop coords to screenshot-local coords."""
    if event.end_xy is None:
        return None
    gx, gy = event.end_xy
    offset = event.end_monitor_offset if event.end_monitor_offset is not None else event.monitor_offset
    if offset is not None:
        ox, oy = offset
        return gx - ox, gy - oy
    return gx, gy


def _global_to_local(event: RecordedEvent, global_xy: tuple[int, int]) -> tuple[int, int]:
    """Subtract the event monitor offset to map a global point into screenshot space."""
    gx, gy = global_xy
    if event.monitor_offset is not None:
        ox, oy = event.monitor_offset
        return gx - ox, gy - oy
    return gx, gy


def _global_to_local_end(event: RecordedEvent, global_xy: tuple[int, int]) -> tuple[int, int]:
    """Map a global point into the after-screenshot's local coordinate space."""
    gx, gy = global_xy
    offset = event.end_monitor_offset if event.end_monitor_offset is not None else event.monitor_offset
    if offset is not None:
        ox, oy = offset
        return gx - ox, gy - oy
    return gx, gy


def _point_to_bbox_distance_sq(
    local_x: int,
    local_y: int,
    bbox: tuple[int, int, int, int],
) -> float:
    """Squared distance from a point to the closest point on an axis-aligned bbox."""
    x, y, w, h = bbox
    x2, y2 = x + w, y + h
    closest_x = min(max(local_x, x), x2)
    closest_y = min(max(local_y, y), y2)
    dx = local_x - closest_x
    dy = local_y - closest_y
    return float(dx * dx + dy * dy)


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    """Return width × height for an axis-aligned ``(x, y, w, h)`` bbox."""
    return int(bbox[2]) * int(bbox[3])


def _visible_text(text: str | None) -> str:
    """Strip Private Use Area icon glyphs and whitespace from OCR text."""
    if not text:
        return ""
    return "".join(ch for ch in text if not is_pua_char(ch)).strip()


def _is_multi_char_text_detection(det: UiDetection) -> bool:
    """True for text-class detections whose visible OCR has more than one character."""
    return det.class_id == YOLO_CLASS_TEXT and len(_visible_text(det.text)) > 1


def _is_single_char_text_detection(det: UiDetection) -> bool:
    """True for text-class detections whose visible OCR is exactly one character."""
    return det.class_id == YOLO_CLASS_TEXT and len(_visible_text(det.text)) == 1


def _is_icon_detection(det: UiDetection) -> bool:
    """True when a detection carries known icon metadata usable as a landmark."""
    return bool(det.icons)


def _icons_include_control_chrome(icons: Any) -> bool:
    """True when any icon ``chinese_id`` / ``id`` is a whitelisted control affordance."""
    if not isinstance(icons, list):
        return False
    for icon in icons:
        if not isinstance(icon, dict):
            continue
        label = str(icon.get("chinese_id") or icon.get("id") or "").strip()
        if label in _CONTROL_CHROME_ICON_IDS:
            return True
    return False


def _icons_are_decorative_only(icons: Any) -> bool:
    """True when every known icon id is decorative/branding (no control chrome)."""
    if not isinstance(icons, list) or not icons:
        return False
    saw_known = False
    for icon in icons:
        if not isinstance(icon, dict):
            continue
        label = str(icon.get("chinese_id") or icon.get("id") or "").strip()
        if not label:
            continue
        saw_known = True
        if label in _CONTROL_CHROME_ICON_IDS:
            return False
        if label not in _DECORATIVE_ICON_IDS:
            return False
    return saw_known


def _usable_uia_landmark_label(text: str | None) -> bool:
    """True when a UIA string is short/stable enough to seed recording landmarks.

    Rejects URL-like names and ultra-long AutomationIds that replay soft-match
    poorly and should not count toward the UIA-sufficiency gate. Icon-glyph
    Names (only FindAll-free EFP peers carry them) stay usable.
    """
    from src.recorder.uia_probe import (
        is_icon_glyph_uia_label,
        is_usable_uia_landmark_label,
    )

    return is_usable_uia_landmark_label(
        _visible_text(text)
    ) or is_icon_glyph_uia_label(text)


def _detection_source(det: UiDetection) -> str:
    """Normalize detection provenance for ranking (uia < ocr < other)."""
    return str(getattr(det, "source", None) or "").strip().lower()


# FindAll snapshot channel vs press/idle EFP injected as a FindAll-shaped peer.
_UIA_FAMILY_SOURCES = frozenset({"uia", "uia_efp"})
# Concrete FindAll leaves beat disagreeing data_item EFP (Excel「儲存」vs cell).
_CONCRETE_FINDALL_CONTROL_TYPES = frozenset(
    {
        "button",
        "tab_item",
        "menu_item",
        "check_box",
        "radio_button",
        "hyperlink",
        "split_button",
        "list_item",
        "header",
        "header_item",
        "custom",
    }
)


def _is_uia_family_source(source: str | None) -> bool:
    """True for FindAll ``uia`` or injected EFP ``uia_efp`` provenance."""
    return str(source or "").strip().lower() in _UIA_FAMILY_SOURCES


def _source_rank_for_label(source: str | None) -> int:
    """Lower is better: prefer UIA labels over OCR over unlabeled YOLO boxes."""
    key = str(source or "").strip().lower()
    if key in _UIA_FAMILY_SOURCES:
        return 0
    if key == "ocr":
        return 1
    return 2


def _is_list_row_hub_label(text: str | None) -> bool:
    """True for generic WinForms list/grid row Names like ``清單 row 3``."""
    raw = _visible_text(text).casefold().replace(" ", "")
    if not raw.startswith("清單row"):
        return False
    return raw[len("清單row") :].isdigit()


def _is_generic_uia_row_hub(det: UiDetection) -> bool:
    """True for FindAll tree/list row containers that should yield to cell EFP."""
    if str(det.uia_control_type or "").strip() == "tree_item":
        return True
    return _is_list_row_hub_label(det.text)


def _uia_click_primary_precedence(det: UiDetection) -> int:
    """Typed FindAll vs EFP precedence for covering click primaries (lower wins).

    0 concrete FindAll (button/tab/…) beats disagreeing cell EFP
    1 usable ``data_item`` EFP beats generic ``清單 row`` / tree_item hubs
    2 other labeled UIA / EFP leaves
    3 generic row FindAll hubs
    4 everything else
    """
    source = _detection_source(det)
    control_type = str(det.uia_control_type or "").strip()
    if source == "uia" and control_type in _CONCRETE_FINDALL_CONTROL_TYPES:
        return 0
    if source == "uia_efp" and control_type == "data_item":
        return 1
    if source == "uia" and _is_generic_uia_row_hub(det):
        return 3
    if _is_uia_family_source(source):
        return 2
    return 4


def _candidate_uia_click_primary_precedence(candidate: dict[str, Any]) -> int:
    """Dict-shaped twin of ``_uia_click_primary_precedence`` for candidate lists."""
    source = str(candidate.get("source") or "").strip().lower()
    control_type = str(candidate.get("uia_control_type") or "").strip()
    if source == "uia" and control_type in _CONCRETE_FINDALL_CONTROL_TYPES:
        return 0
    if source == "uia_efp" and control_type == "data_item":
        return 1
    if source == "uia" and (
        control_type == "tree_item" or _is_list_row_hub_label(candidate.get("text"))
    ):
        return 3
    if _is_uia_family_source(source):
        return 2
    return 4


def _is_efp_labeled_primary(det: UiDetection) -> bool:
    """True when primary is an injected EFP labeled leaf (replay hard-gates Name/Value)."""
    return (
        _detection_source(det) == "uia_efp"
        and det.class_id == YOLO_CLASS_TEXT
        and _usable_uia_landmark_label(det.text)
    )


def _usable_landmark_label_key(det: UiDetection) -> str | None:
    """Casefolded visible label when usable for nearby picking; else ``None``."""
    label = _visible_text(det.text)
    if det.class_id == YOLO_CLASS_TEXT and len(label) >= 2:
        return label.casefold()
    if _is_icon_detection(det):
        icons = det.icons if isinstance(det.icons, list) else []
        for icon in icons:
            if not isinstance(icon, dict):
                continue
            meta = str(icon.get("chinese_id") or icon.get("id") or "").strip()
            if meta:
                return meta.casefold()
        if label:
            return label.casefold()
    return None


def _count_unique_nearby_peer_labels(detections: list[UiDetection]) -> int:
    """Count unique text/icon labels available for ``collect_nearby_hints``."""
    keys: set[str] = set()
    for det in detections:
        key = _usable_landmark_label_key(det)
        if key:
            keys.add(key)
    return len(keys)


def merge_sparse_uia_detections_with_yolo_peers(
    uia_detections: list[UiDetection],
    yolo_detections: list[UiDetection],
    *,
    min_peer_labels: int = _MIN_NEARBY_TEXT_CANDIDATES,
) -> list[UiDetection]:
    """Append unique YOLO peers when the UIA pool is too thin for nearby landmarks.

    Keeps UIA / EFP detections first so click-primary promotion still prefers the
    UIA hub. Used for Excel cells (FindAll omits ``data_item``) and EFP-only
    chrome when settle/hover left an empty snapshot.
    """
    if _count_unique_nearby_peer_labels(uia_detections) >= int(min_peer_labels):
        return list(uia_detections)
    seen: set[str] = set()
    for det in uia_detections:
        key = _usable_landmark_label_key(det)
        if key:
            seen.add(key)
    merged = list(uia_detections)
    for det in yolo_detections:
        key = _usable_landmark_label_key(det)
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(det)
    return merged


def _is_usable_uia_text_detection(det: UiDetection) -> bool:
    """True for UIA-sourced text with a usable landmark label."""
    return (
        _is_uia_family_source(_detection_source(det))
        and det.class_id == YOLO_CLASS_TEXT
        and _usable_uia_landmark_label(det.text)
    )


def _is_uia_textless_control(det: UiDetection) -> bool:
    """True for a UIA input or scrollbar. These controls need no label."""
    return _is_uia_family_source(_detection_source(det)) and det.class_id in (
        YOLO_CLASS_INPUT,
        YOLO_CLASS_SCROLLBAR,
    )


def _detection_contains_click(
    det: UiDetection,
    local_x: int,
    local_y: int,
) -> bool:
    """True when ``(local_x, local_y)`` lies in ``det.bbox`` with OCR hit padding."""
    pad = _BBOX_HIT_TOLERANCE_PX
    bx, by, bw, bh = det.bbox
    return _point_inside_bbox(
        local_x,
        local_y,
        (bx - pad, by - pad, bw + 2 * pad, bh + 2 * pad),
    )


def _hit_content_priority(det: UiDetection) -> int:
    """Lower is better when several boxes share the same click distance.

    Priority:
    1. text with visible length > 1
    2. control-chrome icon (checkbox, radio, tree toggle, chevron, 網格檢視, …)
    3. other non-decorative icons (beat single-char OCR hallucinations)
    4. any other text (including single-char)
    5. decorative icons
    6. others (scrollbar, input, empty element, …)
    """
    if _is_multi_char_text_detection(det):
        return 0
    if _icons_include_control_chrome(det.icons):
        return 1
    if _is_icon_detection(det) and not _icons_are_decorative_only(det.icons):
        return 2
    if _is_single_char_text_detection(det):
        return 3
    if _is_icon_detection(det):
        return 4
    return 5


def _candidate_hit_content_priority(candidate: dict[str, Any]) -> int:
    """Same ranking as ``_hit_content_priority`` for vision candidate dicts."""
    class_name = str(candidate.get("class_name") or "").strip()
    visible = _visible_text(candidate.get("text"))
    icons = candidate.get("icons")
    if class_name == "text" and len(visible) > 1:
        return 0
    if _icons_include_control_chrome(icons):
        return 1
    if icons and not _icons_are_decorative_only(icons):
        return 2
    if class_name == "text" and visible:
        return 3
    if icons:
        return 4
    return 5


def _nearest_candidate_rank_key(
    bbox: tuple[int, int, int, int],
    local_x: int,
    local_y: int,
    *,
    content_priority: int = 5,
    source_rank: int = 2,
) -> tuple[float, int, int, int]:
    """Sort key: distance, content priority, source (UIA first), then area."""
    return (
        _point_to_bbox_distance_sq(local_x, local_y, bbox),
        content_priority,
        source_rank,
        _bbox_area(bbox),
    )


def _nearest_detection_rank_key(
    det: UiDetection,
    local_x: int,
    local_y: int,
) -> tuple[int, float, int, int, int]:
    """Sort key for a detection at a click/drop point.

    Typed FindAll/EFP precedence comes first so concrete FindAll buttons beat
    disagreeing cell EFP, and usable ``data_item`` EFP beats generic row hubs.
    """
    dist, content, source, area = _nearest_candidate_rank_key(
        det.bbox,
        local_x,
        local_y,
        content_priority=_hit_content_priority(det),
        source_rank=_source_rank_for_label(_detection_source(det)),
    )
    return (_uia_click_primary_precedence(det), dist, content, source, area)


def _is_multi_char_text_candidate(candidate: dict[str, Any], label: str) -> bool:
    """True when a candidate is a multi-character text landmark (not a 1-char icon miss)."""
    visible = _visible_text(candidate.get("text"))
    if len(visible) <= 1:
        return False
    class_name = str(candidate.get("class_name") or "").strip()
    return class_name == "text" or label.endswith("文字")


def _detection_directional_cell(
    primary_bbox: tuple[int, int, int, int],
    det: UiDetection,
) -> LandmarkCell | None:
    """Return the 9-grid cell when ``det`` sits on a directed side of primary.

    Center-band neighbors return ``None`` (they stay undirected / 「其他」).
    """
    cell = landmark_cell_from_anchor_bbox(
        primary_bbox,
        det.cx,
        det.cy,
        landmark_bbox=det.bbox,
    )
    return cell if cell in _DIRECTIONAL_LANDMARK_CELLS else None


def _bbox_center_inside(
    outer: tuple[int, int, int, int],
    inner: tuple[int, int, int, int],
) -> bool:
    """True when the center of ``inner`` lies inside the ``outer`` bbox."""
    ix, iy, iw, ih = inner
    return _point_inside_bbox(ix + iw // 2, iy + ih // 2, outer)


def _point_inside_bbox(x: int, y: int, bbox: tuple[int, int, int, int]) -> bool:
    """True when ``(x, y)`` lies inside an axis-aligned ``(x, y, w, h)`` bbox."""
    return point_in_rect_xywh(x, y, bbox)


def _drop_point_inside_candidate(
    drop_x: int,
    drop_y: int,
    candidate: dict[str, Any],
) -> bool:
    """True when the drop point falls inside a candidate's bbox, with a small pad.

    OCR boxes hug glyphs tightly; a few pixels of padding treats near-miss clicks
    (row padding above/below a label) as on-target.
    """
    bbox = candidate.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        pad = _BBOX_HIT_TOLERANCE_PX
        bx, by, bw, bh = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        return _point_inside_bbox(
            drop_x,
            drop_y,
            (bx - pad, by - pad, bw + 2 * pad, bh + 2 * pad),
        )
    return False


def _as_bbox_xywh(value: Any) -> tuple[int, int, int, int] | None:
    """Parse a candidate bbox list/tuple into ``(x, y, w, h)``, or None."""
    if isinstance(value, (list, tuple)) and len(value) == 4:
        return int(value[0]), int(value[1]), int(value[2]), int(value[3])
    return None


def _dict_to_detection(candidate: dict[str, Any]) -> UiDetection | None:
    """Convert a persisted candidate dict into ``UiDetection``, if bbox is valid."""
    bbox = candidate.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    x, y, w, h = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    center = candidate.get("center")
    if isinstance(center, (list, tuple)) and len(center) == 2:
        cx, cy = int(center[0]), int(center[1])
    else:
        cx, cy = x + w // 2, y + h // 2
    class_id = candidate.get("class_id")
    icons = candidate.get("icons")
    source_raw = candidate.get("source")
    source = str(source_raw).strip() if source_raw is not None else None
    control_type = str(candidate.get("uia_control_type") or "").strip()
    return UiDetection(
        bbox=(x, y, w, h),
        cx=cx,
        cy=cy,
        class_id=int(class_id) if class_id is not None else 0,
        class_name=str(candidate.get("class_name") or "element"),
        text=candidate.get("text") if candidate.get("text") is not None else None,
        icons=list(icons) if isinstance(icons, list) else None,
        source=source or None,
        uia_control_type=control_type or None,
    )


def _candidate_text_from_dicts(candidates: list[Any]) -> str:
    """Rebuild LLM-style candidate_text lines after reordering persisted candidates."""
    detections: list[UiDetection] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        det = _dict_to_detection(candidate)
        if det is not None:
            detections.append(det)
    if not detections:
        return ""
    return _format_ui_candidates_text(detections)


def _candidate_center(candidate: dict[str, Any]) -> tuple[int, int] | None:
    """Return the candidate center from ``center`` or by deriving it from ``bbox``."""
    center = candidate.get("center")
    if isinstance(center, (list, tuple)) and len(center) == 2:
        return int(center[0]), int(center[1])
    bbox = candidate.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2
    return None


def _candidate_dict_to_detection(candidate: dict[str, Any]) -> UiDetection:
    """Rebuild a ``UiDetection`` from a serialized candidate dict."""
    bbox = tuple(candidate["bbox"])
    x, y, w, h = bbox
    center = candidate.get("center") or [x + w // 2, y + h // 2]
    control_type = str(candidate.get("uia_control_type") or "").strip()
    return UiDetection(
        bbox=bbox,
        cx=int(center[0]),
        cy=int(center[1]),
        class_id=int(candidate.get("class_id", 0)),
        class_name=str(candidate.get("class_name", "")),
        text=candidate.get("text"),
        icons=candidate.get("icons"),
        source=str(candidate.get("source") or "").strip() or None,
        uia_control_type=control_type or None,
    )


def _detection_to_dict(
    det: UiDetection,
    *,
    spatial_region_rank: int = 0,
    uia_parent_rank: int | None = None,
) -> dict[str, Any]:
    """Serialize a ``UiDetection`` into a JSON-friendly candidate dict."""
    payload: dict[str, Any] = {
        "bbox": list(det.bbox),
        "center": [det.cx, det.cy],
        "class_id": det.class_id,
        "class_name": det.class_name,
        "text": det.text,
        "icons": det.icons,
        "spatial_region_rank": int(spatial_region_rank),
    }
    if uia_parent_rank is not None:
        payload["uia_parent_rank"] = int(uia_parent_rank)
    source = _detection_source(det)
    if source:
        payload["source"] = source
    if det.uia_control_type:
        payload["uia_control_type"] = det.uia_control_type
    return payload


def _copy_recorded_vision_mode(source: dict[str, Any] | None, dest: dict[str, Any]) -> None:
    """Copy ``vision_path`` and its reason onto a compact vision dict."""
    if not isinstance(source, dict):
        return
    path = source.get("vision_path")
    if path in _VISION_PATHS:
        dest["vision_path"] = path
    reason = source.get("vision_path_reason")
    if isinstance(reason, str) and reason.strip():
        dest["vision_path_reason"] = reason.strip()


def _parse_screen_bbox_xywh(
    raw: object,
) -> tuple[int, int, int, int] | None:
    """Parse a screen ``bbox`` xywh list/tuple into ints, or ``None``."""
    if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
        return None
    try:
        x, y, w, h = (int(v) for v in raw[:4])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def _candidate_bbox_tuple(candidate: dict[str, Any] | UiDetection) -> tuple[int, int, int, int] | None:
    """Return ``(x, y, w, h)`` from a candidate dict or detection."""
    if isinstance(candidate, UiDetection):
        return tuple(int(v) for v in candidate.bbox)
    bbox = candidate.get("bbox") if isinstance(candidate, dict) else None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        return int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    return None
