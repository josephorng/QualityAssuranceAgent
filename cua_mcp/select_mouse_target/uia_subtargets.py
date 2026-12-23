"""YOLO subtargets inside UIA boxes and UIA-prefetched detections."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import (
    point_in_rect_xywh,
)
from cua_mcp.instruction_offset import (
    hub_phrase_from_match_fields,
)
from cua_mcp.icon_map import (
    text_is_pua_only as _text_is_pua_only,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _ANCHOR_SUFFIX_BY_CLASS,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.eye.capture import active_monitor_offset
from cua_mcp.select_mouse_target.detections import (
    _detection_from_bbox,
)
from cua_mcp.select_mouse_target.ocr_pending import (
    _MouseOcrPending,
)
from cua_mcp.select_mouse_target.similarity import (
    _CLASS_MATCH_LABELS,
    _detection_similarity_to_query,
    _detection_exact_match_to_query,
    _MOUSE_FILTER_SIMILARITY_THRESHOLD,
)


def _yolo_subtargets_inside_uia(
    uia_det: UiDetection,
    detections: list[UiDetection],
    anchor: str,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """YOLO/OCR dets whose centers lie in ``uia_det`` and match ``anchor``.

    Used after a UIA-first hit on a repaired step: UIA picks the row/item, then
    YOLO picks the expand glyph vs label text inside that box. UIA-sourced dets
    are ignored so the sub-target stays a vision detection.
    """
    query = (anchor or "").strip()
    if not query:
        return []
    uia_box = tuple(int(v) for v in uia_det.bbox)
    allowed = (
        frozenset(int(v) for v in ocr_class_ids)
        if ocr_class_ids is not None
        else None
    )
    matched: list[UiDetection] = []
    for det in detections:
        if str(det.source or "").strip() == "uia":
            continue
        if allowed is not None and int(det.class_id) not in allowed:
            continue
        if not point_in_rect_xywh(det.cx, det.cy, uia_box):
            continue
        if _detection_similarity_to_query(det, query) < threshold:
            continue
        matched.append(det)
    # Prefer exact label matches when present so dense lookalike grids
    # (e.g. HH:MM rows inside a Data Area hub) collapse to a unique twin.
    exact = [
        det
        for det in matched
        if _detection_exact_match_to_query(det, query)
    ]
    return exact or matched


def _pending_yolo_detections(
    pendings: list[_MouseOcrPending],
    *,
    class_ids: frozenset[int] | set[int] | None = None,
) -> list[UiDetection]:
    """Unlabeled YOLO dets from deferred pending ``ocr_boxes`` (no OCR).

    Maps image-local boxes to screen space via ``coord_offset``. Does not mutate
    or finish pendings — OCR remains deferred for soft-miss / subtarget.
    """
    wanted = (
        frozenset(int(v) for v in class_ids)
        if class_ids is not None
        else frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    )
    out: list[UiDetection] = []
    for pending in pendings:
        left, top = pending.coord_offset
        for bbox, cls_id in zip(
            pending.ocr_boxes, pending.ocr_class_id_list, strict=True
        ):
            cid = int(cls_id)
            if cid not in wanted:
                continue
            x, y, w, h = (int(v) for v in bbox)
            screen_bbox = (x + left, y + top, w, h)
            out.append(
                _detection_from_bbox(screen_bbox, cid, source="yolo")
            )
    return out


def _constellation_yolo_dets_from_deferred_timing(
    timing: dict[str, Any] | None,
) -> list[UiDetection]:
    """Hydrate constellation YOLO TEXT/ELEMENT geometry from deferred pending."""
    if not isinstance(timing, dict):
        return []
    raw = timing.get("_ocr_pending")
    if raw is None:
        raw = timing.get("ocr_pending")
    if not isinstance(raw, list) or not raw:
        return []
    pendings = [p for p in raw if isinstance(p, _MouseOcrPending)]
    return _pending_yolo_detections(
        pendings,
        class_ids=frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}),
    )


def _pending_yolo_boxes_inside_uia(
    uia_det: UiDetection,
    pendings: list[_MouseOcrPending],
    class_id: int,
) -> list[UiDetection]:
    """Unlabeled YOLO boxes of ``class_id`` whose centers lie in ``uia_det``.

    Reads deferred ``_MouseOcrPending.ocr_boxes`` (image-local) and maps them to
    screen space via ``coord_offset``, matching ``_finish_deferred_ocr_pendings``.
    """
    uia_box = tuple(int(v) for v in uia_det.bbox)
    wanted = int(class_id)
    matched: list[UiDetection] = []
    for det in _pending_yolo_detections(
        pendings, class_ids=frozenset({wanted})
    ):
        if not point_in_rect_xywh(det.cx, det.cy, uia_box):
            continue
        matched.append(det)
    return matched


def _uia_yolo_subtarget_preferred_class(anchor: str) -> int | None:
    """YOLO class for unique in-box OCR skip, from the fallback hub wrapper.

    Nearby landmarks may force a TEXT+ELEMENT OCR plan, but the click target is
    still ``…文字`` or ``…圖示``. One in-box box of that class can skip OCR;
    multiple need OCR to match the anchor. Ambiguous anchors return ``None``.
    """
    phrase = (anchor or "").strip()
    if not phrase:
        return None
    if "文字" in phrase or "超連結" in phrase:
        return YOLO_CLASS_TEXT
    if "圖示" in phrase or "元素" in phrase:
        return YOLO_CLASS_ELEMENT
    return None


def _preferred_yolo_class_for_near_synth(
    anchor: str,
    control_type_token: str | None = None,
) -> int | None:
    """Preferred YOLO class for near-synth filtering.

    Structured replay passes bare ``match_anchor`` (e.g. ``圖片``) plus
    ``control_type_token`` (``text``). Rebuild the hub wrapper when needed so
    preferred class is TEXT/ELEMENT, not ``None``.
    """
    preferred = _uia_yolo_subtarget_preferred_class(anchor)
    if preferred is not None:
        return preferred
    hub = hub_phrase_from_match_fields(anchor, control_type_token)
    preferred = _uia_yolo_subtarget_preferred_class(hub)
    if preferred is not None:
        return preferred
    token = (control_type_token or "").strip().lower()
    if token in ("text", "hyperlink"):
        return YOLO_CLASS_TEXT
    if token in ("icon", "element"):
        return YOLO_CLASS_ELEMENT
    return None


def _debug_yolo_boxes_inside_uia(
    uia_det: UiDetection,
    vision_timing: dict[str, Any],
    class_id: int,
) -> list[UiDetection]:
    """Unlabeled YOLO boxes from ``debug_layers`` whose centers lie in ``uia_det``.

    Fallback when deferred ``_ocr_pending`` was lost after the YOLO pass but the
    sidecar layers still list text/element boxes (image-local, monitor origin).
    """
    wanted_name = (
        "text"
        if int(class_id) == YOLO_CLASS_TEXT
        else "element"
        if int(class_id) == YOLO_CLASS_ELEMENT
        else None
    )
    if wanted_name is None:
        return []
    uia_box = tuple(int(v) for v in uia_det.bbox)
    layer_groups: list[tuple[tuple[int, int], Any]] = []
    by_monitor = vision_timing.get("debug_layers_by_monitor")
    if isinstance(by_monitor, dict) and by_monitor:
        for monitor_index, layers in by_monitor.items():
            try:
                mon = int(monitor_index)
            except (TypeError, ValueError):
                continue
            left, top = active_monitor_offset(mon)
            layer_groups.append(((left, top), layers))
    else:
        layer_groups.append(((0, 0), vision_timing.get("debug_layers")))
    matched: list[UiDetection] = []
    for (left, top), layers in layer_groups:
        if not isinstance(layers, dict):
            continue
        yolo_boxes = layers.get("yolo")
        if not isinstance(yolo_boxes, list):
            continue
        for item in yolo_boxes:
            if not isinstance(item, dict):
                continue
            if str(item.get("class_name") or "").strip() != wanted_name:
                continue
            raw = item.get("bbox")
            if not (isinstance(raw, (list, tuple)) and len(raw) >= 4):
                continue
            x, y, w, h = (int(v) for v in raw[:4])
            screen_bbox = (x + left, y + top, w, h)
            cx = screen_bbox[0] + screen_bbox[2] // 2
            cy = screen_bbox[1] + screen_bbox[3] // 2
            if not point_in_rect_xywh(cx, cy, uia_box):
                continue
            matched.append(
                _detection_from_bbox(screen_bbox, int(class_id), source="yolo")
            )
    return matched


def _subtarget_yolo_boxes_in_hub(
    hub: UiDetection,
    pendings: list[_MouseOcrPending],
    vision_timing: dict[str, Any],
    class_ids: frozenset[int] | set[int],
) -> list[UiDetection]:
    """Unified in-hub YOLO pool: pending-first, then ``debug_layers`` fallback.

    Callers (unique-box skip, EFP pool, multi-box OCR) must use this so counting
    and finish decisions see the same set. Pending is OCR-capable; debug is
    geometry-only — force a real OCR finish when multi-box and pending is empty.
    """
    matched: list[UiDetection] = []
    seen: set[tuple[int, int, int, int]] = set()
    for class_id in class_ids:
        in_box = _pending_yolo_boxes_inside_uia(hub, pendings, int(class_id))
        if not in_box:
            in_box = _debug_yolo_boxes_inside_uia(
                hub, vision_timing, int(class_id)
            )
        for det in in_box:
            key = (
                int(det.bbox[0]),
                int(det.bbox[1]),
                int(det.bbox[2]),
                int(det.bbox[3]),
            )
            if key in seen:
                continue
            seen.add(key)
            matched.append(det)
    return matched


def _subtarget_should_force_ocr_finish(
    *,
    pending_count: int,
    in_hub_count: int,
    require_ocr_single_box: bool = False,
) -> bool:
    """True when in-hub boxes need OCR but deferred pending is missing."""
    min_boxes = 1 if require_ocr_single_box else 2
    return int(in_hub_count) >= min_boxes and int(pending_count) == 0


def _subtarget_must_ocr_before_efp_fallback(
    *,
    preferred_cls: int | None,
    unique_box: UiDetection | None,
    efp_fallback: UiDetection | None,
    pending_count: int,
    in_hub_count: int,
    ocr_already_finished: bool,
) -> bool:
    """True when twin OCR must run before committing an EFP ocr_miss fallback."""
    if ocr_already_finished:
        return False
    if unique_box is not None:
        return False
    if preferred_cls is None:
        return False
    if efp_fallback is None and int(in_hub_count) < 1:
        return False
    # Need labels whenever unique-box is impossible and we still have geometry
    # (or an EFP fallback that would otherwise win unlabeled).
    if int(pending_count) > 0:
        return False  # caller finishes deferred pendings instead
    return int(in_hub_count) >= 1 or efp_fallback is not None


def _unique_yolo_box_inside_uia(
    uia_det: UiDetection,
    pendings: list[_MouseOcrPending],
    vision_timing: dict[str, Any],
    class_id: int,
) -> UiDetection | None:
    """Return the sole in-box YOLO box of ``class_id``, or ``None``.

    Uses the unified in-hub pool (pending-first, ``debug_layers`` fallback).
    """
    in_box = _subtarget_yolo_boxes_in_hub(
        uia_det, pendings, vision_timing, frozenset({int(class_id)})
    )
    if len(in_box) == 1:
        return in_box[0]
    return None


def _yolo_boxes_inside_uia_for_classes(
    uia_det: UiDetection,
    pendings: list[_MouseOcrPending],
    vision_timing: dict[str, Any],
    class_ids: frozenset[int] | set[int],
) -> list[UiDetection]:
    """All unlabeled in-pane YOLO boxes for ``class_ids`` (unified pool)."""
    return _subtarget_yolo_boxes_in_hub(
        uia_det, pendings, vision_timing, class_ids
    )


def _extract_deferred_ocr_pendings(
    vision_timing: dict[str, Any],
) -> list[_MouseOcrPending]:
    """Pop deferred OCR pending list from a subtarget vision timing dict."""
    pending_raw = vision_timing.pop("_ocr_pending", None)
    if not (isinstance(pending_raw, list) and pending_raw):
        pending_raw = vision_timing.pop("ocr_pending", None)
    if isinstance(pending_raw, list) and pending_raw:
        return list(pending_raw)
    return []


def _detections_from_uia_prefetched(
    uia_prefetched: tuple[
        list[tuple[int, int, int, int]] | None,
        list[tuple[int, int, int, int]] | None,
        list[tuple[tuple[int, int, int, int], str]],
    ]
    | None,
) -> list[UiDetection]:
    """Text, input, and scrollbar candidates from a snapshot. URL names are omitted."""
    if uia_prefetched is None:
        return []
    from src.recorder.uia_probe import (
        coerce_uia_input_xywh,
        is_usable_uia_landmark_label,
        unpack_uia_labeled,
    )

    inputs, scrollbars, labeled = uia_prefetched
    detections: list[UiDetection] = []
    for item in labeled or []:
        box, label, control_type = unpack_uia_labeled(item)
        text = str(label or "").strip()
        if not is_usable_uia_landmark_label(text):
            continue
        detections.append(
            _detection_from_bbox(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                YOLO_CLASS_TEXT,
                text=text,
                source="uia",
                uia_control_type=control_type or None,
            )
        )
    for item in inputs or []:
        box, label = coerce_uia_input_xywh(item)
        if box[2] <= 0 or box[3] <= 0:
            continue
        text = str(label or "").strip() or None
        if text is not None and not is_usable_uia_landmark_label(text):
            text = None
        detections.append(
            _detection_from_bbox(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                YOLO_CLASS_INPUT,
                text=text,
                source="uia",
            )
        )
    for box in scrollbars or []:
        detections.append(
            _detection_from_bbox(
                (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                YOLO_CLASS_SCROLLBAR,
                source="uia",
            )
        )
    return detections


def _labeled_text_boxes(
    detections: list[UiDetection],
    *,
    source: str,
) -> list[tuple[tuple[int, int, int, int], str] | tuple[tuple[int, int, int, int], str, str]]:
    """Screen xywh and text for OCR or UIA text detections.

    UIA rows also carry ``uia_control_type`` when present so replay repair can
    rebuild hub suffixes (``按鈕``, ``清單項目``, …).
    """
    boxes: list[
        tuple[tuple[int, int, int, int], str]
        | tuple[tuple[int, int, int, int], str, str]
    ] = []
    for det in detections:
        text = str(det.text or "").strip()
        if not text or det.class_name != "text":
            continue
        det_source = str(det.source or "")
        if source == "uia" and det_source != "uia":
            continue
        if source == "ocr" and det_source == "uia":
            continue
        control_type = str(det.uia_control_type or "").strip()
        if source == "uia" and control_type:
            boxes.append((det.bbox, text, control_type))
        else:
            boxes.append((det.bbox, text))
    return boxes


def _labeled_ocr_confirm_boxes(
    detections: list[UiDetection],
) -> list[tuple[tuple[int, int, int, int], str]]:
    """Labels for UIA replay repair presence checks (text, icons, input/scrollbar)."""
    boxes: list[tuple[tuple[int, int, int, int], str]] = []
    for det in detections:
        class_name = str(det.class_name or "").strip()
        if class_name in _CLASS_MATCH_LABELS:
            class_label = _ANCHOR_SUFFIX_BY_CLASS.get(class_name, "").strip()
            if class_label:
                boxes.append((det.bbox, class_label))
        if str(det.source or "") == "uia":
            continue
        text = str(det.text or "").strip()
        if class_name == "text" and text and not _text_is_pua_only(text):
            boxes.append((det.bbox, text))
        for icon in det.icons or []:
            chinese_id = str(icon.get("chinese_id") or "").strip()
            if chinese_id:
                boxes.append((det.bbox, chinese_id))
    return boxes


def _uia_scrollbar_boxes(
    detections: list[UiDetection],
) -> list[tuple[int, int, int, int]]:
    """Screen xywh for live UIA scrollbar detections used by replay repair."""
    boxes: list[tuple[int, int, int, int]] = []
    for det in detections:
        if str(det.class_name or "").strip() != "scrollbar":
            continue
        if str(det.source or "") != "uia":
            continue
        x, y, w, h = (int(v) for v in det.bbox[:4])
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes


def _uia_input_boxes(
    detections: list[UiDetection],
) -> list[tuple[int, int, int, int]]:
    """Screen xywh for live UIA input detections used by replay repair."""
    boxes: list[tuple[int, int, int, int]] = []
    for det in detections:
        if str(det.class_name or "").strip() != "input":
            continue
        if str(det.source or "") != "uia":
            continue
        x, y, w, h = (int(v) for v in det.bbox[:4])
        if w > 0 and h > 0:
            boxes.append((x, y, w, h))
    return boxes
