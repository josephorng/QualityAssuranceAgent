"""ElementFromPoint peer detections and EFP/focus label checks."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import point_in_rect_xywh
from cua_mcp.select_mouse_target.detections import _detection_from_bbox
from cua_mcp.select_mouse_target.landmarks import _detections_same_place
from cua_mcp.select_ui_element import UiDetection
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.recorder.vision_context.detections import (
    _bbox_area,
    _detection_source,
    _is_uia_family_source,
    _visible_text,
    _is_usable_uia_text_detection,
    _parse_screen_bbox_xywh,
)
from src.recorder.vision_context.scrollbar_press import (
    _forced_scrollbar_covers_release,
)


def _bboxes_overlap_xywh(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> bool:
    ax, ay, aw, ah = (int(v) for v in a[:4])
    bx, by, bw, bh = (int(v) for v in b[:4])
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return False
    return not (
        ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay
    )


def _efp_name_overlapping_input(
    existing: list[UiDetection],
    *,
    local_bbox: tuple[int, int, int, int],
    local_x: int,
    local_y: int,
) -> int | None:
    """Index of the tightest FindAll input covering the click / overlapping EFP."""
    best_i: int | None = None
    best_area: int | None = None
    for i, det in enumerate(existing):
        if str(det.class_name or "").strip() != "input":
            continue
        covers = point_in_rect_xywh(int(local_x), int(local_y), det.bbox)
        overlaps = _bboxes_overlap_xywh(local_bbox, det.bbox)
        if not covers and not overlaps:
            continue
        area = _bbox_area(det.bbox)
        if best_area is None or area < best_area:
            best_i = i
            best_area = area
    return best_i


# Half-size of a click-local synthetic peer when EFP/focused geometry is unusable.
_EFP_CLICK_LOCAL_PEER_HALF_PX = 8


def _efp_focused_labels_agree(
    efp_label: str,
    focused_element: dict[str, Any] | None,
) -> bool:
    """True when post-settle focused Name/Value soft-agrees with the EFP label."""
    if not isinstance(focused_element, dict):
        return False
    from src.recorder.uia_probe import (
        ocr_uia_labels_soft_agree,
        resolve_usable_uia_probe_label,
    )

    focused_label = resolve_usable_uia_probe_label(
        name=str(focused_element.get("name") or "").strip(),
        value=str(focused_element.get("value") or "").strip(),
    )
    if not focused_label:
        return False
    left = _visible_text(efp_label)
    right = _visible_text(focused_label)
    if not left or not right:
        return False
    if left.casefold() == right.casefold():
        return True
    return ocr_uia_labels_soft_agree(left, right)


def _efp_peer_local_bbox(
    element_from_point: dict[str, Any],
    *,
    monitor_offset: tuple[int, int],
    local_x: int,
    local_y: int,
    control_type: str | None,
    efp_label: str,
    focused_element: dict[str, Any] | None,
) -> tuple[tuple[int, int, int, int], str] | None:
    """Resolve a click-containing local xywh for an EFP peer.

    Preference: press EFP bbox → focused_element bbox (label agree) → click-local
    synthetic leaf (non-input only). Returns ``(local_bbox, source)``.
    """
    origin_x, origin_y = int(monitor_offset[0]), int(monitor_offset[1])
    efp_box = _parse_screen_bbox_xywh(element_from_point.get("bbox"))
    if efp_box is not None:
        sx, sy, sw, sh = efp_box
        local_bbox = (sx - origin_x, sy - origin_y, sw, sh)
        if point_in_rect_xywh(int(local_x), int(local_y), local_bbox):
            return local_bbox, "efp"

    if efp_label and _efp_focused_labels_agree(efp_label, focused_element):
        focused_box = _parse_screen_bbox_xywh(
            focused_element.get("bbox") if isinstance(focused_element, dict) else None
        )
        if focused_box is not None:
            fx, fy, fw, fh = focused_box
            focused_local = (fx - origin_x, fy - origin_y, fw, fh)
            if point_in_rect_xywh(int(local_x), int(local_y), focused_local):
                return focused_local, "focused_element"

    from src.recorder.uia_probe import is_input_host_control_type

    if is_input_host_control_type(control_type):
        return None
    half = int(_EFP_CLICK_LOCAL_PEER_HALF_PX)
    return (
        (int(local_x) - half, int(local_y) - half, half * 2, half * 2),
        "click_local",
    )


def _glyph_peer_icons(
    glyph: str,
    *,
    local_bbox: tuple[int, int, int, int],
    local_x: int,
    local_y: int,
    icon_detections: list[UiDetection] | None,
) -> list[dict[str, Any]]:
    """Icon metadata for an icon-glyph EFP peer.

    Tightest non-UIA icon detection overlapping the leaf (click-containing
    first); else the icon map's record for the glyph (the ``unknown_icon``
    entry when the icon font is not in the map).
    """
    best: UiDetection | None = None
    best_key: tuple[int, int] | None = None
    for det in icon_detections or []:
        if not det.icons or _is_uia_family_source(_detection_source(det)):
            continue
        if not _bboxes_overlap_xywh(local_bbox, det.bbox):
            continue
        covers = point_in_rect_xywh(int(local_x), int(local_y), det.bbox)
        key = (0 if covers else 1, _bbox_area(det.bbox))
        if best_key is None or key < best_key:
            best, best_key = det, key
    if best is not None:
        return [dict(icon) for icon in best.icons if isinstance(icon, dict)]
    from cua_mcp.icon_map import describe_text_icons

    return describe_text_icons(glyph)


def _efp_peer_detection_from_payload(
    element_from_point: dict[str, Any] | None,
    *,
    monitor_offset: tuple[int, int],
    local_x: int,
    local_y: int,
    existing: list[UiDetection],
    focused_element: dict[str, Any] | None = None,
    timing_out: dict[str, Any] | None = None,
    forced_scrollbar_bbox: tuple[int, int, int, int] | None = None,
    icon_detections: list[UiDetection] | None = None,
) -> UiDetection | None:
    """Build a FindAll-shaped UIA peer from stored press-time EFP.

    Control-type split matches FindAll channels:

    - ``input`` / ``combo_box`` → named input peer (or Name copied onto an
      overlapping FindAll Edit/ComboBox, returning ``None`` so a second
      same-box peer is not injected)
    - structural scrollbar part (leaf ``thumb``/``scrollbar`` or ScrollBar
      parent) or legacy WinForms Name ``Position`` → scrollbar peer using the
      parent ScrollBar ``bbox`` when recorded (skipped when a covering
      scrollbar is already in ``existing``; never injects a lone thumb leaf).
      Drag-release analysis may pass ``forced_scrollbar_bbox`` (press bar) so
      a cross-axis-snapped off-track drop still injects that bar; click/start
      leaves it ``None`` and keeps a strict inside-track gate.
    - tokens in ``UIA_CONTROL_TYPE_SUFFIX`` → labeled text peer
    - empty / legacy → text peer (contained/coextensive promotion may name Edit)

    When the press EFP bbox misses the click, prefer post-settle
    ``focused_element`` bounds (label must agree) or a small click-local
    synthetic leaf for non-input peers.

    Icon-glyph Names (``\\uf0f3``) keep the raw glyph as ``text`` for replay
    and borrow ``icons`` from the overlapping YOLO/OCR icon in
    ``icon_detections`` so the instruction reads 「通知鈴鐺」圖示.

    Returns ``None`` when bbox/label is missing or unusable, when a same-label
    labeled leaf already covers the click / overlaps the leaf, or when an
    overlapping FindAll input was named in place.

    Disagreeing FindAll covering leaves no longer block injection: FindAll and
    EFP stay combined in one pool, and typed primary precedence picks the hub
    (concrete FindAll button over cell EFP; usable ``data_item`` EFP over
    generic ``清單 row`` / tree_item hubs).
    """
    if not isinstance(element_from_point, dict):
        return None
    from src.recorder.uia_probe import (
        UIA_CONTROL_TYPE_SUFFIX,
        efp_payload_is_scrollbar_part,
        efp_scrollbar_parent_bbox_xywh,
        is_icon_glyph_uia_label,
        is_input_host_control_type,
        is_usable_efp_leaf_label,
        is_weak_efp_hub_label,
        is_winforms_scrollbar_thumb_efp_name,
        ocr_uia_labels_soft_agree,
        resolve_usable_uia_probe_label,
    )

    name = str(element_from_point.get("name") or "").strip()
    value = str(element_from_point.get("value") or "").strip()
    label = resolve_usable_uia_probe_label(name=name, value=value)
    control_type = str(element_from_point.get("control_type") or "").strip() or None
    if not control_type and isinstance(focused_element, dict):
        focused_type = str(focused_element.get("control_type") or "").strip()
        if focused_type:
            control_type = focused_type

    # Scrollbar structure (and legacy Name=Position) before landmark-label gate —
    # thumb Names like 位置 must not become labeled text hubs.
    is_scrollbar_peer = efp_payload_is_scrollbar_part(
        element_from_point
    ) or (
        is_winforms_scrollbar_thumb_efp_name(name) and control_type is None
    )
    if is_scrollbar_peer:
        origin_x, origin_y = int(monitor_offset[0]), int(monitor_offset[1])
        parent_box = efp_scrollbar_parent_bbox_xywh(element_from_point)
        local_parent: tuple[int, int, int, int] | None = None
        if parent_box is not None:
            sx, sy, sw, sh = parent_box
            local_parent = (sx - origin_x, sy - origin_y, sw, sh)
            if point_in_rect_xywh(int(local_x), int(local_y), local_parent):
                if isinstance(timing_out, dict):
                    timing_out["efp_peer_bbox_source"] = "scrollbar_parent"
                return _detection_from_bbox(
                    local_parent,
                    YOLO_CLASS_SCROLLBAR,
                    text=None,
                    source="uia_efp",
                )
        # The leaf itself is the ScrollBar (groove press): its bbox is the
        # track, so a missed YOLO/FindAll scrollbar cannot drop the step to
        # YOLO+OCR.
        if control_type == "scrollbar":
            from src.recorder.uia_probe import efp_payload_screen_bbox_xywh

            leaf_box = efp_payload_screen_bbox_xywh(element_from_point)
            if leaf_box is not None:
                local_leaf = (
                    int(leaf_box[0]) - origin_x,
                    int(leaf_box[1]) - origin_y,
                    int(leaf_box[2]),
                    int(leaf_box[3]),
                )
                if point_in_rect_xywh(int(local_x), int(local_y), local_leaf):
                    if isinstance(timing_out, dict):
                        timing_out["efp_peer_bbox_source"] = "scrollbar_leaf"
                    return _detection_from_bbox(
                        local_leaf,
                        YOLO_CLASS_SCROLLBAR,
                        text=None,
                        source="uia_efp",
                    )
        # No usable parent track: promote the tightest covering YOLO/FindAll
        # scrollbar so vision_path stays UIA (never invent a lone thumb track).
        covering: UiDetection | None = None
        covering_area: int | None = None
        for det in existing:
            if str(det.class_name or "").strip() != "scrollbar":
                continue
            if not point_in_rect_xywh(int(local_x), int(local_y), det.bbox):
                continue
            area = max(0, int(det.bbox[2])) * max(0, int(det.bbox[3]))
            if covering is None or covering_area is None or area < covering_area:
                covering = det
                covering_area = area
        if covering is not None:
            if isinstance(timing_out, dict):
                timing_out["efp_peer_bbox_source"] = "covering_scrollbar"
            return _detection_from_bbox(
                covering.bbox,
                YOLO_CLASS_SCROLLBAR,
                text=covering.text,
                icons=list(covering.icons) if covering.icons else None,
                source="uia_efp",
                uia_control_type=covering.uia_control_type,
            )
        # Drag release: press bar may still own a cross-axis-snapped drop.
        if forced_scrollbar_bbox is not None:
            forced = tuple(int(v) for v in forced_scrollbar_bbox[:4])
            if (
                len(forced) == 4
                and _forced_scrollbar_covers_release(
                    int(local_x), int(local_y), forced
                )
            ):
                inject = forced
                if local_parent is not None:
                    parent_det = _detection_from_bbox(
                        local_parent,
                        YOLO_CLASS_SCROLLBAR,
                        source="uia_efp",
                    )
                    forced_det = _detection_from_bbox(
                        forced,
                        YOLO_CLASS_SCROLLBAR,
                        source="uia_efp",
                    )
                    if _detections_same_place(parent_det, forced_det):
                        inject = local_parent
                if isinstance(timing_out, dict):
                    timing_out["efp_peer_bbox_source"] = "forced_press_scrollbar"
                return _detection_from_bbox(
                    inject,
                    YOLO_CLASS_SCROLLBAR,
                    text=None,
                    source="uia_efp",
                )
        # No parent track bbox and no covering scrollbar in ``existing``: do not
        # inject the thumb leaf as a track (wrong % / orientation).
        return None

    # Weak host generics (CoreInput) stay EFP-only; do not inject as FindAll peers.
    if (
        not label
        or not is_usable_efp_leaf_label(label)
        or is_weak_efp_hub_label(label)
    ):
        return None
    glyph_label = is_icon_glyph_uia_label(label)

    # Note FindAll covering-label disagree for debug; still inject so both
    # channels remain editable and typed precedence can choose the primary.
    covering_labels = [
        _visible_text(det.text)
        for det in existing
        if _is_usable_uia_text_detection(det)
        and point_in_rect_xywh(int(local_x), int(local_y), det.bbox)
    ]
    covering_labels = [text for text in covering_labels if text]
    if covering_labels and not any(
        text.casefold() == _visible_text(label).casefold()
        or ocr_uia_labels_soft_agree(text, label)
        for text in covering_labels
    ):
        if isinstance(timing_out, dict):
            timing_out["efp_findall_label_disagree"] = True

    resolved = _efp_peer_local_bbox(
        element_from_point,
        monitor_offset=monitor_offset,
        local_x=local_x,
        local_y=local_y,
        control_type=control_type,
        efp_label=label,
        focused_element=focused_element,
    )
    if resolved is None:
        return None
    local_bbox, bbox_source = resolved
    if isinstance(timing_out, dict):
        timing_out["efp_peer_bbox_source"] = bbox_source

    if is_input_host_control_type(control_type):
        # Prefer naming an existing FindAll Edit/ComboBox over a duplicate peer.
        hit_i = _efp_name_overlapping_input(
            existing,
            local_bbox=local_bbox,
            local_x=local_x,
            local_y=local_y,
        )
        if hit_i is not None:
            host = existing[hit_i]
            if _visible_text(host.text).casefold() != _visible_text(label).casefold():
                existing[hit_i] = _detection_from_bbox(
                    host.bbox,
                    YOLO_CLASS_INPUT,
                    text=label,
                    source=host.source or "uia",
                    uia_control_type=None,
                )
            return None
        return _detection_from_bbox(
            local_bbox,
            YOLO_CLASS_INPUT,
            text=label,
            source="uia_efp",
            uia_control_type=None,
        )

    label_n = _visible_text(label).casefold()
    for det in existing if label_n else []:
        if _visible_text(det.text).casefold() != label_n:
            continue
        if point_in_rect_xywh(int(local_x), int(local_y), det.bbox):
            return None
        if _bboxes_overlap_xywh(local_bbox, det.bbox):
            return None

    # Labeled leaves keep uia_control_type; unknown/legacy stay text for promote.
    peer_type = (
        control_type if control_type in UIA_CONTROL_TYPE_SUFFIX else None
    )
    icons: list[dict[str, Any]] | None = None
    if glyph_label:
        icons = _glyph_peer_icons(
            label,
            local_bbox=local_bbox,
            local_x=local_x,
            local_y=local_y,
            icon_detections=icon_detections,
        )
        if isinstance(timing_out, dict):
            timing_out["efp_peer_icon_glyph"] = True
    return _detection_from_bbox(
        local_bbox,
        YOLO_CLASS_TEXT,
        text=label,
        icons=icons,
        source="uia_efp",
        uia_control_type=peer_type,
    )
