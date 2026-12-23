"""In-hub twins, toggle subtargets, and the EFP subtarget gate."""

from __future__ import annotations

import re
from typing import Any

from cua_mcp.geometry import (
    point_in_rect_xywh,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_TEXT,
)
from cua_mcp.select_mouse_target.detections import (
    _detection_from_bbox,
)
from cua_mcp.select_mouse_target.efp_scan import (
    _leaf_bbox_contains_point,
    _clamp_point_into_bbox_xywh,
)
from cua_mcp.select_mouse_target.uia_subtargets import (
    _yolo_subtargets_inside_uia,
)
from cua_mcp.select_mouse_target.capture_candidates import (
    _mouse_select_fields_from_ocr_fallback_instruction,
)


# Overshoot beyond the hub (px) that still counts as a near miss worth clamping
# to the edge; anything farther means the twin offset is unrelated to the hub.
_TWIN_CLAMP_MAX_OVERSHOOT_PX = 12


def _contain_twin_point_in_hub(
    x: int,
    y: int,
    bbox: tuple[int, int, int, int],
    *,
    max_overshoot: int = _TWIN_CLAMP_MAX_OVERSHOOT_PX,
) -> tuple[int, int, str]:
    """Pull a twin+offset point back into ``bbox``; returns ``(x, y, mode)``.

    Small overshoot is clamped to the nearest hub pixel (``mode="edge"``). A
    point far outside the hub is not a near miss, so the hub centre is used
    instead of an edge pixel (``mode="center"``).
    """
    bx, by, bw, bh = (int(v) for v in bbox)
    if bw <= 0 or bh <= 0:
        return int(x), int(y), "edge"
    over_x = max(bx - int(x), int(x) - (bx + bw - 1), 0)
    over_y = max(by - int(y), int(y) - (by + bh - 1), 0)
    if max(over_x, over_y) > max(0, int(max_overshoot)):
        return bx + bw // 2, by + bh // 2, "center"
    clamped_x, clamped_y = _clamp_point_into_bbox_xywh(x, y, bbox)
    return clamped_x, clamped_y, "edge"


# Twin methods where the click origin is the in-hub YOLO/OCR glyph (not synth).
_TWIN_GLYPH_SUBTARGET_METHODS = frozenset(
    {
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
        "uia_yolo_subtarget_already_in_state",
    }
)

# Toggle-state icon pairs: always classify in-hub boxes (bypass unique_box_skip_ocr)
# and cancel follow-up actions (e.g. click) when the exact opposite state is shown.
_TOGGLE_SUBTARGET_OPPOSITES: dict[str, str] = {
    "展開節點": "收合節點",
    "收合節點": "展開節點",
    "方框、矩形框線": "已勾選方框",
    "已勾選方框": "方框、矩形框線",
}


def _toggle_subtarget_icon_id(anchor: str) -> str | None:
    """Return the bare icon ID when ``anchor`` names a toggle-state icon."""
    raw = (anchor or "").strip()
    if not raw:
        return None
    m = re.search(r"「([^」]+)」", raw)
    icon_id = (m.group(1) if m else raw).strip()
    return icon_id if icon_id in _TOGGLE_SUBTARGET_OPPOSITES else None


def _toggle_subtarget_opposite_icon_id(anchor: str) -> str | None:
    """Return the exact opposite icon ID when ``anchor`` names a toggle icon."""
    icon_id = _toggle_subtarget_icon_id(anchor)
    return _TOGGLE_SUBTARGET_OPPOSITES.get(icon_id) if icon_id else None


def _in_hub_exact_icon_matches(
    hub: UiDetection,
    detections: list[UiDetection],
    icon_id: str,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
) -> list[UiDetection]:
    """In-hub vision detections whose icon ``chinese_id`` equals ``icon_id`` exactly.

    Exact ``chinese_id`` equality is used on purpose: the fuzzy label matcher
    scores ``收合節點`` vs ``展開節點`` near the 0.5 threshold (shared ``節點``),
    so it cannot tell the two toggle states apart.
    """
    target_id = (icon_id or "").strip()
    if not target_id:
        return []
    hub_box = tuple(int(v) for v in hub.bbox)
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
        if not point_in_rect_xywh(det.cx, det.cy, hub_box):
            continue
        icons = det.icons or []
        if any(
            isinstance(ic, dict)
            and str(ic.get("chinese_id") or "").strip() == target_id
            for ic in icons
        ):
            matched.append(det)
    return matched


def _in_hub_opposite_toggle_icon(
    hub: UiDetection,
    detections: list[UiDetection],
    opposite_icon_id: str,
    *,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
) -> UiDetection | None:
    """Unique in-hub exact match for ``opposite_icon_id``, else ``None``."""
    matched = _in_hub_exact_icon_matches(
        hub,
        detections,
        opposite_icon_id,
        ocr_class_ids=ocr_class_ids,
    )
    return matched[0] if len(matched) == 1 else None


def _twin_offsets_from_ocr_fallback(
    ocr_fallback: Any | None,
) -> tuple[int, int]:
    """Parse twin-relative ``offset_dx/dy`` from ``yolo_ocr_fallback.instruction``."""
    if ocr_fallback is None:
        return 0, 0
    instruction = str(getattr(ocr_fallback, "instruction", "") or "").strip()
    if not instruction:
        return 0, 0
    nearby = getattr(ocr_fallback, "nearby_objects", None)
    fields = _mouse_select_fields_from_ocr_fallback_instruction(
        instruction,
        list(nearby) if nearby else None,
    )
    return int(fields["offset_dx"]), int(fields["offset_dy"])


def _adopt_twin_glyph_offsets(
    *,
    method: str,
    ocr_fallback: Any | None,
) -> tuple[int, int, bool] | None:
    """Return ``(dx, dy, from_twin)`` when ``method`` is a glyph twin commit.

    Synth / EFP-pool commits are left unchanged by the caller.
    """
    if str(method or "") not in _TWIN_GLYPH_SUBTARGET_METHODS:
        return None
    dx, dy = _twin_offsets_from_ocr_fallback(ocr_fallback)
    return int(dx), int(dy), True


_EFP_SUBTARGET_GATE_PAD_PX = 12
# YOLO crop around the UIA hub for in-pane twins (expand icon, etc.). Larger
# than the select gate so left/right chrome glyphs still land in-frame without
# running Stage-1 on the whole maximized client area.
_EFP_SUBTARGET_YOLO_CROP_PAD_PX = 48


def _twin_anchor_fits_hub(
    offset_dx: int,
    offset_dy: int,
    hub_bbox: tuple[int, int, int, int] | None,
    *,
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> bool:
    """True when a twin anchor with this offset can lie inside ``hub_bbox``.

    The recorded click was inside the UIA hub, so an anchor that is also inside
    the hub is at most ``hub_w`` / ``hub_h`` away from the click. A larger
    offset means the anchor is a landmark outside the hub (for example
    ``「LINE」文字右方317個像素`` on a 114x111 tile) and the in-hub subtarget
    path must not treat any box in the hub as that anchor.
    """
    if hub_bbox is None:
        return True
    _bx, _by, bw, bh = (int(v) for v in hub_bbox)
    if bw <= 0 or bh <= 0:
        return True
    p = max(0, int(pad))
    return abs(int(offset_dx)) <= bw + p and abs(int(offset_dy)) <= bh + p


def _select_in_hub_twin(
    ocr_fallback: Any | None,
    hub_bbox: tuple[int, int, int, int] | None,
) -> tuple[Any | None, str]:
    """Pick the twin the in-hub subtarget path may use for a matched UIA hub.

    Returns ``(twin_or_None, reason)``. ``None`` means skip the in-hub twin and
    keep the normal UIA hit. Recordings that carry an ``in_hub_twin`` use only
    that twin; recordings made after in-hub twins existed but without one have
    no usable in-hub anchor. Legacy recordings reuse the whole-screen fallback
    but only when its anchor offset can fit inside the hub.
    """
    if ocr_fallback is None:
        return None, "no_fallback"
    in_hub = getattr(ocr_fallback, "in_hub", None)
    if in_hub is not None:
        candidate: Any = in_hub
        source = "in_hub_twin"
    elif bool(getattr(ocr_fallback, "in_hub_checked", False)):
        return None, "recording has no in-hub twin"
    else:
        candidate = ocr_fallback
        source = "legacy_fallback"
    dx, dy = _twin_offsets_from_ocr_fallback(candidate)
    if not _twin_anchor_fits_hub(dx, dy, hub_bbox):
        return None, (
            f"twin anchor outside hub: offset=({dx},{dy}) "
            f"hub={list(hub_bbox) if hub_bbox is not None else None!r}"
        )
    return candidate, source


def _pad_bbox_xywh(
    bbox: tuple[int, int, int, int],
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> tuple[int, int, int, int]:
    """Expand ``(x, y, w, h)`` by ``pad`` on each side (clamped pad >= 0)."""
    x, y, w, h = (int(v) for v in bbox)
    p = max(0, int(pad))
    return (x - p, y - p, w + 2 * p, h + 2 * p)


def _subtarget_yolo_roi_screen_xyxy(
    hub: UiDetection,
    *,
    pad: int = _EFP_SUBTARGET_YOLO_CROP_PAD_PX,
) -> tuple[int, int, int, int] | None:
    """Screen ``(left, top, right, bottom)`` hub OCR gate for subtarget twins.

    Passed as ``yolo_roi_screen`` so OCR/admission stay hub-scoped. Stage-1 YOLO
    uses the live window crop (or full-frame), not this tight rectangle.
    """
    try:
        hx, hy, hw, hh = (int(v) for v in hub.bbox)
    except (TypeError, ValueError):
        return None
    if hw <= 0 or hh <= 0:
        return None
    x, y, w, h = _pad_bbox_xywh((hx, hy, hw, hh), pad)
    return (x, y, x + w, y + h)


def _intersect_bbox_xywh(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """Return ``(x, y, w, h)`` intersection of two boxes, or ``None`` if empty."""
    ax, ay, aw, ah = (int(v) for v in a)
    bx, by, bw, bh = (int(v) for v in b)
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return None
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    return (x1, y1, w, h)


def _subtarget_hub_for_efp_gate(
    *,
    leaf_bbox: tuple[int, int, int, int] | None,
    uia_hub: UiDetection,
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> UiDetection:
    """Synthetic hub bbox: padded live EFP leaf, else padded UIA-first hub."""
    if leaf_bbox is not None:
        lx, ly, lw, lh = (int(v) for v in leaf_bbox)
        if lw > 0 and lh > 0:
            return _detection_from_bbox(
                _pad_bbox_xywh((lx, ly, lw, lh), pad),
                YOLO_CLASS_TEXT,
                source="uia",
            )
    hx, hy, hw, hh = (int(v) for v in uia_hub.bbox)
    return _detection_from_bbox(
        _pad_bbox_xywh((hx, hy, hw, hh), pad),
        YOLO_CLASS_TEXT,
        source="uia",
    )


def _findall_efp_intersect_gate(
    *,
    leaf_bbox: tuple[int, int, int, int] | None,
    uia_hub: UiDetection,
    efp_fallback: UiDetection | None,
    pad: int = _EFP_SUBTARGET_GATE_PAD_PX,
) -> tuple[UiDetection | None, UiDetection | None]:
    """FindAll∩EFP leaf gate; clear fallback when outside intersection.

    Returns ``(gate_or_None, efp_fallback_or_None)``. Empty intersection means
    no EFP gate and no pane fallback — caller OCRs inside the FindAll hub.
    Optional ``pad`` expands only the intersection result (YOLO margin).
    """
    if leaf_bbox is None:
        return None, None
    inter = _intersect_bbox_xywh(tuple(int(v) for v in uia_hub.bbox), leaf_bbox)
    if inter is None:
        return None, None
    gate = _detection_from_bbox(
        _pad_bbox_xywh(inter, pad),
        YOLO_CLASS_TEXT,
        source="uia",
    )
    kept_fallback = efp_fallback
    if kept_fallback is not None and not _leaf_bbox_contains_point(
        gate.bbox, int(kept_fallback.cx), int(kept_fallback.cy)
    ):
        kept_fallback = None
    return gate, kept_fallback


def _choose_uia_yolo_subtarget_in_hub(
    *,
    hub: UiDetection,
    labeled_detections: list[UiDetection],
    anchor: str,
    preferred_cls: int | None,
    efp_fallback: UiDetection | None,
    unique_unlabeled: UiDetection | None = None,
    ocr_class_ids: frozenset[int] | set[int] | None = None,
) -> tuple[UiDetection | None, str]:
    """Pick twin subtarget inside ``hub``; fall back to EFP pool det when needed.

    Returns ``(detection_or_None, selection_method)``. ``unique_unlabeled`` is the
    sole preferred-class YOLO box inside the hub (OCR still deferred); when set,
    OCR matching is skipped. When OCR/unique is not unique and ``efp_fallback``
    is set, keep today's Name/Value pool pick.
    """
    if unique_unlabeled is not None:
        return unique_unlabeled, "uia_yolo_subtarget"
    if preferred_cls is not None:
        subtarget_classes: frozenset[int] | set[int] | None = frozenset(
            {preferred_cls}
        )
    else:
        subtarget_classes = ocr_class_ids
    subtargets = _yolo_subtargets_inside_uia(
        hub,
        labeled_detections,
        anchor,
        ocr_class_ids=subtarget_classes,
    )
    if len(subtargets) == 1:
        method = (
            "uia_yolo_subtarget_efp_ocr"
            if efp_fallback is not None
            else "uia_yolo_subtarget"
        )
        return subtargets[0], method
    if efp_fallback is not None:
        return efp_fallback, "uia_yolo_subtarget_efp"
    return None, "uia_yolo_subtarget"


def _prefer_pool_over_efp_leaf(
    pool_det: UiDetection | None,
    leaf_bbox: tuple[int, int, int, int] | None,
) -> bool:
    """Keep a visual glyph pool box instead of snapping to the EFP leaf.

    Name/Value EFP on a tree-row chrome icon (``展開節點`` etc.) still reports
    the row leaf; snapping would click the label instead of the glyph. Prefer
    the pool det when it is an ELEMENT/icon whose center sits inside the leaf.
    Coarse TEXT/INPUT/DataItem hubs keep leaf snap.
    """
    if pool_det is None or leaf_bbox is None:
        return False
    is_element = (
        int(pool_det.class_id) == YOLO_CLASS_ELEMENT
        or str(pool_det.class_name or "").strip().lower() == "element"
    )
    has_icons = bool(pool_det.icons)
    if not is_element and not has_icons:
        return False
    return _leaf_bbox_contains_point(leaf_bbox, int(pool_det.cx), int(pool_det.cy))
