"""Pick and promote the click/scroll/drop primary candidate."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import intersection_area_xywh, iou_xywh
from cua_mcp.select_mouse_target.landmarks import _GENERIC_CONTAINER_EFP_NAMES
from cua_mcp.select_ui_element import UiDetection
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_TEXT,
)
from src.recorder.vision_context.detections import (
    _point_to_bbox_distance_sq,
    _bbox_area,
    _visible_text,
    _icons_include_control_chrome,
    _icons_are_decorative_only,
    _detection_source,
    _is_uia_family_source,
    _source_rank_for_label,
    _candidate_uia_click_primary_precedence,
    _hit_content_priority,
    _candidate_hit_content_priority,
    _bbox_center_inside,
    _point_inside_bbox,
    _drop_point_inside_candidate,
    _as_bbox_xywh,
    _candidate_dict_to_detection,
    _detection_to_dict,
)
from src.recorder.vision_context.nearby_hints import (
    _candidate_label_for_hint,
    _nearby_hint_tier,
    _tier0_cell_rank,
)
from src.recorder.vision_context.scrollbar_tracks import (
    _find_containing_scrollbar,
    _owning_scroll_viewport_region,
    _promote_scrollbar_in_candidates,
)


def _destination_target_at_point(
    all_detections: list[UiDetection],
    x: int,
    y: int,
) -> UiDetection | None:
    """Return the preferred text/element whose bbox contains the drop point.

    Uses the same content priority as click ranking (multi-char text,
    control-chrome icons, other text, other icons, then others), with smallest
    area as the final tie-breaker.
    """
    hits = [
        det
        for det in all_detections
        if det.class_id in (YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT)
        and _point_inside_bbox(x, y, det.bbox)
    ]
    if not hits:
        return None
    return min(
        hits,
        key=lambda det: (
            _hit_content_priority(det),
            _source_rank_for_label(_detection_source(det)),
            _bbox_area(det.bbox),
        ),
    )


# Text Name coextensive with an Input (e.g. Word document surface) → named input.
_COEXTENSIVE_TEXT_INPUT_IOU = 0.7
# UIA Name leaf mostly inside a field-sized Edit (WinForms TextBox) → named input.
# Caps Input/Text area so Explorer rows inside page-sized Documents stay text.
_CONTAINED_TEXT_INPUT_AREA_RATIO = 12.0
_CONTAINED_TEXT_IN_INPUT_FRAC = 0.85
# Explicit non-input UIA leaf types must not promote onto a containing Input.
_NON_INPUT_UIA_LEAF_TYPES = frozenset(
    {
        "button",
        "custom",
        "check_box",
        "hyperlink",
        "list_item",
        "menu_item",
        "radio_button",
        "tab_item",
        "text",
        "tree_item",
        "data_item",
        "split_button",
        "header",
        "header_item",
    }
)


def _candidate_usable_non_decorative_icon(candidate: dict[str, Any]) -> bool:
    """True when ``candidate`` has a labeled icon that is not decorative-only."""
    icons = candidate.get("icons")
    if not isinstance(icons, list) or not icons:
        return False
    has_label = False
    for icon in icons:
        if not isinstance(icon, dict):
            continue
        label = str(icon.get("chinese_id") or icon.get("id") or "").strip()
        if label:
            has_label = True
            break
    if not has_label:
        return False
    return not _icons_are_decorative_only(icons)


def _hits_include_uia_non_input_leaf(hits: list[dict[str, Any]]) -> bool:
    """True when hits include a UIA multi-char leaf that should own the click.

    Field Name leaves (``_uia_text_may_name_containing_input``) may share the
    Input hit set; nested chrome icons still win over those. Concrete non-input
    leaves (button, list_item, …) must not lose to hallucinated OCR icons.
    """
    for candidate in hits:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("class_name") or "").strip() != "text":
            continue
        if len(_visible_text(candidate.get("text"))) <= 1:
            continue
        source = str(candidate.get("source") or "").strip().lower()
        if not _is_uia_family_source(source):
            continue
        # Field Name leaves may share the Input hit set; nested chrome still wins.
        if _uia_text_may_name_containing_input(candidate):
            continue
        return True
    return False


def _hits_include_efp_input(hits: list[dict[str, Any]]) -> bool:
    """True when hits include the injected press-time EFP Input (``uia_efp``).

    Keys on ``source == "uia_efp"`` only (not ``vision_path`` or the wider UIA
    family) so prefetched ``uia`` inputs on the YOLO+OCR path keep today's
    nested-icon behavior.
    """
    for candidate in hits:
        if not isinstance(candidate, dict):
            continue
        if str(candidate.get("class_name") or "").strip() != "input":
            continue
        if str(candidate.get("source") or "").strip().lower() == "uia_efp":
            return True
    return False


def _prefer_nested_icon_over_containing_input(
    hits: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Prefer a smaller nested non-decorative icon over a containing Input.

    Runs before named-input promotion so chevron / show-password / taskbar glyph
    clicks are not absorbed into a named ``輸入欄`` hub. Input may carry
    Name/Value text; the cursor must still be on the icon (both are in ``hits``).

    Skips when a concrete UIA non-input leaf (e.g. EFP button) also contains the
    click so normal ranking can prefer that leaf over a hallucinated OCR icon.

    Skips when the click is inside an injected EFP Input (``source=uia_efp``):
    on the UIA path that EFP hub owns the click, so an OCR/YOLO icon nested in
    it must not become the primary. The icon stays the primary on the YOLO+OCR
    path and in the ``yolo_ocr_fallback`` twin, whose candidates never carry the
    EFP peer.

    Returns ``(icon, input)`` when a pair qualifies.
    """
    if _hits_include_uia_non_input_leaf(hits):
        return None
    if _hits_include_efp_input(hits):
        return None
    inputs = [
        c for c in hits if str(c.get("class_name") or "").strip() == "input"
    ]
    icons = [c for c in hits if _candidate_usable_non_decorative_icon(c)]
    if not inputs or not icons:
        return None

    best: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_key: tuple[int, int] | None = None
    for inp in inputs:
        ib = _as_bbox_xywh(inp.get("bbox"))
        if ib is None:
            continue
        input_area = _bbox_area(ib)
        if input_area <= 0:
            continue
        for icon in icons:
            ob = _as_bbox_xywh(icon.get("bbox"))
            if ob is None:
                continue
            icon_area = _bbox_area(ob)
            if icon_area <= 0 or icon_area >= input_area:
                continue
            if not _bbox_center_inside(ib, ob):
                continue
            key = (_candidate_hit_content_priority(icon), icon_area)
            if best_key is None or key < best_key:
                best = (icon, inp)
                best_key = key
    return best


#: Injected EFP text hubs larger than this multiple of a nested chrome icon's
#: area lose the containing-click primary to that icon (grid ``Scrolling
#: Region`` / ``Data Area`` vs checkbox).
_EFP_TEXT_OVER_CHROME_ICON_AREA_RATIO = 8


def _prefer_nested_chrome_icon_over_containing_efp_text(
    hits: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Prefer a small control-chrome icon over a huge valueless generic EFP text.

    Valueless Syncfusion ``group`` EFP (empty Value, generic host Name such as
    ``Data Area`` / ``Scrolling Region``) injects a giant text peer whose label
    is only that generic name; UIA precedence would then beat the OCR checkbox
    under the click. When a chrome icon's center sits inside that peer and the
    peer area is much larger, the icon owns the click.

    EFP leaves with a real Name|Value (e.g. tree ``工程部|2`` check_box) are not
    generic containers: they stay the primary and the chrome icon is resolved
    as a subtarget inside that hub instead.
    """
    efp_texts = [
        c
        for c in hits
        if isinstance(c, dict)
        and str(c.get("class_name") or "").strip() == "text"
        and str(c.get("source") or "").strip().lower() == "uia_efp"
        and _visible_text(c.get("text")) in _GENERIC_CONTAINER_EFP_NAMES
    ]
    chrome_icons = [
        c
        for c in hits
        if isinstance(c, dict) and _icons_include_control_chrome(c.get("icons"))
    ]
    if not efp_texts or not chrome_icons:
        return None

    best: dict[str, Any] | None = None
    best_area: int | None = None
    for text in efp_texts:
        tb = _as_bbox_xywh(text.get("bbox"))
        if tb is None:
            continue
        text_area = _bbox_area(tb)
        if text_area <= 0:
            continue
        for icon in chrome_icons:
            ib = _as_bbox_xywh(icon.get("bbox"))
            if ib is None:
                continue
            icon_area = _bbox_area(ib)
            if icon_area <= 0:
                continue
            if text_area < int(_EFP_TEXT_OVER_CHROME_ICON_AREA_RATIO) * icon_area:
                continue
            if not _bbox_center_inside(tb, ib):
                continue
            if best_area is None or icon_area < best_area:
                best = icon
                best_area = icon_area
    return best


def _prefer_coextensive_named_input(
    hits: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """When a multi-char Text and an Input nearly share a bbox, prefer the Input.

    Copies the Text label onto the Input so the hub is that named input.
    A UIA/EFP name is phrased ``「…」輸入欄``; OCR text inside the field stays
    ``「…」文字所在的輸入欄``. Small leaves inside a large Input (low IoU) are
    left alone so Explorer-style named rows stay ``「…」文字``.
    """
    texts: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for candidate in hits:
        class_name = str(candidate.get("class_name") or "").strip()
        if class_name == "text" and len(_visible_text(candidate.get("text"))) > 1:
            texts.append(candidate)
        elif class_name == "input":
            inputs.append(candidate)
    if not texts or not inputs:
        return None

    best_input: dict[str, Any] | None = None
    best_label = ""
    best_iou = 0.0
    for inp in inputs:
        ib = _as_bbox_xywh(inp.get("bbox"))
        if ib is None:
            continue
        for txt in texts:
            tb = _as_bbox_xywh(txt.get("bbox"))
            if tb is None:
                continue
            iou = iou_xywh(ib, tb)
            if iou < _COEXTENSIVE_TEXT_INPUT_IOU:
                continue
            label = _visible_text(txt.get("text"))
            if iou > best_iou and label:
                best_input = inp
                best_label = label
                best_iou = iou
    if best_input is None or not best_label:
        return None
    best_input["text"] = best_label
    return best_input


def _uia_text_may_name_containing_input(candidate: dict[str, Any]) -> bool:
    """True when a UIA Text leaf may donate its Name onto a containing Input."""
    if not _is_uia_family_source(str(candidate.get("source") or "").strip().lower()):
        return False
    if str(candidate.get("class_name") or "").strip() != "text":
        return False
    if len(_visible_text(candidate.get("text"))) <= 1:
        return False
    leaf_type = str(candidate.get("uia_control_type") or "").strip()
    # Empty (legacy EFP) or ``input``/``combo_box`` field hosts may promote.
    # Labeled non-input leaves (list_item, button, FindAll Text, …) stay text.
    if leaf_type in _NON_INPUT_UIA_LEAF_TYPES:
        return False
    return True


def _prefer_contained_named_input(
    hits: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """When a UIA Name Text sits mostly inside a field-sized Input, prefer Input.

    Covers WinForms TextBox cases where EFP Name bbox is slightly smaller than
    the FindAll Edit (IoU below :data:`_COEXTENSIVE_TEXT_INPUT_IOU`). Copies the
    Name onto the Input so the hub is ``「…」輸入欄``.
    """
    texts = [c for c in hits if _uia_text_may_name_containing_input(c)]
    inputs = [
        c for c in hits if str(c.get("class_name") or "").strip() == "input"
    ]
    if not texts or not inputs:
        return None

    best_input: dict[str, Any] | None = None
    best_label = ""
    best_score = -1.0
    for inp in inputs:
        ib = _as_bbox_xywh(inp.get("bbox"))
        if ib is None:
            continue
        input_area = float(_bbox_area(ib))
        if input_area <= 0:
            continue
        for txt in texts:
            tb = _as_bbox_xywh(txt.get("bbox"))
            if tb is None:
                continue
            text_area = float(_bbox_area(tb))
            if text_area <= 0:
                continue
            if input_area / text_area > _CONTAINED_TEXT_INPUT_AREA_RATIO:
                continue
            if not _bbox_center_inside(ib, tb):
                continue
            contained = intersection_area_xywh(ib, tb) / text_area
            if contained < _CONTAINED_TEXT_IN_INPUT_FRAC:
                continue
            label = _visible_text(txt.get("text"))
            if not label:
                continue
            # Prefer tighter field hosts, then higher containment.
            score = contained + (1.0 / (input_area / text_area))
            if score > best_score:
                best_input = inp
                best_label = label
                best_score = score
    if best_input is None or not best_label:
        return None
    best_input["text"] = best_label
    return best_input


def _candidate_containing_click(
    candidates: list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> dict[str, Any] | None:
    """Return the best candidate whose padded bbox contains the click, if any.

    Prefers multi-char text, then control-chrome icons, then other non-decorative
    icons, then other text, then decorative icons, then others; UIA before OCR;
    smallest area breaks ties. Includes inputs/scrollbars so an on-field click
    keeps that container as the primary anchor.

    Exceptions (in order):
    1. A smaller nested non-decorative icon inside a containing Input (Name/Value
       text allowed) → that icon. Promote keeps the Input as secondary.
    2. A multi-char Text nearly coextensive with a containing Input
       (document-surface Name), or a UIA Name leaf mostly inside a field-sized
       Edit → the Input with that Name copied on.
    """
    hits = [
        candidate
        for candidate in candidates
        if isinstance(candidate, dict)
        and _drop_point_inside_candidate(local_x, local_y, candidate)
    ]
    if not hits:
        return None

    nested_icon = _prefer_nested_icon_over_containing_input(hits)
    if nested_icon is not None:
        return nested_icon[0]

    # Chrome checkbox/chevron inside a huge valueless generic EFP text hub
    # (``Scrolling Region`` / ``Data Area``, empty Value) — prefer the icon.
    chrome_over_efp = _prefer_nested_chrome_icon_over_containing_efp_text(hits)
    if chrome_over_efp is not None:
        return chrome_over_efp

    named_input = _prefer_coextensive_named_input(hits)
    if named_input is not None:
        return named_input
    named_input = _prefer_contained_named_input(hits)
    if named_input is not None:
        return named_input

    def _hit_key(candidate: dict[str, Any]) -> tuple[int, int, int, int]:
        bbox = _as_bbox_xywh(candidate.get("bbox"))
        area = _bbox_area(bbox) if bbox is not None else 0
        return (
            _candidate_uia_click_primary_precedence(candidate),
            _candidate_hit_content_priority(candidate),
            _source_rank_for_label(
                str(candidate.get("source") or "").strip().lower() or None
            ),
            area,
        )

    return min(hits, key=_hit_key)


def _click_landmark_primary_rank_key(
    candidate: dict[str, Any],
    *,
    local_x: int,
    local_y: int,
    click_bbox: tuple[int, int, int, int],
) -> tuple[int, int, float, int] | None:
    """Sort key for landmark-style primary pick around the click point.

    Matches nearby-landmark preference: multi-char text first, then other
    labels, then icons; within Tier 0, prefer left/right/top/bottom cells
    relative to the click; then closer edge distance and smaller area.
    Returns ``None`` when the candidate has no meaningful hub label.
    """
    label = _candidate_label_for_hint(candidate)
    if not label:
        return None
    bbox = _as_bbox_xywh(candidate.get("bbox"))
    if bbox is None:
        return None
    tier = _nearby_hint_tier(candidate, label)
    cell_rank = (
        _tier0_cell_rank(candidate, primary_bbox=click_bbox) if tier == 0 else 0
    )
    dist_sq = _point_to_bbox_distance_sq(local_x, local_y, bbox)
    return tier, cell_rank, dist_sq, _bbox_area(bbox)


def select_click_primary_candidate(
    candidates: list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> dict[str, Any] | None:
    """Choose the click instruction primary using the click point as reference.

    1. If the click lies inside any candidate (with OCR hit padding), keep that
       containing target (content-priority + smallest area).
    2. Otherwise pick a single nearby-style landmark around the click point
       (multi-char text preferred, sides relative to the click).
    """
    if not candidates:
        return None
    containing = _candidate_containing_click(candidates, local_x, local_y)
    if containing is not None:
        return containing

    click_bbox = (local_x, local_y, 1, 1)
    best: dict[str, Any] | None = None
    best_key: tuple[int, int, float, int] | None = None
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        key = _click_landmark_primary_rank_key(
            candidate,
            local_x=local_x,
            local_y=local_y,
            click_bbox=click_bbox,
        )
        if key is None:
            continue
        if best_key is None or key < best_key:
            best = candidate
            best_key = key
    return best


def _containing_input_secondary_for_icon(
    candidates: list[dict[str, Any]],
    icon: dict[str, Any],
    local_x: int,
    local_y: int,
) -> dict[str, Any] | None:
    """Return the containing Input to keep as secondary after an icon primary."""
    ib = _as_bbox_xywh(icon.get("bbox"))
    if ib is None:
        return None
    icon_area = _bbox_area(ib)
    best: dict[str, Any] | None = None
    best_area: int | None = None
    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate is icon:
            continue
        if str(candidate.get("class_name") or "").strip() != "input":
            continue
        if not _drop_point_inside_candidate(local_x, local_y, candidate):
            continue
        ob = _as_bbox_xywh(candidate.get("bbox"))
        if ob is None:
            continue
        input_area = _bbox_area(ob)
        if input_area <= icon_area:
            continue
        if not _bbox_center_inside(ob, ib):
            continue
        if best_area is None or input_area < best_area:
            best = candidate
            best_area = input_area
    return best


def promote_click_primary_candidates(
    candidates: list[dict[str, Any]],
    local_x: int,
    local_y: int,
) -> list[dict[str, Any]]:
    """Return candidates with the click-anchor primary moved to index 0.

    Preserves relative order of the remaining entries. When no better primary
    is found, returns ``candidates`` unchanged (same object if already correct).

    When the primary is a nested non-decorative icon inside a containing Input,
    order becomes ``[icon, input, …rest]`` so repair can fall back to Input.
    """
    if not candidates:
        return candidates
    primary = select_click_primary_candidate(candidates, local_x, local_y)
    if primary is None:
        return candidates
    try:
        index = next(i for i, c in enumerate(candidates) if c is primary)
    except StopIteration:
        # Equality fallback when callers pass copies.
        primary_bbox = primary.get("bbox")
        index = next(
            (
                i
                for i, c in enumerate(candidates)
                if isinstance(c, dict) and c.get("bbox") == primary_bbox
            ),
            0,
        )

    secondary: dict[str, Any] | None = None
    if _candidate_usable_non_decorative_icon(primary):
        secondary = _containing_input_secondary_for_icon(
            candidates, primary, local_x, local_y
        )

    if secondary is not None:
        secondary_bbox = secondary.get("bbox")

        def _is_secondary(c: dict[str, Any]) -> bool:
            return c is secondary or (
                isinstance(c, dict) and c.get("bbox") == secondary_bbox
            )

        rest = [
            c
            for i, c in enumerate(candidates)
            if i != index and not (isinstance(c, dict) and _is_secondary(c))
        ]
        ordered = [candidates[index], secondary, *rest]
        if ordered == candidates:
            return candidates
        return ordered

    if index == 0:
        return candidates
    return [candidates[index], *candidates[:index], *candidates[index + 1 :]]


def ensure_click_primary_candidate(vision: dict[str, Any]) -> dict[str, Any]:
    """Reorder ``vision["candidates"]`` so the click-landmark primary is first.

    Mutates ``vision`` in place when a local cursor and candidates are present.
    """
    local = vision.get("local_cursor")
    candidates = vision.get("candidates")
    if not isinstance(local, (list, tuple)) or len(local) != 2:
        return vision
    if not isinstance(candidates, list) or not candidates:
        return vision
    promoted = promote_click_primary_candidates(
        candidates,
        int(local[0]),
        int(local[1]),
    )
    if promoted is not candidates:
        vision["candidates"] = promoted
    return vision


def ensure_scroll_primary_candidate(vision: dict[str, Any]) -> dict[str, Any]:
    """Promote the owning scrollbar for scroll steps and stash viewport hover.

    On-bar: promote the containing scrollbar (instruction stays
    ``在滾動條附近…``). Content-area with an owning bar: promote that bar and
    set ``scroll_hover_local`` to the viewport center so compile/replay aims
    at the pane, not a volatile leaf. No owning bar: leave nearest-leaf ranking.
    """
    local = vision.get("local_cursor")
    candidates = vision.get("candidates")
    if not isinstance(local, (list, tuple)) or len(local) != 2:
        return vision
    if not isinstance(candidates, list) or not candidates:
        return vision
    lx, ly = int(local[0]), int(local[1])
    vision.pop("scroll_hover_local", None)
    containing = _find_containing_scrollbar(candidates, lx, ly)
    if isinstance(containing, dict):
        vision["candidates"] = _promote_scrollbar_in_candidates(candidates, containing)
        return vision
    region = _owning_scroll_viewport_region(candidates, lx, ly)
    if region is None:
        return vision
    viewport_bbox, scrollbar = region
    vx, vy, vw, vh = viewport_bbox
    if vw <= 0 or vh <= 0:
        return vision
    vision["candidates"] = _promote_scrollbar_in_candidates(candidates, scrollbar)
    vision["scroll_hover_local"] = [int(vx + vw // 2), int(vy + vh // 2)]
    return vision


def _promote_click_primary_detections(
    detections: list[UiDetection],
    local_x: int,
    local_y: int,
) -> list[UiDetection]:
    """Reorder detections with the click-landmark primary first.

    Rebuilds from promoted candidate dicts so coextensive/contained Name copies
    survive frozen ``UiDetection``, and same-bbox Text+Input picks Input by
    class rather than the first bbox match.
    """
    if not detections:
        return detections
    as_dicts = [_detection_to_dict(det) for det in detections]
    promoted = promote_click_primary_candidates(as_dicts, local_x, local_y)
    rebuilt = [_candidate_dict_to_detection(c) for c in promoted]
    if len(rebuilt) != len(detections):
        return rebuilt
    unchanged = all(
        rebuilt[i].bbox == detections[i].bbox
        and rebuilt[i].class_name == detections[i].class_name
        and rebuilt[i].text == detections[i].text
        and rebuilt[i].uia_control_type == detections[i].uia_control_type
        for i in range(len(detections))
    )
    return detections if unchanged else rebuilt
