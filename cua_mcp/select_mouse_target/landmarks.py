"""Nearby labels, live overlay fields, anchor prefilters, and EFP gate checks."""

from __future__ import annotations

import math
from typing import Any

from cua_mcp.geometry import (
    iou_xywh,
    point_in_rect_xywh,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _assign_exclusive_neighbors_to_anchors,
)
from src.common.nearby_side import (
    NearbyHint,
    anchor_satisfies_side,
    merge_nearby_hints,
    nearby_hints_to_labels,
    nearby_hints_to_phrases,
    normalize_nearby_hints,
)
from cua_mcp.select_mouse_target.detections import (
    DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD,
)
from cua_mcp.select_mouse_target.similarity import (
    _normalize_similarity_label,
    _detection_similarity_to_query,
    _MOUSE_FILTER_SIMILARITY_THRESHOLD,
)
from cua_mcp.select_mouse_target.efp_identity import (
    _recorded_efp_present,
    _probe_efp_leaf_at,
)


def _normalize_nearby_labels(labels: list[str] | None) -> list[str]:
    """Strip, drop empties, and dedupe nearby labels while preserving order."""
    return nearby_hints_to_labels(normalize_nearby_hints(labels))


def _merge_nearby_labels(*sources: list[str] | None) -> list[str]:
    """Merge nearby label lists; earlier sources win on duplicates."""
    return nearby_hints_to_phrases(merge_nearby_hints(*sources))


def _hint_covered_by_neighbors(
    anchor: UiDetection,
    neighbors: list[UiDetection],
    hint: NearbyHint,
    *,
    threshold: float,
    require_side: bool,
) -> bool:
    """True when some neighbor matches ``hint`` (label, optional side)."""
    for neigh in neighbors:
        if _detection_similarity_to_query(neigh, hint.label) < threshold:
            continue
        if require_side and hint.side is not None:
            if not anchor_satisfies_side(
                anchor.bbox,
                neigh.cx,
                neigh.cy,
                hint.side,
                landmark_bbox=neigh.bbox,
            ):
                continue
        return True
    return False


# Overlay landmark matching is stricter than mouse prefilter so 「100%」does not
# claim a bare 「10」detection (SequenceMatcher ≈ 0.67 at the 0.5 prefilter bar).
_LIVE_OVERLAY_LABEL_SIMILARITY = 0.9


def _overlay_label_similarity(det: UiDetection, query: str) -> float:
    """Similarity for HTML landmark binding; short labels require an exact fold."""
    query = (query or "").strip()
    if not query:
        return 0.0
    sim = _detection_similarity_to_query(det, query)
    if sim <= 0.0:
        return 0.0
    normalized = _normalize_similarity_label(query)
    # "10" must not bind via partial ratio to "100%" / "10o%" noise.
    if len(normalized) <= 3 and sim < 1.0:
        return 0.0
    return sim


def _live_html_overlay_fields(
    chosen: UiDetection,
    detections: list[UiDetection],
    nearby_matches: list[UiDetection],
    nearby_hints: list[NearbyHint] | None,
    *,
    threshold: float = _LIVE_OVERLAY_LABEL_SIMILARITY,
) -> dict[str, Any]:
    """Peer / landmark geometry for session HTML (screen xywh / LTRB).

    Landmarks include every nearby hint that matches a live detection by label.
    Directed ``side`` is stored for the arrow overlay; assignment prefers a
    side-compatible detection but still keeps the hint when only off-side hits
    exist. Detections are claimed exclusively so 「100%」cannot steal 「10」.
    """
    peer_bboxes: list[dict[str, int]] = []
    if chosen.class_name in ("input", "scrollbar"):
        for det in detections:
            if det.class_name != chosen.class_name:
                continue
            if det.bbox == chosen.bbox:
                continue
            x, y, w, h = det.bbox
            peer_bboxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})

    # Prefer filter nearby hits, then fall back to the full detection list so a
    # label OCR'd on screen still overlays even when side prefilter dropped it.
    landmark_pool: list[UiDetection] = []
    seen_ids: set[int] = set()
    for det in [*nearby_matches, *detections]:
        det_id = id(det)
        if det_id in seen_ids:
            continue
        seen_ids.add(det_id)
        landmark_pool.append(det)

    # (hint_index, det, sim, side_miss, short_x, short_y, dist_sq)
    # short_x/y prefer leftmost exact short labels (row-header 「10」over mid-grid OCR).
    candidates: list[
        tuple[int, UiDetection, float, int, int, int, float]
    ] = []
    hints = list(nearby_hints or [])
    for hi, hint in enumerate(hints):
        label = (hint.label or "").strip()
        if not label:
            continue
        normalized = _normalize_similarity_label(label)
        short_exact = len(normalized) <= 3
        for det in landmark_pool:
            sim = _overlay_label_similarity(det, label)
            if sim < threshold:
                continue
            side_miss = 0
            if hint.side is not None and not anchor_satisfies_side(
                chosen.bbox,
                det.cx,
                det.cy,
                hint.side,
                landmark_bbox=det.bbox,
            ):
                side_miss = 1
            dist = float((det.cx - chosen.cx) ** 2 + (det.cy - chosen.cy) ** 2)
            short_x = int(det.cx) if short_exact and sim >= 1.0 else 0
            short_y = int(det.cy) if short_exact and sim >= 1.0 else 0
            candidates.append((hi, det, sim, side_miss, short_x, short_y, dist))

    # Best label match; side-compatible; leftmost short exact; then closer.
    candidates.sort(key=lambda row: (-row[2], row[3], row[4], row[5], row[6], row[0]))
    claimed_dets: set[int] = set()
    chosen_for_hint: dict[int, UiDetection] = {}
    for hi, det, _sim, _side_miss, _sx, _sy, _dist in candidates:
        if hi in chosen_for_hint:
            continue
        det_id = id(det)
        if det_id in claimed_dets:
            continue
        claimed_dets.add(det_id)
        chosen_for_hint[hi] = det

    landmarks: list[dict[str, Any]] = []
    for hi, hint in enumerate(hints):
        label = (hint.label or "").strip()
        det = chosen_for_hint.get(hi)
        if not label or det is None:
            continue
        x, y, w, h = det.bbox
        landmarks.append(
            {
                "label": label,
                "side": hint.side.value if hint.side is not None else None,
                "rect": [int(x), int(y), int(x + w), int(y + h)],
            }
        )
    return {"peer_bboxes": peer_bboxes, "landmarks": landmarks}


def _prefilter_anchors_by_nearby(
    anchors: list[UiDetection],
    nearby_matches: list[UiDetection],
    nearby_labels: list[str] | list[NearbyHint] | None,
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """Narrow anchors using exclusive nearby-landmark assignment.

    Keep only the anchors with **maximal** hint coverage (label and optional
    side); full coverage of every hint is just the best possible case. Ranking by
    coverage matters when a hint is uncoverable — e.g. a landmark the OCR
    mislabelled, leaving a same-named distractor elsewhere on screen: without
    ranking, an anchor matching 1 of 3 hints survives alongside the one matching
    2 of 3.

    Directed sides are checked against **all** ``nearby_matches`` for each anchor
    (so exclusive distance assignment cannot hide the correct side); distance
    never disqualifies a landmark. Undirected labels still use exclusive
    assignment. If directed sides wipe every anchor, retry with label-only
    coverage. If none match, return ``anchors`` unchanged.
    """
    hints = normalize_nearby_hints(nearby_labels)
    if not anchors or not nearby_matches or not hints:
        return anchors

    assigned = _assign_exclusive_neighbors_to_anchors(anchors, nearby_matches)

    def _select(require_side: bool) -> list[UiDetection]:
        coverage: list[set[int]] = []
        for i, neighbors in enumerate(assigned):
            covered: set[int] = set()
            for li, hint in enumerate(hints):
                pool = (
                    nearby_matches
                    if (require_side and hint.side is not None)
                    else neighbors
                )
                if _hint_covered_by_neighbors(
                    anchors[i],
                    pool,
                    hint,
                    threshold=threshold,
                    require_side=require_side,
                ):
                    covered.add(li)
            coverage.append(covered)

        best = max((len(covered) for covered in coverage), default=0)
        if not best:
            return []
        return [
            anchors[i] for i, covered in enumerate(coverage) if len(covered) == best
        ]

    selected = _select(require_side=True)
    if selected:
        return selected

    if any(hint.side is not None for hint in hints):
        selected = _select(require_side=False)
        if selected:
            return selected

    return anchors


# Gaps within this many pixels of the minimum count as the same closest tier.
_LANDMARK_CLOSEST_GAP_TIE_PX = 1.0


def _box_edge_gap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> float:
    """Euclidean gap between the closest edges of two ``(x, y, w, h)`` boxes.

    Overlapping or touching boxes have gap 0.
    """
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    if ax2 < bx:
        dx = float(bx - ax2)
    elif bx2 < ax:
        dx = float(ax - bx2)
    else:
        dx = 0.0
    if ay2 < by:
        dy = float(by - ay2)
    elif by2 < ay:
        dy = float(ay - by2)
    else:
        dy = 0.0
    return math.hypot(dx, dy)


def _detections_same_place(a: UiDetection, b: UiDetection) -> bool:
    """True when ``a`` and ``b`` are the same on-screen control.

    Heavy overlap counts, as does either center lying inside the other box.
    """
    if iou_xywh(a.bbox, b.bbox) > DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD:
        return True
    if point_in_rect_xywh(a.cx, a.cy, b.bbox):
        return True
    return point_in_rect_xywh(b.cx, b.cy, a.bbox)


# Class words that exist only as a UIA control suffix after 「…」.
_UIA_ONLY_ANCHOR_SUFFIXES = (
    "清單項目",
    "功能表項目",
    "樹狀項目",
    "資料項目",
    "超連結",
)
# Named UIA controls are on-object labels. 按鈕 is included so 「X」按鈕 is
# text-like for fallback policy, while the older scan still finds bare 按鈕.
_UIA_LABELED_ANCHOR_SUFFIXES = frozenset(
    _UIA_ONLY_ANCHOR_SUFFIXES + ("按鈕",)
)


def _anchor_type_suffix(anchor: str) -> str | None:
    """Return the class suffix in ``anchor`` (圖示, 文字, …), if any.

    UIA-only words are taken from the text after the closing quote so a name
    that contains 清單項目 does not hide a trailing 文字. The older scan still
    prefers 輸入欄 inside 「…」文字所在的輸入欄.
    """
    text = anchor or ""
    close = text.find("」")
    if close >= 0:
        tail = text[close + 1 :]
        for suffix in _UIA_ONLY_ANCHOR_SUFFIXES:
            if tail.startswith(suffix):
                return suffix
    for suffix in ("圖示", "輸入欄", "滾動條", "按鈕", "文字", "未知", "元素"):
        if suffix in text:
            return suffix
    return None


# UIA-first reasons that already matched recorded EFP Name/Value (or data_item
# Name FindFirst). Subtarget soft-miss must not clear these into OCR twin.
_EFP_VERIFIED_UIA_FIRST_REASONS = frozenset(
    {
        "landmark_efp_hit",
        "landmark_efp_synth_hit",
        "landmark_efp_neighbor_hit",
        "uia_data_item_name_hit",
        "efp_path_hit",
    }
)


def _keep_uia_first_on_subtarget_efp_soft_miss(
    uia_first_reason: str,
    hub_source: str | None = None,
) -> bool:
    """True when subtarget EFP soft-miss should keep the UIA-first hub.

    EFP-verified constellation / data_item / ancestor-path hits stay.
    ``hub_source`` is accepted for call-site compatibility but ignored
    (findall hubs are no longer a soft-miss keep path).
    """
    del hub_source
    return str(uia_first_reason or "").strip() in _EFP_VERIFIED_UIA_FIRST_REASONS


def _hub_is_input_or_scrollbar(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
) -> bool:
    """True when the click hub is an 輸入欄 / 滾動條 (including named-input form).

    Used to skip ``uia_yolo_subtarget``: those hubs are the click target itself,
    not a container that needs an in-pane YOLO leaf.
    """
    token = (control_type_token or "").strip().lower()
    if token in ("input", "combo_box", "scrollbar"):
        return True
    for phrase in (anchor, instruction):
        suffix = _anchor_type_suffix(phrase or "")
        if suffix in ("輸入欄", "滾動條"):
            return True
    return False


def _efp_gate_required_for_hub(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
) -> bool:
    """True when recorded EFP must match live EFP before committing.

    Input/scrollbar hubs treat press-time Name/Value as a soft preference only
    (constellation / nearby already disambiguate textless fields). Labeled
    leaves (text, button, list_item, …) keep a hard Name/Value gate.
    """
    if not _recorded_efp_present(recorded_efp_name, recorded_efp_value):
        return False
    if _hub_is_input_or_scrollbar(
        instruction=instruction,
        anchor=anchor,
        control_type_token=control_type_token,
    ):
        return False
    return True


# Syncfusion/WinForms group hosts that steal chrome-icon clicks when used as
# recorded EFP Name (see efp_payload_opens_uia_hub / vision_context comments).
_GENERIC_CONTAINER_EFP_NAMES = frozenset(
    {
        "Scrolling Region",
        "Data Area",
    }
)


def _hub_is_icon_or_element(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
) -> bool:
    """True when the click hub is a painted ``圖示`` / ``元素`` glyph."""
    token = (control_type_token or "").strip().lower()
    if token in ("icon", "element"):
        return True
    for phrase in (anchor, instruction):
        suffix = _anchor_type_suffix(phrase or "")
        if suffix in ("圖示", "元素"):
            return True
    return False


def _soft_efp_miss_for_painted_icon(
    *,
    instruction: str = "",
    anchor: str = "",
    control_type_token: str | None = None,
    recorded_efp_name: str | None = None,
    anchor_matches: list[UiDetection],
) -> bool:
    """True when hard EFP should soft-continue for a unique painted icon.

    WinForms/Syncfusion often stamp generic container Names (``Scrolling
    Region`` / ``Data Area``) under chrome icons that have empty live EFP.
    A unique YOLO/OCR icon match must not hard-fail on that stale identity.
    """
    if not _hub_is_icon_or_element(
        instruction=instruction,
        anchor=anchor,
        control_type_token=control_type_token,
    ):
        return False
    if len(anchor_matches) != 1:
        return False
    rn = str(recorded_efp_name or "").strip()
    if rn not in _GENERIC_CONTAINER_EFP_NAMES:
        return False
    det = anchor_matches[0]
    live_name, live_value, _bbox = _probe_efp_leaf_at(int(det.cx), int(det.cy))
    return not str(live_name or "").strip() and not str(live_value or "").strip()


def _anchor_is_text(anchor: str) -> bool:
    """True when the anchor is an on-object named label (``…文字`` or a UIA type)."""
    suffix = _anchor_type_suffix(anchor)
    return suffix == "文字" or suffix in _UIA_LABELED_ANCHOR_SUFFIXES


def _is_relative_offset_position(instruction: str) -> bool:
    """True for empty-space clicks encoded with relative pixel offsets."""
    text = instruction or ""
    return "個像素" in text and "的位置" in text
