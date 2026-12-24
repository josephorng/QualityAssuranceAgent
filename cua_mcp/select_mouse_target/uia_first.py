"""UIA-first unique selection."""

from __future__ import annotations

from typing import Any

from cua_mcp.geometry import (
    point_in_rect_xywh,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _format_ui_candidates_text,
)
from src.common.nearby_side import (
    NearbyHint,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_INPUT,
    YOLO_CLASS_NAMES,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from cua_mcp.select_mouse_target.detections import (
    _detection_from_bbox,
)
from cua_mcp.select_mouse_target.similarity import (
    _detection_match_labels,
    _normalize_recorded_anchor_label,
    _normalize_similarity_label,
)
from cua_mcp.select_mouse_target.landmarks import (
    _hub_is_input_or_scrollbar,
)
from cua_mcp.select_mouse_target.landmark_geometry import (
    _resolve_with_landmark_geometry,
)
from cua_mcp.select_mouse_target.efp_identity import (
    _recorded_efp_present,
    _normalize_hub_source,
    _should_run_constellation_efp,
    _efp_name_value_matches,
    _parents_agree_at_point,
)
from cua_mcp.select_mouse_target.efp_scan import (
    _scan_efp_neighbors_for_name,
    _scan_container_empty_point,
)
from cua_mcp.select_mouse_target.geometry_verify import (
    _verify_geometry_candidates_with_efp,
    _FINDALL_EFP_POOL_K,
    _recorded_geometry_scale,
    _filter_yolo_for_near_synth_pool,
    _findall_pool_near_synth,
    _synth_detection_at_point,
)
from cua_mcp.select_mouse_target.uia_subtargets import (
    _preferred_yolo_class_for_near_synth,
)


def _filter_uia_anchor_by_name_then_value(
    detections: list[UiDetection],
    anchor: str,
    *,
    recorded_anchor: bool = False,
) -> list[UiDetection]:
    """Match UIA anchors by Name first; use Value only to break ties.

    Recording may store ``Name|Value`` while live FindAll often exposes Name
    alone (transient tree-item Values). Table cells share a column Name and
    need Value to pick the row. A unique Name hit whose live Value disagrees
    with the query Value is rejected (header vs cell guardrail). Unique Name
    with empty live Value still accepts a query that carries a Value.
    """
    from src.recorder.uia_probe import split_uia_name_value_label

    normalize = (
        _normalize_recorded_anchor_label
        if recorded_anchor
        else _normalize_similarity_label
    )
    query_n = normalize(anchor or "")
    if not query_n:
        return []
    name_q, value_q = split_uia_name_value_label(query_n)
    if not name_q:
        return []

    name_matches: list[tuple[UiDetection, str]] = []
    seen: set[int] = set()
    for det in detections:
        det_id = id(det)
        if det_id in seen:
            continue
        for label in _detection_match_labels(det):
            label_n = normalize(label)
            if not label_n:
                continue
            name_d, value_d = split_uia_name_value_label(label_n)
            if name_d == name_q:
                name_matches.append((det, value_d))
                seen.add(det_id)
                break

    if not name_matches:
        _log_info(
            "move_mouse uia name_then_value "
            f"name_matches=0 value_matches=0 name={name_q!r} value_q={value_q!r}"
        )
        return []

    def _values_agree(value_d: str, value_query: str) -> bool:
        """Exact Value match, or trailing AutomationId token agreement.

        Recorded EFP labels may be ``Name|Textbox|txt_Fax`` while FindAll
        composes ``Name|txt_Fax``. Empty live Value still accepts a query Value.
        """
        if not value_query:
            return True
        if not value_d:
            return True
        if value_d == value_query:
            return True
        from src.recorder.uia_probe import uia_value_matches

        if uia_value_matches(value_query, value_d):
            return True
        query_tail = value_query.split("|")[-1].strip()
        det_tail = value_d.split("|")[-1].strip()
        if query_tail and det_tail and query_tail == det_tail:
            return True
        if query_tail and (
            value_d == query_tail or value_d.endswith("|" + query_tail)
        ):
            return True
        return False

    if len(name_matches) == 1:
        det, value_d = name_matches[0]
        if value_q and value_d and not _values_agree(value_d, value_q):
            _log_info(
                "move_mouse uia name_then_value "
                f"name_matches=1 value_disagree name={name_q!r} "
                f"value_q={value_q!r} det_value={value_d!r}"
            )
            return []
        _log_info(
            "move_mouse uia name_then_value "
            f"name_matches=1 value_matches=1 name={name_q!r} "
            f"value_q={value_q!r} det_value={value_d!r}"
        )
        return [det]

    if not value_q:
        _log_info(
            "move_mouse uia name_then_value "
            f"name_matches={len(name_matches)} value_matches=0 "
            f"name={name_q!r} value_q='' (no tiebreak)"
        )
        return [det for det, _value_d in name_matches]

    value_matches = [
        det for det, value_d in name_matches if _values_agree(value_d, value_q)
    ]
    _log_info(
        "move_mouse uia name_then_value "
        f"name_matches={len(name_matches)} value_matches={len(value_matches)} "
        f"name={name_q!r} value_q={value_q!r}"
    )
    return value_matches


def _log_move_mouse_detections(label: str, detections: list[UiDetection]) -> None:
    """Dump candidate geometries for run.log debugging (empty → still note count)."""
    if not detections:
        _log_info(f"move_mouse {label}: (none)")
        return
    _log_info(
        f"move_mouse {label} ({len(detections)}):\n"
        + _format_ui_candidates_text(detections, include_geometry=True)
    )


def _uia_snapshot_class_counts(detections: list[UiDetection]) -> str:
    """Compact ``input=N text=M …`` summary for a UIA FindAll snapshot."""
    counts: dict[str, int] = {}
    for det in detections:
        key = str(det.class_name or "unknown")
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return "empty"
    return " ".join(f"{name}={counts[name]}" for name in sorted(counts))


def _try_uia_first_unique_select(
    detections: list[UiDetection],
    *,
    anchor: str,
    nearby_hints: list[NearbyHint],
    nearby_labels: list[str],
    nearby_phrases: list[str],
    filter_by_control_type: bool = False,
    control_type_token: str | None = None,
    recorded_anchor: bool = False,
    landmark_geometry: dict[str, Any] | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    recorded_efp_control_type: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    point_probe_fn: Any | None = None,
    parents_probe_fn: Any | None = None,
    data_item_lookup_fn: Any | None = None,
    efp_path_lookup_fn: Any | None = None,
) -> tuple[UiDetection | None, str]:
    """UIA-first commit for ``hub_source=uia_efp`` (ancestor-path format).

    Order:
    1. Unique ancestor-scoped Name lookup via ``efp_path_lookup_fn``
       (``find_uia_leaf_by_efp_path``) → ``efp_path_hit`` for non-container
       leaf hubs. Child-hosting containers skip this center-click.
    2. Constellation-EFP (geometry + live EFP verify) when
       :func:`_should_run_constellation_efp`; on hit, require
       ``parents_chains_agree`` with the recorded ancestor chain.
    3. Excel ``data_item`` Name lookup (thin special case).
    4. Soft miss → caller falls through to YOLO+OCR.

    ``nearby_*`` / ``filter_by_control_type`` / ``recorded_anchor`` remain for
    call-site compatibility; Name shortlist / FindAll recovery is gone.
    """
    del nearby_hints, nearby_labels, nearby_phrases
    del filter_by_control_type, recorded_anchor

    from src.recorder.uia_probe import (
        control_type_id_from_token,
        is_child_hosting_container_control_type,
        split_uia_name_value_label,
        uia_label_combine_name_value,
    )
    from src.recorder.uia_probe.parents import _normalize_parents_chain

    token = (control_type_token or "").strip().lower()
    container_hub = is_child_hosting_container_control_type(token)
    parents = _normalize_parents_chain(recorded_efp_parents)
    efp_identity = _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    run_uia_efp = (
        _normalize_hub_source(hub_source) == "uia_efp" or efp_identity
    )

    def _parents_agree_at(cx: int, cy: int) -> bool:
        return _parents_agree_at_point(
            int(cx),
            int(cy),
            parents,
            parents_probe_fn=parents_probe_fn,
            log_prefix="move_mouse uia_first",
        )

    def _commit_with_parents(
        det: UiDetection, reason: str
    ) -> tuple[UiDetection | None, str]:
        if _parents_agree_at(int(det.cx), int(det.cy)):
            return det, reason
        return None, "parents_chain_miss"

    def _data_item_target_name() -> str:
        name = str(recorded_efp_name or "").strip()
        if name:
            return name
        return str(split_uia_name_value_label(anchor)[0] or "").strip()

    def _try_data_item_name_lookup() -> tuple[UiDetection | None, str | None]:
        if token != "data_item" or data_item_lookup_fn is None:
            return None, None
        target_name = _data_item_target_name()
        if not target_name:
            return None, None
        target_value = str(recorded_efp_value or "").strip()
        try:
            hit = data_item_lookup_fn(target_name, target_value)
        except TypeError:
            try:
                hit = data_item_lookup_fn(target_name)
            except Exception as exc:
                _log_info(
                    "move_mouse uia_first data_item_name_lookup error "
                    f"name={target_name!r} value={target_value!r} err={exc!r}"
                )
                return None, None
        except Exception as exc:
            _log_info(
                "move_mouse uia_first data_item_name_lookup error "
                f"name={target_name!r} value={target_value!r} err={exc!r}"
            )
            return None, None
        if hit is None:
            _log_info(
                "move_mouse uia_first data_item_name_miss "
                f"name={target_name!r} value={target_value!r}"
            )
            return None, None
        bbox, live_name, live_value = hit
        if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
            return None, None
        try:
            sx, sy, sw, sh = (int(v) for v in bbox[:4])
        except (TypeError, ValueError):
            return None, None
        if sw <= 0 or sh <= 0:
            return None, None
        live_name_s = str(live_name or "").strip()
        live_value_s = str(live_value or "").strip()
        if not _efp_name_value_matches(
            live_name_s,
            live_value_s,
            target_name,
            target_value,
        ):
            _log_info(
                "move_mouse uia_first data_item_name_value_mismatch "
                f"name={target_name!r} value={target_value!r} "
                f"live_name={live_name_s!r} live_value={live_value_s!r}"
            )
            return None, None
        label = (
            uia_label_combine_name_value(live_name_s, live_value_s)
            or live_name_s
            or target_name
        )
        det = _detection_from_bbox(
            (sx, sy, sw, sh),
            YOLO_CLASS_TEXT,
            text=label,
            source="uia",
            uia_control_type="data_item",
        )
        if not _parents_agree_at(int(det.cx), int(det.cy)):
            return None, None
        _log_info(
            "move_mouse uia_first uia_data_item_name_hit "
            f"center=[{det.cx},{det.cy}] name={live_name_s!r} "
            f"value={live_value_s!r}"
        )
        return det, "uia_data_item_name_hit"

    def _efp_path_raw_hit() -> tuple[Any, str, str] | None:
        """Ancestor-scoped path lookup payload, or ``None``.

        Returns ``(hit_tuple, raw_name, raw_value)`` where ``hit_tuple[0]`` is
        the screen bbox xywh. Shared by center-click ``efp_path_hit`` and
        container empty-background bbox resolve (no center commit).
        """
        if efp_path_lookup_fn is None:
            return None
        raw_name = str(recorded_efp_name or "").strip()
        if not raw_name:
            raw_name = str(split_uia_name_value_label(anchor)[0] or "").strip()
        if not raw_name:
            return None
        raw_value = str(recorded_efp_value or "").strip()
        efp_ct_token = str(recorded_efp_control_type or "").strip().lower()
        type_id = control_type_id_from_token(efp_ct_token or token)
        lookup_parents = parents
        if token == "scrollbar" and parents:
            from src.recorder.uia_probe.parents import (
                _efp_parent_signature_is_scrollbar,
            )

            if _efp_parent_signature_is_scrollbar(parents[0]):
                # The recorded chain starts at the ScrollBar itself (the target).
                # As an ancestor scope it would make the descendant FindAll look
                # *inside* the ScrollBar and never find it, so scope by its
                # real ancestors only.
                lookup_parents = list(parents[1:])
        try:
            hit = efp_path_lookup_fn(raw_name, raw_value, type_id, lookup_parents)
        except TypeError:
            try:
                hit = efp_path_lookup_fn(raw_name, raw_value, type_id)
            except Exception as exc:
                _log_info(
                    "move_mouse uia_first efp_path_lookup error "
                    f"name={raw_name!r} value={raw_value!r} err={exc!r}"
                )
                return None
        except Exception as exc:
            _log_info(
                "move_mouse uia_first efp_path_lookup error "
                f"name={raw_name!r} value={raw_value!r} err={exc!r}"
            )
            return None
        if hit is None:
            _log_info(
                "move_mouse uia_first efp_path_miss "
                f"name={raw_name!r} value={raw_value!r} "
                f"parents={len(parents)}"
            )
            return None
        if not (
            isinstance(hit, tuple)
            and len(hit) >= 3
            and isinstance(hit[0], (list, tuple))
            and len(hit[0]) == 4
        ):
            return None
        return hit, raw_name, raw_value

    def _resolve_efp_path_bbox() -> tuple[int, int, int, int] | None:
        """Container bbox via efp_path — geometry only, no center click."""
        packed = _efp_path_raw_hit()
        if packed is None:
            return None
        hit, _raw_name, _raw_value = packed
        try:
            sx, sy, sw, sh = (int(v) for v in hit[0][:4])
        except (TypeError, ValueError):
            return None
        if sw <= 0 or sh <= 0:
            return None
        return (sx, sy, sw, sh)

    def _try_efp_path_lookup() -> tuple[UiDetection | None, str | None]:
        packed = _efp_path_raw_hit()
        if packed is None:
            return None, None
        hit, raw_name, _raw_value = packed
        try:
            sx, sy, sw, sh = (int(v) for v in hit[0][:4])
        except (TypeError, ValueError):
            return None, None
        if sw <= 0 or sh <= 0:
            return None, None
        live_name = str(hit[1] or "").strip()
        live_value = str(hit[2] or "").strip() if len(hit) > 2 else ""
        live_ct = (
            str(hit[3] or "").strip() if len(hit) > 3 else ""
        ) or None
        label = (
            uia_label_combine_name_value(live_name, live_value).strip()
            or live_name
            or raw_name
        )
        det = _detection_from_bbox(
            (sx, sy, sw, sh),
            YOLO_CLASS_SCROLLBAR if token == "scrollbar" else YOLO_CLASS_TEXT,
            text=label,
            source="uia_efp",
            uia_control_type=live_ct or token or None,
        )
        _log_info(
            "move_mouse uia_first efp_path_hit "
            f"center=[{det.cx},{det.cy}] name={live_name!r} "
            f"value={live_value!r} parents={len(parents)}"
        )
        return det, "efp_path_hit"

    if not run_uia_efp:
        if not detections:
            return None, "no_detections"
        return None, "no_efp_identity"

    # Inputs/scrollbars only — full UIA text dumps are too large for every step.
    _log_move_mouse_detections(
        "uia_first inputs",
        [
            det
            for det in detections
            if det.class_id in (YOLO_CLASS_INPUT, YOLO_CLASS_SCROLLBAR)
            or det.class_name in ("input", "scrollbar")
        ],
    )

    # Unique efp_path first for leaf hubs (exactly-one Name match under ancestor
    # scope). Skip center-click for child-hosting containers — those still need
    # constellation empty-background / YOLO twin, not a container center.
    path_attempted = False
    if not container_hub and efp_path_lookup_fn is not None:
        path_attempted = True
        path_det, path_reason = _try_efp_path_lookup()
        if path_det is not None and path_reason is not None:
            return path_det, path_reason

    constellation_ran = False
    if _should_run_constellation_efp(
        hub_source=hub_source,
        landmark_geometry=landmark_geometry,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        anchor=anchor,
    ):
        constellation_ran = True
        geom_hit = _resolve_with_landmark_geometry(
            detections,
            landmark_geometry,
            anchor=anchor,
            nearby_hints=[],
            synth_only=True,
        )
        if geom_hit is None:
            name_det, name_reason = _try_data_item_name_lookup()
            if name_det is not None and name_reason is not None:
                return name_det, name_reason
            _log_info(
                "move_mouse uia_first landmark_geom_unavailable; "
                "continue efp_path"
            )
            constellation_ran = False
        else:
            _geom_det, geom_point, _geom_method = geom_hit
            scale = _recorded_geometry_scale(landmark_geometry)
            preferred_yolo = _preferred_yolo_class_for_near_synth(
                anchor, control_type_token
            )
            pool_detections = _filter_yolo_for_near_synth_pool(
                detections, preferred_yolo_class=preferred_yolo
            )
            pool = _findall_pool_near_synth(
                pool_detections, geom_point, scale=scale, k=_FINDALL_EFP_POOL_K
            )
            yolo_class_note = ""
            if preferred_yolo is not None:
                yolo_class_note = (
                    " yolo_class="
                    f"{YOLO_CLASS_NAMES.get(preferred_yolo, preferred_yolo)!r}"
                )
            _log_info(
                "move_mouse uia_first constellation_near_synth "
                f"pool={len(pool)} k={_FINDALL_EFP_POOL_K} "
                f"synth=[{int(geom_point[0])},{int(geom_point[1])}] "
                f"scale={scale!r}{yolo_class_note}"
            )
            _log_move_mouse_detections("uia_first constellation_near_synth", pool)
            efp_det, efp_point, efp_reason = _verify_geometry_candidates_with_efp(
                pool,
                synth=geom_point,
                geom_det=None,
                recorded_name=str(recorded_efp_name or ""),
                recorded_value=str(recorded_efp_value or ""),
                point_probe_fn=point_probe_fn,
                prefer_synth_first=False,
                control_type_token=control_type_token,
                recorded_efp_parents=recorded_efp_parents,
                parents_probe_fn=parents_probe_fn,
            )
            if efp_reason == "hit" and efp_det is not None:
                committed, commit_reason = _commit_with_parents(
                    efp_det, "landmark_efp_hit"
                )
                if committed is not None:
                    _log_info(
                        "move_mouse uia_first landmark_efp_hit "
                        f"center=[{committed.cx},{committed.cy}] "
                        f"text={committed.text!r}"
                    )
                    return committed, commit_reason
            elif efp_reason == "synth_hit" and efp_point is not None:
                synth_det = _synth_detection_at_point(
                    efp_point, text=str(recorded_efp_name or "").strip() or None
                )
                committed, commit_reason = _commit_with_parents(
                    synth_det, "landmark_efp_synth_hit"
                )
                if committed is not None:
                    _log_info(
                        "move_mouse uia_first landmark_efp_synth_hit "
                        f"point=[{efp_point[0]},{efp_point[1]}]"
                    )
                    return committed, commit_reason
            if container_hub:
                # Synth sits on a child / non-hub: resolve container bbox via
                # efp_path (bbox only), scan for empty host background, then
                # soft-miss to YOLO twin — never center-click the container.
                path_bbox = _resolve_efp_path_bbox()
                empty_pt: tuple[int, int] | None = None
                if path_bbox is not None and point_in_rect_xywh(
                    int(geom_point[0]), int(geom_point[1]), path_bbox
                ):
                    empty_pt = _scan_container_empty_point(
                        geom_point,
                        path_bbox,
                        str(recorded_efp_name or ""),
                        str(recorded_efp_value or ""),
                        point_probe_fn=point_probe_fn,
                    )
                if empty_pt is not None:
                    empty_det = _synth_detection_at_point(
                        empty_pt,
                        text=str(recorded_efp_name or "").strip() or None,
                    )
                    committed, commit_reason = _commit_with_parents(
                        empty_det, "landmark_efp_synth_hit"
                    )
                    if committed is not None:
                        _log_info(
                            "move_mouse uia_first landmark_container_empty_synth "
                            f"point=[{empty_pt[0]},{empty_pt[1]}] "
                            f"container={list(path_bbox)!r}"
                        )
                        return committed, commit_reason
                _log_info(
                    "move_mouse uia_first landmark_efp_miss "
                    f"container_hub pool={len(pool)}; skip efp_path → YOLO twin"
                )
                return None, "landmark_efp_miss"
            if token == "data_item":
                name_det, name_reason = _try_data_item_name_lookup()
                if name_det is not None and name_reason is not None:
                    return name_det, name_reason
                neighbor = _scan_efp_neighbors_for_name(
                    geom_point,
                    str(recorded_efp_name or ""),
                    str(recorded_efp_value or ""),
                    point_probe_fn=point_probe_fn,
                )
                if neighbor is not None:
                    neighbor_det = _synth_detection_at_point(
                        neighbor,
                        text=str(recorded_efp_name or "").strip() or None,
                    )
                    committed, commit_reason = _commit_with_parents(
                        neighbor_det, "landmark_efp_neighbor_hit"
                    )
                    if committed is not None:
                        _log_info(
                            "move_mouse uia_first landmark_efp_neighbor_hit "
                            f"point=[{neighbor[0]},{neighbor[1]}]"
                        )
                        return committed, commit_reason
            hub_note = (
                "soft_input_hub "
                if _hub_is_input_or_scrollbar(
                    anchor=anchor,
                    control_type_token=control_type_token,
                )
                else ""
            )
            if path_attempted:
                _log_info(
                    "move_mouse uia_first landmark_efp_miss "
                    f"{hub_note}pool={len(pool)}; "
                    "efp_path already missed"
                )
            else:
                _log_info(
                    "move_mouse uia_first landmark_efp_miss "
                    f"{hub_note}pool={len(pool)}; continue efp_path"
                )

    if not constellation_ran and token == "data_item":
        name_det, name_reason = _try_data_item_name_lookup()
        if name_det is not None and name_reason is not None:
            return name_det, name_reason

    # Case C / non-container: efp_path center remains available when no
    # landmark geometry ran, or constellation soft-missed a leaf hub.
    # Skip when path-first already attempted (unique miss → constellation).
    if not path_attempted:
        path_det, path_reason = _try_efp_path_lookup()
        if path_det is not None and path_reason is not None:
            return path_det, path_reason

    if token == "data_item":
        name_det, name_reason = _try_data_item_name_lookup()
        if name_det is not None and name_reason is not None:
            return name_det, name_reason

    if constellation_ran:
        return None, "landmark_efp_miss"
    return None, "efp_path_miss"
