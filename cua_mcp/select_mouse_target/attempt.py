"""One find_mouse_point attempt."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np

from cua_mcp.instruction_offset import (
    hub_phrase_from_match_fields,
    parse_mouse_target_instruction,
    split_vision_mode,
)
from cua_mcp.scrollbar_arrows import point_from_scrollbar_percent
from cua_mcp.caption_buttons import (
    caption_button_cell_screen_rect,
    caption_role_from_instruction,
    resolve_caption_button_mouse_point,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _format_ui_candidates_text,
    _select_center_with_llm,
    _sort_detections_reading_order,
)
from src.common.nearby_side import (
    merge_nearby_hints,
    nearby_hints_to_labels,
    nearby_hints_to_phrases,
)
from cua_mcp.yolo_onnx import (
    DEFAULT_CONF_YOLOV26_END2END,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_TEXT,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)
from cua_mcp.select_mouse_target._shared import (
    EMPTY_IN_HUB_YOLO_MAX_EXTRA,
)
from cua_mcp.select_mouse_target.vision_plan import (
    _MouseVisionPlan,
    _mouse_vision_plan,
    _live_uia_scan_needed,
    _live_uia_scan_kwargs,
)
from cua_mcp.select_mouse_target.detections import (
    _detection_from_bbox,
)
from cua_mcp.select_mouse_target.timing import (
    _notify_replay_phase,
    _notify_replay_vision_path,
    _notify_replay_primary_targets,
    _fold_prior_vision_pass,
    _build_move_mouse_timing,
)
from cua_mcp.select_mouse_target.yolo_prefetch import (
    _yolo_prefetch_enabled,
    _live_window_yolo_crop,
    _YoloPrefetch,
    _subtarget_skip_flags,
    _yolo_prefetch_kwargs,
    _should_prefetch_yolo,
)
from cua_mcp.select_mouse_target.candidate_filter import (
    _filter_mouse_candidates,
    _admit_unknown_icon_peers,
    _merge_anchor_detections,
)
from cua_mcp.select_mouse_target.monitor_detect import (
    _resolve_char_target_point,
)
from cua_mcp.select_mouse_target.landmarks import (
    _live_html_overlay_fields,
    _prefilter_anchors_by_nearby,
    _keep_uia_first_on_subtarget_efp_soft_miss,
    _efp_gate_required_for_hub,
    _soft_efp_miss_for_painted_icon,
    _anchor_is_text,
    _is_relative_offset_position,
)
from cua_mcp.select_mouse_target.landmark_geometry import (
    _unique_target_from_landmarks,
    _resolve_with_landmark_geometry,
    _resolve_text_anchor_with_landmark_geometry,
    _synth_point_within_bounds,
    _landmark_geometry_synth_meta,
)
from cua_mcp.select_mouse_target.disambiguate import (
    _write_yolo_ocr_sidecars,
    _finish_deferred_ocr_pendings,
)
from cua_mcp.select_mouse_target.efp_identity import (
    _recorded_efp_present,
    _normalize_hub_source,
    _should_run_constellation_efp,
    _efp_identity_and_parents_agree_at,
    _recorded_efp_sidecar_present,
    _probe_efp_leaf_at,
)
from cua_mcp.select_mouse_target.efp_scan import (
    _index_or_append_detection,
    _leaf_bbox_contains_point,
)
from cua_mcp.select_mouse_target.twin import (
    _contain_twin_point_in_hub,
    _TWIN_GLYPH_SUBTARGET_METHODS,
    _toggle_subtarget_icon_id,
    _toggle_subtarget_opposite_icon_id,
    _in_hub_exact_icon_matches,
    _twin_offsets_from_ocr_fallback,
    _adopt_twin_glyph_offsets,
    _select_in_hub_twin,
    _subtarget_yolo_roi_screen_xyxy,
    _subtarget_hub_for_efp_gate,
    _choose_uia_yolo_subtarget_in_hub,
)
from cua_mcp.select_mouse_target.geometry_verify import (
    _offset_synth_lands_on_glyph,
    _verify_geometry_candidates_with_efp,
    _synth_detection_at_point,
)
from cua_mcp.select_mouse_target.uia_first import (
    _log_move_mouse_detections,
    _try_uia_first_unique_select,
)
from cua_mcp.select_mouse_target.uia_subtargets import (
    _yolo_subtargets_inside_uia,
    _constellation_yolo_dets_from_deferred_timing,
    _uia_yolo_subtarget_preferred_class,
    _subtarget_yolo_boxes_in_hub,
    _subtarget_should_force_ocr_finish,
    _subtarget_must_ocr_before_efp_fallback,
    _unique_yolo_box_inside_uia,
    _yolo_boxes_inside_uia_for_classes,
    _extract_deferred_ocr_pendings,
    _labeled_ocr_confirm_boxes,
)
from cua_mcp.select_mouse_target.capture_candidates import (
    _recapture_deferred_subtarget_yolo,
    _grab_selected_monitors,
    _finish_captured_mouse_candidates,
    _capture_and_detect_mouse_candidates,
    _mouse_select_fields_from_ocr_fallback_instruction,
    _ocr_fallback_keeps_scrollbar_metric,
)
from cua_mcp.select_mouse_target.ui_change import (
    similarity_match_required,
    _log_replay_nearby_landmark_coverage,
    _UiChangeFingerprint,
    _fingerprint_from_captured,
)


async def _find_mouse_point_attempt(
    instruction: str,
    *,
    nearby_objects: list[str] | None = None,
    yolo_conf_threshold: float = DEFAULT_CONF_YOLOV26_END2END,
    click_window: dict[str, Any] | None = None,
    landmark_geometry: dict[str, Any] | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    hub_source: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
    ocr_fallback: Any | None = None,
) -> tuple[
    tuple[int, int, dict[str, Any]] | None,
    _UiChangeFingerprint | None,
]:
    """One locator pass; returns ``(result, capture_fingerprint)``.

    ``ocr_fallback`` is popped once in :func:`find_mouse_point` and passed here
    so a ui_change_retry reuses the same twin instead of consuming the next slot.
    """
    instruction_text = (instruction or "").strip()
    if not instruction_text:
        raise ValueError("instruction must be non-empty")
    captured_for_fp: list[tuple[int, np.ndarray]] = []
    # Set by the toggle-state opposite-icon branch; stamped onto every return path.
    skip_following_actions = False
    skip_reason: str | None = None

    def _pack(
        *args: Any,
    ) -> tuple[
        tuple[int, int, dict[str, Any]] | None,
        _UiChangeFingerprint | None,
    ]:
        # Supports ``_pack(None)``, ``_pack(gx, gy, meta)``, and
        # ``_pack(_landmark_geometry_synth_meta(...))``.
        if len(args) == 1:
            result = args[0]
        elif len(args) == 3:
            result = (args[0], args[1], args[2])
        else:
            raise TypeError(
                f"_pack expected 1 or 3 args, got {len(args)}"
            )
        if (
            skip_following_actions
            and result is not None
            and len(result) >= 3
            and isinstance(result[2], dict)
        ):
            result[2]["skip_following_actions"] = True
            if skip_reason:
                result[2]["skip_reason"] = skip_reason
        return result, _fingerprint_from_captured(captured_for_fp, click_window)

    def _note_capture(frames: list[tuple[int, np.ndarray]]) -> None:
        captured_for_fp.clear()
        captured_for_fp.extend(frames)
    structured_anchor_text = (
        str(anchor_text).strip() if isinstance(anchor_text, str) else ""
    ) or None
    structured_control_type = (
        str(control_type).strip() if isinstance(control_type, str) else ""
    ) or None
    structured_vision_mode = (
        str(vision_mode).strip() if isinstance(vision_mode, str) else ""
    ) or None
    if structured_vision_mode not in (None, "uia", "yolo_ocr"):
        structured_vision_mode = None
    recorded_efp_name = (
        str(recorded_efp_name).strip() if isinstance(recorded_efp_name, str) else ""
    )
    recorded_efp_value = (
        str(recorded_efp_value).strip() if isinstance(recorded_efp_value, str) else ""
    )
    hub_source = _normalize_hub_source(hub_source)
    from src.recorder.uia_probe.parents import _normalize_parents_chain

    recorded_efp_parents = _normalize_parents_chain(recorded_efp_parents) or None
    recorded_anchor_match = structured_anchor_text is not None

    total_started = time.perf_counter()
    caption_role = caption_role_from_instruction(instruction_text)
    if caption_role is not None and click_window:
        _notify_replay_phase("選取 · 標題列")
        caption_hit = await asyncio.to_thread(
            resolve_caption_button_mouse_point,
            instruction_text,
            click_window,
        )
        if caption_hit is not None:
            gx, gy, meta = caption_hit
            if nearby_objects:
                meta["nearby_objects"] = [
                    item.strip()
                    for item in nearby_objects
                    if isinstance(item, str) and item.strip()
                ]
            elapsed = time.perf_counter() - total_started
            meta["timing"] = _build_move_mouse_timing(
                total_s=elapsed,
                capture_s=0.0,
                vision={},
                parse_s=0.0,
                select_s=elapsed,
                select_phase="caption_button",
            )
            _log_info(
                "move_mouse caption button "
                f"role={caption_role} point=[{gx},{gy}]"
            )
            return _pack(gx, gy, meta)
        caption_roi_screen = await asyncio.to_thread(
            caption_button_cell_screen_rect,
            instruction_text,
            click_window,
        )
        if caption_roi_screen is not None:
            _log_info(
                "move_mouse caption button "
                f"role={caption_role} not confirmed; "
                f"vision roi={tuple(int(v) for v in caption_roi_screen)}"
            )
        else:
            _log_info(
                "move_mouse caption button "
                f"role={caption_role} not confirmed; using window vision"
            )
    else:
        caption_roi_screen = None

    parsed_vision_mode, _instruction_body = split_vision_mode(instruction_text)
    vision_mode = structured_vision_mode or parsed_vision_mode
    vision_plan = _mouse_vision_plan(instruction_text, nearby_objects)
    _log_info(
        f"move_mouse vision plan {vision_plan.describe()} vision_mode={vision_mode!r}"
    )

    parse_started = time.perf_counter()
    (
        anchor,
        offset_dx,
        offset_dy,
        nearby_from_instruction,
        char_target,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction(instruction_text)
    parse_s = time.perf_counter() - parse_started
    _notify_replay_primary_targets(
        parsed_anchor=anchor,
        anchor_text=structured_anchor_text,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        ocr_fallback=ocr_fallback,
    )
    match_anchor = anchor
    control_type_token = structured_control_type
    if recorded_anchor_match:
        # Match against the recorded name directly; keep a hub phrase for
        # suffix/type heuristics (圖示 / 按鈕 / …).
        match_anchor = structured_anchor_text or anchor
        policy_phrase = hub_phrase_from_match_fields(
            structured_anchor_text,
            structured_control_type,
            vision_mode=None,
        )
        if policy_phrase:
            anchor = policy_phrase
        _log_info(
            "move_mouse structured match "
            f"anchor_text={structured_anchor_text!r} "
            f"control_type={structured_control_type!r} "
            f"vision_mode={vision_mode!r}"
        )
    nearby_hints = merge_nearby_hints(nearby_objects, nearby_from_instruction)
    nearby_labels = nearby_hints_to_labels(nearby_hints)
    nearby_phrases = nearby_hints_to_phrases(nearby_hints)

    uia_first_chosen: UiDetection | None = None
    uia_first_reason = ""
    uia_yolo_subtarget_chosen: UiDetection | None = None
    uia_yolo_subtarget_method = "uia_yolo_subtarget"
    # True when offset_dx/dy came from yolo_ocr_fallback (twin-relative), not UIA.
    offset_from_twin_fallback = False
    # EFP hub used for twin containment clamp (set when a twin glyph is committed).
    twin_containment_hub: UiDetection | None = None
    uia_first_s = 0.0
    # Stage-1 YOLO started in the background while UIA runs (see _YoloPrefetch).
    yolo_prefetch: _YoloPrefetch | None = None
    # Phase seconds from vision passes later superseded (empty-pool recapture,
    # force-OCR re-run) so ``timing`` keeps matching wall-clock.
    prior_vision_passes: dict[str, Any] = {}
    uia_first_measured = False
    uia_snapshot_was_empty = False
    grabbed_frames = False
    uia_dets: list[UiDetection] = []
    captured: list[tuple[int, np.ndarray]] = []
    click_hwnd = 0
    if isinstance(click_window, dict):
        try:
            click_hwnd = int(click_window.get("hwnd") or 0)
        except (TypeError, ValueError):
            click_hwnd = 0
    repair_request = None
    if similarity_match_required():
        from src.recorder.uia_replay_repair import take_uia_replay_repair

        repair_request = take_uia_replay_repair()
        if repair_request is None:
            _log_info(
                "uia replay repair skipped: no repair slot "
                f"vision_mode={vision_mode!r}"
            )
        elif vision_mode != "yolo_ocr":
            _log_info(
                "uia replay repair skipped: vision_mode not yolo_ocr "
                f"vision_mode={vision_mode!r} "
                f"event={repair_request.event_index} "
                f"side={repair_request.side} "
                f"recorded={repair_request.recorded_text!r}"
            )
        else:
            _log_info(
                "uia replay repair armed "
                f"event={repair_request.event_index} "
                f"side={repair_request.side} "
                f"recorded={repair_request.recorded_text!r} "
                f"bbox={repair_request.recorded_bbox}"
            )
    # Skip repair only when analysis already stamped a UIA hub. A YOLO step may
    # still carry press-time EFP name/value/parents as a sidecar without
    # hub_source=uia_efp — those must remain repairable.
    if repair_request is not None and hub_source == "uia_efp":
        _log_info(
            "uia replay repair skipped: already_efp_hub "
            f"event={repair_request.event_index} "
            f"side={repair_request.side} "
            f"hub_source={hub_source!r}"
        )
        repair_request = None
    # YOLO→UIA repair via live EFP (no budgeted FindAll walk).
    repair_yolo = repair_request is not None and vision_mode == "yolo_ocr"
    uia_repair_task: asyncio.Task[Any] | None = None
    if repair_yolo and not isinstance(click_window, dict):
        _log_info(
            "uia replay repair miss "
            f"event={repair_request.event_index} side={repair_request.side} "
            f"recorded={repair_request.recorded_text!r} "
            "reason=no_click_window_for_efp"
        )
        repair_yolo = False
    allow_uia_select = vision_mode != "yolo_ocr"
    filter_by_control_type = vision_mode == "uia"
    constellation_yolo_dets: list[UiDetection] = []
    constellation_yolo_timing: dict[str, Any] = {}
    use_uia_efp_path = (
        hub_source == "uia_efp"
        or _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    )
    if (
        allow_uia_select
        and vision_plan.refine_with_uia
        and isinstance(click_window, dict)
        and click_hwnd
    ):
        monitor_indices, image_paths, captured, capture_s = await asyncio.to_thread(
            _grab_selected_monitors, click_window
        )
        _note_capture(captured)
        grabbed_frames = True

        def _data_item_lookup_by_name(
            name: str,
            value: str = "",
        ) -> tuple[tuple[int, int, int, int], str, str] | None:
            from src.recorder.uia_probe import find_uia_data_item_by_name
            from src.recorder.window_snapshot import find_matching_click_window

            live = find_matching_click_window(click_window)
            if live is None or not int(live.hwnd or 0):
                return None
            return find_uia_data_item_by_name(
                int(live.hwnd),
                str(name),
                value=str(value or ""),
            )

        def _efp_path_lookup(
            name: str,
            value: str,
            control_type_id: int | None,
            parents: list[dict[str, str]] | None,
        ) -> tuple[tuple[int, int, int, int], str, str, str] | None:
            from src.recorder.uia_probe import find_uia_leaf_by_efp_path
            from src.recorder.window_snapshot import find_matching_click_window

            live = find_matching_click_window(click_window)
            if live is None or not int(live.hwnd or 0):
                return None
            return find_uia_leaf_by_efp_path(
                int(live.hwnd),
                str(name),
                value=str(value or ""),
                control_type_id=control_type_id,
                parents=parents,
            )

        def _select_uia_snapshot(
            dets: list[UiDetection],
        ) -> tuple[UiDetection | None, str]:
            return _try_uia_first_unique_select(
                dets,
                anchor=match_anchor,
                nearby_hints=nearby_hints,
                nearby_labels=nearby_labels,
                nearby_phrases=nearby_phrases,
                filter_by_control_type=filter_by_control_type,
                control_type_token=control_type_token,
                recorded_anchor=recorded_anchor_match,
                landmark_geometry=landmark_geometry,
                recorded_efp_name=recorded_efp_name,
                recorded_efp_value=recorded_efp_value,
                recorded_efp_control_type=recorded_efp_control_type,
                hub_source=hub_source,
                recorded_efp_parents=recorded_efp_parents,
                data_item_lookup_fn=_data_item_lookup_by_name,
                efp_path_lookup_fn=_efp_path_lookup if use_uia_efp_path else None,
            )

        constellation_joint = _should_run_constellation_efp(
            hub_source=hub_source,
            landmark_geometry=landmark_geometry,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            anchor=match_anchor,
        )
        if _yolo_prefetch_enabled():
            _pf_skip = _subtarget_skip_flags(
                offset_dx=offset_dx,
                offset_dy=offset_dy,
                instruction_text=instruction_text,
                recorded_efp_name=recorded_efp_name,
                recorded_efp_value=recorded_efp_value,
                hub_source=hub_source,
                control_type_token=control_type_token,
            )
            _pf_crops: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
            try:
                for _pf_idx, _pf_bgr in captured:
                    _pf_crop = _live_window_yolo_crop(
                        click_window, _pf_idx, _pf_bgr, log_miss=False
                    )
                    if _pf_crop is not None:
                        _pf_crops.append((_pf_bgr, _pf_crop))
            except Exception as exc:
                _log_info(
                    f"move_mouse yolo prefetch crop failed: {type(exc).__name__}: {exc}"
                )
                _pf_crops = []
            if _should_prefetch_yolo(
                enabled=True,
                has_crop=len(_pf_crops) == 1,
                ocr_fallback_present=ocr_fallback is not None,
                skip_subtarget=bool(_pf_skip[1] or _pf_skip[3]),
                constellation_joint=bool(constellation_joint),
            ):
                try:
                    yolo_prefetch = _YoloPrefetch(
                        _pf_crops[0][0], _pf_crops[0][1], yolo_conf_threshold
                    )
                    _log_info(
                        "move_mouse yolo prefetch started "
                        f"crop={tuple(int(v) for v in _pf_crops[0][1])} "
                        f"constellation={bool(constellation_joint)}"
                    )
                except Exception as exc:
                    yolo_prefetch = None
                    _log_info(
                        "move_mouse yolo prefetch not started: "
                        f"{type(exc).__name__}: {exc}"
                    )
        uia_dets: list[UiDetection] = []
        uia_first_started = time.perf_counter()
        uia_first_measured = True
        select_pool: list[UiDetection] = []
        # Amber badge: current action is under UIA for the whole first-pass.
        # Nearby landmarks are always YOLO+OCR-labeled, but that OCR is support
        # for UIA-first — keep the path row on UIA until a YOLO+OCR *target*
        # commit (see below after ``uia_first_chosen is None`` select).
        _notify_replay_vision_path("uia")
        from src.recorder.uia_probe import is_child_hosting_container_control_type

        # Cheap unique efp_path before constellation YOLO. Container hubs skip
        # path-first center-click (empty-pool path would center the host).
        path_first_hit = False
        uia_first_chosen: UiDetection | None = None
        uia_first_reason = ""
        allow_path_first = (
            use_uia_efp_path
            and not is_child_hosting_container_control_type(control_type_token)
        )
        if allow_path_first:
            _notify_replay_phase("選取 · EFP路徑", vision_path="uia")
            early_chosen, early_reason = _select_uia_snapshot([])
            if early_chosen is not None and early_reason == "efp_path_hit":
                uia_first_chosen = early_chosen
                uia_first_reason = early_reason
                path_first_hit = True
                _log_info(
                    "move_mouse uia_first efp_path_hit before constellation YOLO "
                    f"center=[{early_chosen.cx},{early_chosen.cy}]"
                )
        if constellation_joint and not path_first_hit:
            _notify_replay_phase("選取 · OCR", vision_path="uia")
            scan_needed, _scan_reason = _live_uia_scan_needed(
                instruction_text,
                nearby_objects,
                control_type_token,
                track_percent=track_percent,
            )
            vision = await asyncio.to_thread(
                _finish_captured_mouse_candidates,
                monitor_indices,
                image_paths,
                captured,
                capture_s,
                yolo_conf_threshold,
                ocr_class_ids=frozenset(
                    {YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}
                ),
                refine_with_uia=False,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                landmark_geometry=landmark_geometry,
                **_live_uia_scan_kwargs(scan_needed),
                **_yolo_prefetch_kwargs(yolo_prefetch),
                defer_ocr=False,
            )
            (
                monitor_indices,
                image_paths,
                captured,
                _yolo_raw,
                constellation_yolo_timing,
            ) = vision
            _note_capture(captured)
            capture_s = float(
                constellation_yolo_timing.get("capture_s", capture_s)
            )
            deferred_constellation = _extract_deferred_ocr_pendings(
                constellation_yolo_timing
            )
            if deferred_constellation:
                # Label landmarks under UIA before EFP constellation match.
                constellation_yolo_dets, constellation_yolo_timing = (
                    await asyncio.to_thread(
                        _finish_deferred_ocr_pendings,
                        deferred_constellation,
                        timing_base={
                            **constellation_yolo_timing,
                            "capture_s": capture_s,
                        },
                        vision_path="uia",
                    )
                )
                capture_s = float(
                    constellation_yolo_timing.get("capture_s", capture_s)
                )
                _write_yolo_ocr_sidecars(
                    captured,
                    image_paths,
                    constellation_yolo_dets,
                    constellation_yolo_timing,
                )
            elif _yolo_raw:
                constellation_yolo_dets = list(_yolo_raw)
            else:
                constellation_yolo_dets = (
                    _constellation_yolo_dets_from_deferred_timing(
                        constellation_yolo_timing
                    )
                )
            select_pool = _sort_detections_reading_order(
                list(constellation_yolo_dets)
            )
            _log_info(
                "move_mouse uia_first constellation_yolo "
                f"n={len(constellation_yolo_dets)} "
                f"yolo_s={float(constellation_yolo_timing.get('yolo_s', 0.0)):.3f} "
                f"ocr_s={float(constellation_yolo_timing.get('ocr_s', 0.0)):.3f}"
            )
        if not path_first_hit:
            _notify_replay_phase("選取 · EFP路徑", vision_path="uia")
            uia_first_chosen, uia_first_reason = _select_uia_snapshot(select_pool)
        uia_first_s += time.perf_counter() - uia_first_started
        if uia_first_chosen is None:
            uia_snapshot_was_empty = not uia_dets
            _log_info(f"move_mouse uia_first miss reason={uia_first_reason}")
            if ocr_fallback is not None:
                keep_scrollbar_metric = _ocr_fallback_keeps_scrollbar_metric(
                    instruction_text,
                    str(ocr_fallback.instruction or ""),
                )
                if keep_scrollbar_metric:
                    _log_info(
                        "move_mouse uia miss; YOLO+OCR fallback "
                        f"instruction={ocr_fallback.instruction!r}"
                    )
                    fb_fields = _mouse_select_fields_from_ocr_fallback_instruction(
                        ocr_fallback.instruction,
                        list(ocr_fallback.nearby_objects) or None,
                    )
                    instruction_text = str(fb_fields["instruction_text"])
                    nearby_objects = fb_fields["nearby_objects"]
                    landmark_geometry = ocr_fallback.landmark_geometry
                    if hub_source is None:
                        hub_source = _normalize_hub_source(
                            getattr(ocr_fallback, "hub_source", None)
                        )
                    recorded_anchor_match = bool(fb_fields["recorded_anchor_match"])
                    control_type_token = fb_fields["control_type_token"]
                    vision_mode = str(fb_fields["vision_mode"] or "")
                    vision_plan = fb_fields["vision_plan"]
                    allow_uia_select = bool(fb_fields["allow_uia_select"])
                    filter_by_control_type = bool(fb_fields["filter_by_control_type"])
                    anchor = str(fb_fields["anchor"] or "")
                    offset_dx = int(fb_fields["offset_dx"])
                    offset_dy = int(fb_fields["offset_dy"])
                    offset_from_twin_fallback = True
                    char_target = fb_fields["char_target"]
                    char_occurrence = int(fb_fields["char_occurrence"] or 0)
                    track_percent = fb_fields["track_percent"]
                    match_anchor = str(fb_fields["match_anchor"] or "")
                    nearby_hints = list(fb_fields["nearby_hints"])
                    nearby_labels = list(fb_fields["nearby_labels"])
                    nearby_phrases = list(fb_fields["nearby_phrases"])
                else:
                    _log_info(
                        "move_mouse uia miss; keep scrollbar metric instruction "
                        f"original={instruction_text!r} "
                        f"ignored_twin={ocr_fallback.instruction!r}"
                    )
                    vision_mode = "yolo_ocr"
                    allow_uia_select = False
                    filter_by_control_type = False
                    recorded_anchor_match = False
                    control_type_token = None
                    vision_plan = _mouse_vision_plan(
                        instruction_text, nearby_objects
                    )
                    if hub_source is None:
                        hub_source = _normalize_hub_source(
                            getattr(ocr_fallback, "hub_source", None)
                        )
                    if ocr_fallback.landmark_geometry is not None:
                        landmark_geometry = ocr_fallback.landmark_geometry
                    offset_from_twin_fallback = False
                (
                    monitor_indices,
                    image_paths,
                    captured,
                    capture_s,
                ) = await asyncio.to_thread(
                    _grab_selected_monitors, click_window
                )
                _note_capture(captured)
                constellation_yolo_dets = []
                constellation_yolo_timing = {}
                _log_info(
                    "move_mouse uia→yolo fallback recapture before YOLO"
                )
            else:
                _log_info(
                    "move_mouse uia_efp miss; YOLO+OCR fallback without twin "
                    f"anchor={match_anchor!r}"
                )
                vision_mode = "yolo_ocr"
                allow_uia_select = False
                filter_by_control_type = False
                recorded_anchor_match = False
                control_type_token = None
                if "|" in str(match_anchor or ""):
                    match_anchor = (
                        str(match_anchor).split("|", 1)[0].strip() or match_anchor
                    )
                vision_plan = _MouseVisionPlan(
                    ocr_class_ids=frozenset(
                        {YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}
                    ),
                    refine_with_uia=True,
                )
                (
                    monitor_indices,
                    image_paths,
                    captured,
                    capture_s,
                ) = await asyncio.to_thread(
                    _grab_selected_monitors, click_window
                )
                _note_capture(captured)
                constellation_yolo_dets = []
                constellation_yolo_timing = {}
                _log_info(
                    "move_mouse uia→yolo empty-fallback recapture before YOLO"
                )
        (
            is_offset_click,
            skip_yolo_subtarget_empty_offset,
            require_ocr_input,
            skip_yolo_subtarget_scrollbar,
        ) = _subtarget_skip_flags(
            offset_dx=offset_dx,
            offset_dy=offset_dy,
            instruction_text=instruction_text,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            hub_source=hub_source,
            control_type_token=control_type_token,
        )
        skip_yolo_subtarget = bool(
            skip_yolo_subtarget_empty_offset
            or skip_yolo_subtarget_scrollbar
        )
        # EFP-verified constellation synth / neighbor / data_item is the click
        # target. efp_path_hit still refines via uia_yolo_subtarget for TEXT and
        # icon OCR twins (button caption glyphs, 展開節點, etc.).
        commit_efp_synth = uia_first_reason in (
            "landmark_efp_synth_hit",
            "landmark_efp_neighbor_hit",
            "uia_data_item_name_hit",
        )
        # In-hub twin gate: the subtarget path may only use a twin whose anchor
        # can lie inside the matched UIA hub. A whole-screen fallback anchored
        # on a distant landmark must never be applied to a box in the hub.
        in_hub_twin_fb: Any | None = None
        skip_in_hub_twin = False
        if (
            uia_first_chosen is not None
            and ocr_fallback is not None
            and not (skip_yolo_subtarget or commit_efp_synth)
        ):
            in_hub_twin_fb, in_hub_twin_reason = _select_in_hub_twin(
                ocr_fallback,
                tuple(int(v) for v in uia_first_chosen.bbox),
            )
            if in_hub_twin_fb is None:
                skip_in_hub_twin = True
                _log_info(
                    "move_mouse uia_yolo_subtarget skipped: "
                    f"{in_hub_twin_reason}; using UIA hit "
                    f"center=[{uia_first_chosen.cx},{uia_first_chosen.cy}]"
                )
        if uia_first_chosen is not None and (
            ocr_fallback is None
            or skip_yolo_subtarget
            or commit_efp_synth
            or skip_in_hub_twin
        ):
            if constellation_yolo_dets:
                detections = _sort_detections_reading_order(
                    [*uia_dets, *constellation_yolo_dets]
                )
            else:
                detections = _sort_detections_reading_order(uia_dets)
            yolo_s_hit = float(constellation_yolo_timing.get("yolo_s", 0.0))
            ocr_s_hit = float(constellation_yolo_timing.get("ocr_s", 0.0))
            icon_ocr_hit = float(
                constellation_yolo_timing.get("icon_ocr_retry_s", 0.0)
            )
            vision_timing = {
                "capture_s": capture_s,
                "uia_first_s": uia_first_s,
                "yolo_s": yolo_s_hit,
                "line_s": float(constellation_yolo_timing.get("line_s", 0.0)),
                "uia_input_s": float(
                    constellation_yolo_timing.get("uia_input_s", 0.0)
                ),
                "uia_scrollbar_s": float(
                    constellation_yolo_timing.get("uia_scrollbar_s", 0.0)
                ),
                "uia_text_s": float(
                    constellation_yolo_timing.get("uia_text_s", 0.0)
                ),
                "ocr_s": ocr_s_hit,
                "icon_ocr_retry_s": icon_ocr_hit,
                "total_s": (
                    float(capture_s)
                    + float(uia_first_s)
                    + yolo_s_hit
                    + ocr_s_hit
                    + icon_ocr_hit
                ),
                "vision_path": (
                    "uia_yolo_constellation_efp"
                    if constellation_yolo_dets
                    else "uia"
                ),
                "uia_first_hit": True,
            }
            for key in (
                "ocr_roi",
                "ocr_rois",
                "ocr_roi_pad",
                "ocr_reused",
                "ocr_fresh",
                "uia_text_orphans",
                "uia_text_ocr_skipped",
                "debug_layers",
                "debug_layers_by_monitor",
            ):
                if key in constellation_yolo_timing:
                    vision_timing[key] = constellation_yolo_timing[key]
            _notify_replay_vision_path(vision_timing.get("vision_path"))
            ocr_pendings = []
            if commit_efp_synth and ocr_fallback is not None:
                _log_info(
                    f"move_mouse uia_first={uia_first_reason}; "
                    "commit synth/neighbor, skip ocr_fallback"
                )
            elif skip_yolo_subtarget and ocr_fallback is not None:
                if skip_yolo_subtarget_empty_offset:
                    _log_info(
                        "move_mouse uia_first=hit; skip uia_yolo_subtarget "
                        "for empty-EFP relative-offset"
                    )
                else:
                    _log_info(
                        "move_mouse uia_first=hit; skip uia_yolo_subtarget"
                    )
            else:
                _log_info(
                    "move_mouse uia_first=hit; skipping YOLO"
                    if not constellation_yolo_dets
                    else "move_mouse uia_first=hit; constellation YOLO+landmark "
                    "OCR already ran"
                )
        elif uia_first_chosen is not None and ocr_fallback is not None:
            # Repaired YOLO step: UIA picked a real FindAll pane/item; YOLO
            # picks expand vs text inside that box.
            # Defer OCR so a unique in-box box of the fallback target class can
            # skip it (even when nearby landmarks inflate the OCR plan to both
            # TEXT and ELEMENT). Multiple in-box boxes of that class need OCR.
            # ``sub_fb`` is the twin cleared by ``_select_in_hub_twin`` (the
            # recorded ``in_hub_twin`` or a legacy fallback whose anchor fits
            # the hub). ``ocr_fallback`` stays the whole-screen fallback.
            sub_fb = in_hub_twin_fb if in_hub_twin_fb is not None else ocr_fallback
            fb_plan = _mouse_vision_plan(
                sub_fb.instruction,
                list(sub_fb.nearby_objects) or None,
            )
            (
                fb_anchor,
                _fb_dx,
                _fb_dy,
                _fb_nearby,
                _fb_char,
                _fb_occ,
                _fb_track,
            ) = parse_mouse_target_instruction(sub_fb.instruction)
            _notify_replay_phase("選取 · 子目標", vision_path="uia_yolo_subtarget")
            subtarget_yolo_roi = _subtarget_yolo_roi_screen_xyxy(uia_first_chosen)
            # Subtarget twins are text / icon glyphs inside the hub; the live UIA
            # input/scrollbar FindAll never feeds them (and found 0 boxes in 5s+).
            sub_scan_needed, _sub_scan_reason = _live_uia_scan_needed(
                sub_fb.instruction,
                list(sub_fb.nearby_objects) or None,
                None,
            )
            vision = await asyncio.to_thread(
                _finish_captured_mouse_candidates,
                monitor_indices,
                image_paths,
                captured,
                capture_s,
                yolo_conf_threshold,
                ocr_class_ids=fb_plan.ocr_class_ids,
                refine_with_uia=False,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                yolo_roi_screen=subtarget_yolo_roi,
                landmark_geometry=sub_fb.landmark_geometry,
                defer_ocr=True,
                **_live_uia_scan_kwargs(sub_scan_needed),
                **_yolo_prefetch_kwargs(yolo_prefetch),
            )
            (
                monitor_indices,
                image_paths,
                captured,
                yolo_detections,
                vision_timing,
            ) = vision
            _note_capture(captured)
            vision_timing["vision_path"] = "uia_yolo_subtarget"
            _notify_replay_vision_path("uia_yolo_subtarget")
            vision_timing["uia_first_hit"] = True
            deferred_pendings = _extract_deferred_ocr_pendings(vision_timing)
            if vision_timing.get("uia_first_pending") and not deferred_pendings:
                _log_info(
                    "move_mouse uia_yolo_subtarget ocr deferred but "
                    "_ocr_pending missing; using debug_layers for unique-box"
                )
            ocr_pendings = []
            preferred_cls = _uia_yolo_subtarget_preferred_class(fb_anchor)
            efp_subtarget_hit = False
            efp_subtarget_required_miss = False
            efp_fallback_det: UiDetection | None = None
            efp_gate_hub: UiDetection | None = None
            do_in_hub_ocr = False
            # Class set used for empty-pool paint-lag retries and EFP probing.
            if preferred_cls is not None:
                in_hub_probe_ids: frozenset[int] = frozenset({int(preferred_cls)})
            elif fb_plan.ocr_class_ids:
                in_hub_probe_ids = frozenset(
                    int(v) for v in fb_plan.ocr_class_ids
                )
            else:
                in_hub_probe_ids = frozenset(
                    {YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}
                )
            if not is_offset_click:
                in_hub_probe = _yolo_boxes_inside_uia_for_classes(
                    uia_first_chosen,
                    deferred_pendings,
                    vision_timing,
                    in_hub_probe_ids,
                )
                for empty_attempt in range(1, int(EMPTY_IN_HUB_YOLO_MAX_EXTRA) + 1):
                    if in_hub_probe:
                        break
                    # The recapture replaces ``vision_timing`` / ``capture_s``;
                    # bank the pass being discarded so timing stays whole.
                    _fold_prior_vision_pass(
                        prior_vision_passes,
                        vision_timing,
                        capture_s,
                        label=f"empty_pool_retry_{empty_attempt}",
                    )
                    (
                        monitor_indices,
                        image_paths,
                        captured,
                        yolo_detections,
                        vision_timing,
                        deferred_pendings,
                        capture_s,
                    ) = await _recapture_deferred_subtarget_yolo(
                        click_window=click_window,
                        caption_roi_screen=caption_roi_screen,
                        landmark_geometry=ocr_fallback.landmark_geometry,
                        yolo_conf_threshold=yolo_conf_threshold,
                        ocr_class_ids=fb_plan.ocr_class_ids,
                        note_capture=_note_capture,
                        yolo_roi_screen=subtarget_yolo_roi,
                        **_live_uia_scan_kwargs(sub_scan_needed),
                    )
                    if (
                        vision_timing.get("uia_first_pending")
                        and not deferred_pendings
                    ):
                        _log_info(
                            "move_mouse uia_yolo_subtarget ocr deferred but "
                            "_ocr_pending missing; using debug_layers "
                            "for unique-box"
                        )
                    in_hub_probe = _yolo_boxes_inside_uia_for_classes(
                        uia_first_chosen,
                        deferred_pendings,
                        vision_timing,
                        in_hub_probe_ids,
                    )
                    _log_info(
                        "move_mouse uia_yolo_subtarget empty_pool_retry "
                        f"attempt={empty_attempt} pool={len(in_hub_probe)}"
                    )
            if _recorded_efp_present(recorded_efp_name, recorded_efp_value):
                # Prefer live EFP Name/Value over OCR twin text for in-pane
                # disambiguation (e.g. 下載 vs 圖片 inside one Explorer pane).
                # Non-offset: EFP only gates the row; OCR/unique still picks the
                # twin glyph inside a padded leaf rect.
                efp_class_ids = in_hub_probe_ids
                efp_pool = _yolo_boxes_inside_uia_for_classes(
                    uia_first_chosen,
                    deferred_pendings,
                    vision_timing,
                    efp_class_ids,
                )
                if is_offset_click:
                    # Relative-offset: probe in-hub YOLO boxes and the
                    # offset synth point (empty-space destination). Soft-miss
                    # only when both miss — not when the in-hub pool is empty.
                    offset_synth = (
                        int(uia_first_chosen.cx) + int(offset_dx),
                        int(uia_first_chosen.cy) + int(offset_dy),
                    )
                    efp_det, efp_pt, efp_reason = (
                        _verify_geometry_candidates_with_efp(
                            efp_pool,
                            synth=offset_synth,
                            geom_det=None,
                            recorded_name=recorded_efp_name,
                            recorded_value=recorded_efp_value,
                            control_type_token=control_type_token,
                            recorded_efp_parents=recorded_efp_parents,
                        )
                    )
                    if efp_reason == "hit" and efp_det is not None:
                        uia_yolo_subtarget_chosen = efp_det
                        uia_yolo_subtarget_method = "uia_yolo_subtarget_efp"
                        if _offset_synth_lands_on_glyph(efp_det, offset_synth):
                            # The hub-relative offset only addresses this
                            # nested glyph; click its center, not center+offset.
                            offset_dx = 0
                            offset_dy = 0
                        detections = _sort_detections_reading_order(
                            [*uia_dets, *yolo_detections, efp_det]
                        )
                        efp_subtarget_hit = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp "
                            f"center=[{efp_det.cx},{efp_det.cy}] "
                            f"pool={len(efp_pool)} "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                    elif efp_reason == "synth_hit" and efp_pt is not None:
                        synth_det = _synth_detection_at_point(
                            efp_pt,
                            text=(
                                str(recorded_efp_name or "").strip() or None
                            ),
                        )
                        uia_yolo_subtarget_chosen = synth_det
                        uia_yolo_subtarget_method = (
                            "uia_yolo_subtarget_efp_synth"
                        )
                        # Synth already includes the instruction offset.
                        offset_dx = 0
                        offset_dy = 0
                        detections = _sort_detections_reading_order(
                            [*uia_dets, *yolo_detections, synth_det]
                        )
                        efp_subtarget_hit = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp_synth "
                            f"point=[{efp_pt[0]},{efp_pt[1]}] "
                            f"pool={len(efp_pool)} "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                    else:
                        efp_subtarget_required_miss = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp_miss "
                            f"pool={len(efp_pool)}; soft-miss "
                            "(skip unique_box_skip_ocr) "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                elif efp_pool:
                    efp_det, _efp_pt, efp_reason = (
                        _verify_geometry_candidates_with_efp(
                            efp_pool,
                            synth=(
                                int(uia_first_chosen.cx),
                                int(uia_first_chosen.cy),
                            ),
                            geom_det=None,
                            recorded_name=recorded_efp_name,
                            recorded_value=recorded_efp_value,
                            control_type_token=control_type_token,
                            recorded_efp_parents=recorded_efp_parents,
                        )
                    )
                    if efp_reason != "miss" and efp_det is not None:
                        # Gate only — do not commit pool det; OCR/unique picks
                        # the twin inside the padded leaf. FindAll hubs clamp
                        # to intersection(FindAll, EFP leaf) so parent panes
                        # like CoreInput cannot replace the Name leaf.
                        efp_fallback_det = efp_det
                        _leaf_name, _leaf_value, leaf_bbox = _probe_efp_leaf_at(
                            int(efp_det.cx), int(efp_det.cy)
                        )
                        efp_gate_hub = _subtarget_hub_for_efp_gate(
                            leaf_bbox=leaf_bbox,
                            uia_hub=uia_first_chosen,
                        )
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp gate "
                            f"fallback_center=[{efp_det.cx},{efp_det.cy}] "
                            f"gate={list(efp_gate_hub.bbox)!r} "
                            f"leaf_bbox="
                            f"{list(leaf_bbox) if leaf_bbox else None!r} "
                            f"pool={len(efp_pool)} "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                    else:
                        efp_subtarget_required_miss = True
                        _log_info(
                            "move_mouse uia_yolo_subtarget_efp_miss "
                            f"pool={len(efp_pool)}; soft-miss "
                            "(skip unique_box_skip_ocr) "
                            f"recorded_name={recorded_efp_name!r} "
                            f"recorded_value={recorded_efp_value!r}"
                        )
                else:
                    efp_subtarget_required_miss = True
                    _log_info(
                        "move_mouse uia_yolo_subtarget_efp_miss "
                        "pool=0; soft-miss (skip unique_box_skip_ocr) "
                        f"recorded_name={recorded_efp_name!r} "
                        f"recorded_value={recorded_efp_value!r}"
                    )
            if efp_subtarget_hit:
                pass
            elif efp_subtarget_required_miss:
                # Recorded EFP was required and missed. When UIA-first already
                # EFP-verified the hub (constellation / data_item name) or the
                # hub came from Name FindAll, keep that hub — do not clear into
                # OCR twin. FindAll soft-miss still tries OCR-inside under the
                # hub; verified constellation commits the hub center.
                # Other unverified hubs still adopt OCR-twin fallthrough.
                uia_yolo_subtarget_chosen = None
                if _keep_uia_first_on_subtarget_efp_soft_miss(
                    uia_first_reason, hub_source=hub_source
                ):
                    detections = _sort_detections_reading_order(
                        [*uia_dets, *yolo_detections, uia_first_chosen]
                    )
                    _log_info(
                        "move_mouse uia_yolo_subtarget_efp soft_miss; "
                        f"keeping UIA center reason={uia_first_reason!r}"
                    )
                else:
                    uia_first_chosen = None
                    _log_info(
                        "move_mouse uia_yolo_subtarget_efp soft_miss; "
                        "clearing uia_first for YOLO fallthrough; "
                        "adopting ocr_fallback instruction"
                    )
                    fb_fields = _mouse_select_fields_from_ocr_fallback_instruction(
                        ocr_fallback.instruction,
                        list(ocr_fallback.nearby_objects) or None,
                    )
                    instruction_text = str(fb_fields["instruction_text"])
                    nearby_objects = fb_fields["nearby_objects"]
                    landmark_geometry = ocr_fallback.landmark_geometry
                    if hub_source is None:
                        hub_source = _normalize_hub_source(
                            getattr(ocr_fallback, "hub_source", None)
                        )
                    recorded_anchor_match = bool(fb_fields["recorded_anchor_match"])
                    control_type_token = fb_fields["control_type_token"]
                    vision_mode = str(fb_fields["vision_mode"] or "")
                    vision_plan = fb_fields["vision_plan"]
                    allow_uia_select = bool(fb_fields["allow_uia_select"])
                    filter_by_control_type = bool(
                        fb_fields["filter_by_control_type"]
                    )
                    anchor = str(fb_fields["anchor"] or "")
                    offset_dx = int(fb_fields["offset_dx"])
                    offset_dy = int(fb_fields["offset_dy"])
                    offset_from_twin_fallback = True
                    char_target = fb_fields["char_target"]
                    char_occurrence = int(fb_fields["char_occurrence"] or 0)
                    track_percent = fb_fields["track_percent"]
                    match_anchor = str(fb_fields["match_anchor"] or "")
                    nearby_hints = list(fb_fields["nearby_hints"])
                    nearby_labels = list(fb_fields["nearby_labels"])
                    nearby_phrases = list(fb_fields["nearby_phrases"])
            else:
                do_in_hub_ocr = True
            if do_in_hub_ocr and uia_first_chosen is not None:
                sub_hub = (
                    efp_gate_hub
                    if efp_gate_hub is not None
                    else uia_first_chosen
                )
                toggle_opposite_id = _toggle_subtarget_opposite_icon_id(fb_anchor)
                unique_box: UiDetection | None = None
                if (
                    preferred_cls is not None
                    and toggle_opposite_id is None
                    and not require_ocr_input
                ):
                    unique_box = _unique_yolo_box_inside_uia(
                        sub_hub,
                        deferred_pendings,
                        vision_timing,
                        preferred_cls,
                    )
                if unique_box is not None:
                    # Backstop: only treat the sole in-hub box as the twin
                    # anchor when the twin offset keeps the click inside the
                    # hub. Otherwise the anchor is not this box; run OCR.
                    twin_dx, twin_dy = _twin_offsets_from_ocr_fallback(sub_fb)
                    twin_point = (
                        int(unique_box.cx) + int(twin_dx),
                        int(unique_box.cy) + int(twin_dy),
                    )
                    if not _leaf_bbox_contains_point(
                        uia_first_chosen.bbox, twin_point[0], twin_point[1]
                    ):
                        _log_info(
                            "move_mouse uia_yolo_subtarget unique_box_skip_ocr "
                            "rejected: twin offset leaves hub "
                            f"box=[{unique_box.cx},{unique_box.cy}] "
                            f"offset=({twin_dx},{twin_dy}) "
                            f"hub={list(uia_first_chosen.bbox)!r}; "
                            "running OCR"
                        )
                        unique_box = None
                if unique_box is not None:
                    chosen, method = _choose_uia_yolo_subtarget_in_hub(
                        hub=sub_hub,
                        labeled_detections=[],
                        anchor=fb_anchor,
                        preferred_cls=preferred_cls,
                        efp_fallback=efp_fallback_det,
                        unique_unlabeled=unique_box,
                    )
                    uia_yolo_subtarget_chosen = chosen
                    uia_yolo_subtarget_method = method
                    if chosen is not None:
                        twin_containment_hub = uia_first_chosen
                        adopted = _adopt_twin_glyph_offsets(
                            method=method,
                            ocr_fallback=sub_fb,
                        )
                        if adopted is not None:
                            offset_dx, offset_dy, offset_from_twin_fallback = (
                                adopted
                            )
                    detections = _sort_detections_reading_order(
                        [*uia_dets, *yolo_detections, unique_box]
                    )
                    _log_info(
                        "move_mouse uia_yolo_subtarget unique_box_skip_ocr "
                        f"anchor={fb_anchor!r} "
                        f"class_id={unique_box.class_id} "
                        f"center=[{unique_box.cx},{unique_box.cy}]"
                        + (
                            f" gate={list(sub_hub.bbox)!r}"
                            if efp_gate_hub is not None
                            else ""
                        )
                    )
                else:
                    force_cls_ids: frozenset[int] | set[int]
                    if preferred_cls is not None:
                        force_cls_ids = frozenset({int(preferred_cls)})
                    else:
                        force_cls_ids = (
                            frozenset(int(v) for v in fb_plan.ocr_class_ids)
                            if fb_plan.ocr_class_ids
                            else frozenset()
                        )
                    in_hub_pool = (
                        _subtarget_yolo_boxes_in_hub(
                            sub_hub,
                            deferred_pendings,
                            vision_timing,
                            force_cls_ids,
                        )
                        if force_cls_ids
                        else []
                    )
                    ocr_finished_for_subtarget = False
                    if deferred_pendings:
                        yolo_detections, vision_timing = await asyncio.to_thread(
                            _finish_deferred_ocr_pendings,
                            deferred_pendings,
                            timing_base=vision_timing,
                            vision_path="uia_yolo_subtarget",
                        )
                        capture_s = float(vision_timing.get("capture_s", 0.0))
                        vision_timing["vision_path"] = "uia_yolo_subtarget"
                        _notify_replay_vision_path("uia_yolo_subtarget")
                        vision_timing["uia_first_hit"] = True
                        ocr_finished_for_subtarget = True
                    elif (
                        preferred_cls is not None
                        and (
                            _subtarget_should_force_ocr_finish(
                                pending_count=0,
                                in_hub_count=len(in_hub_pool),
                                require_ocr_single_box=(
                                    toggle_opposite_id is not None
                                ),
                            )
                            or _subtarget_must_ocr_before_efp_fallback(
                                preferred_cls=preferred_cls,
                                unique_box=None,
                                efp_fallback=efp_fallback_det,
                                pending_count=0,
                                in_hub_count=len(in_hub_pool),
                                ocr_already_finished=False,
                            )
                        )
                    ):
                        # Pending lost / unlabeled geometry — re-finish so twin
                        # OCR can run before any EFP ocr_miss pane fallback.
                        _log_info(
                            "move_mouse uia_yolo_subtarget force_ocr "
                            "multi_box pending_missing "
                            f"n={len(in_hub_pool)} "
                            f"class_id={int(preferred_cls)} "
                            f"efp_fallback={efp_fallback_det is not None}"
                        )
                        # This re-run overwrites the phase keys below; bank the
                        # superseded pass (no new capture: frames are reused).
                        _fold_prior_vision_pass(
                            prior_vision_passes,
                            vision_timing,
                            0.0,
                            label="force_ocr",
                        )
                        force_vision = await asyncio.to_thread(
                            _finish_captured_mouse_candidates,
                            monitor_indices,
                            image_paths,
                            captured,
                            capture_s,
                            yolo_conf_threshold,
                            ocr_class_ids=fb_plan.ocr_class_ids,
                            refine_with_uia=False,
                            click_window=click_window,
                            caption_roi_screen=caption_roi_screen,
                            yolo_roi_screen=subtarget_yolo_roi,
                            landmark_geometry=ocr_fallback.landmark_geometry,
                            defer_ocr=False,
                            **_live_uia_scan_kwargs(sub_scan_needed),
                        )
                        (
                            monitor_indices,
                            image_paths,
                            captured,
                            yolo_detections,
                            force_timing,
                        ) = force_vision
                        _note_capture(captured)
                        capture_s = float(
                            force_timing.get("capture_s", capture_s)
                        )
                        for key in (
                            "yolo_s",
                            "line_s",
                            "uia_input_s",
                            "uia_scrollbar_s",
                            "uia_text_s",
                            "ocr_s",
                            "icon_ocr_retry_s",
                            "ocr_reused",
                            "ocr_fresh",
                            "ocr_roi",
                            "ocr_roi_pad",
                            "debug_layers",
                            "debug_layers_by_monitor",
                        ):
                            if key in force_timing:
                                vision_timing[key] = force_timing[key]
                        vision_timing["vision_path"] = "uia_yolo_subtarget"
                        _notify_replay_vision_path("uia_yolo_subtarget")
                        vision_timing["uia_first_hit"] = True
                        vision_timing["uia_yolo_subtarget_force_ocr"] = True
                        ocr_finished_for_subtarget = True
                    choose_efp_fallback = efp_fallback_det
                    if choose_efp_fallback is not None and require_ocr_input:
                        _log_info(
                            "move_mouse uia_yolo_subtarget skip_efp_fallback; "
                            "input hub requires OCR twin match"
                        )
                        choose_efp_fallback = None
                    # Refuse unlabeled EFP ocr_miss when OCR never ran.
                    if (
                        choose_efp_fallback is not None
                        and not ocr_finished_for_subtarget
                        and preferred_cls is not None
                    ):
                        _log_info(
                            "move_mouse uia_yolo_subtarget skip_efp_fallback; "
                            "OCR not finished for preferred twin"
                        )
                        choose_efp_fallback = None
                    opposite_toggle_det: UiDetection | None = None
                    if (
                        toggle_opposite_id is not None
                        and ocr_finished_for_subtarget
                    ):
                        toggle_classes = (
                            frozenset({int(preferred_cls)})
                            if preferred_cls is not None
                            else fb_plan.ocr_class_ids
                        )
                        target_icon_id = _toggle_subtarget_icon_id(fb_anchor)
                        target_hits = (
                            _in_hub_exact_icon_matches(
                                sub_hub,
                                yolo_detections,
                                target_icon_id,
                                ocr_class_ids=toggle_classes,
                            )
                            if target_icon_id
                            else []
                        )
                        if not target_hits:
                            opposite_hits = _in_hub_exact_icon_matches(
                                sub_hub,
                                yolo_detections,
                                toggle_opposite_id,
                                ocr_class_ids=toggle_classes,
                            )
                            if len(opposite_hits) == 1:
                                opposite_toggle_det = opposite_hits[0]
                    if opposite_toggle_det is not None:
                        chosen = opposite_toggle_det
                        method = "uia_yolo_subtarget_already_in_state"
                        uia_yolo_subtarget_chosen = chosen
                        uia_yolo_subtarget_method = method
                        skip_following_actions = True
                        skip_reason = f"already_in_state:{toggle_opposite_id}"
                        twin_containment_hub = uia_first_chosen
                        detections = _sort_detections_reading_order(
                            [*uia_dets, *yolo_detections, chosen]
                        )
                        _log_info(
                            "move_mouse uia_yolo_subtarget already_in_state "
                            f"anchor={fb_anchor!r} "
                            f"opposite={toggle_opposite_id!r} "
                            f"center=[{chosen.cx},{chosen.cy}] "
                            f"gate={list(sub_hub.bbox)!r}; "
                            "moving mouse and canceling following actions"
                        )
                    else:
                        chosen, method = _choose_uia_yolo_subtarget_in_hub(
                            hub=sub_hub,
                            labeled_detections=yolo_detections,
                            anchor=fb_anchor,
                            preferred_cls=preferred_cls,
                            efp_fallback=choose_efp_fallback,
                            ocr_class_ids=fb_plan.ocr_class_ids,
                        )
                        uia_yolo_subtarget_chosen = chosen
                        uia_yolo_subtarget_method = method
                        if chosen is not None:
                            twin_containment_hub = uia_first_chosen
                            adopted = _adopt_twin_glyph_offsets(
                                method=method,
                                ocr_fallback=sub_fb,
                            )
                            if adopted is not None:
                                (
                                    offset_dx,
                                    offset_dy,
                                    offset_from_twin_fallback,
                                ) = adopted
                        detections = _sort_detections_reading_order(
                            [
                                *uia_dets,
                                *yolo_detections,
                                *([chosen] if chosen is not None else []),
                            ]
                        )
                        if (
                            chosen is not None
                            and method == "uia_yolo_subtarget_efp_ocr"
                        ):
                            _log_info(
                                "move_mouse uia_yolo_subtarget_efp_ocr "
                                f"anchor={fb_anchor!r} "
                                f"center=[{chosen.cx},{chosen.cy}] "
                                f"gate={list(sub_hub.bbox)!r} "
                                f"text={chosen.text!r} "
                                f"icons={chosen.icons!r}"
                            )
                        elif (
                            chosen is not None
                            and method == "uia_yolo_subtarget_efp"
                        ):
                            _log_info(
                                "move_mouse uia_yolo_subtarget_efp "
                                f"center=[{chosen.cx},{chosen.cy}] "
                                f"gate={list(sub_hub.bbox)!r} "
                                "ocr_miss fallback "
                                f"recorded_name={recorded_efp_name!r} "
                                f"recorded_value={recorded_efp_value!r}"
                            )
                        elif chosen is not None:
                            _log_info(
                                "move_mouse uia_yolo_subtarget hit "
                                f"anchor={fb_anchor!r} "
                                f"center=[{chosen.cx},{chosen.cy}] "
                                f"text={chosen.text!r} "
                                f"icons={chosen.icons!r}"
                            )
                        else:
                            if (
                                str(uia_first_chosen.uia_control_type or "")
                                .strip()
                                .lower()
                                == "document"
                                and _fb_dx == 0
                                and _fb_dy == 0
                            ):
                                _log_info(
                                    "move_mouse uia_yolo_subtarget miss "
                                    f"anchor={fb_anchor!r} "
                                    f"hub={list(sub_hub.bbox)!r}; "
                                    "document hub subtarget miss; falling back to YOLO+OCR"
                                )
                                uia_first_chosen = None
                            else:
                                _log_info(
                                    "move_mouse uia_yolo_subtarget miss "
                                    f"anchor={fb_anchor!r} "
                                    f"hub={list(sub_hub.bbox)!r}; "
                                    "keeping UIA center"
                                )

    if uia_first_chosen is None:
        # Defer leftover OCR only when a UIA soft-select might skip it.
        # （YOLO+OCR）never commits via UIA, so OCR must run during capture
        # (and overlaps the parallel UIA replay-repair walk when present).
        # Nearby-landmark OCR after a UIA-first miss still keeps the amber path
        # on UIA; flip to YOLO+OCR only when the *click target* commits below.
        defer_ocr = bool(allow_uia_select)
        live_vision_path = (
            "uia" if (uia_first_measured or defer_ocr) else "yolo_ocr"
        )
        _notify_replay_phase(
            "選取 · YOLO" if defer_ocr else "選取 · OCR",
            vision_path=live_vision_path,
        )
        main_scan_needed, _main_scan_reason = _live_uia_scan_needed(
            instruction_text,
            nearby_objects,
            control_type_token,
            track_percent=track_percent,
        )
        if grabbed_frames:
            vision = await asyncio.to_thread(
                _finish_captured_mouse_candidates,
                monitor_indices,
                image_paths,
                captured,
                capture_s,
                yolo_conf_threshold,
                ocr_class_ids=vision_plan.ocr_class_ids,
                refine_with_uia=True,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                landmark_geometry=landmark_geometry,
                defer_ocr=False,
                **_live_uia_scan_kwargs(main_scan_needed),
            )
        else:
            vision = await asyncio.to_thread(
                _capture_and_detect_mouse_candidates,
                yolo_conf_threshold,
                ocr_class_ids=vision_plan.ocr_class_ids,
                refine_with_uia=vision_plan.refine_with_uia,
                click_window=click_window,
                caption_roi_screen=caption_roi_screen,
                landmark_geometry=landmark_geometry,
                defer_ocr=defer_ocr,
                **_live_uia_scan_kwargs(main_scan_needed),
            )
        monitor_indices, image_paths, captured, detections, vision_timing = vision
        _note_capture(captured)
        capture_s = float(vision_timing.get("capture_s", 0.0))
        if grabbed_frames:
            vision_timing["vision_path"] = live_vision_path
            _notify_replay_vision_path(live_vision_path)
            ocr_pendings = []
        else:
            vision_timing["vision_path"] = live_vision_path
            _notify_replay_vision_path(live_vision_path)
            ocr_pending_raw = vision_timing.pop("_ocr_pending", None)
            ocr_pendings = (
                list(ocr_pending_raw)
                if isinstance(ocr_pending_raw, list) and ocr_pending_raw
                else []
            )
            if (
                vision_timing.get("uia_first_pending")
                and not ocr_pendings
            ):
                _log_info(
                    "move_mouse ocr deferred flag set but _ocr_pending missing; "
                    "text OCR will not run"
                )

    def _timing_meta(*, select_s: float, select_phase: str) -> dict[str, Any]:
        timing_vision = dict(vision_timing)
        if uia_first_measured:
            timing_vision["uia_first_s"] = uia_first_s
        built = _build_move_mouse_timing(
            total_s=time.perf_counter() - total_started,
            capture_s=capture_s,
            vision=timing_vision,
            parse_s=parse_s,
            select_s=select_s,
            select_phase=select_phase,
            prior_passes=prior_vision_passes or None,
        )
        if yolo_prefetch is not None:
            # ``yolo_s`` above is only the time blocked on the prefetch; the
            # rest overlapped the UIA lookup.
            prefetch_fields = yolo_prefetch.timing_fields()
            built.update(prefetch_fields)
            _log_info(
                "move_mouse yolo prefetch summary "
                + " ".join(f"{k}={v}" for k, v in prefetch_fields.items())
            )
        return built

    # No-window callers still finish a deferred OCR pass. A click-window UIA hit
    # already set ``uia_first_chosen`` and must not be replaced.
    if (
        allow_uia_select
        and uia_first_chosen is None
        and ocr_pendings
        and detections
    ):
        uia_first_chosen, uia_first_reason = _try_uia_first_unique_select(
            detections,
            anchor=match_anchor,
            nearby_hints=nearby_hints,
            nearby_labels=nearby_labels,
            nearby_phrases=nearby_phrases,
            filter_by_control_type=filter_by_control_type,
            control_type_token=control_type_token,
            recorded_anchor=recorded_anchor_match,
            landmark_geometry=landmark_geometry,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            hub_source=hub_source,
            recorded_efp_parents=recorded_efp_parents,
        )
        if uia_first_chosen is None:
            _log_info(f"move_mouse uia_first miss reason={uia_first_reason}")
            # Still landmark/candidate labeling; path flips at YOLO target commit.
            pending_path = (
                "uia" if (uia_first_measured or allow_uia_select) else "yolo_ocr"
            )
            detections, vision_timing = await asyncio.to_thread(
                _finish_deferred_ocr_pendings,
                ocr_pendings,
                timing_base=vision_timing,
                vision_path=pending_path,
            )
            capture_s = float(vision_timing.get("capture_s", 0.0))
            vision_timing["vision_path"] = pending_path
            _notify_replay_vision_path(pending_path)
            _write_yolo_ocr_sidecars(
                captured, image_paths, detections, vision_timing
            )
            if detections:
                _log_info(
                    "move_mouse all_ocr_candidates (after deferred OCR):\n"
                    + _format_ui_candidates_text(detections, include_geometry=True)
                )
        else:
            # Soft-select recovered UIA; leftover OCR is skipped. Path stayed UIA
            # during the deferred YOLO capture — keep / reaffirm it here.
            vision_timing["uia_first_hit"] = True
            vision_timing["vision_path"] = "uia"
            vision_timing.pop("uia_first_pending", None)
            ocr_pendings = []
            _notify_replay_phase("選取 · EFP路徑", vision_path="uia")
            _log_info("move_mouse uia_first=hit; skipping leftover OCR")
    elif ocr_pendings and not detections:
        # Should not happen (pending implies partial candidates), but finish anyway.
        pending_path = (
            "uia" if (uia_first_measured or allow_uia_select) else "yolo_ocr"
        )
        detections, vision_timing = await asyncio.to_thread(
            _finish_deferred_ocr_pendings,
            ocr_pendings,
            timing_base=vision_timing,
            vision_path=pending_path,
        )
        capture_s = float(vision_timing.get("capture_s", 0.0))
        vision_timing["vision_path"] = pending_path
        ocr_pendings = []
    elif ocr_pendings and not allow_uia_select:
        # Safety net: （YOLO+OCR）normally runs OCR during capture (defer_ocr=
        # False). If a pending still arrives, finish it before select/repair.
        # After UIA-first, keep UIA on the badge until the target commits.
        pending_path = "uia" if uia_first_measured else "yolo_ocr"
        detections, vision_timing = await asyncio.to_thread(
            _finish_deferred_ocr_pendings,
            ocr_pendings,
            timing_base=vision_timing,
            vision_path=pending_path,
        )
        capture_s = float(vision_timing.get("capture_s", 0.0))
        vision_timing["vision_path"] = pending_path
        ocr_pendings = []
        _write_yolo_ocr_sidecars(
            captured, image_paths, detections, vision_timing
        )
        if detections:
            _log_info(
                "move_mouse all_ocr_candidates (after deferred OCR):\n"
                + _format_ui_candidates_text(detections, include_geometry=True)
            )

    if repair_yolo:
        from src.recorder.uia_replay_repair import attempt_uia_replay_repair

        if ocr_pendings:
            detections, vision_timing = await asyncio.to_thread(
                _finish_deferred_ocr_pendings,
                ocr_pendings,
                timing_base=vision_timing,
                vision_path="yolo_ocr",
            )
            capture_s = float(vision_timing.get("capture_s", 0.0))
            vision_timing["vision_path"] = "yolo_ocr"
            ocr_pendings = []
        assert repair_request is not None
        # Empty labeled pools: repair chooses via ElementFromPoint + OCR confirm.
        repaired = attempt_uia_replay_repair(
            repair_request,
            click_window,
            [],
            _labeled_ocr_confirm_boxes(detections),
            uia_scrollbar_boxes=[],
            uia_input_boxes=[],
            live_uia_snapshot=None,
        )
        if repaired is not None:
            gx, gy, repair_meta = repaired
            image_path = image_paths[0] if image_paths else ""
            repair_meta["anchor_instruction"] = instruction_text
            repair_meta["nearby_objects"] = nearby_phrases
            repair_meta["screenshot_path"] = image_path
            repair_meta["screenshot_paths"] = image_paths
            efp_s = repair_meta.get("element_from_point_s")
            if isinstance(efp_s, (int, float)) and not isinstance(efp_s, bool):
                vision_timing["element_from_point_s"] = float(efp_s)
            efp_n = repair_meta.get("element_from_point_n")
            if isinstance(efp_n, int) and not isinstance(efp_n, bool):
                vision_timing["element_from_point_n"] = int(efp_n)
            select_phase = "uia_replay_repair"
            # Same-run: YOLO already ran for this step — prefer a unique
            # in-box sub-target (expand glyph vs label) like later UIA runs.
            target_kind = str(repair_meta.get("target_kind") or "")
            bbox_raw = repair_meta.get("target_bbox")
            if (
                target_kind not in ("scrollbar", "input")
                and isinstance(bbox_raw, dict)
                and detections
            ):
                try:
                    uia_box = (
                        int(bbox_raw["x"]),
                        int(bbox_raw["y"]),
                        int(bbox_raw["w"]),
                        int(bbox_raw["h"]),
                    )
                except (KeyError, TypeError, ValueError):
                    uia_box = None
                if uia_box is not None and uia_box[2] > 0 and uia_box[3] > 0:
                    uia_shell = _detection_from_bbox(
                        uia_box,
                        YOLO_CLASS_TEXT,
                        text=str(repair_meta.get("target_text") or ""),
                        source="uia",
                    )
                    subtargets = _yolo_subtargets_inside_uia(
                        uia_shell,
                        detections,
                        match_anchor,
                        ocr_class_ids=vision_plan.ocr_class_ids,
                    )
                    if len(subtargets) == 1:
                        chosen = subtargets[0]
                        gx, gy = chosen.cx, chosen.cy
                        select_phase = "uia_yolo_subtarget"
                        repair_meta["selection_method"] = "uia_yolo_subtarget"
                        repair_meta["class_name"] = chosen.class_name
                        repair_meta["target_kind"] = chosen.class_name
                        repair_meta["target_text"] = chosen.text or ""
                        repair_meta["target_icons"] = chosen.icons or []
                        repair_meta["image_center"] = {"x": gx, "y": gy}
                        repair_meta["resolved_center"] = {"x": gx, "y": gy}
                        repair_meta["target_bbox"] = {
                            "x": chosen.bbox[0],
                            "y": chosen.bbox[1],
                            "w": chosen.bbox[2],
                            "h": chosen.bbox[3],
                        }
                        vision_timing["vision_path"] = "uia_yolo_subtarget"
                        _notify_replay_vision_path("uia_yolo_subtarget")
                        _log_info(
                            "move_mouse uia_replay_repair yolo_subtarget hit "
                            f"anchor={match_anchor!r} "
                            f"center=[{gx},{gy}] "
                            f"text={chosen.text!r} icons={chosen.icons!r}"
                        )
                    else:
                        _log_info(
                            "move_mouse uia_replay_repair yolo_subtarget miss "
                            f"anchor={match_anchor!r} n={len(subtargets)}; "
                            "keeping UIA repair center"
                        )
            repair_meta["timing"] = _timing_meta(
                select_s=0.0, select_phase=select_phase
            )
            return _pack(gx, gy, repair_meta)

    selection_method: str | None = None
    if uia_first_chosen is not None:
        select_started = time.perf_counter()
        if uia_yolo_subtarget_chosen is not None:
            chosen = uia_yolo_subtarget_chosen
            selection_method = uia_yolo_subtarget_method
            select_phase = uia_yolo_subtarget_method
            hub_for_twin = twin_containment_hub or uia_first_chosen
            # Twin center must stay inside the EFP hub; else discard twin.
            if (
                str(selection_method or "") != "uia_yolo_subtarget_efp_synth"
                and not _leaf_bbox_contains_point(
                    hub_for_twin.bbox, int(chosen.cx), int(chosen.cy)
                )
            ):
                _log_info(
                    "move_mouse twin center outside EFP hub; keeping hub "
                    f"twin=[{chosen.cx},{chosen.cy}] "
                    f"hub={list(hub_for_twin.bbox)!r}"
                )
                chosen = uia_first_chosen
                if uia_first_reason in (
                    "landmark_efp_hit",
                    "landmark_efp_synth_hit",
                    "landmark_efp_neighbor_hit",
                    "uia_data_item_name_hit",
                    "efp_path_hit",
                ):
                    selection_method = uia_first_reason
                    select_phase = uia_first_reason
                else:
                    selection_method = "uia_first_unique"
                    select_phase = "select_unique"
                if offset_from_twin_fallback:
                    offset_dx = 0
                    offset_dy = 0
                    offset_from_twin_fallback = False
                twin_containment_hub = None
            elif str(selection_method or "") in _TWIN_GLYPH_SUBTARGET_METHODS:
                twin_containment_hub = hub_for_twin
        else:
            chosen = uia_first_chosen
            if uia_first_reason in (
                "landmark_efp_hit",
                "landmark_efp_synth_hit",
                "landmark_efp_neighbor_hit",
                "uia_data_item_name_hit",
                "efp_path_hit",
            ):
                selection_method = uia_first_reason
                select_phase = uia_first_reason
            else:
                selection_method = "uia_first_unique"
                select_phase = "select_unique"
            # Twin-relative offset must not apply to a bare hub.
            if offset_from_twin_fallback:
                _log_info(
                    "move_mouse clear twin-relative offset on hub keep "
                    f"dx={offset_dx} dy={offset_dy}"
                )
                offset_dx = 0
                offset_dy = 0
                offset_from_twin_fallback = False
        idx = 0
        selected_text = chosen.text
        select_s = time.perf_counter() - select_started
        nearby_matches: list[UiDetection] = []
        # Jump to resolve / meta construction (same as unique path below).
        resolved_x = chosen.cx + offset_dx
        resolved_y = chosen.cy + offset_dy
        char_center: dict[str, int] | None = None
        if char_target:
            char_point = _resolve_char_target_point(
                chosen,
                captured,
                char_target,
                char_occurrence=char_occurrence,
            )
            if char_point is not None:
                resolved_x, resolved_y = char_point
                char_center = {"x": resolved_x, "y": resolved_y}
            else:
                _log_info(
                    "move_mouse char target fallback to anchor center "
                    f"char={char_target!r} occurrence={char_occurrence} "
                    f"anchor=[{chosen.cx},{chosen.cy}]"
                )
        elif track_percent is not None and chosen.class_name == "scrollbar":
            resolved_x, resolved_y = point_from_scrollbar_percent(
                chosen.bbox, track_percent
            )
        elif twin_containment_hub is not None and not _leaf_bbox_contains_point(
            twin_containment_hub.bbox, int(resolved_x), int(resolved_y)
        ):
            clamped_x, clamped_y, clamp_mode = _contain_twin_point_in_hub(
                resolved_x, resolved_y, twin_containment_hub.bbox
            )
            _log_info(
                "move_mouse clamp twin+offset into EFP hub "
                f"from=[{resolved_x},{resolved_y}] "
                f"to=[{clamped_x},{clamped_y}] mode={clamp_mode} "
                f"hub={list(twin_containment_hub.bbox)!r}"
            )
            resolved_x, resolved_y = clamped_x, clamped_y
            offset_dx = int(resolved_x) - int(chosen.cx)
            offset_dy = int(resolved_y) - int(chosen.cy)
        image_path = image_paths[0] if image_paths else ""
        overlay = _live_html_overlay_fields(
            chosen,
            detections,
            nearby_matches,
            nearby_hints,
        )
        meta = {
            "selected_index": idx,
            "class_name": chosen.class_name,
            "image_center": {"x": chosen.cx, "y": chosen.cy},
            "resolved_center": {"x": resolved_x, "y": resolved_y},
            "relative_offset": {"dx": offset_dx, "dy": offset_dy},
            "track_percent": track_percent,
            "char_target": char_target,
            "char_occurrence": char_occurrence,
            "anchor_instruction": instruction_text,
            "nearby_objects": nearby_phrases,
            "screenshot_path": image_path,
            "screenshot_paths": image_paths,
            "target_kind": chosen.class_name,
            "target_text": chosen.text or "",
            "target_icons": chosen.icons or [],
            "target_bbox": {
                "x": chosen.bbox[0],
                "y": chosen.bbox[1],
                "w": chosen.bbox[2],
                "h": chosen.bbox[3],
            },
            "peer_bboxes": overlay["peer_bboxes"],
            "landmarks": overlay["landmarks"],
            "selection_method": selection_method,
            "timing": _timing_meta(
                select_s=select_s, select_phase=select_phase
            ),
        }
        if selected_text is not None:
            meta["selected_text"] = selected_text
        if char_center is not None:
            meta["char_center"] = char_center
        return _pack(resolved_x, resolved_y, meta)

    # UIA-first missed (or never ran): the click target is now YOLO+OCR.
    # Landmark OCR above may have kept the amber path on UIA — flip only here.
    vision_timing["vision_path"] = "yolo_ocr"
    vision_timing["uia_first_hit"] = False
    _notify_replay_vision_path("yolo_ocr")

    if not detections:
        if similarity_match_required():
            _log_info(
                "move_mouse: no YOLO candidates; similarity match required, "
                "skipping Gemma ROI fallback"
            )
            return _pack(None)
        # Stage B: Gemma ROI → YOLO/OCR on crop → index pick.
        _log_info(
            "move_mouse: no YOLO candidates; trying Gemma ROI + YOLO-on-crop fallback"
        )
        from cua_mcp.gemma_roi_refine import resolve_target_via_gemma_roi

        select_started = time.perf_counter()
        grounded = await resolve_target_via_gemma_roi(
            instruction_text,
            image_paths=image_paths,
            monitor_indices=monitor_indices,
            captured=captured,
            yolo_conf_threshold=yolo_conf_threshold,
        )
        select_s = time.perf_counter() - select_started
        if grounded is None:
            _log_info("move_mouse: Gemma ROI fallback found nothing")
            return _pack(None)
        gx, gy, roi_meta = grounded
        gx = int(gx) + offset_dx
        gy = int(gy) + offset_dy
        meta = dict(roi_meta)
        meta["relative_offset"] = {"dx": offset_dx, "dy": offset_dy}
        meta["resolved_center"] = {"x": gx, "y": gy}
        meta["anchor_instruction"] = instruction_text
        meta["nearby_objects"] = nearby_phrases
        meta["char_target"] = char_target
        meta["char_occurrence"] = char_occurrence
        meta["track_percent"] = track_percent
        meta["timing"] = _timing_meta(select_s=select_s, select_phase="gemma_roi")
        return _pack(gx, gy, meta)

    anchor_matches, nearby_matches = _filter_mouse_candidates(
        detections,
        match_anchor,
        nearby_labels,
        recorded_anchor=recorded_anchor_match,
    )
    _log_info(
        f"move_mouse after_filter anchor={len(anchor_matches)} "
        f"nearby={len(nearby_matches)} "
        f"anchor={match_anchor!r} nearby_labels={nearby_phrases!r}"
    )
    _log_move_mouse_detections("after_filter anchor_matches", anchor_matches)
    _log_move_mouse_detections("after_filter nearby_matches", nearby_matches)

    _log_replay_nearby_landmark_coverage(detections, nearby_hints)

    selected_text: str | None = None
    select_phase = "select"
    select_started = time.perf_counter()
    is_offset_click = bool(offset_dx or offset_dy) or _is_relative_offset_position(
        instruction_text
    )

    # Empty-space / relative-offset clicks: prefer constellation over raw pixels.
    if (
        similarity_match_required()
        and landmark_geometry is not None
        and is_offset_click
    ):
        geom_hit = _resolve_with_landmark_geometry(
            detections,
            landmark_geometry,
            anchor=anchor,
            nearby_hints=nearby_hints,
            synth_only=True,
        )
        if geom_hit is not None:
            _geom_det, geom_point, geom_method = geom_hit
            if _synth_point_within_bounds(
                geom_point,
                captured=captured,
                click_window=click_window,
            ):
                select_s = time.perf_counter() - select_started
                _log_info(
                    "move_mouse: landmark geometry synth for offset click "
                    f"point=[{geom_point[0]},{geom_point[1]}] "
                    f"(ignoring raw pixel offset dx={offset_dx} dy={offset_dy})"
                )
                return _pack(_landmark_geometry_synth_meta(
                    point=geom_point,
                    offset_dx=0,
                    offset_dy=0,
                    track_percent=track_percent,
                    char_target=char_target,
                    char_occurrence=char_occurrence,
                    instruction_text=instruction_text,
                    nearby_phrases=nearby_phrases,
                    image_paths=image_paths,
                    selection_method=geom_method,
                    timing=_timing_meta(
                        select_s=select_s, select_phase=geom_method
                    ),
                ))
            _log_info(
                "move_mouse: landmark_geometry_synth_out_of_bounds "
                f"point=[{geom_point[0]},{geom_point[1]}] "
                "(offset click; continuing select)"
            )

    # On-object text + constellation: radius gate, then highest similarity.
    # Never synth-click text; miss falls through to top-similarity / LLM.
    used_geometry = False
    if (
        similarity_match_required()
        and landmark_geometry is not None
        and _anchor_is_text(anchor)
        and not is_offset_click
    ):
        text_hit = _resolve_text_anchor_with_landmark_geometry(
            detections,
            landmark_geometry,
            match_anchor=match_anchor,
            recorded_anchor=recorded_anchor_match,
        )
        if text_hit is not None:
            chosen, _geom_point, selection_method = text_hit
            idx = _index_or_append_detection(detections, chosen)
            select_phase = selection_method
            used_geometry = True
            _log_info(
                "move_mouse: text landmark geometry radius-similarity pick "
                f"center=[{chosen.cx},{chosen.cy}] method={selection_method} "
                f"anchor={match_anchor!r}"
            )

    if used_geometry:
        pass
    elif not anchor_matches:
        # On-object text anchors must still resolve via OCR/similarity (or the
        # radius-similarity path above). Non-text may still snap to a near-synth
        # detection / landmark-unique; bare constellation synth is refused.
        if (
            similarity_match_required()
            and _anchor_is_text(anchor)
            and not is_offset_click
        ):
            _log_info(
                "move_mouse: no similarity match for text anchor; "
                "failing step (no constellation synth for 文字)"
            )
            return _pack(None)
        if (
            similarity_match_required()
            and landmark_geometry is not None
            and not _anchor_is_text(anchor)
        ):
            geom_hit = _resolve_with_landmark_geometry(
                detections,
                landmark_geometry,
                anchor=anchor,
                nearby_hints=nearby_hints,
            )
            if geom_hit is not None:
                geom_det, geom_point, geom_method = geom_hit
                if geom_det is not None:
                    chosen = geom_det
                    idx = detections.index(geom_det)
                    selection_method = geom_method
                    select_phase = geom_method
                    _log_info(
                        "move_mouse: landmark geometry pick "
                        f"center=[{chosen.cx},{chosen.cy}] method={geom_method}"
                    )
                else:
                    # On-object: never click bare synth (empty-space uses
                    # synth_only above). Defend against stale (None, synth) hits.
                    _log_info(
                        "move_mouse: landmark_geometry_synth_refused "
                        f"point=[{geom_point[0]},{geom_point[1]}] "
                        "(on-object; no near detection)"
                    )
        unique = _unique_target_from_landmarks(
            detections,
            nearby_hints,
            anchor=anchor,
        )
        if unique is not None and selection_method is None:
            chosen = unique
            idx = detections.index(unique)
            selection_method = "landmark_unique"
            select_phase = "landmark_unique"
            _log_info(
                "move_mouse: landmark-unique fallback "
                f"center=[{chosen.cx},{chosen.cy}] "
                f"nearby_labels={nearby_phrases!r}"
            )
        elif selection_method is not None:
            pass
        elif similarity_match_required():
            _log_info(
                "move_mouse: no similarity anchor matches; similarity match required, "
                "skipping visual one-pass fallback"
            )
            return _pack(None)
        else:
            # Stage A: similarity miss but detections exist → Gemma pick among all.
            _log_info(
                "move_mouse: no similarity anchor matches; "
                "trying visual one-pass fallback over all detections"
            )
            from cua_mcp.gemma_roi_refine import pick_candidate_with_gemma

            try:
                idx, selected_text, chosen = await pick_candidate_with_gemma(
                    instruction_text,
                    detections,
                    image_paths,
                )
            except Exception as exc:
                _log_info(
                    "move_mouse: visual one-pass fallback failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                return _pack(None)
            selection_method = "visual_one_pass_fallback"
            select_phase = "visual_one_pass"
            _log_info(
                "move_mouse: visual one-pass fallback "
                f"index={idx} text={selected_text!r} center=[{chosen.cx},{chosen.cy}]"
            )
            nearby_matches = []
    else:
        before_nearby = len(anchor_matches)
        admitted_unknowns = _admit_unknown_icon_peers(
            detections,
            anchor_matches,
            nearby_matches,
            nearby_hints,
            anchor=anchor,
        )
        if admitted_unknowns:
            centers = ", ".join(f"({d.cx},{d.cy})" for d in admitted_unknowns)
            _log_info(
                "move_mouse: admitted blank unknown icon peers "
                f"count={len(admitted_unknowns)} centers=[{centers}] "
                f"labeled_anchors={before_nearby}"
            )
            anchor_matches = _merge_anchor_detections(
                anchor_matches, admitted_unknowns
            )
        after_admit = len(anchor_matches)
        anchor_matches = _prefilter_anchors_by_nearby(
            anchor_matches, nearby_matches, nearby_hints
        )
        if len(anchor_matches) != before_nearby or admitted_unknowns:
            _log_info(
                "move_mouse nearby prefilter "
                f"anchors {before_nearby} -> {after_admit} admitted -> "
                f"{len(anchor_matches)} nearby_labels={nearby_phrases!r}"
            )
        _log_move_mouse_detections("anchors_after_nearby", anchor_matches)

        # Cache replay with recorded constellation: prefer geometry over LLM pick
        # (e.g. multiple 輸入欄 class matches). On-object text uses the
        # radius-similarity path above (never synth among anchors).
        # When recorded ElementFromPoint Name/Value is present, verify (and
        # retry nearer candidates) before committing the geometry pick.
        if (
            similarity_match_required()
            and landmark_geometry is not None
            and not _anchor_is_text(anchor)
            and not is_offset_click
        ):
            geom_hit = _resolve_with_landmark_geometry(
                detections,
                landmark_geometry,
                anchor=anchor,
                nearby_hints=nearby_hints,
                candidate_pool=anchor_matches,
            )
            if geom_hit is not None:
                geom_det, geom_point, geom_method = geom_hit
                efp_present = _recorded_efp_present(
                    recorded_efp_name, recorded_efp_value
                )
                hard_efp = _efp_gate_required_for_hub(
                    instruction=instruction_text,
                    anchor=match_anchor or anchor,
                    control_type_token=control_type_token,
                    recorded_efp_name=recorded_efp_name,
                    recorded_efp_value=recorded_efp_value,
                )
                if hard_efp and uia_snapshot_was_empty:
                    # Dead UIA tree: do not let empty ElementFromPoint veto OCR.
                    hard_efp = False
                    _log_info(
                        "move_mouse: soft EFP gate after empty UIA snapshot "
                        f"vision_mode={vision_mode!r}"
                    )
                skip_geom_after_hard_miss = False
                if efp_present:
                    efp_det, efp_point, efp_reason = (
                        _verify_geometry_candidates_with_efp(
                            list(anchor_matches),
                            synth=geom_point,
                            geom_det=geom_det,
                            recorded_name=recorded_efp_name,
                            recorded_value=recorded_efp_value,
                            control_type_token=control_type_token,
                            recorded_efp_parents=recorded_efp_parents,
                        )
                    )
                    if efp_reason == "hit" and efp_det is not None:
                        chosen = efp_det
                        idx = _index_or_append_detection(detections, efp_det)
                        selection_method = "landmark_geometry_efp_pick"
                        select_phase = selection_method
                        used_geometry = True
                        _log_info(
                            "move_mouse: landmark geometry EFP pick among anchors "
                            f"center=[{chosen.cx},{chosen.cy}] "
                            f"pool={len(anchor_matches)}"
                        )
                    elif efp_reason == "synth_hit" and efp_point is not None:
                        efp_resolved = (
                            int(efp_point[0]) + int(offset_dx),
                            int(efp_point[1]) + int(offset_dy),
                        )
                        if _synth_point_within_bounds(
                            efp_resolved,
                            captured=captured,
                            click_window=click_window,
                        ):
                            select_s = time.perf_counter() - select_started
                            _log_info(
                                "move_mouse: landmark geometry EFP synth among anchors "
                                f"point=[{efp_point[0]},{efp_point[1]}] "
                                f"pool={len(anchor_matches)}"
                            )
                            return _pack(_landmark_geometry_synth_meta(
                                point=efp_point,
                                offset_dx=offset_dx,
                                offset_dy=offset_dy,
                                track_percent=track_percent,
                                char_target=char_target,
                                char_occurrence=char_occurrence,
                                instruction_text=instruction_text,
                                nearby_phrases=nearby_phrases,
                                image_paths=image_paths,
                                selection_method="landmark_geometry_efp_synth",
                                timing=_timing_meta(
                                    select_s=select_s,
                                    select_phase="landmark_geometry_efp_synth",
                                ),
                            ))
                        _log_info(
                            "move_mouse: landmark_geometry_synth_out_of_bounds "
                            f"point=[{efp_resolved[0]},{efp_resolved[1]}] "
                            "(efp synth; continuing select)"
                        )
                        skip_geom_after_hard_miss = True
                    elif hard_efp:
                        _log_info(
                            "move_mouse: landmark_geometry_efp_miss among anchors "
                            f"vision_mode={vision_mode!r} pool={len(anchor_matches)}"
                        )
                        if vision_mode == "uia":
                            # Geometry/UIA locate failed Name/Value gate.
                            return _pack(None)
                        # yolo_ocr hard gate: skip geometry commit; continue select.
                        skip_geom_after_hard_miss = True
                    else:
                        _log_info(
                            "move_mouse: landmark_geometry_efp_miss soft_input_hub "
                            f"vision_mode={vision_mode!r} pool={len(anchor_matches)}; "
                            "commit geometry without EFP"
                        )
                if not used_geometry and not skip_geom_after_hard_miss:
                    if geom_det is not None:
                        chosen = geom_det
                        idx = detections.index(geom_det)
                        selection_method = geom_method
                        select_phase = geom_method
                        used_geometry = True
                        _log_info(
                            "move_mouse: landmark geometry pick among anchors "
                            f"center=[{chosen.cx},{chosen.cy}] method={geom_method} "
                            f"pool={len(anchor_matches)}"
                        )
                    else:
                        _log_info(
                            "move_mouse: landmark_geometry_synth_refused "
                            f"point=[{geom_point[0]},{geom_point[1]}] "
                            f"pool={len(anchor_matches)} "
                            "(on-object; no near detection)"
                        )

        selection_done = bool(used_geometry)
        if (
            not selection_done
            and _recorded_efp_present(recorded_efp_name, recorded_efp_value)
            and anchor_matches
        ):
            # Recorded press-time Name/Value: prefer live EFP among the shortlist.
            # Input/scrollbar hubs soft-miss into unique/LLM; labeled hubs hard-fail.
            hard_efp = _efp_gate_required_for_hub(
                instruction=instruction_text,
                anchor=match_anchor or anchor,
                control_type_token=control_type_token,
                recorded_efp_name=recorded_efp_name,
                recorded_efp_value=recorded_efp_value,
            )
            if hard_efp and uia_snapshot_was_empty:
                hard_efp = False
                _log_info(
                    "move_mouse: soft EFP gate after empty UIA snapshot "
                    f"vision_mode={vision_mode!r} pool={len(anchor_matches)}"
                )
            mean_cx = int(
                round(sum(int(d.cx) for d in anchor_matches) / len(anchor_matches))
            )
            mean_cy = int(
                round(sum(int(d.cy) for d in anchor_matches) / len(anchor_matches))
            )
            efp_det, _efp_point, efp_reason = _verify_geometry_candidates_with_efp(
                list(anchor_matches),
                synth=(mean_cx, mean_cy),
                geom_det=None,
                recorded_name=recorded_efp_name,
                recorded_value=recorded_efp_value,
                control_type_token=control_type_token,
                recorded_efp_parents=recorded_efp_parents,
            )
            if efp_reason == "hit" and efp_det is not None:
                chosen = efp_det
                idx = _index_or_append_detection(detections, efp_det)
                selection_method = "anchor_efp_pick"
                select_phase = selection_method
                selection_done = True
                _log_info(
                    "move_mouse: anchor_efp_pick "
                    f"center=[{chosen.cx},{chosen.cy}] pool={len(anchor_matches)}"
                )
                # Refine to in-hub YOLO/OCR twin when available; apply twin offset.
                empty_efp_space = bool(
                    (
                        bool(offset_dx or offset_dy)
                        or _is_relative_offset_position(instruction_text)
                    )
                    and not _recorded_efp_present(
                        recorded_efp_name, recorded_efp_value
                    )
                )
                hub_fb: Any | None = None
                if ocr_fallback is not None and not empty_efp_space:
                    hub_fb, hub_fb_reason = _select_in_hub_twin(
                        ocr_fallback,
                        tuple(int(v) for v in chosen.bbox),
                    )
                    if hub_fb is None:
                        _log_info(
                            "move_mouse: anchor_efp_pick twin skipped: "
                            f"{hub_fb_reason}"
                        )
                        if offset_from_twin_fallback:
                            offset_dx = 0
                            offset_dy = 0
                            offset_from_twin_fallback = False
                if hub_fb is not None:
                    fb_anchor_ref = str(
                        parse_mouse_target_instruction(
                            str(hub_fb.instruction or "")
                        )[0]
                        or ""
                    )
                    preferred_cls = _uia_yolo_subtarget_preferred_class(
                        fb_anchor_ref
                    )
                    twin, twin_method = _choose_uia_yolo_subtarget_in_hub(
                        hub=chosen,
                        labeled_detections=list(detections),
                        anchor=fb_anchor_ref,
                        preferred_cls=preferred_cls,
                        efp_fallback=None,
                        ocr_class_ids=(
                            frozenset({int(preferred_cls)})
                            if preferred_cls is not None
                            else None
                        ),
                    )
                    if twin is not None and _leaf_bbox_contains_point(
                        chosen.bbox, int(twin.cx), int(twin.cy)
                    ):
                        hub_before_twin = chosen
                        chosen = twin
                        idx = _index_or_append_detection(detections, twin)
                        selection_method = twin_method
                        select_phase = twin_method
                        twin_containment_hub = hub_before_twin
                        adopted = _adopt_twin_glyph_offsets(
                            method=twin_method,
                            ocr_fallback=hub_fb,
                        )
                        if adopted is not None:
                            offset_dx, offset_dy, offset_from_twin_fallback = (
                                adopted
                            )
                        _log_info(
                            "move_mouse: anchor_efp_pick twin refine "
                            f"method={twin_method} "
                            f"center=[{chosen.cx},{chosen.cy}] "
                            f"offset=[{offset_dx},{offset_dy}]"
                        )
                    elif offset_from_twin_fallback:
                        _log_info(
                            "move_mouse: anchor_efp_pick no unique twin; "
                            "clear twin-relative offset on hub "
                            f"dx={offset_dx} dy={offset_dy}"
                        )
                        offset_dx = 0
                        offset_dy = 0
                        offset_from_twin_fallback = False
            elif hard_efp:
                soft_painted_icon = _soft_efp_miss_for_painted_icon(
                    instruction=instruction_text,
                    anchor=match_anchor or anchor,
                    control_type_token=control_type_token,
                    recorded_efp_name=recorded_efp_name,
                    anchor_matches=list(anchor_matches),
                )
                if soft_painted_icon:
                    _log_info(
                        "move_mouse: anchor_efp_miss soft_painted_icon "
                        f"pool={len(anchor_matches)} "
                        f"recorded_name={recorded_efp_name!r} "
                        f"recorded_value={recorded_efp_value!r}; continue select"
                    )
                else:
                    _log_info(
                        "move_mouse: anchor_efp_miss "
                        f"pool={len(anchor_matches)} "
                        f"recorded_name={recorded_efp_name!r} "
                        f"recorded_value={recorded_efp_value!r}"
                    )
                    return _pack(None)
            else:
                _log_info(
                    "move_mouse: anchor_efp_miss soft_input_hub "
                    f"pool={len(anchor_matches)} "
                    f"recorded_name={recorded_efp_name!r} "
                    f"recorded_value={recorded_efp_value!r}; continue select"
                )
        if not selection_done:
            if len(anchor_matches) == 1:
                idx = 0
                chosen = anchor_matches[0]
                select_phase = "select_unique"
                _log_info(
                    "move_mouse: single anchor candidate after filter; "
                    "skipping LLM pick"
                )
            else:
                pool_idx, selected_text = await _select_center_with_llm(
                    anchor,
                    anchor_matches,
                    image_paths,
                    neighbor_candidates=nearby_matches,
                    nearby_labels=nearby_phrases,
                )
                idx = pool_idx
                chosen = anchor_matches[pool_idx]
                select_phase = "llm_pick"
                _log_info(
                    f"move_mouse: LLM picked index={pool_idx} "
                    f"text={selected_text!r} center=[{chosen.cx},{chosen.cy}]"
                )
    select_s = time.perf_counter() - select_started

    # similar_function_describe runs on move_mouse_visual only (see visual_mouse.py).

    if (
        offset_from_twin_fallback
        and str(selection_method or "") not in _TWIN_GLYPH_SUBTARGET_METHODS
        and twin_containment_hub is None
    ):
        _log_info(
            "move_mouse clear twin-relative offset without twin commit "
            f"dx={offset_dx} dy={offset_dy} method={selection_method!r}"
        )
        offset_dx = 0
        offset_dy = 0
        offset_from_twin_fallback = False

    resolved_x = chosen.cx + offset_dx
    resolved_y = chosen.cy + offset_dy
    char_center: dict[str, int] | None = None
    if char_target:
        char_point = _resolve_char_target_point(
            chosen,
            captured,
            char_target,
            char_occurrence=char_occurrence,
        )
        if char_point is not None:
            resolved_x, resolved_y = char_point
            char_center = {"x": resolved_x, "y": resolved_y}
            _log_info(
                "move_mouse char target applied "
                f"char={char_target!r} occurrence={char_occurrence} "
                f"resolved=[{resolved_x},{resolved_y}]"
            )
        else:
            _log_info(
                "move_mouse char target fallback to anchor center "
                f"char={char_target!r} occurrence={char_occurrence} "
                f"anchor=[{chosen.cx},{chosen.cy}]"
            )
    elif track_percent is not None:
        scrollbar = chosen
        if chosen.class_name != "scrollbar":
            scrollbar = next(
                (det for det in anchor_matches if det.class_name == "scrollbar"),
                chosen,
            )
        if scrollbar.class_name == "scrollbar":
            resolved_x, resolved_y = point_from_scrollbar_percent(
                scrollbar.bbox, track_percent
            )
            chosen = scrollbar
            _log_info(
                "move_mouse scrollbar track percent applied "
                f"percent={track_percent} "
                f"bbox={list(scrollbar.bbox)} "
                f"resolved=[{resolved_x},{resolved_y}]"
            )
        elif offset_dx or offset_dy:
            _log_info(
                "move_mouse relative offset applied "
                f"dx={offset_dx} dy={offset_dy} "
                f"anchor=[{chosen.cx},{chosen.cy}] resolved=[{resolved_x},{resolved_y}]"
            )
    elif offset_dx or offset_dy:
        _log_info(
            "move_mouse relative offset applied "
            f"dx={offset_dx} dy={offset_dy} "
            f"anchor=[{chosen.cx},{chosen.cy}] resolved=[{resolved_x},{resolved_y}]"
        )

    if twin_containment_hub is not None and not _leaf_bbox_contains_point(
        twin_containment_hub.bbox, int(resolved_x), int(resolved_y)
    ):
        clamped_x, clamped_y, clamp_mode = _contain_twin_point_in_hub(
            resolved_x, resolved_y, twin_containment_hub.bbox
        )
        _log_info(
            "move_mouse clamp twin+offset into EFP hub "
            f"from=[{resolved_x},{resolved_y}] "
            f"to=[{clamped_x},{clamped_y}] mode={clamp_mode} "
            f"hub={list(twin_containment_hub.bbox)!r}"
        )
        resolved_x, resolved_y = clamped_x, clamped_y
        offset_dx = int(resolved_x) - int(chosen.cx)
        offset_dy = int(resolved_y) - int(chosen.cy)

    # YOLO+OCR fallthrough: same EFP Name/Value + parents gate as UIA-first.
    # Labeled hubs hard-fail; input/scrollbar keep soft Name/Value but parents
    # still veto. Empty UIA snapshot softens Name/Value only.
    if _recorded_efp_sidecar_present(
        recorded_efp_name,
        recorded_efp_value,
        recorded_efp_parents,
        recorded_efp_control_type,
        recorded_efp_toggle_state,
    ):
        hard_nv = _efp_gate_required_for_hub(
            instruction=instruction_text,
            anchor=match_anchor or anchor,
            control_type_token=control_type_token,
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
        )
        if hard_nv and uia_snapshot_was_empty:
            hard_nv = False
            _log_info(
                "move_mouse: soft YOLO EFP name/value after empty UIA snapshot "
                f"vision_mode={vision_mode!r} center=[{chosen.cx},{chosen.cy}]"
            )
        gate_hwnd: int | None = None
        if click_window:
            try:
                from src.recorder.window_snapshot import find_matching_click_window

                live_win = find_matching_click_window(click_window)
                if live_win is not None and int(live_win.hwnd or 0) > 0:
                    gate_hwnd = int(live_win.hwnd)
            except Exception:
                gate_hwnd = None
        if not _efp_identity_and_parents_agree_at(
            int(chosen.cx),
            int(chosen.cy),
            recorded_efp_name=recorded_efp_name,
            recorded_efp_value=recorded_efp_value,
            recorded_efp_parents=recorded_efp_parents,
            recorded_efp_control_type=recorded_efp_control_type,
            recorded_efp_toggle_state=recorded_efp_toggle_state,
            hwnd=gate_hwnd,
            require_name_value=hard_nv,
            log_prefix="move_mouse yolo_ocr_efp_gate",
        ):
            _log_info(
                "move_mouse: yolo_ocr_efp_gate_miss "
                f"center=[{chosen.cx},{chosen.cy}] "
                f"phase={select_phase!r} "
                f"recorded_name={recorded_efp_name!r} "
                f"recorded_value={recorded_efp_value!r} "
                f"require_name_value={hard_nv}"
            )
            return _pack(None)

    image_path = image_paths[0] if image_paths else ""
    overlay = _live_html_overlay_fields(
        chosen,
        detections,
        nearby_matches,
        nearby_hints,
    )
    meta: dict[str, Any] = {
        "selected_index": idx,
        "class_name": chosen.class_name,
        "image_center": {"x": chosen.cx, "y": chosen.cy},
        "resolved_center": {"x": resolved_x, "y": resolved_y},
        "relative_offset": {"dx": offset_dx, "dy": offset_dy},
        "track_percent": track_percent,
        "char_target": char_target,
        "char_occurrence": char_occurrence,
        "anchor_instruction": instruction_text,
        "nearby_objects": nearby_phrases,
        "screenshot_path": image_path,
        "screenshot_paths": image_paths,
        "target_kind": chosen.class_name,
        "target_text": chosen.text or "",
        "target_icons": chosen.icons or [],
        "target_bbox": {
            "x": chosen.bbox[0],
            "y": chosen.bbox[1],
            "w": chosen.bbox[2],
            "h": chosen.bbox[3],
        },
        "peer_bboxes": overlay["peer_bboxes"],
        "landmarks": overlay["landmarks"],
        "timing": _timing_meta(select_s=select_s, select_phase=select_phase),
    }
    if selected_text is not None:
        meta["selected_text"] = selected_text
    if char_center is not None:
        meta["resolved_char_center"] = char_center
    if selection_method is not None:
        meta["selection_method"] = selection_method
    return _pack(resolved_x, resolved_y, meta)
