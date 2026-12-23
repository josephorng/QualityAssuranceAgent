"""Vision timing payloads and replay phase/path/target notifications."""

from __future__ import annotations

from typing import Any

from cua_mcp.instruction_offset import (
    parse_mouse_target_instruction,
)
from src.common.run_control import (
    notify_step_progress,
    notify_step_targets,
    notify_step_vision_path,
)


def _round_timing_s(value: float) -> float:
    return round(max(0.0, float(value)), 3)


def _normalize_ocr_roi_xywh(raw: Any) -> list[int] | None:
    """Return image-local ``[x, y, w, h]`` when ``raw`` is a 4-number ROI."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        return [int(v) for v in raw]
    except (TypeError, ValueError):
        return None


def _vision_roi_fields(vision: dict[str, Any]) -> dict[str, Any]:
    """Pull ``ocr_roi`` / ``ocr_rois`` from a vision timing dict for tool results."""
    out: dict[str, Any] = {}
    single = _normalize_ocr_roi_xywh(vision.get("ocr_roi"))
    if single is not None:
        out["ocr_roi"] = single
    raw_list = vision.get("ocr_rois")
    if isinstance(raw_list, list):
        rois = [
            roi
            for item in raw_list
            for roi in (_normalize_ocr_roi_xywh(item),)
            if roi is not None
        ]
        if rois:
            out["ocr_rois"] = rois
            if "ocr_roi" not in out and len(rois) == 1:
                out["ocr_roi"] = rois[0]
    pad = vision.get("ocr_roi_pad")
    if isinstance(pad, (int, float)):
        out["ocr_roi_pad"] = int(pad)
    return out


def _ocr_reuse_count_fields(source: dict[str, Any]) -> dict[str, int]:
    """Copy OCR box reuse / UIA text-assist counts when present as integers."""
    out: dict[str, int] = {}
    for key in (
        "ocr_reused",
        "ocr_fresh",
        "uia_text_orphans",
        "uia_text_ocr_skipped",
    ):
        raw = source.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int):
            continue
        out[key] = int(raw)
    return out


def _timing_payload_with_roi(
    *,
    yolo_s: float,
    line_s: float,
    ocr_s: float,
    total_s: float,
    ocr_roi: tuple[int, int, int, int] | None = None,
    ocr_roi_pad: int | None = None,
    ocr_reused: int | None = None,
    ocr_fresh: int | None = None,
    uia_text_orphans: int | None = None,
    uia_text_ocr_skipped: int | None = None,
    icon_ocr_retry_s: float = 0.0,
    uia_input_s: float = 0.0,
    uia_scrollbar_s: float = 0.0,
    uia_text_s: float = 0.0,
) -> dict[str, Any]:
    """Build a per-monitor vision timing dict, optionally including the OCR ROI."""
    payload: dict[str, Any] = {
        "yolo_s": yolo_s,
        "line_s": line_s,
        "uia_input_s": uia_input_s,
        "uia_scrollbar_s": uia_scrollbar_s,
        "uia_text_s": uia_text_s,
        "ocr_s": ocr_s,
        "icon_ocr_retry_s": icon_ocr_retry_s,
        "total_s": total_s,
    }
    roi = _normalize_ocr_roi_xywh(ocr_roi)
    if roi is not None:
        payload["ocr_roi"] = roi
    if ocr_roi_pad is not None:
        payload["ocr_roi_pad"] = int(ocr_roi_pad)
    if ocr_reused is not None:
        payload["ocr_reused"] = int(ocr_reused)
    if ocr_fresh is not None:
        payload["ocr_fresh"] = int(ocr_fresh)
    if uia_text_orphans is not None:
        payload["uia_text_orphans"] = int(uia_text_orphans)
    if uia_text_ocr_skipped is not None:
        payload["uia_text_ocr_skipped"] = int(uia_text_ocr_skipped)
    return payload


def _notify_replay_phase(
    phase: str,
    *,
    vision_path: str | None = None,
) -> None:
    """Publish a coarse live phase for the replay「重播中」badge (best-effort).

    When ``vision_path`` is set, also publish the UIA / YOLO+OCR row so the
    amber badge shows which select path the current action is under.
    """
    if vision_path is not None:
        _notify_replay_vision_path(vision_path)
    try:
        notify_step_progress(phase)
    except Exception:
        pass


def _replay_vision_path_label(vision_path: str | None) -> str:
    """Map ``timing.vision_path`` to the amber-badge label (UIA / YOLO+OCR)."""
    key = str(vision_path or "").strip().lower()
    if key == "yolo_ocr":
        return "YOLO+OCR"
    if key == "uia" or key.startswith("uia_"):
        return "UIA"
    return ""


def _notify_replay_vision_path(vision_path: str | None) -> None:
    """Publish the live resolve path for the replay「重播中」badge (best-effort)."""
    label = _replay_vision_path_label(vision_path)
    if not label:
        return
    try:
        notify_step_vision_path(label)
    except Exception:
        pass


def _truncate_overlay_target(text: str, *, max_len: int = 36) -> str:
    cleaned = " ".join(str(text or "").split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _replay_primary_targets_for_overlay(
    *,
    parsed_anchor: str,
    anchor_text: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    ocr_fallback: Any | None = None,
) -> tuple[str, str]:
    """Return ``(efp_target, yolo_ocr_target)`` labels for the amber replay badge.

    ``parsed_anchor`` is the anchor already produced by the locator's own
    instruction parse, so this does not re-parse the instruction.
    """
    efp_raw = str(recorded_efp_name or "").strip() or str(recorded_efp_value or "").strip()
    efp_target = _truncate_overlay_target(efp_raw)

    yolo_raw = ""
    if ocr_fallback is not None:
        fb_inst = str(getattr(ocr_fallback, "instruction", "") or "").strip()
        if fb_inst:
            try:
                fb_anchor = parse_mouse_target_instruction(fb_inst)[0]
            except Exception:
                fb_anchor = ""
            yolo_raw = str(fb_anchor or "").strip() or fb_inst
    if not yolo_raw:
        yolo_raw = str(anchor_text or "").strip() or str(parsed_anchor or "").strip()
    yolo_target = _truncate_overlay_target(yolo_raw)
    return efp_target, yolo_target


def _notify_replay_primary_targets(
    *,
    parsed_anchor: str,
    anchor_text: str | None = None,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    ocr_fallback: Any | None = None,
) -> None:
    """Publish EFP and YOLO+OCR primary targets for the amber replay badge."""
    efp_target, yolo_target = _replay_primary_targets_for_overlay(
        parsed_anchor=parsed_anchor,
        anchor_text=anchor_text,
        recorded_efp_name=recorded_efp_name,
        recorded_efp_value=recorded_efp_value,
        ocr_fallback=ocr_fallback,
    )
    try:
        notify_step_targets(efp_target, yolo_target)
    except Exception:
        pass


def _add_vision_phase_timing(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Accumulate YOLO/line/OCR phase seconds (and ROIs) from one monitor into ``dst``."""
    for key in (
        "yolo_s",
        "line_s",
        "uia_input_s",
        "uia_scrollbar_s",
        "uia_text_s",
        "ocr_s",
        "icon_ocr_retry_s",
        "total_s",
    ):
        raw = src.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            dst[key] = float(dst.get(key, 0.0)) + float(raw)
    for key in (
        "ocr_reused",
        "ocr_fresh",
        "uia_text_orphans",
        "uia_text_ocr_skipped",
    ):
        raw = src.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int):
            continue
        previous = dst.get(key, 0)
        if isinstance(previous, bool) or not isinstance(previous, int):
            previous = 0
        dst[key] = int(previous) + int(raw)
    roi = _normalize_ocr_roi_xywh(src.get("ocr_roi"))
    if roi is not None:
        rois = dst.setdefault("ocr_rois", [])
        if isinstance(rois, list):
            rois.append(roi)
        if "ocr_roi" not in dst:
            dst["ocr_roi"] = roi
    if "ocr_roi_pad" not in dst:
        pad = src.get("ocr_roi_pad")
        if isinstance(pad, (int, float)):
            dst["ocr_roi_pad"] = int(pad)


_FOLDED_PASS_KEYS: tuple[str, ...] = (
    "yolo_s",
    "line_s",
    "uia_input_s",
    "uia_scrollbar_s",
    "uia_text_s",
    "ocr_s",
    "icon_ocr_retry_s",
)


def _vision_pass_wall_s(vision: dict[str, Any]) -> float:
    """Wall seconds of one vision pass: YOLO overlaps the live UIA FindAll."""
    def _f(key: str) -> float:
        raw = vision.get(key, 0.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return 0.0
        return float(raw)

    return (
        max(_f("yolo_s"), _f("uia_input_s"), _f("uia_scrollbar_s"))
        + _f("line_s")
        + _f("uia_text_s")
        + _f("ocr_s")
        + _f("icon_ocr_retry_s")
    )


def _fold_prior_vision_pass(
    acc: dict[str, Any],
    vision: dict[str, Any],
    capture_s: float,
    *,
    label: str,
) -> None:
    """Bank a vision pass that is about to be replaced into ``acc``."""
    for key in _FOLDED_PASS_KEYS:
        raw = vision.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            acc[key] = float(acc.get(key, 0.0)) + float(raw)
    wall = _vision_pass_wall_s(vision)
    acc["capture_s"] = float(acc.get("capture_s", 0.0)) + float(capture_s)
    acc["wall_s"] = float(acc.get("wall_s", 0.0)) + wall
    acc["passes"] = int(acc.get("passes", 0)) + 1


def _build_move_mouse_timing(
    *,
    total_s: float,
    capture_s: float,
    vision: dict[str, Any],
    parse_s: float,
    select_s: float,
    select_phase: str = "select",
    prior_passes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Structured timing for move_mouse / check_object_exists tool results.

    ``prior_passes`` holds phase seconds from vision passes that were superseded
    (see :func:`_fold_prior_vision_pass`); they are added to the phase totals so
    the reported phases cover the whole wall-clock. ``other_s`` is the leftover
    (sleeps, window match, JSON/OCR-cache work, etc.) after overlap-aware
    accounting (YOLO runs in parallel with the live UIA FindAll).
    """
    prior = prior_passes or {}

    def _pv(key: str) -> float:
        raw = prior.get(key, 0.0)
        extra = (
            float(raw)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool)
            else 0.0
        )
        return float(vision.get(key, 0.0)) + extra

    yolo_s = _round_timing_s(_pv("yolo_s"))
    line_s = _round_timing_s(_pv("line_s"))
    uia_first_s = _round_timing_s(float(vision.get("uia_first_s", 0.0)))
    uia_input_s = _round_timing_s(_pv("uia_input_s"))
    uia_scrollbar_s = _round_timing_s(_pv("uia_scrollbar_s"))
    uia_text_s = _round_timing_s(_pv("uia_text_s"))
    element_from_point_s = _round_timing_s(
        float(vision.get("element_from_point_s", 0.0))
    )
    ocr_s = _round_timing_s(_pv("ocr_s"))
    icon_ocr_retry_s = _round_timing_s(_pv("icon_ocr_retry_s"))
    vision_passes = 1 + int(prior.get("passes", 0) or 0)
    accounted_s = (
        float(capture_s)
        + float(prior.get("capture_s", 0.0) or 0.0)
        + float(vision.get("uia_first_s", 0.0))
        + _vision_pass_wall_s(vision)
        + float(prior.get("wall_s", 0.0) or 0.0)
        + float(element_from_point_s)
        + float(parse_s)
        + float(select_s)
    )
    capture_s = _round_timing_s(
        float(capture_s) + float(prior.get("capture_s", 0.0) or 0.0)
    )
    other_s = _round_timing_s(max(0.0, float(total_s) - accounted_s))
    parse_s = _round_timing_s(parse_s)
    select_s = _round_timing_s(select_s)
    total_s = _round_timing_s(total_s)
    roi_fields = _vision_roi_fields(vision)
    reuse_fields = _ocr_reuse_count_fields(vision)
    yolo_phase: dict[str, Any] = {"name": "yolo", "seconds": yolo_s, **roi_fields}
    ocr_phase: dict[str, Any] = {"name": "ocr", "seconds": ocr_s, **roi_fields, **reuse_fields}
    efp_phase: dict[str, Any] = {
        "name": "element_from_point",
        "seconds": element_from_point_s,
    }
    efp_n = vision.get("element_from_point_n")
    if isinstance(efp_n, int) and not isinstance(efp_n, bool):
        efp_phase["calls"] = int(efp_n)
    phases: list[dict[str, Any]] = [
        {"name": "capture", "seconds": capture_s},
        {"name": "uia_first", "seconds": uia_first_s},
        yolo_phase,
        {"name": "line_refine", "seconds": line_s, **roi_fields},
        {"name": "uia_input", "seconds": uia_input_s, **roi_fields},
        {"name": "uia_scrollbar", "seconds": uia_scrollbar_s, **roi_fields},
        {"name": "uia_text", "seconds": uia_text_s, **roi_fields},
        ocr_phase,
        {"name": "icon_ocr_retry", "seconds": icon_ocr_retry_s},
        efp_phase,
        {"name": "other_unmeasured", "seconds": other_s},
        {"name": "parse_instruction", "seconds": parse_s, "overlapped": False},
        {"name": select_phase, "seconds": select_s},
    ]
    result: dict[str, Any] = {
        "other_s": other_s,
        "vision_passes": vision_passes,
        "total_s": total_s,
        "capture_s": capture_s,
        "uia_first_s": uia_first_s,
        "yolo_s": yolo_s,
        "line_s": line_s,
        "uia_input_s": uia_input_s,
        "uia_scrollbar_s": uia_scrollbar_s,
        "uia_text_s": uia_text_s,
        "element_from_point_s": element_from_point_s,
        "ocr_s": ocr_s,
        "icon_ocr_retry_s": icon_ocr_retry_s,
        "parse_s": parse_s,
        "select_s": select_s,
        "phases": phases,
    }
    if isinstance(efp_n, int) and not isinstance(efp_n, bool):
        result["element_from_point_n"] = int(efp_n)
    if "uia_first_hit" in vision:
        result["uia_first_hit"] = bool(vision.get("uia_first_hit"))
    if vision.get("vision_path"):
        result["vision_path"] = vision.get("vision_path")
    result.update(roi_fields)
    result.update(reuse_fields)
    return result
