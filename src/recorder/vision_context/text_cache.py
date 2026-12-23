"""Text-resolution cache: fingerprints, save/load, and rebuilding vision from it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.common.io_utils import write_json
from src.recorder.models import (
    POINTER_EVENT_KINDS,
    RecordedEvent,
    screenshot_path_for_event,
    screenshot_path_for_event_end,
)
from src.recorder.vision_context.fallback import (
    _yolo_ocr_fallback_vision_from_payload,
    _in_hub_twin_vision_from_payload,
)
from src.recorder.vision_context.detections import (
    _local_cursor,
    _local_end_cursor,
    _copy_recorded_vision_mode,
)
from src.recorder.vision_context.field_hints import (
    format_field_context_hint,
)
from src.recorder.vision_context.yolo_payload import (
    load_yolo_ocr_payload,
)
from src.recorder.vision_context.instruction_text import (
    format_drag_destination_offset_hints,
)
from src.recorder.vision_context.destination import (
    _build_filtered_destination_vision,
)
from src.recorder.vision_context.scrollbar_tracks import (
    _align_drag_scrollbar_tracks_with_press,
)


def vision_source_fingerprint(event: RecordedEvent) -> str:
    """Stable hash of event fields that affect YOLO/OCR / text-resolve reuse.

    Click settle may late-patch ``focus_rect`` for debug overlays; that must not
    invalidate mid-recording prefetch caches. ``focus_rect`` / ``ocr_clip_rect`` /
    ``anchor_click_xy`` are hashed only for ``text_input``, where they change OCR.

    ``focused_element`` is hashed whenever present: it can repair EFP peer
    geometry after settle, so a late patch must rebuild vision.
    """
    payload = {
        "index": int(event.index),
        "kind": str(event.kind),
        "screenshot_path": str(event.screenshot_path or ""),
        "end_screenshot_path": str(event.end_screenshot_path or ""),
        "cursor_xy": list(event.cursor_xy) if event.cursor_xy is not None else None,
        "end_xy": list(event.end_xy) if event.end_xy is not None else None,
        "text": event.text,
        "click_count": event.click_count,
    }
    if event.kind == "text_input":
        payload["focus_rect"] = (
            list(event.focus_rect) if event.focus_rect is not None else None
        )
        payload["ocr_clip_rect"] = (
            list(event.ocr_clip_rect) if event.ocr_clip_rect is not None else None
        )
        payload["anchor_click_xy"] = (
            list(event.anchor_click_xy) if event.anchor_click_xy is not None else None
        )
    focused = getattr(event, "focused_element", None)
    if isinstance(focused, dict):
        payload["focused_element"] = focused
    if event.end_click_window is not None:
        payload["end_click_window"] = event.end_click_window
    if event.uia_snapshot is not None:
        payload["uia_snapshot"] = event.uia_snapshot
    if event.end_uia_snapshot is not None:
        payload["end_uia_snapshot"] = event.end_uia_snapshot
    efp = getattr(event, "element_from_point", None)
    if isinstance(efp, dict):
        payload["element_from_point"] = {
            "name": efp.get("name"),
            "value": efp.get("value"),
            "control_type": efp.get("control_type"),
            "bbox": efp.get("bbox"),
            "parents": efp.get("parents"),
        }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def text_resolution_cache_path(run_dir: Path, event_index: int) -> Path:
    return Path(run_dir) / "yolo_ocr" / f"event_{int(event_index):03d}_text_resolution.json"


def save_text_resolution_cache(
    run_dir: Path,
    event: RecordedEvent,
    text_resolution: dict[str, Any],
) -> None:
    """Persist text-input resolve fields for mid-recording prefetch reuse."""
    write_json(
        text_resolution_cache_path(run_dir, event.index),
        {
            "source_fingerprint": vision_source_fingerprint(event),
            "text_resolution": dict(text_resolution),
        },
    )


def load_text_resolution_cache(
    event: RecordedEvent,
    run_dir: Path,
) -> dict[str, Any] | None:
    """Return cached text_resolution when fingerprint still matches."""
    path = text_resolution_cache_path(run_dir, event.index)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("source_fingerprint") != vision_source_fingerprint(event):
        return None
    text_resolution = payload.get("text_resolution")
    return text_resolution if isinstance(text_resolution, dict) else None


def _payload_fingerprint_matches(payload: dict[str, Any] | None, fingerprint: str) -> bool:
    if not isinstance(payload, dict):
        return False
    return payload.get("source_fingerprint") == fingerprint


def _payload_worth_reusing(payload: dict[str, Any]) -> bool:
    """True when cached YOLO/OCR is usable (skip transient empty load failures)."""
    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        return True
    if payload.get("yolo_error"):
        return False
    # Successful run with zero detections is still a cache hit.
    return "candidates" in payload


def _vision_from_yolo_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Rebuild compact LLM-facing vision from a persisted yolo_ocr payload."""
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
    local = payload.get("local_cursor")
    if isinstance(local, (list, tuple)) and len(local) == 2:
        local_cursor: tuple[int, int] | list[Any] | None = (int(local[0]), int(local[1]))
    else:
        local_cursor = local
    vision: dict[str, Any] = {
        "used_vision": True,
        "candidate_text": str(payload.get("candidate_text") or ""),
        "local_cursor": local_cursor,
        "candidates": candidates,
        "detection_count": payload.get("detection_count", len(candidates)),
        "field_context": format_field_context_hint(
            {
                "candidates": candidates,
                "local_cursor": local_cursor,
            }
        ),
    }
    if payload.get("yolo_error"):
        vision["yolo_error"] = payload.get("yolo_error")
    track = payload.get("scrollbar_track")
    if isinstance(track, dict):
        vision["scrollbar_track"] = track
    _copy_recorded_vision_mode(payload, vision)
    twin = _yolo_ocr_fallback_vision_from_payload(
        payload.get("yolo_ocr_fallback")
        if isinstance(payload.get("yolo_ocr_fallback"), dict)
        else None,
        local_cursor=local_cursor,
    )
    if twin is not None:
        vision["yolo_ocr_fallback_vision"] = twin
    if payload.get("in_hub_twin_checked"):
        vision["in_hub_twin_checked"] = True
    in_hub_twin = _in_hub_twin_vision_from_payload(
        payload.get("in_hub_twin")
        if isinstance(payload.get("in_hub_twin"), dict)
        else None,
        local_cursor=local_cursor,
    )
    if in_hub_twin is not None:
        vision["in_hub_twin_vision"] = in_hub_twin
    return vision


def try_rebuild_vision_from_cache(
    event: RecordedEvent,
    run_dir: Path,
) -> dict[str, Any] | None:
    """Rebuild pointer-event vision from fingerprinted ``yolo_ocr`` files, or None."""
    if event.kind not in POINTER_EVENT_KINDS:
        return None
    fingerprint = vision_source_fingerprint(event)
    run_root = Path(run_dir)

    if event.kind == "drag":
        start_payload = load_yolo_ocr_payload(run_root, event.index, suffix="")
        end_payload = load_yolo_ocr_payload(run_root, event.index, suffix="_end")
        if not _payload_fingerprint_matches(start_payload, fingerprint):
            return None
        if not _payload_fingerprint_matches(end_payload, fingerprint):
            return None
        assert start_payload is not None and end_payload is not None
        if not _payload_worth_reusing(start_payload):
            return None
        if not _payload_worth_reusing(end_payload) and not load_yolo_ocr_payload(
            run_root, event.index, suffix="_end_filtered"
        ):
            return None

        start_compact = _vision_from_yolo_payload(start_payload)
        filtered_payload = load_yolo_ocr_payload(
            run_root, event.index, suffix="_end_filtered"
        )
        end_local = _local_end_cursor(event)
        if (
            isinstance(filtered_payload, dict)
            and _payload_fingerprint_matches(filtered_payload, fingerprint)
            and isinstance(filtered_payload.get("candidates"), list)
        ):
            local = filtered_payload.get("local_cursor")
            if isinstance(local, (list, tuple)) and len(local) == 2:
                dest_local = (int(local[0]), int(local[1]))
            elif end_local is not None:
                dest_local = end_local
            else:
                dest_local = (0, 0)
            end_compact = {
                "used_vision": True,
                "candidate_text": str(filtered_payload.get("candidate_text") or ""),
                "local_cursor": dest_local,
                "candidates": list(filtered_payload.get("candidates") or []),
                "detection_count": filtered_payload.get(
                    "detection_count",
                    len(filtered_payload.get("candidates") or []),
                ),
                "field_context": format_field_context_hint(
                    {
                        "candidates": list(filtered_payload.get("candidates") or []),
                        "local_cursor": dest_local,
                    }
                ),
            }
            filtered_track = filtered_payload.get("scrollbar_track")
            if isinstance(filtered_track, dict):
                end_compact["scrollbar_track"] = filtered_track
            end_compact["destination_offset_hints"] = format_drag_destination_offset_hints(
                end_compact,
                omit_when_inside=False,
            )
            # The filtered file is a candidate subset. The mode lives on the
            # full end payload, including a side later marked UIA by repair.
            _copy_recorded_vision_mode(end_payload, end_compact)
            twin = _yolo_ocr_fallback_vision_from_payload(
                filtered_payload.get("yolo_ocr_fallback")
                if isinstance(filtered_payload.get("yolo_ocr_fallback"), dict)
                else (
                    end_payload.get("yolo_ocr_fallback")
                    if isinstance(end_payload.get("yolo_ocr_fallback"), dict)
                    else None
                ),
                local_cursor=dest_local,
            )
            if twin is not None:
                end_compact["yolo_ocr_fallback_vision"] = twin
        elif end_local is not None:
            end_result = _vision_from_yolo_payload(end_payload)
            end_compact = _build_filtered_destination_vision(
                end_result,
                end_local=end_local,
            )
        else:
            return None

        _align_drag_scrollbar_tracks_with_press(
            start_compact,
            end_compact,
            start_local=_local_cursor(event),
            end_local=end_local,
            force_primary_end=not isinstance(end_compact.get("scrollbar_track"), dict),
            force_dest_twin=False,
        )

        combined_error = start_compact.get("yolo_error") or end_payload.get("yolo_error")
        return {
            **start_compact,
            "used_vision": bool(
                start_compact.get("used_vision") or end_compact.get("used_vision")
            ),
            "destination": end_compact,
            "field_context": start_compact["field_context"],
            "destination_field_context": end_compact["field_context"],
            **({"yolo_error": combined_error} if combined_error else {}),
        }

    start_payload = load_yolo_ocr_payload(run_root, event.index, suffix="")
    if not _payload_fingerprint_matches(start_payload, fingerprint):
        return None
    assert start_payload is not None
    if not _payload_worth_reusing(start_payload):
        return None
    return _vision_from_yolo_payload(start_payload)


def try_rebuild_text_input_from_cache(
    event: RecordedEvent,
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return ``(text_resolution, vision)`` from cache when fingerprints match."""
    if event.kind != "text_input":
        return None
    text_resolution = load_text_resolution_cache(event, run_dir)
    if text_resolution is None:
        return None
    fingerprint = vision_source_fingerprint(event)
    # Prefer the typing end frame payload when present.
    for suffix in ("_end", ""):
        payload = load_yolo_ocr_payload(Path(run_dir), event.index, suffix=suffix)
        if not _payload_fingerprint_matches(payload, fingerprint):
            continue
        assert payload is not None
        if not _payload_worth_reusing(payload) and not text_resolution.get("resolved_text"):
            continue
        vision = _vision_from_yolo_payload(payload)
        # Match text_resolve._vision_for_llm shape (no field_context required).
        vision_for_llm = {
            "used_vision": vision.get("used_vision"),
            "candidate_text": vision.get("candidate_text"),
            "local_cursor": vision.get("local_cursor"),
            "candidates": vision.get("candidates"),
            "detection_count": vision.get("detection_count"),
        }
        return text_resolution, vision_for_llm
    # Text resolution alone is enough when vision was unavailable.
    return text_resolution, {
        "used_vision": False,
        "candidate_text": "",
        "local_cursor": None,
        "candidates": [],
        "detection_count": 0,
    }


def resolve_event_screenshot_path(
    event: RecordedEvent,
    run_dir: Path,
    *,
    image_path: str | None = None,
    debug_name: str | None = None,
) -> Path | None:
    """Resolve a screenshot that may still point at a pre-rename recording folder."""
    end_shot = debug_name == "_end"
    raw = image_path
    if raw is None:
        raw = event.end_screenshot_path if end_shot and event.end_screenshot_path else event.screenshot_path
    fallback = (
        screenshot_path_for_event_end(run_dir, event.index)
        if end_shot
        else screenshot_path_for_event(run_dir, event.index)
    )
    candidates: list[Path] = []
    if raw:
        stored = Path(raw)
        candidates.append(stored)
        candidates.append(run_dir / "screenshots" / stored.name)
        if not stored.is_absolute():
            candidates.append(run_dir / stored)
    candidates.append(fallback)
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.is_file():
            return path
    return None
