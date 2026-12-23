"""Load per-event YOLO/OCR payloads and turn them into vision dicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.recorder.models import (
    POINTER_EVENT_KINDS,
)


def load_yolo_ocr_payload(
    run_root: Path,
    event_index: int,
    *,
    suffix: str = "",
) -> dict[str, Any] | None:
    """Load a persisted ``yolo_ocr/event_NNN{suffix}.json`` payload, if present."""
    path = Path(run_root) / "yolo_ocr" / f"event_{int(event_index):03d}{suffix}.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def yolo_ocr_payload_has_candidates(payload: dict[str, Any] | None) -> bool:
    """True when a persisted YOLO/OCR payload has usable detections."""
    if not isinstance(payload, dict):
        return False
    if payload.get("yolo_error"):
        return False
    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates:
        return True
    count = payload.get("detection_count")
    return isinstance(count, int) and count > 0


def recording_pointer_yolo_ocr_failed(
    run_root: Path,
    event_index: int,
    kind: str,
    *,
    require_payload: bool = False,
) -> bool:
    """True when a pointer step would show 「YOLO/OCR 未偵測到目標」.

    Drag steps fail only when both the start and end payloads lack detections.
    ``require_payload`` skips events that never wrote a ``yolo_ocr`` file, so an
    automatic retry does not invent a run for steps vision never persisted.
    """
    if kind not in POINTER_EVENT_KINDS:
        return False
    start = load_yolo_ocr_payload(run_root, event_index, suffix="")
    end = (
        load_yolo_ocr_payload(run_root, event_index, suffix="_end")
        if kind == "drag"
        else None
    )
    if require_payload and start is None and end is None:
        return False
    if yolo_ocr_payload_has_candidates(start):
        return False
    if kind == "drag":
        return not yolo_ocr_payload_has_candidates(end)
    return True


def vision_from_yolo_ocr(
    run_root: Path,
    event_index: int,
    *,
    suffix: str = "",
) -> dict[str, Any]:
    """Build a minimal vision dict from persisted YOLO/OCR debug JSON."""
    payload = load_yolo_ocr_payload(run_root, event_index, suffix=suffix)
    if payload is None:
        return {"used_vision": False, "candidates": []}
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        candidates = []
    return {
        "used_vision": True,
        "candidate_text": str(payload.get("candidate_text") or ""),
        "candidates": candidates,
        "local_cursor": payload.get("local_cursor"),
        "detection_count": payload.get("detection_count", len(candidates)),
    }
