"""YOLO+OCR twin helpers and live EFP UIA replay repair.

``（YOLO+OCR）`` pointer steps can promote to UIA during cache replay when live
OCR still confirms the recorded target and ElementFromPoint at the mapped
point yields a usable leaf (soft-agree with the OCR hub). Repair stamps
``hub_source=uia_efp`` plus ``name`` / ``value`` / ``parents`` — no budgeted
FindAll walk.

YOLO twin fallbacks (``yolo_ocr_fallback`` / ``YoloOcrMoveFallback``) stay
active so soft-miss select can adopt the recorded OCR sentence.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator

from src.common.io_utils import read_json, write_json
from src.recorder.models import RecordedEvent, event_json_path
from src.recorder.uia_probe import OCR_UIA_LABEL_SOFT_AGREE_THRESHOLD

RectXywh = tuple[int, int, int, int]
# (bbox, label) or (bbox, label, uia_control_type)
LabeledBox = tuple[RectXywh, str] | tuple[RectXywh, str, str]

# Floor for breaking FindAll name ambiguity via OCR similarity (text targets).
_REPAIR_OCR_SIMILARITY_THRESHOLD = float(OCR_UIA_LABEL_SOFT_AGREE_THRESHOLD)
# Soft floor for ``_ocr_confirms`` only (not mouse-filter matching). Allows
# single-character OCR garble like 空白文件↔空自文件 while still rejecting
# unrelated overlapping captions.
_REPAIR_OCR_CONFIRM_SIMILARITY_THRESHOLD = 0.5


def _labeled_parts(item: LabeledBox) -> tuple[RectXywh, str, str]:
    box = item[0]
    label = str(item[1] or "").strip()
    control_type = str(item[2] or "").strip() if len(item) >= 3 else ""
    return box, label, control_type


@dataclass(frozen=True)
class UiaReplayRepairRequest:
    """One recorded OCR target eligible for live FindAll UIA repair."""

    recording_dir: Path
    event_index: int
    side: str
    recorded_bbox: RectXywh
    recorded_text: str
    recorded_window_xywh: RectXywh
    recorded_is_icon: bool = False


@dataclass(frozen=True)
class UiaReplayRepairHit:
    label: str
    bbox: RectXywh
    source: str
    cx: int
    cy: int
    control_type: str = ""
    # Live EFP sidecar for compile (name/value/parents → hub_source=uia_efp).
    element_from_point: dict[str, Any] | None = None


@dataclass(frozen=True)
class YoloOcrMoveFallback:
    """One OCR pointer resolve kept after the step instruction is repaired to UIA."""

    instruction: str
    nearby_objects: tuple[str, ...] = ()
    landmark_geometry: dict[str, Any] | None = None
    hub_source: str | None = None
    # Twin whose anchors all lie inside the UIA hub (recorded as ``in_hub_twin``).
    in_hub: "YoloOcrMoveFallback | None" = None
    # True when the recording was made with in-hub twins (even if none was kept).
    in_hub_checked: bool = False


_repair_slots: ContextVar[list[UiaReplayRepairRequest | None] | None] = ContextVar(
    "uia_replay_repair_slots",
    default=None,
)
_yolo_ocr_fallback_slots: ContextVar[list[YoloOcrMoveFallback | None] | None] = ContextVar(
    "yolo_ocr_fallback_slots",
    default=None,
)


@contextmanager
def bind_uia_replay_repairs(
    slots: list[UiaReplayRepairRequest | None],
) -> Iterator[None]:
    """Queue one slot per upcoming ``find_mouse_point`` call. ``None`` skips that call."""
    token = _repair_slots.set(list(slots))
    try:
        yield
    finally:
        _repair_slots.reset(token)


def take_uia_replay_repair() -> UiaReplayRepairRequest | None:
    """Pop the next replay-repair slot. ``None`` when this call should not repair."""
    slots = _repair_slots.get()
    if not slots:
        return None
    return slots.pop(0)


@contextmanager
def bind_yolo_ocr_fallbacks(
    slots: list[YoloOcrMoveFallback | None],
) -> Iterator[None]:
    """Queue one OCR fallback per upcoming ``find_mouse_point`` call."""
    token = _yolo_ocr_fallback_slots.set(list(slots))
    try:
        yield
    finally:
        _yolo_ocr_fallback_slots.reset(token)


def take_yolo_ocr_fallback() -> YoloOcrMoveFallback | None:
    """Pop the OCR arguments for this pointer resolve. ``None`` when unset."""
    slots = _yolo_ocr_fallback_slots.get()
    if not slots:
        return None
    return slots.pop(0)


def _yolo_ocr_mode(text: str) -> bool:
    from cua_mcp.instruction_offset import split_vision_mode

    return split_vision_mode(text.strip())[0] == "yolo_ocr"


def yolo_ocr_fallback_payload(value: Any) -> dict[str, Any] | None:
    """Return a stored OCR fallback when it still has a YOLO+OCR sentence and calls."""
    if not isinstance(value, dict):
        return None
    instruction = value.get("instruction")
    calls = value.get("tool_calls")
    if not isinstance(instruction, str) or not _yolo_ocr_mode(instruction):
        return None
    if not isinstance(calls, list) or not calls:
        return None
    return value


def _phrase_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(
        item.strip() for item in value if isinstance(item, str) and item.strip()
    )


def _move_fallback_from_args(
    args: dict[str, Any],
    *,
    instruction_key: str,
    nearby_key: str,
    geometry_key: str = "landmark_geometry",
    hub_key: str = "hub_source",
) -> YoloOcrMoveFallback | None:
    instruction = str(args.get(instruction_key) or "").strip()
    if not instruction:
        return None
    geometry = args.get(geometry_key)
    raw_hub = args.get(hub_key)
    # Sole hub provenance is uia_efp; never accept legacy findall.
    hub_source = (
        "uia_efp"
        if isinstance(raw_hub, str) and str(raw_hub).strip().lower() == "uia_efp"
        else None
    )
    return YoloOcrMoveFallback(
        instruction=instruction,
        nearby_objects=_phrase_tuple(args.get(nearby_key)),
        landmark_geometry=geometry if isinstance(geometry, dict) else None,
        hub_source=hub_source,
    )


def remember_yolo_ocr_fallback(
    analysis: dict[str, Any],
    event: RecordedEvent,
    run_dir: Path,
) -> None:
    """Keep the current YOLO+OCR sentence when a later repair replaces it.

    An existing fallback stays. Saving again would store the UIA sentence.
    """
    if yolo_ocr_fallback_payload(analysis.get("yolo_ocr_fallback")) is not None:
        return
    instruction = str(analysis.get("instruction") or "").strip()
    if not _yolo_ocr_mode(instruction):
        return
    from src.recorder.compile_tool_calls import compile_tool_calls

    calls = compile_tool_calls(event, instruction, analysis, run_dir=Path(run_dir))
    if not calls:
        existing = analysis.get("tool_calls")
        calls = existing if isinstance(existing, list) and existing else None
    if not calls:
        return
    analysis["yolo_ocr_fallback"] = {
        "instruction": instruction,
        "tool_calls": calls,
    }


def build_yolo_ocr_fallback_from_vision(
    event: RecordedEvent,
    vision: dict[str, Any] | None,
    *,
    run_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Compile a durable YOLO+OCR twin from ``vision["yolo_ocr_fallback_vision"]``."""
    if not isinstance(vision, dict):
        return None
    twin = vision.get("yolo_ocr_fallback_vision")
    if not isinstance(twin, dict):
        return None
    twin_candidates = twin.get("candidates")
    if not isinstance(twin_candidates, list) or not twin_candidates:
        return None
    from src.recorder.vision_context import trim_vision_candidates_near_click

    twin_vision = {**twin, "vision_path": "yolo_ocr"}
    twin_vision.pop("vision_path_reason", None)
    # Dense Excel OCR twins can be hundreds of cells; nearby/geometry only need
    # the click neighborhood (full payload stays in yolo_ocr/ on disk).
    trimmed = trim_vision_candidates_near_click(twin_vision)
    if isinstance(trimmed, dict):
        twin_vision = trimmed
    destination = vision.get("destination")
    twin_destination: dict[str, Any] | None = None
    if isinstance(destination, dict):
        dest_twin = destination.get("yolo_ocr_fallback_vision")
        if isinstance(dest_twin, dict) and isinstance(dest_twin.get("candidates"), list):
            if dest_twin["candidates"]:
                twin_destination = {**dest_twin, "vision_path": "yolo_ocr"}
                twin_destination.pop("vision_path_reason", None)
                dest_trimmed = trim_vision_candidates_near_click(twin_destination)
                if isinstance(dest_trimmed, dict):
                    twin_destination = dest_trimmed
    from src.recorder.analyze import rebuild_pointer_instruction
    from src.recorder.compile_tool_calls import compile_tool_calls

    instruction = rebuild_pointer_instruction(
        event,
        twin_vision,
        twin_destination,
        include_nearby=True,
        run_dir=Path(run_dir) if run_dir is not None else None,
    )
    if not isinstance(instruction, str) or not instruction.strip():
        return None
    if not _yolo_ocr_mode(instruction):
        from cua_mcp.instruction_offset import vision_mode_prefix

        instruction = vision_mode_prefix("yolo_ocr") + instruction.lstrip()
    compile_vision = twin_vision
    if twin_destination is not None:
        compile_vision = {**twin_vision, "destination": twin_destination}
    calls = compile_tool_calls(
        event,
        instruction.strip(),
        vision=compile_vision,
        run_dir=Path(run_dir) if run_dir is not None else None,
    )
    if not calls:
        return None
    return {
        "instruction": instruction.strip(),
        "tool_calls": calls,
    }


def build_in_hub_twin_from_vision(
    event: RecordedEvent,
    vision: dict[str, Any] | None,
    *,
    run_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Compile the in-hub YOLO+OCR twin from ``vision["in_hub_twin_vision"]``.

    The twin is built only from detections inside the UIA hub, so its anchor
    can never be a landmark outside the matched element. ``None`` when the
    recording has no hub or the hub held no usable detection.
    """
    if not isinstance(vision, dict) or event.kind == "drag":
        return None
    twin = vision.get("in_hub_twin_vision")
    if not isinstance(twin, dict):
        return None
    candidates = twin.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None
    from src.recorder.vision_context import trim_vision_candidates_near_click

    twin_vision = {**twin, "vision_path": "yolo_ocr"}
    twin_vision.pop("vision_path_reason", None)
    trimmed = trim_vision_candidates_near_click(twin_vision)
    if isinstance(trimmed, dict):
        twin_vision = trimmed
    from src.recorder.analyze import rebuild_pointer_instruction
    from src.recorder.compile_tool_calls import compile_tool_calls

    resolved_run_dir = Path(run_dir) if run_dir is not None else None
    instruction = rebuild_pointer_instruction(
        event,
        twin_vision,
        None,
        include_nearby=True,
        run_dir=resolved_run_dir,
    )
    if not isinstance(instruction, str) or not instruction.strip():
        return None
    if not _yolo_ocr_mode(instruction):
        from cua_mcp.instruction_offset import vision_mode_prefix

        instruction = vision_mode_prefix("yolo_ocr") + instruction.lstrip()
    calls = compile_tool_calls(
        event,
        instruction.strip(),
        vision=twin_vision,
        run_dir=resolved_run_dir,
    )
    if not calls:
        return None
    payload: dict[str, Any] = {
        "instruction": instruction.strip(),
        "tool_calls": calls,
    }
    hub = twin.get("hub_bbox")
    if isinstance(hub, (list, tuple)) and len(hub) == 4:
        payload["hub_bbox"] = [int(v) for v in hub]
    return payload


def apply_in_hub_twin_to_analysis(
    analysis: dict[str, Any],
    event: RecordedEvent,
    vision: dict[str, Any] | None,
    *,
    run_dir: Path | None = None,
) -> None:
    """Write ``in_hub_twin`` / ``in_hub_twin_checked`` onto ``analysis`` in place.

    ``in_hub_twin_checked`` marks a recording made with in-hub twins, so replay
    can tell "no usable in-hub anchor" apart from a legacy recording.
    """
    checked = isinstance(vision, dict) and bool(vision.get("in_hub_twin_checked"))
    twin = build_in_hub_twin_from_vision(event, vision, run_dir=run_dir)
    if twin is not None:
        analysis["in_hub_twin"] = twin
        analysis["in_hub_twin_checked"] = True
        return
    analysis.pop("in_hub_twin", None)
    if checked:
        analysis["in_hub_twin_checked"] = True
    else:
        analysis.pop("in_hub_twin_checked", None)


def backfill_yolo_ocr_fallbacks(run_dir: Path) -> int:
    """Store a report.json YOLO+OCR line onto a repaired analysis that lost it.

    Report lines follow instruction-event order. Replay reads the analysis field.
    """
    root = Path(run_dir)
    report = read_json(root / "report.json", {})
    lines = report.get("instructions") if isinstance(report, dict) else None
    if not isinstance(lines, list):
        return 0
    from src.common.script_helper import _recording_event_json_paths
    from src.recorder.compile_tool_calls import compile_tool_calls

    updated = 0
    step = 0
    for event_path in _recording_event_json_paths(root):
        raw_event = read_json(event_path, None)
        if not isinstance(raw_event, dict) or not isinstance(raw_event.get("index"), int):
            continue
        event_index = int(raw_event["index"])
        analysis_path = root / "analysis" / f"event_{event_index:03d}.json"
        analysis = read_json(analysis_path, None)
        if not isinstance(analysis, dict):
            continue
        instruction = analysis.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            continue
        report_line = lines[step] if step < len(lines) else None
        step += 1
        if yolo_ocr_fallback_payload(analysis.get("yolo_ocr_fallback")) is not None:
            continue
        if not isinstance(analysis.get("uia_replay_repair"), dict):
            continue
        if not isinstance(report_line, str) or not _yolo_ocr_mode(report_line):
            continue
        try:
            event = RecordedEvent.from_dict(raw_event)
        except (KeyError, TypeError, ValueError):
            continue
        calls = compile_tool_calls(event, report_line.strip(), analysis, run_dir=root)
        if not calls:
            continue
        analysis["yolo_ocr_fallback"] = {
            "instruction": report_line.strip(),
            "tool_calls": calls,
        }
        write_json(analysis_path, analysis)
        updated += 1
    return updated


def _drag_pins_destination_without_resolve(args: dict[str, Any]) -> bool:
    """True when drag instructions pin dest on a scrollbar metric (no 2nd resolve)."""
    from cua_mcp.instruction_offset import (
        extract_scrollbar_drag_scroll_percents,
        extract_scrollbar_drag_scroll_values,
        extract_scroll_value,
        extract_track_percent,
    )

    start = str(args.get("start_instruction") or "")
    dest = str(args.get("destination_instruction") or "")
    if extract_scrollbar_drag_scroll_values(start) is not None:
        return True
    start_v = extract_scroll_value(start)
    end_v = extract_scroll_value(dest)
    if start_v is not None and end_v is not None:
        return True
    if extract_scrollbar_drag_scroll_percents(start) is not None:
        return True
    start_pct = extract_track_percent(start)
    end_pct = extract_track_percent(dest)
    return start_pct is not None and end_pct is not None


def _in_hub_move_fallback(value: Any) -> YoloOcrMoveFallback | None:
    """Parse a stored ``in_hub_twin`` payload into a move fallback."""
    payload = yolo_ocr_fallback_payload(value)
    if payload is None:
        return None
    for item in payload["tool_calls"]:
        if not isinstance(item, dict) or str(item.get("name") or "") != "move_mouse":
            continue
        args = item.get("arguments")
        if isinstance(args, dict):
            return _move_fallback_from_args(
                args, instruction_key="instruction", nearby_key="nearby_objects"
            )
    return None


def yolo_ocr_fallback_slots(
    recording_dir: Path,
    event_index: int,
    calls: list[dict[str, Any]],
) -> list[YoloOcrMoveFallback | None]:
    """Slots aligned with ``find_mouse_point`` calls for this step's OCR fallback."""
    analysis = read_json(
        Path(recording_dir) / "analysis" / f"event_{int(event_index):03d}.json",
        None,
    )
    payload = yolo_ocr_fallback_payload(
        analysis.get("yolo_ocr_fallback") if isinstance(analysis, dict) else None
    )
    if payload is None:
        return []
    stored = [item for item in payload["tool_calls"] if isinstance(item, dict)]
    cursor = 0

    def take_named(name: str) -> dict[str, Any] | None:
        nonlocal cursor
        while cursor < len(stored):
            item = stored[cursor]
            cursor += 1
            if str(item.get("name") or "") == name:
                return item
        return None

    in_hub_checked = bool(
        isinstance(analysis, dict) and analysis.get("in_hub_twin_checked")
    )
    in_hub_fallback = _in_hub_move_fallback(
        analysis.get("in_hub_twin") if isinstance(analysis, dict) else None
    )

    slots: list[YoloOcrMoveFallback | None] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        name = str(call.get("name") or "")
        if name == "move_mouse":
            found = take_named("move_mouse")
            args = found.get("arguments") if isinstance(found, dict) else None
            move_fb = (
                _move_fallback_from_args(
                    args, instruction_key="instruction", nearby_key="nearby_objects"
                )
                if isinstance(args, dict)
                else None
            )
            if move_fb is not None and (in_hub_checked or in_hub_fallback is not None):
                move_fb = replace(
                    move_fb,
                    in_hub=in_hub_fallback,
                    in_hub_checked=True,
                )
            slots.append(move_fb)
        elif name == "drag":
            found = take_named("drag")
            args = found.get("arguments") if isinstance(found, dict) else None
            if not isinstance(args, dict):
                slots.extend([None, None])
                continue
            slots.append(
                _move_fallback_from_args(
                    args,
                    instruction_key="start_instruction",
                    nearby_key="start_nearby_objects",
                    geometry_key="start_landmark_geometry",
                    hub_key="start_hub_source",
                )
            )
            # Scroll value/percent drags pin destination on the start track —
            # no second find_mouse_point, so do not arm a dest YOLO twin.
            if _drag_pins_destination_without_resolve(args):
                slots.append(None)
            else:
                slots.append(
                    _move_fallback_from_args(
                        args,
                        instruction_key="destination_instruction",
                        nearby_key="destination_nearby_objects",
                    )
                )
    if not any(slot is not None for slot in slots):
        return []
    return slots


# Match recording's ``_BBOX_HIT_TOLERANCE_PX`` for click-vs-UIA coverage.
_REPAIR_HIT_TOLERANCE_PX = 4


def snapshot_has_usable_text(snapshot: dict[str, Any] | None) -> bool:
    """True when a recorded snapshot already has a landmark label.

    Prefer :func:`snapshot_has_usable_text_at_point` for repair eligibility:
    a rich window can have usable labels elsewhere while the click itself has none.
    """
    if not isinstance(snapshot, dict):
        return False
    texts = snapshot.get("texts")
    if not isinstance(texts, list):
        return False
    from src.recorder.uia_probe import is_usable_uia_landmark_label

    for item in texts:
        if not isinstance(item, dict):
            continue
        if is_usable_uia_landmark_label(str(item.get("text") or "")):
            return True
    return False


def snapshot_usable_covering_labels(
    snapshot: dict[str, Any] | None,
    screen_xy: tuple[int, int] | None,
) -> list[str]:
    """Usable non-oversized UIA text labels whose bbox covers ``screen_xy``.

    Snapshot ``texts[*].bbox`` values are screen ``xyxy``. Window-sized labels
    are ignored the same way recording drops them in ``uia_snapshot_image_local``.
    """
    if not isinstance(snapshot, dict) or screen_xy is None:
        return []
    texts = snapshot.get("texts")
    if not isinstance(texts, list):
        return []
    from src.recorder.uia_probe import (
        is_oversized_uia_rect,
        is_usable_uia_landmark_label,
    )

    try:
        x, y = int(screen_xy[0]), int(screen_xy[1])
    except (TypeError, ValueError, IndexError):
        return []
    window = _xywh_tuple(snapshot.get("window"))
    pad = _REPAIR_HIT_TOLERANCE_PX
    labels: list[str] = []
    for item in texts:
        if not isinstance(item, dict):
            continue
        label = str(item.get("text") or "").strip()
        if not is_usable_uia_landmark_label(label):
            continue
        box = item.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            left, top, right, bottom = (int(v) for v in box[:4])
        except (TypeError, ValueError):
            continue
        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            continue
        xywh = (left, top, width, height)
        if window is not None and is_oversized_uia_rect(xywh, window):
            continue
        if _point_in_box(
            x,
            y,
            (left - pad, top - pad, width + 2 * pad, height + 2 * pad),
        ):
            labels.append(label)
    return labels


def snapshot_has_usable_text_at_point(
    snapshot: dict[str, Any] | None,
    screen_xy: tuple[int, int] | None,
) -> bool:
    """True when a non-oversized usable UIA text covers ``screen_xy``."""
    return bool(snapshot_usable_covering_labels(snapshot, screen_xy))


def _xywh_tuple(raw: Any) -> RectXywh | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        box = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    except (TypeError, ValueError):
        return None
    if box[2] <= 0 or box[3] <= 0:
        return None
    return box


def _repair_probe_screen_xy(
    event: RecordedEvent,
    side: str,
    recorded_window: RectXywh,
    recorded_bbox: RectXywh,
    snapshot: dict[str, Any] | None,
) -> tuple[int, int] | None:
    """Screen point for the repair coverage gate (cursor, else mapped bbox center)."""
    xy = event.end_xy if side == "end" else event.cursor_xy
    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
        try:
            return (int(xy[0]), int(xy[1]))
        except (TypeError, ValueError):
            pass
    snap_window = (
        _xywh_tuple(snapshot.get("window")) if isinstance(snapshot, dict) else None
    )
    dest = snap_window if snap_window is not None else recorded_window
    _mapped, center = map_recorded_box_to_screen(
        recorded_bbox, recorded_window, dest
    )
    return center


def _xywh_to_xyxy(box: RectXywh) -> list[int]:
    x, y, w, h = (int(v) for v in box)
    return [x, y, x + w, y + h]


def build_repair_uia_snapshot(
    *,
    live_hwnd: int,
    live_window_xywh: RectXywh,
    live_uia_snapshot: dict[str, Any] | None = None,
    uia_boxes: list[LabeledBox] | None = None,
    uia_input_boxes: list[RectXywh] | None = None,
    uia_scrollbar_boxes: list[RectXywh] | None = None,
) -> dict[str, Any]:
    """Copy the live FindAll into recorded ``uia_snapshot`` shape for debug.

    Prefer the raw ``snapshot_uia_screen`` dict from the repair walk. When that
    is missing, rebuild texts/inputs/scrollbars from the boxes used to match.
    """
    hwnd = int(live_hwnd or 0)
    if isinstance(live_uia_snapshot, dict):
        out = dict(live_uia_snapshot)
        if hwnd > 0:
            out["hwnd"] = hwnd
        if out.get("window") is None:
            out["window"] = [int(v) for v in live_window_xywh]
        return out
    texts: list[dict[str, Any]] = []
    for item in uia_boxes or []:
        box, label, control_type = _labeled_parts(item)
        text = str(label or "").strip()
        if not text:
            continue
        entry: dict[str, Any] = {
            "bbox": _xywh_to_xyxy(box),
            "text": text,
        }
        if control_type:
            entry["control_type"] = control_type
        texts.append(entry)
    return {
        "hwnd": hwnd if hwnd > 0 else None,
        "window": [int(v) for v in live_window_xywh],
        "inputs": [_xywh_to_xyxy(box) for box in (uia_input_boxes or [])],
        "scrollbars": [_xywh_to_xyxy(box) for box in (uia_scrollbar_boxes or [])],
        "texts": texts,
    }


def map_recorded_box_to_screen(
    recorded_bbox: RectXywh,
    recorded_window_xywh: RectXywh,
    live_window_xywh: RectXywh,
) -> tuple[RectXywh, tuple[int, int]]:
    """Window-relative recorded box placed on the live window. Returns xywh and center."""
    rx, ry, rw, rh = (int(v) for v in recorded_bbox)
    wx, wy, _ww, _wh = (int(v) for v in recorded_window_xywh)
    lx, ly, _lw, _lh = (int(v) for v in live_window_xywh)
    mapped = (lx + (rx - wx), ly + (ry - wy), rw, rh)
    center = (mapped[0] + rw // 2, mapped[1] + rh // 2)
    return mapped, center


def choose_uia_replay_repair(
    *,
    recorded_bbox: RectXywh,
    recorded_text: str,
    recorded_window_xywh: RectXywh,
    live_window_xywh: RectXywh,
    uia_boxes: list[LabeledBox],
    ocr_boxes: list[LabeledBox],
    point_probe_fn: Any = None,
    uia_scrollbar_boxes: list[RectXywh] | None = None,
    uia_input_boxes: list[RectXywh] | None = None,
    recorded_is_icon: bool = False,
) -> UiaReplayRepairHit | None:
    """Accept one UIA label when live OCR still shows the recorded target.

    Text targets: the smallest UIA text rect that contains the mapped point
    wins when names agree; otherwise the most OCR-similar name at/above
    ``_REPAIR_OCR_SIMILARITY_THRESHOLD``. Icon targets skip FindAll name
    selection and use the ``ElementFromPoint`` leaf Name/Value. An empty
    FindAll (text) falls through to
    ``point_probe_fn(x, y) -> (label, xywh[, control_type[, name, value]])``.

    When ``recorded_text`` is ``滾動條``, the smallest live UIA scrollbar that
    contains the mapped point wins (EFP unused). For ``輸入欄``, a usable EFP
    leaf is preferred when the probe returns a landmark label; otherwise the
    smallest live input box under the point wins.
    """
    hit, _reason = choose_uia_replay_repair_with_reason(
        recorded_bbox=recorded_bbox,
        recorded_text=recorded_text,
        recorded_window_xywh=recorded_window_xywh,
        live_window_xywh=live_window_xywh,
        uia_boxes=uia_boxes,
        ocr_boxes=ocr_boxes,
        point_probe_fn=point_probe_fn,
        uia_scrollbar_boxes=uia_scrollbar_boxes,
        uia_input_boxes=uia_input_boxes,
        recorded_is_icon=recorded_is_icon,
    )
    return hit


def choose_uia_replay_repair_with_reason(
    *,
    recorded_bbox: RectXywh,
    recorded_text: str,
    recorded_window_xywh: RectXywh,
    live_window_xywh: RectXywh,
    uia_boxes: list[LabeledBox],
    ocr_boxes: list[LabeledBox],
    point_probe_fn: Any = None,
    uia_scrollbar_boxes: list[RectXywh] | None = None,
    uia_input_boxes: list[RectXywh] | None = None,
    recorded_is_icon: bool = False,
) -> tuple[UiaReplayRepairHit | None, str]:
    """Same as ``choose_uia_replay_repair``, plus a short miss/hit reason string."""
    text = str(recorded_text or "").strip()
    if not text:
        return None, "empty_recorded_text"
    mapped, center = map_recorded_box_to_screen(
        recorded_bbox, recorded_window_xywh, live_window_xywh
    )
    if not _ocr_confirms(mapped, text, ocr_boxes):
        return None, (
            "ocr_did_not_confirm "
            f"recorded={text!r} mapped={mapped} center={center} "
            f"ocr_n={len(ocr_boxes)}"
        )

    if text == "滾動條":
        hit, reason = _choose_uia_class_hit_with_reason(
            center,
            uia_scrollbar_boxes,
            label="滾動條",
            source="uia_scrollbar",
        )
        return hit, reason
    if text == "輸入欄":
        from src.recorder.uia_probe import (
            is_usable_uia_landmark_label,
            is_weak_efp_hub_label,
        )

        efp_hit, efp_reason = _choose_efp_leaf_probe_with_reason(
            center,
            point_probe_fn=point_probe_fn,
            uia_n=len(uia_boxes),
            recorded_text=None,
        )
        # Promote EFP leaf to hub only when it is a usable landmark name — not
        # a weak host generic (e.g. CoreInput).
        if (
            efp_hit is not None
            and is_usable_uia_landmark_label(efp_hit.label)
            and not is_weak_efp_hub_label(efp_hit.label)
        ):
            return efp_hit, efp_reason
        hit, reason = _choose_uia_class_hit_with_reason(
            center,
            uia_input_boxes,
            label="輸入欄",
            source="uia_input",
        )
        return hit, reason

    if recorded_is_icon:
        return _choose_efp_leaf_probe_with_reason(
            center,
            point_probe_fn=point_probe_fn,
            uia_n=len(uia_boxes),
            recorded_text=None,
        )

    # Prefer live EFP that soft-agrees with the OCR hub (avoids chrome theft).
    efp_hit, efp_reason = _choose_efp_leaf_probe_with_reason(
        center,
        point_probe_fn=point_probe_fn,
        uia_n=len(uia_boxes),
        recorded_text=text,
    )
    if efp_hit is not None:
        return efp_hit, efp_reason

    containing: list[tuple[RectXywh, str, str]] = []
    for item in uia_boxes:
        box, label, control_type = _labeled_parts(item)
        if not str(label or "").strip():
            continue
        if not _point_in_box(center[0], center[1], box):
            continue
        containing.append((box, label, control_type))
    if containing:
        names = sorted({label for _box, label, _control in containing})
        if len(names) == 1:
            box, label, control_type = min(
                containing, key=lambda item: int(item[0][2]) * int(item[0][3])
            )
            return (
                _hit(label, box, "uia_labeled", control_type=control_type),
                f"uia_labeled label={label!r}",
            )
        chosen, score = _pick_most_ocr_similar_containing(containing, text)
        if chosen is not None:
            box, label, control_type = chosen
            return (
                _hit(label, box, "uia_labeled", control_type=control_type),
                f"uia_labeled_ocr_similar label={label!r} score={score:.3f}",
            )
        preview = ",".join(names[:5])
        more = "" if len(names) <= 5 else f"+{len(names) - 5}"
        return None, (
            "ambiguous_uia_names "
            f"names=[{preview}{more}] n={len(names)} "
            f"best_score={score:.3f} center={center} "
            f"uia_n={len(uia_boxes)} efp_reason={efp_reason}"
        )

    # No labeled pool: accept EFP even when OCR soft-agree fails (Excel cells /
    # short Accessibility Names that OCR garbled).
    return _choose_efp_leaf_probe_with_reason(
        center,
        point_probe_fn=point_probe_fn,
        uia_n=len(uia_boxes),
        recorded_text=None,
    )


def _probe_name_value_suffix(name: str, value: str) -> str:
    """Append raw UIA Name/Value when the point probe returned them."""
    if not name and not value:
        return ""
    return f" name={name!r} value={value!r}"


def _pick_most_ocr_similar_containing(
    containing: list[tuple[RectXywh, str, str]],
    recorded_text: str,
) -> tuple[tuple[RectXywh, str, str] | None, float]:
    """Most OCR-similar containing label, or None when best score is below floor."""
    from cua_mcp.select_mouse_target.similarity import _label_similarity

    scores: dict[str, float] = {}
    for _box, label, _control in containing:
        if label not in scores:
            scores[label] = float(_label_similarity(recorded_text, label))
    if not scores:
        return None, 0.0
    best_score = max(scores.values())
    if best_score < _REPAIR_OCR_SIMILARITY_THRESHOLD:
        return None, best_score
    winners = {name for name, score in scores.items() if score == best_score}
    tied = [item for item in containing if item[1] in winners]
    chosen = min(tied, key=lambda item: int(item[0][2]) * int(item[0][3]))
    return chosen, best_score


def _choose_icon_leaf_probe_with_reason(
    center: tuple[int, int],
    *,
    point_probe_fn: Any,
    uia_n: int,
) -> tuple[UiaReplayRepairHit | None, str]:
    """Backward-compatible alias for :func:`_choose_efp_leaf_probe_with_reason`."""
    return _choose_efp_leaf_probe_with_reason(
        center,
        point_probe_fn=point_probe_fn,
        uia_n=uia_n,
        recorded_text=None,
    )


def _choose_efp_leaf_probe_with_reason(
    center: tuple[int, int],
    *,
    point_probe_fn: Any,
    uia_n: int,
    recorded_text: str | None,
) -> tuple[UiaReplayRepairHit | None, str]:
    """ElementFromPoint leaf; optional soft-agree with ``recorded_text``.

    Builds the EFP sidecar from the probe tuple only. ``attempt_uia_replay_repair``
    enriches ``parents`` via ``parents_chain_at_point`` after a hit.
    """
    from src.recorder.uia_probe import (
        ocr_uia_labels_soft_agree,
        resolve_usable_uia_probe_label,
    )

    if point_probe_fn is None:
        return None, (
            "no_uia_text_at_point_and_no_probe "
            f"center={center} uia_n={uia_n}"
        )
    probed = point_probe_fn(int(center[0]), int(center[1]))
    if not isinstance(probed, tuple) or len(probed) not in (2, 3, 5):
        return None, (
            "point_probe_empty "
            f"center={center} uia_n={uia_n}"
        )
    preferred = str(probed[0] or "").strip()
    raw_box = probed[1]
    control_type = str(probed[2] or "").strip() if len(probed) >= 3 else ""
    probe_name = str(probed[3] or "").strip() if len(probed) >= 5 else ""
    probe_value = str(probed[4] or "").strip() if len(probed) >= 5 else ""
    name_value = _probe_name_value_suffix(probe_name, probe_value)
    label = resolve_usable_uia_probe_label(
        preferred=preferred,
        name=probe_name,
        value=probe_value,
    )
    if not label:
        return None, (
            "point_probe_empty_label "
            f"label={preferred!r}{name_value} center={center}"
        )
    recorded = str(recorded_text or "").strip()
    if recorded and not ocr_uia_labels_soft_agree(recorded, label):
        return None, (
            "efp_label_disagree "
            f"recorded={recorded!r} label={label!r}{name_value} center={center}"
        )
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None, (
            f"point_probe_bad_box label={label!r}{name_value} center={center}"
        )
    try:
        box = tuple(int(v) for v in raw_box)
    except (TypeError, ValueError):
        return None, (
            f"point_probe_bad_box label={label!r}{name_value} center={center}"
        )
    if not _point_in_box(center[0], center[1], box):
        return None, (
            "point_probe_box_misses_point "
            f"label={label!r}{name_value} box={box} center={center}"
        )
    efp_payload: dict[str, Any] = {
        "bbox": [int(box[0]), int(box[1]), int(box[2]), int(box[3])],
    }
    if probe_name or probe_value:
        efp_payload["name"] = probe_name
        efp_payload["value"] = probe_value
    elif preferred:
        # Short probe form without raw Name/Value — keep preferred as name.
        efp_payload["name"] = preferred
        efp_payload["value"] = ""
    if control_type:
        efp_payload["control_type"] = control_type
    return (
        _hit(
            label,
            box,
            "element_from_point",
            control_type=control_type,
            element_from_point=efp_payload,
        ),
        f"element_from_point label={label!r}{name_value}",
    )


def _choose_uia_class_hit(
    center: tuple[int, int],
    uia_boxes: list[RectXywh] | None,
    *,
    label: str,
    source: str,
) -> UiaReplayRepairHit | None:
    """Smallest live UIA control bbox containing ``center``, or None."""
    hit, _reason = _choose_uia_class_hit_with_reason(
        center, uia_boxes, label=label, source=source
    )
    return hit


def _choose_uia_class_hit_with_reason(
    center: tuple[int, int],
    uia_boxes: list[RectXywh] | None,
    *,
    label: str,
    source: str,
) -> tuple[UiaReplayRepairHit | None, str]:
    """Smallest live UIA control bbox containing ``center``, plus a miss reason."""
    containing: list[RectXywh] = []
    for raw in uia_boxes or []:
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            continue
        try:
            box = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
        except (TypeError, ValueError):
            continue
        if box[2] <= 0 or box[3] <= 0:
            continue
        if not _point_in_box(center[0], center[1], box):
            continue
        containing.append(box)
    total = len(uia_boxes or [])
    if not containing:
        return None, (
            f"no_{source}_at_point "
            f"label={label!r} center={center} class_n={total}"
        )
    box = min(containing, key=lambda item: int(item[2]) * int(item[3]))
    return _hit(label, box, source), f"{source} label={label!r}"


def replay_repair_slots(
    recording_dir: Path,
    event_index: int,
    calls: list[dict[str, Any]],
) -> list[UiaReplayRepairRequest | None]:
    """Slots aligned with ``find_mouse_point`` calls inside this step's tool list."""
    names = [
        str(call.get("name") or "")
        for call in calls
        if isinstance(call, dict)
    ]
    if not any(name in ("drag", "move_mouse") for name in names):
        _log(
            "uia replay repair no slots "
            f"event={int(event_index)} reason=no_pointer_tool_calls "
            f"tools={names!r}"
        )
        return []
    slots: list[UiaReplayRepairRequest | None] = []
    for name in names:
        if name == "drag":
            slots.append(_load_request(recording_dir, event_index, "start"))
            slots.append(_load_request(recording_dir, event_index, "end"))
        elif name == "move_mouse":
            slots.append(_load_request(recording_dir, event_index, "click"))
    if not any(slot is not None for slot in slots):
        return []
    return slots


def attempt_uia_replay_repair(
    request: UiaReplayRepairRequest,
    click_window: dict[str, Any] | None,
    uia_boxes: list[LabeledBox],
    ocr_boxes: list[LabeledBox],
    *,
    uia_scrollbar_boxes: list[RectXywh] | None = None,
    uia_input_boxes: list[RectXywh] | None = None,
    live_uia_snapshot: dict[str, Any] | None = None,
) -> tuple[int, int, dict[str, Any]] | None:
    """Match, persist the UIA instruction, and return the click point."""
    from src.recorder.uia_probe import (
        bind_element_from_point_timing,
        summarize_element_from_point_timing,
        uia_text_element_at_point,
    )
    from src.recorder.window_snapshot import find_matching_click_window

    prefix = (
        "uia replay repair miss "
        f"event={request.event_index} side={request.side} "
        f"recorded={request.recorded_text!r}"
    )
    if not isinstance(click_window, dict):
        _log(f"{prefix} reason=no_click_window")
        return None
    live = find_matching_click_window(click_window)
    if live is None:
        _log(f"{prefix} reason=no_live_click_window_match")
        return None
    with bind_element_from_point_timing() as efp_samples:
        hit, reason = choose_uia_replay_repair_with_reason(
            recorded_bbox=request.recorded_bbox,
            recorded_text=request.recorded_text,
            recorded_window_xywh=request.recorded_window_xywh,
            live_window_xywh=live.screen_rect(),
            uia_boxes=uia_boxes,
            ocr_boxes=ocr_boxes,
            point_probe_fn=uia_text_element_at_point,
            uia_scrollbar_boxes=uia_scrollbar_boxes,
            uia_input_boxes=uia_input_boxes,
            recorded_is_icon=bool(request.recorded_is_icon),
        )
        write_request = request
        if hit is None and request.recorded_is_icon:
            from src.recorder.vision_context import load_yolo_ocr_payload

            suffix = "_end" if request.side == "end" else ""
            payload = load_yolo_ocr_payload(
                Path(request.recording_dir), request.event_index, suffix=suffix
            )
            input_primary = _recorded_input_primary(payload)
            if input_primary is not None:
                input_bbox, input_text = input_primary
                _log(
                    "uia replay repair icon miss; trying input fallback "
                    f"event={request.event_index} side={request.side} "
                    f"icon_reason={reason} input_bbox={input_bbox}"
                )
                hit, reason = choose_uia_replay_repair_with_reason(
                    recorded_bbox=input_bbox,
                    recorded_text=input_text,
                    recorded_window_xywh=request.recorded_window_xywh,
                    live_window_xywh=live.screen_rect(),
                    uia_boxes=uia_boxes,
                    ocr_boxes=ocr_boxes,
                    point_probe_fn=uia_text_element_at_point,
                    uia_scrollbar_boxes=uia_scrollbar_boxes,
                    uia_input_boxes=uia_input_boxes,
                    recorded_is_icon=False,
                )
                if hit is not None:
                    write_request = UiaReplayRepairRequest(
                        recording_dir=request.recording_dir,
                        event_index=request.event_index,
                        side=request.side,
                        recorded_bbox=input_bbox,
                        recorded_text=input_text,
                        recorded_window_xywh=request.recorded_window_xywh,
                        recorded_is_icon=False,
                    )
    efp_s, efp_n = summarize_element_from_point_timing(efp_samples)
    efp_timing_note = f" element_from_point_s={efp_s:.3f} n={efp_n}"
    if hit is not None and hit.source == "element_from_point":
        from src.recorder.uia_probe import parents_chain_at_point

        try:
            parents = parents_chain_at_point(int(hit.cx), int(hit.cy))
        except Exception:
            parents = []
        if parents:
            efp_sidecar = dict(hit.element_from_point or {})
            efp_sidecar["parents"] = parents
            hit = UiaReplayRepairHit(
                label=hit.label,
                bbox=hit.bbox,
                source=hit.source,
                cx=hit.cx,
                cy=hit.cy,
                control_type=hit.control_type,
                element_from_point=efp_sidecar,
            )
    if hit is None:
        _log(
            f"{prefix} reason={reason} "
            f"uia_n={len(uia_boxes)} ocr_n={len(ocr_boxes)} "
            f"input_n={len(uia_input_boxes or [])} "
            f"scrollbar_n={len(uia_scrollbar_boxes or [])} "
            f"bbox={request.recorded_bbox} "
            f"recorded_window={request.recorded_window_xywh} "
            f"live_window={live.screen_rect()}"
            f"{efp_timing_note}"
        )
        return None
    others = [
        item
        for item in uia_boxes
        if _labeled_parts(item)[1] != hit.label or _labeled_parts(item)[0] != hit.bbox
    ]
    is_scrollbar = (
        hit.label == "滾動條"
        or hit.source == "uia_scrollbar"
        or hit.control_type == "scrollbar"
    )
    is_input = (
        hit.label == "輸入欄"
        or hit.source == "uia_input"
        or hit.control_type == "input"
        or hit.control_type == "combo_box"
    )
    track_percent = _recorded_track_percent(write_request) if is_scrollbar else None
    repair_snapshot = build_repair_uia_snapshot(
        live_hwnd=int(live.hwnd or 0),
        live_window_xywh=live.screen_rect(),
        live_uia_snapshot=live_uia_snapshot,
        uia_boxes=uia_boxes,
        uia_input_boxes=uia_input_boxes,
        uia_scrollbar_boxes=uia_scrollbar_boxes,
    )
    try:
        write_uia_replay_repair(
            write_request,
            label=hit.label,
            source=hit.source,
            bbox=hit.bbox,
            others=others,
            control_type=hit.control_type,
            track_percent=track_percent,
            uia_snapshot=repair_snapshot,
            element_from_point=hit.element_from_point,
        )
    except Exception as exc:
        _log(
            "uia replay repair persist failed "
            f"event={request.event_index} {type(exc).__name__}: {exc}"
        )
    cx, cy = hit.cx, hit.cy
    class_name = "text"
    target_kind = "text"
    if track_percent is not None:
        from cua_mcp.scrollbar_arrows import point_from_scrollbar_percent

        cx, cy = point_from_scrollbar_percent(hit.bbox, track_percent)
        class_name = "scrollbar"
        target_kind = "scrollbar"
    elif is_input:
        class_name = "input"
        target_kind = "input"
    _log(
        "uia replay repair hit "
        f"event={request.event_index} side={request.side} "
        f"label={hit.label!r} source={hit.source} "
        f"center=[{cx},{cy}]"
        + (f" track_percent={track_percent}" if track_percent is not None else "")
        + efp_timing_note
    )
    return cx, cy, {
        "selected_index": 0,
        "class_name": class_name,
        "image_center": {"x": cx, "y": cy},
        "resolved_center": {"x": cx, "y": cy},
        "relative_offset": {"dx": 0, "dy": 0},
        "track_percent": track_percent,
        "char_target": None,
        "char_occurrence": None,
        "target_kind": target_kind,
        "target_text": hit.label,
        "target_icons": [],
        "target_bbox": {
            "x": hit.bbox[0],
            "y": hit.bbox[1],
            "w": hit.bbox[2],
            "h": hit.bbox[3],
        },
        "peer_bboxes": [],
        "landmarks": [],
        "selection_method": "uia_replay_repair",
        "uia_replay_repair": {"label": hit.label, "source": hit.source},
        "element_from_point_s": round(float(efp_s), 3),
        "element_from_point_n": int(efp_n),
    }


def write_uia_replay_repair(
    request: UiaReplayRepairRequest,
    *,
    label: str,
    source: str,
    bbox: RectXywh,
    others: list[LabeledBox],
    control_type: str = "",
    track_percent: int | None = None,
    uia_snapshot: dict[str, Any] | None = None,
    element_from_point: dict[str, Any] | None = None,
) -> str | None:
    """Rewrite the analysis instruction from UIA labels and refresh the tool cache."""
    run_dir = Path(request.recording_dir)
    event_path = event_json_path(run_dir, request.event_index)
    raw_event = read_json(event_path, None)
    if not isinstance(raw_event, dict):
        return None
    # Stamp live EFP onto the event so compile emits hub_source=uia_efp + parents.
    if isinstance(element_from_point, dict) and element_from_point:
        from src.recorder.uia_probe.parents import _normalize_parents_chain

        efp_out: dict[str, Any] = {}
        if "name" in element_from_point:
            efp_out["name"] = str(element_from_point.get("name") or "")
        if "value" in element_from_point:
            efp_out["value"] = str(element_from_point.get("value") or "")
        parents = _normalize_parents_chain(element_from_point.get("parents"))
        if parents:
            efp_out["parents"] = parents
        ct = str(element_from_point.get("control_type") or control_type or "").strip()
        if ct:
            efp_out["control_type"] = ct
        bbox_efp = element_from_point.get("bbox")
        if isinstance(bbox_efp, (list, tuple)) and len(bbox_efp) == 4:
            try:
                efp_out["bbox"] = [int(v) for v in bbox_efp]
            except (TypeError, ValueError):
                pass
        if efp_out:
            raw_event["element_from_point"] = efp_out
            write_json(event_path, raw_event)
    event = RecordedEvent.from_dict(raw_event)
    analysis_path = run_dir / "analysis" / f"event_{int(request.event_index):03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        analysis = {"event_index": int(request.event_index)}
    instruction = _instruction_from_hit(
        event,
        request,
        label,
        bbox,
        others,
        analysis,
        control_type=control_type,
        track_percent=track_percent,
        hub_source="uia_efp" if source == "element_from_point" else None,
    )
    if not instruction:
        return None
    remember_yolo_ocr_fallback(analysis, event, run_dir)
    from src.recorder.vision_context import mark_recorded_side_repaired_to_uia

    mark_recorded_side_repaired_to_uia(run_dir, request.event_index, request.side)
    analysis["instruction"] = instruction
    block = analysis.get("uia_replay_repair")
    if not isinstance(block, dict):
        block = {}
    side_block: dict[str, Any] = {"label": label, "source": source}
    if control_type:
        side_block["control_type"] = control_type
    if track_percent is not None:
        side_block["track_percent"] = int(track_percent)
    if isinstance(uia_snapshot, dict):
        side_block["uia_snapshot"] = uia_snapshot
    if isinstance(element_from_point, dict) and element_from_point:
        side_block["element_from_point"] = element_from_point
    block[request.side] = side_block
    # Scrollbar drag: the other side is the same bar at another percent — mark it
    # too so pin-skipped end loads do not leave a stranded yolo_ocr repair slot.
    if event.kind == "drag" and label == "滾動條":
        other_side, other_percent = _paired_scrollbar_other_side(request)
        if other_side is not None and other_percent is not None:
            mark_recorded_side_repaired_to_uia(
                run_dir, request.event_index, other_side
            )
            other_block: dict[str, Any] = {
                "label": "滾動條",
                "source": source,
                "track_percent": int(other_percent),
            }
            if isinstance(uia_snapshot, dict):
                other_block["uia_snapshot"] = uia_snapshot
            block[other_side] = other_block
    block["label"] = label
    block["source"] = source
    if control_type:
        block["control_type"] = control_type
    if track_percent is not None:
        block["track_percent"] = int(track_percent)
    if isinstance(uia_snapshot, dict):
        block["uia_snapshot"] = uia_snapshot
    analysis["uia_replay_repair"] = block

    from src.recorder.compile_tool_calls import (
        rebuild_recording_instruction_tool_cache,
        set_analysis_tool_calls,
    )

    set_analysis_tool_calls(
        analysis,
        event,
        instruction,
        run_dir=run_dir,
        vision=_vision_for_side(
            request.side,
            label,
            bbox,
            others,
            control_type=control_type,
            track_percent=track_percent,
            hub_source="uia_efp" if source == "element_from_point" else None,
        ),
    )
    write_json(analysis_path, analysis)
    rebuild_recording_instruction_tool_cache(run_dir)
    from src.common.run_control import mark_recording_replay_dirty
    from src.common.script_helper import invalidate_recording_replay_cache

    invalidate_recording_replay_cache(run_dir)
    mark_recording_replay_dirty()
    return instruction


def _instruction_from_hit(
    event: RecordedEvent,
    request: UiaReplayRepairRequest,
    label: str,
    bbox: RectXywh,
    others: list[LabeledBox],
    analysis: dict[str, Any],
    *,
    control_type: str = "",
    track_percent: int | None = None,
    hub_source: str | None = None,
) -> str | None:
    from src.recorder.analyze import (
        is_scrollbar_metric_drag_instruction,
        rebuild_pointer_instruction,
        restored_scrollbar_metric_drag_instruction,
    )

    primary = _candidate(
        label, bbox, control_type=control_type, hub_source=hub_source
    )
    extra = []
    for item in others:
        box, text, other_type = _labeled_parts(item)
        if not text or (text == label and box == bbox):
            continue
        if text in _CLASS_REPAIR_LABELS:
            continue
        extra.append(_candidate(text, box, control_type=other_type))
    repaired = _vision([primary, *extra], (bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2))
    from src.recorder.vision_context import VISION_PATH_REPAIR_REASON

    repaired["vision_path"] = "uia"
    repaired["vision_path_reason"] = VISION_PATH_REPAIR_REASON
    if label == "滾動條" and track_percent is not None:
        _attach_scrollbar_track(repaired, bbox, track_percent)
    if event.kind == "drag":
        other = _other_side_vision(request)
        if other is None:
            other_text = _other_side_text(request)
            if not other_text:
                other_text = _fallback_other_anchor(
                    str(analysis.get("instruction") or ""), request
                )
            if not other_text:
                return _replace_anchor(
                    str(analysis.get("instruction") or ""), request, label
                )
            other = _vision([_candidate(other_text, (0, 0, 8, 8))], (4, 4))
            other_side = "start" if request.side == "end" else "end"
            _copy_stored_vision_mode(request, other, other_side)
        repair_run_dir = Path(request.recording_dir)
        if request.side == "end":
            rebuilt = rebuild_pointer_instruction(
                event,
                other,
                repaired,
                promote_primary=False,
                run_dir=repair_run_dir,
            )
        else:
            rebuilt = rebuild_pointer_instruction(
                event,
                repaired,
                other,
                promote_primary=False,
                run_dir=repair_run_dir,
            )
        if rebuilt:
            return rebuilt
        return _replace_anchor(str(analysis.get("instruction") or ""), request, label)

    rebuilt = rebuild_pointer_instruction(
        event,
        repaired,
        promote_primary=False,
        run_dir=Path(request.recording_dir),
    )
    stored = str(analysis.get("instruction") or "")
    if rebuilt and is_scrollbar_metric_drag_instruction(rebuilt):
        return rebuilt
    if is_scrollbar_metric_drag_instruction(stored):
        restored = restored_scrollbar_metric_drag_instruction(stored, repaired)
        if restored:
            return restored
    if rebuilt:
        return rebuilt
    return _replace_anchor(str(analysis.get("instruction") or ""), request, label)


def _vision_for_side(
    side: str,
    label: str,
    bbox: RectXywh,
    others: list[LabeledBox],
    *,
    control_type: str = "",
    track_percent: int | None = None,
    hub_source: str | None = None,
) -> dict[str, Any]:
    primary = _candidate(
        label, bbox, control_type=control_type, hub_source=hub_source
    )
    extra = [
        _candidate(text, box, control_type=other_type)
        for box, text, other_type in (_labeled_parts(item) for item in others)
        if text and text not in _CLASS_REPAIR_LABELS
    ]
    vision = _vision(
        [primary, *extra],
        (bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2),
    )
    if label == "滾動條" and track_percent is not None:
        _attach_scrollbar_track(vision, bbox, track_percent)
    if side == "end":
        end_vision: dict[str, Any] = {
            "candidates": [
                _candidate(
                    label, bbox, control_type=control_type, hub_source=hub_source
                )
            ],
            "used_vision": True,
        }
        if label == "滾動條" and track_percent is not None:
            _attach_scrollbar_track(end_vision, bbox, track_percent)
        return end_vision
    return vision


def _load_request(
    recording_dir: Path,
    event_index: int,
    side: str,
) -> UiaReplayRepairRequest | None:
    request, reason = _load_request_with_reason(recording_dir, event_index, side)
    if request is None and reason:
        _log(
            "uia replay repair slot skip "
            f"event={int(event_index)} side={side} reason={reason}"
        )
    return request


def _load_request_with_reason(
    recording_dir: Path,
    event_index: int,
    side: str,
) -> tuple[UiaReplayRepairRequest | None, str]:
    """Build a repair request, or ``(None, reason)`` when this side is not repairable."""
    run_dir = Path(recording_dir)
    raw_event = read_json(event_json_path(run_dir, event_index), None)
    if not isinstance(raw_event, dict):
        return None, "no_event_json"
    try:
        event = RecordedEvent.from_dict(raw_event)
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"bad_event_json:{type(exc).__name__}"
    analysis = read_json(run_dir / "analysis" / f"event_{int(event_index):03d}.json", None)
    instruction = ""
    if isinstance(analysis, dict):
        instruction = str(analysis.get("instruction") or "")
    from cua_mcp.caption_buttons import caption_role_from_instruction

    if instruction and caption_role_from_instruction(instruction):
        return None, "caption_button_instruction"
    if instruction:
        from cua_mcp.instruction_offset import parse_mouse_target_instruction

        _, offset_dx, offset_dy, _, _, _, _ = parse_mouse_target_instruction(
            instruction
        )
        if offset_dx != 0 or offset_dy != 0:
            return None, "pixel_offset_instruction"
    window = event.end_click_window if side == "end" else event.click_window
    recorded_window = _window_xywh(window if isinstance(window, dict) else None)
    if recorded_window is None:
        return None, "no_recorded_click_window"
    from src.recorder.vision_context import load_yolo_ocr_payload

    suffix = "_end" if side == "end" else ""
    payload = load_yolo_ocr_payload(run_dir, event_index, suffix=suffix)
    if not isinstance(payload, dict):
        return None, "no_yolo_ocr_payload"
    vision_path = str(payload.get("vision_path") or "").strip()
    if vision_path != "yolo_ocr":
        return None, f"vision_path_not_yolo_ocr:{vision_path or 'missing'}"
    scrollbar_primary = _recorded_scrollbar_primary(
        payload, allow_off_track=(side == "end")
    )
    icon_primary = (
        None if scrollbar_primary is not None else _recorded_icon_primary(payload)
    )
    input_primary = (
        None
        if scrollbar_primary is not None or icon_primary is not None
        else _recorded_input_primary(payload)
    )
    recorded_is_icon = False
    if scrollbar_primary is not None:
        bbox, text = scrollbar_primary
    elif icon_primary is not None:
        bbox, text, recorded_is_icon = icon_primary
    elif input_primary is not None:
        bbox, text = input_primary
    else:
        snapshot = event.end_uia_snapshot if side == "end" else event.uia_snapshot
        primary = _recorded_primary(payload)
        if primary is None:
            return None, "no_recorded_primary_candidate"
        bbox, text, recorded_is_icon = primary
        # Legacy FindAll snapshot cover veto (new recordings leave snapshot empty).
        probe = _repair_probe_screen_xy(
            event,
            side,
            recorded_window,
            bbox,
            snapshot if isinstance(snapshot, dict) else None,
        )
        covering = snapshot_usable_covering_labels(
            snapshot if isinstance(snapshot, dict) else None,
            probe,
        )
        if covering:
            from src.recorder.uia_probe import ocr_uia_labels_soft_agree

            if not any(ocr_uia_labels_soft_agree(text, label) for label in covering):
                return None, "recorded_uia_snapshot_already_usable"
    return (
        UiaReplayRepairRequest(
            recording_dir=run_dir,
            event_index=int(event_index),
            side=side,
            recorded_bbox=bbox,
            recorded_text=text,
            recorded_window_xywh=recorded_window,
            recorded_is_icon=recorded_is_icon,
        ),
        "",
    )


def _first_icon_chinese_id(cand: dict[str, Any]) -> str:
    icons = cand.get("icons")
    if not isinstance(icons, list):
        return ""
    for icon in icons:
        if not isinstance(icon, dict):
            continue
        chinese_id = str(icon.get("chinese_id") or "").strip()
        if chinese_id:
            return chinese_id
    return ""


def _class_repair_label(class_name: str) -> str:
    from cua_mcp.select_ui_element import _ANCHOR_SUFFIX_BY_CLASS

    if class_name not in ("input", "scrollbar"):
        return ""
    return str(_ANCHOR_SUFFIX_BY_CLASS.get(class_name) or "").strip()


def _parse_candidate_bbox(cand: dict[str, Any]) -> RectXywh | None:
    bbox = cand.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        box = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
    except (TypeError, ValueError):
        return None
    if box[2] <= 0 or box[3] <= 0:
        return None
    return box


def _payload_local_cursor(payload: dict[str, Any] | None) -> tuple[int, int] | None:
    if not isinstance(payload, dict):
        return None
    local = payload.get("local_cursor")
    if not isinstance(local, (list, tuple)) or len(local) < 2:
        local = payload.get("cursor_xy")
    if not isinstance(local, (list, tuple)) or len(local) < 2:
        return None
    try:
        return int(local[0]), int(local[1])
    except (TypeError, ValueError):
        return None


def _recorded_scrollbar_primary(
    payload: dict[str, Any] | None,
    *,
    allow_off_track: bool = False,
) -> tuple[RectXywh, str] | None:
    """Return the scrollbar under the recorded cursor when present.

    Drag-end releases may sit slightly off the track; pass
    ``allow_off_track=True`` so those still count via
    ``_forced_scrollbar_covers_release``. Click/start sides must hit the bar.
    """
    if not isinstance(payload, dict):
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return None
    cursor = _payload_local_cursor(payload)
    from src.recorder.vision_context.scrollbar_press import (
        _forced_scrollbar_covers_release,
    )

    bars: list[RectXywh] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        if str(cand.get("class_name") or "").strip() != "scrollbar":
            continue
        box = _parse_candidate_bbox(cand)
        if box is None:
            continue
        if cursor is None:
            bars.append(box)
            continue
        lx, ly = cursor
        if _point_in_box(lx, ly, box):
            bars.append(box)
            continue
        if allow_off_track and _forced_scrollbar_covers_release(lx, ly, box):
            bars.append(box)
    if not bars:
        return None
    box = min(bars, key=lambda item: int(item[2]) * int(item[3]))
    return box, "滾動條"


def _recorded_input_primary(
    payload: dict[str, Any] | None,
) -> tuple[RectXywh, str] | None:
    """Return the input under the recorded cursor when present."""
    if not isinstance(payload, dict):
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return None
    cursor = _payload_local_cursor(payload)
    fields: list[RectXywh] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        if str(cand.get("class_name") or "").strip() != "input":
            continue
        box = _parse_candidate_bbox(cand)
        if box is None:
            continue
        if cursor is None:
            fields.append(box)
            continue
        if _point_in_box(cursor[0], cursor[1], box):
            fields.append(box)
    if not fields:
        return None
    box = min(fields, key=lambda item: int(item[2]) * int(item[3]))
    return box, "輸入欄"


def _recorded_icon_primary(
    payload: dict[str, Any] | None,
) -> tuple[RectXywh, str, bool] | None:
    """Return the smallest PUA icon under the recorded cursor, if any.

    Requires ``local_cursor`` so a bare icon list cannot steal field-body clicks.
    """
    if not isinstance(payload, dict):
        return None
    cursor = _payload_local_cursor(payload)
    if cursor is None:
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return None
    from cua_mcp.icon_map import text_is_pua_only

    icons: list[tuple[RectXywh, str]] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        box = _parse_candidate_bbox(cand)
        if box is None:
            continue
        if not _point_in_box(cursor[0], cursor[1], box):
            continue
        text = str(cand.get("text") or "").strip()
        if not text or not text_is_pua_only(text):
            continue
        chinese_id = _first_icon_chinese_id(cand)
        if not chinese_id:
            continue
        icons.append((box, chinese_id))
    if not icons:
        return None
    box, chinese_id = min(icons, key=lambda item: int(item[0][2]) * int(item[0][3]))
    return box, chinese_id, True


def _recorded_primary(
    payload: dict[str, Any] | None,
) -> tuple[RectXywh, str, bool] | None:
    """Return ``(bbox, text, recorded_is_icon)`` for the first repairable candidate."""
    if not isinstance(payload, dict):
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return None
    from cua_mcp.icon_map import text_is_pua_only

    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        box = _parse_candidate_bbox(cand)
        if box is None:
            continue
        class_label = _class_repair_label(str(cand.get("class_name") or "").strip())
        if class_label:
            return box, class_label, False
        text = str(cand.get("text") or "").strip()
        if not text:
            continue
        if text_is_pua_only(text):
            chinese_id = _first_icon_chinese_id(cand)
            if chinese_id:
                return box, chinese_id, True
        return box, text, False
    return None


def _recorded_track_percent(request: UiaReplayRepairRequest) -> int | None:
    """Track percent from stored payload or recorded cursor on the recorded bar."""
    from cua_mcp.scrollbar_arrows import scrollbar_axis_percent
    from src.recorder.vision_context import load_yolo_ocr_payload

    suffix = "_end" if request.side == "end" else ""
    payload = load_yolo_ocr_payload(
        Path(request.recording_dir), request.event_index, suffix=suffix
    )
    if isinstance(payload, dict):
        track = payload.get("scrollbar_track")
        if isinstance(track, dict):
            percent = track.get("percent")
            if isinstance(percent, int) and not isinstance(percent, bool):
                if 0 <= percent <= 100:
                    return percent
        cursor = _payload_local_cursor(payload)
        if cursor is not None:
            return scrollbar_axis_percent(
                cursor[0], cursor[1], request.recorded_bbox
            )
    raw_event = read_json(event_json_path(Path(request.recording_dir), request.event_index), None)
    if not isinstance(raw_event, dict):
        return None
    try:
        event = RecordedEvent.from_dict(raw_event)
    except (KeyError, TypeError, ValueError):
        return None
    xy = event.end_xy if request.side == "end" else event.cursor_xy
    if not isinstance(xy, (list, tuple)) or len(xy) < 2:
        return None
    try:
        return scrollbar_axis_percent(int(xy[0]), int(xy[1]), request.recorded_bbox)
    except (TypeError, ValueError):
        return None


def _attach_scrollbar_track(
    vision: dict[str, Any],
    bbox: RectXywh,
    percent: int,
) -> None:
    from cua_mcp.scrollbar_arrows import scrollbar_orientation

    x, y, w, h = (int(v) for v in bbox)
    vision["scrollbar_track"] = {
        "bbox": [x, y, w, h],
        "axis": scrollbar_orientation((x, y, w, h)),
        "percent": int(percent),
        "anchor_class": "scrollbar",
    }


def _window_xywh(raw: dict[str, Any] | None) -> RectXywh | None:
    if not isinstance(raw, dict):
        return None
    rect = raw.get("rect")
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return None
    try:
        box = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
    except (TypeError, ValueError):
        return None
    if box[2] <= 0 or box[3] <= 0:
        return None
    return box


def _other_side_text(request: UiaReplayRepairRequest) -> str:
    from src.recorder.vision_context import load_yolo_ocr_payload

    suffix = "" if request.side == "end" else "_end"
    primary = _recorded_primary(
        load_yolo_ocr_payload(Path(request.recording_dir), request.event_index, suffix=suffix)
    )
    if primary is None:
        return ""
    return primary[1]


def _paired_scrollbar_other_side(
    request: UiaReplayRepairRequest,
) -> tuple[str | None, int | None]:
    """Other drag side name and track percent when that side is also a scrollbar."""
    other = _other_side_vision(request)
    if not isinstance(other, dict):
        return None, None
    track = other.get("scrollbar_track")
    if not isinstance(track, dict):
        return None, None
    percent = track.get("percent")
    if not isinstance(percent, int) or isinstance(percent, bool):
        return None, None
    if not (0 <= percent <= 100):
        return None, None
    other_side = "start" if request.side == "end" else "end"
    return other_side, percent


def _other_side_vision(request: UiaReplayRepairRequest) -> dict[str, Any] | None:
    """Build the other drag side as a scrollbar+track when that side was a bar."""
    from src.recorder.vision_context import (
        VISION_PATH_REPAIR_REASON,
        load_yolo_ocr_payload,
    )

    other_side = "start" if request.side == "end" else "end"
    suffix = "_end" if other_side == "end" else ""
    payload = load_yolo_ocr_payload(
        Path(request.recording_dir), request.event_index, suffix=suffix
    )
    scrollbar = _recorded_scrollbar_primary(
        payload, allow_off_track=(other_side == "end")
    )
    if scrollbar is None:
        return None
    box, _label = scrollbar
    other_request = UiaReplayRepairRequest(
        recording_dir=Path(request.recording_dir),
        event_index=int(request.event_index),
        side=other_side,
        recorded_bbox=box,
        recorded_text="滾動條",
        recorded_window_xywh=request.recorded_window_xywh,
    )
    percent = _recorded_track_percent(other_request)
    if percent is None:
        return None
    vision = _vision(
        [_candidate("滾動條", box)],
        (box[0] + box[2] // 2, box[1] + box[3] // 2),
    )
    _attach_scrollbar_track(vision, box, percent)
    # Same physical bar as the repaired side — promote both to UIA together.
    vision["vision_path"] = "uia"
    vision["vision_path_reason"] = VISION_PATH_REPAIR_REASON
    return vision


def persist_pinned_scrollbar_end_repair(
    request: UiaReplayRepairRequest,
    *,
    bbox: RectXywh,
    track_percent: int,
    others: list[LabeledBox] | None = None,
) -> str | None:
    """Persist end-side UIA repair after drag pins onto the start scrollbar.

    Skips YOLO/OCR; the live pin already named the bar and destination percent.
    """
    if str(request.recorded_text or "").strip() != "滾動條":
        return None
    if not (0 <= int(track_percent) <= 100):
        return None
    x, y, w, h = (int(v) for v in bbox)
    if w <= 0 or h <= 0:
        return None
    return write_uia_replay_repair(
        request,
        label="滾動條",
        source="uia_scrollbar",
        bbox=(x, y, w, h),
        others=list(others or []),
        track_percent=int(track_percent),
    )


def landmarks_to_labeled_boxes(landmarks: Any) -> list[LabeledBox]:
    """Convert move_mouse landmark rects into repair nearby boxes."""
    if not isinstance(landmarks, list):
        return []
    boxes: list[LabeledBox] = []
    for item in landmarks:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        rect = item.get("rect")
        if not isinstance(rect, (list, tuple)) or len(rect) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(v) for v in rect[:4])
        except (TypeError, ValueError):
            continue
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        boxes.append(((x1, y1, w, h), label))
    return boxes


def _fallback_other_anchor(instruction: str, request: UiaReplayRepairRequest) -> str:
    """The other drag anchor, taken from the current instruction when YOLO is missing."""
    import re

    names = re.findall(r"「([^」]+)」", instruction or "")
    recorded = request.recorded_text
    for name in names:
        if name != recorded:
            return name
    return ""


_CLASS_REPAIR_LABELS = frozenset({"輸入欄", "滾動條"})


def _replace_anchor(
    instruction: str,
    request: UiaReplayRepairRequest,
    label: str,
) -> str | None:
    from src.common.nearby_side import strip_nearby_context_comments

    stripped = strip_nearby_context_comments(instruction or "").strip()
    recorded = str(request.recorded_text or "").strip()
    replacement = f"「{label}」"
    needle = f"「{recorded}」"
    if needle in stripped:
        return stripped.replace(needle, replacement, 1)
    if recorded in _CLASS_REPAIR_LABELS and recorded in stripped:
        # Keep bare 滾動條 / 輸入欄 when the repair target is still that class.
        if label in _CLASS_REPAIR_LABELS:
            return stripped
        return stripped.replace(recorded, f"{replacement}文字", 1)
    return None


def _candidate(
    text: str,
    bbox: RectXywh,
    *,
    control_type: str = "",
    hub_source: str | None = None,
) -> dict[str, Any]:
    x, y, w, h = (int(v) for v in bbox)
    label = str(text or "").strip()
    token = str(control_type or "").strip()
    source = str(hub_source or "").strip().lower()
    if label == "滾動條" or token == "scrollbar":
        from cua_mcp.yolo_onnx import YOLO_CLASS_SCROLLBAR

        out = {
            "bbox": [x, y, w, h],
            "center": [x + w // 2, y + h // 2],
            "class_id": YOLO_CLASS_SCROLLBAR,
            "class_name": "scrollbar",
            "text": None,
        }
        if source in {"uia", "uia_efp"}:
            out["source"] = source
        return out
    if label == "輸入欄" or token in {"input", "combo_box"}:
        from cua_mcp.yolo_onnx import YOLO_CLASS_INPUT

        # Named field hosts (EFP Edit/ComboBox Name) keep text so the hub is
        # 「…」輸入欄. Bare class-only 輸入欄 stays unlabeled geometry.
        named = None if label == "輸入欄" else (label or None)
        out = {
            "bbox": [x, y, w, h],
            "center": [x + w // 2, y + h // 2],
            "class_id": YOLO_CLASS_INPUT,
            "class_name": "input",
            "text": named,
        }
        if source in {"uia", "uia_efp"}:
            out["source"] = source
        return out
    payload: dict[str, Any] = {
        "bbox": [x, y, w, h],
        "center": [x + w // 2, y + h // 2],
        "class_name": "text",
        "text": text,
    }
    if source == "uia_efp":
        payload["source"] = "uia_efp"
    if token:
        from src.recorder.uia_probe import UIA_CONTROL_TYPE_SUFFIX

        if token in UIA_CONTROL_TYPE_SUFFIX:
            payload["uia_control_type"] = token
    return payload


def _copy_stored_vision_mode(
    request: UiaReplayRepairRequest,
    vision: dict[str, Any],
    side: str,
) -> None:
    """Keep the other drag side on the path already stored in its yolo_ocr file."""
    from src.recorder.vision_context import load_yolo_ocr_payload
    from src.recorder.vision_context.detections import _copy_recorded_vision_mode

    suffix = "_end" if side == "end" else ""
    _copy_recorded_vision_mode(
        load_yolo_ocr_payload(Path(request.recording_dir), request.event_index, suffix=suffix),
        vision,
    )


def _vision(candidates: list[dict[str, Any]], cursor: tuple[int, int]) -> dict[str, Any]:
    return {
        "used_vision": True,
        "candidates": candidates,
        "local_cursor": [int(cursor[0]), int(cursor[1])],
    }


def _hit(
    label: str,
    box: RectXywh,
    source: str,
    *,
    control_type: str = "",
    element_from_point: dict[str, Any] | None = None,
) -> UiaReplayRepairHit:
    x, y, w, h = (int(v) for v in box)
    token = str(control_type or "").strip()
    if token:
        from src.recorder.uia_probe import UIA_CONTROL_TYPE_SUFFIX

        # Field hosts are outside the labeled-suffix map but must stay typed so
        # repair rebuilds 「…」輸入欄 / 滾動條 hubs.
        if token not in UIA_CONTROL_TYPE_SUFFIX and token not in (
            "input",
            "scrollbar",
        ):
            token = ""
    return UiaReplayRepairHit(
        label=label,
        bbox=(x, y, w, h),
        source=source,
        cx=x + w // 2,
        cy=y + h // 2,
        control_type=token,
        element_from_point=element_from_point,
    )


def _ocr_confirms(mapped: RectXywh, recorded_text: str, ocr_boxes: list[LabeledBox]) -> bool:
    """True when live OCR still shows ``recorded_text`` over the mapped box.

    Accepts a single overlapping label at the repair-confirm similarity floor, or
    a split caption: every whitespace token covered by some overlapping label,
    or a reading-order stitch (space / no-space join) of those labels.
    """
    from cua_mcp.geometry import boxes_overlap, sort_by_reading_order
    from cua_mcp.select_mouse_target.similarity import _label_similarity

    floor = float(_REPAIR_OCR_CONFIRM_SIMILARITY_THRESHOLD)
    recorded = str(recorded_text or "").strip()
    if not recorded:
        return False
    overlapping: list[tuple[RectXywh, str]] = []
    for item in ocr_boxes:
        box, text, _control = _labeled_parts(item)
        label = str(text or "").strip()
        if not label:
            continue
        if not boxes_overlap(mapped, box):
            continue
        if _label_similarity(recorded, label) >= floor:
            return True
        overlapping.append((box, label))
    if not overlapping:
        return False
    tokens = [tok for tok in recorded.split() if tok]
    if len(tokens) >= 2:
        if all(
            any(
                _label_similarity(token, label) >= floor
                for _box, label in overlapping
            )
            for token in tokens
        ):
            return True
    ordered = sort_by_reading_order(
        overlapping,
        center_fn=lambda item: (item[0][0] + item[0][2] / 2.0, item[0][1] + item[0][3] / 2.0),
        row_height_fn=lambda item: float(item[0][3]),
        x_fn=lambda item: float(item[0][0]),
    )
    labels = [label for _box, label in ordered]
    joined_space = " ".join(labels)
    joined_tight = "".join(labels)
    return (
        _label_similarity(recorded, joined_space) >= floor
        or _label_similarity(recorded, joined_tight) >= floor
    )


def _point_in_box(x: int, y: int, box: RectXywh) -> bool:
    from cua_mcp.geometry import point_in_rect_xywh

    return point_in_rect_xywh(x, y, box)


def _log(message: str) -> None:
    try:
        from cua_mcp.select_mouse_target import _log_info

        _log_info(message)
    except Exception:
        pass
