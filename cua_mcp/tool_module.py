from __future__ import annotations

import time
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

from cua_mcp import hand_tools
from cua_mcp.instruction_offset import (
    extract_scrollbar_drag_scroll_percents,
    extract_scrollbar_drag_scroll_values,
    extract_scroll_value,
    extract_track_percent,
)
from cua_mcp.scrollbar_arrows import (
    estimate_scrollbar_thumb_center_from_bgr,
    point_from_scrollbar_percent,
)
from cua_mcp.select_mouse_target import find_mouse_point, resolve_mouse_point
from cua_mcp.visual_mouse import resolve_visual_mouse_point
from cua_mcp.storage import store_clipboard_text, store_image, store_text, _current_run_paths
from src.common.runtime_context import is_smart_mode


def _append_hand_move_timing(meta: dict[str, Any], hand_move_s: float) -> None:
    """Add cursor-move duration onto resolve ``timing`` when present."""
    timing = meta.get("timing")
    if not isinstance(timing, dict):
        return
    seconds = round(max(0.0, float(hand_move_s)), 3)
    timing["hand_move_s"] = seconds
    total = timing.get("total_s")
    if isinstance(total, (int, float)):
        timing["total_s"] = round(float(total) + seconds, 3)
    phases = timing.get("phases")
    if isinstance(phases, list):
        phases.append({"name": "hand_move", "seconds": seconds})


def _with_unified_target_metadata(
    result: dict[str, Any],
    *,
    target_kind: str,
    target_text: str = "",
    target_icons: list[dict[str, Any]] | None = None,
    target_bbox: dict[str, int] | None = None,
) -> dict[str, Any]:
    merged = dict(result)
    merged["target_kind"] = target_kind
    merged["target_text"] = target_text
    merged["target_icons"] = list(target_icons or [])
    if target_bbox is not None:
        merged["target_bbox"] = dict(target_bbox)
    return merged


def _click(
    button: str = "left",
    modifiers: list[str] | None = None,
    clicks: int = 1,
) -> dict[str, Any]:
    n = max(1, int(clicks))
    return hand_tools.click(
        button=button,
        clicks=n,
        interval=0.1 if n > 1 else 0.0,
        modifiers=modifiers,
    )


def _type_text(text: str) -> dict[str, Any]:
    return hand_tools.type_text(text=text)


def _combo_box_readback(combo_name: str, value: str, x: int, y: int) -> tuple[bool, dict[str, Any]]:
    from src.recorder.verify_signals import focused_values_match, read_uia_fields

    fields = read_uia_fields(
        cursor_xy=(x, y),
        want_control=False,
        want_focused=True,
        want_scroll=False,
        want_combo=True,
    )
    focused = fields.get("focused") if isinstance(fields.get("focused"), dict) else {}
    focused_ok = str(focused.get("name") or "") == combo_name and focused_values_match(
        value, str(focused.get("value") or "")
    )
    combo_ok = focused_values_match(value, str(fields.get("combo_value") or ""))
    readback = {
        "focused_name": focused.get("name"),
        "focused_value": focused.get("value"),
        "combo_value": fields.get("combo_value"),
    }
    return focused_ok or combo_ok, readback


def _set_combo_box_value(combo_name: str, value: str, x: int, y: int) -> dict[str, Any]:
    """Focus the combobox at ``(x, y)`` and set its value; type it when SetValue misses."""
    from src.recorder.verify_signals import set_combo_value

    x, y = int(x), int(y)
    set_combo_value(cursor_xy=(x, y), value=value, focus=True)
    ok, readback = _combo_box_readback(combo_name, value, x, y)
    if ok:
        return {"combo_name": combo_name, "value": value, "method": "value_pattern"}
    hand_tools.click(x=x, y=y, button="left")
    hand_tools.hotkey(keys=["ctrl", "a"])
    hand_tools.type_text(text=value)
    ok, readback = _combo_box_readback(combo_name, value, x, y)
    if not ok:
        raise RuntimeError(
            f"combobox {combo_name!r} did not take value {value!r}: {readback}"
        )
    return {"combo_name": combo_name, "value": value, "method": "typed"}


def _press_key(key: str) -> dict[str, Any]:
    return hand_tools.hotkey(keys=key)


def _hotkey(keys: list[str] | str) -> dict[str, Any]:
    return hand_tools.hotkey(keys=keys)


async def _move_mouse(
    instruction: str,
    nearby_objects: list[str] | None = None,
    duration: float = 0.0,
    click_window: dict | None = None,
    landmark_geometry: dict | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    name: str | None = None,
    value: str | None = None,
    hub_source: str | None = None,
    parents: list | None = None,
    efp_control_type: str | None = None,
    efp_toggle_state: str | None = None,
) -> dict[str, Any]:
    gx, gy, meta = await resolve_mouse_point(
        instruction,
        nearby_objects=nearby_objects,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        recorded_efp_name=name,
        recorded_efp_value=value,
        hub_source=hub_source,
        recorded_efp_parents=parents,
        recorded_efp_control_type=efp_control_type,
        recorded_efp_toggle_state=efp_toggle_state,
    )
    move_started = time.perf_counter()
    result = hand_tools.move(x=gx, y=gy, duration=duration)
    _append_hand_move_timing(meta, time.perf_counter() - move_started)
    merged: dict[str, Any] = dict(result)
    merged.update(meta)
    merged["instruction"] = instruction
    if nearby_objects is not None:
        merged["nearby_objects_arg"] = list(nearby_objects)
    if click_window is not None:
        merged["click_window"] = click_window
    if landmark_geometry is not None:
        merged["landmark_geometry"] = landmark_geometry
    if anchor_text is not None:
        merged["anchor_text"] = anchor_text
    if control_type is not None:
        merged["control_type"] = control_type
    if vision_mode is not None:
        merged["vision_mode"] = vision_mode
    # Feasibility: echo recorded ElementFromPoint Name/Value into action args.
    if name is not None:
        merged["name"] = name
    if value is not None:
        merged["value"] = value
    if hub_source is not None:
        merged["hub_source"] = hub_source
    if parents is not None:
        merged["parents"] = parents
    return _with_unified_target_metadata(
        merged,
        target_kind=str(meta.get("target_kind", "mouse_target")),
        target_text=str(meta.get("target_text", "")),
        target_icons=meta.get("target_icons", []),
        target_bbox=meta.get("target_bbox"),
    )


async def _move_mouse_visual(
    instruction: str,
    duration: float = 0.0,
) -> dict[str, Any]:
    """Move to the candidate selected by one multimodal screenshot+OCR LLM pass."""
    gx, gy, meta = await resolve_visual_mouse_point(instruction)
    move_started = time.perf_counter()
    result = hand_tools.move(x=gx, y=gy, duration=duration)
    _append_hand_move_timing(meta, time.perf_counter() - move_started)
    merged: dict[str, Any] = dict(result)
    merged.update(meta)
    merged["instruction"] = instruction
    return _with_unified_target_metadata(
        merged,
        target_kind=str(meta.get("target_kind", "visual_mouse_target")),
        target_text=str(meta.get("target_text", "")),
        target_icons=meta.get("target_icons", []),
        target_bbox=meta.get("target_bbox"),
    )


async def _check_object_exists(
    instruction: str,
    nearby_objects: list[str] | None = None,
) -> dict[str, Any]:
    """Report whether a UI target is on screen; does not move or click."""
    found = await find_mouse_point(
        instruction,
        nearby_objects=nearby_objects,
    )
    if found is None:
        result: dict[str, Any] = {
            "exists": False,
            "instruction": instruction,
        }
        if nearby_objects is not None:
            result["nearby_objects_arg"] = list(nearby_objects)
        return result

    gx, gy, meta = found
    merged: dict[str, Any] = {
        "exists": True,
        "instruction": instruction,
        "x": gx,
        "y": gy,
    }
    merged.update(meta)
    if nearby_objects is not None:
        merged["nearby_objects_arg"] = list(nearby_objects)
    return _with_unified_target_metadata(
        merged,
        target_kind=str(meta.get("target_kind", "mouse_target")),
        target_text=str(meta.get("target_text", "")),
        target_icons=meta.get("target_icons", []),
        target_bbox=meta.get("target_bbox"),
    )


def _wait(seconds: float) -> dict[str, Any]:
    return hand_tools.wait(seconds=seconds)


def _key(key: str) -> dict[str, Any]:
    return hand_tools.key_press(key)


def _right_click() -> dict[str, Any]:
    return hand_tools.click(button="right")


def _middle_click() -> dict[str, Any]:
    return hand_tools.click(button="middle")


def _double_click(modifiers: list[str] | None = None) -> dict[str, Any]:
    return hand_tools.click(button="left", clicks=2, interval=0.1, modifiers=modifiers)


def _triple_click(modifiers: list[str] | None = None) -> dict[str, Any]:
    return hand_tools.click(button="left", clicks=3, interval=0.1, modifiers=modifiers)


def _drag_at_points(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    duration: float = 0.5,
    button: str = "left",
) -> dict[str, Any]:
    return hand_tools.drag(x1, y1, x2, y2, duration=duration, button=button)


def _scrollbar_track_pin_xy(
    bbox: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Stable ElementFromPoint on the track (avoid arrow caps at the ends)."""
    bx, by, bw, bh = bbox
    return bx + max(0, bw // 2), by + max(0, bh // 2)


def _bbox_tuple_from_meta(meta: dict[str, Any]) -> tuple[int, int, int, int] | None:
    bbox = meta.get("target_bbox")
    if not isinstance(bbox, dict):
        return None
    try:
        return (int(bbox["x"]), int(bbox["y"]), int(bbox["w"]), int(bbox["h"]))
    except (KeyError, TypeError, ValueError):
        return None


def _scroll_value_goals_for_drag(
    start_instruction: str,
    destination_instruction: str,
) -> tuple[float, float] | None:
    """RangeValue raw (start, end) from value drag instructions."""
    combined = extract_scrollbar_drag_scroll_values(start_instruction)
    if combined is not None:
        return combined
    start_v = extract_scroll_value(start_instruction)
    end_v = extract_scroll_value(destination_instruction)
    if start_v is None or end_v is None:
        return None
    return float(start_v), float(end_v)


def _scroll_percent_goals_for_drag(
    start_instruction: str,
    destination_instruction: str,
    start_meta: dict[str, Any],
) -> tuple[float, float] | None:
    """UIA ScrollPercent (start, end) when this drag should use closed-loop."""
    if start_meta.get("class_name") != "scrollbar":
        return None
    if _bbox_tuple_from_meta(start_meta) is None:
        return None
    if _scroll_value_goals_for_drag(
        start_instruction, destination_instruction
    ) is not None:
        return None
    combined = extract_scrollbar_drag_scroll_percents(start_instruction)
    if combined is not None:
        return combined
    # Tool cache splits ``從滾動條的A%處`` / ``B%處`` into start/dest args.
    start_pct = extract_track_percent(start_instruction)
    end_pct = extract_track_percent(destination_instruction)
    if start_pct is None or end_pct is None:
        return None
    return float(start_pct), float(end_pct)


def _scrollbar_metric_drag_requested(
    start_instruction: str,
    destination_instruction: str,
) -> bool:
    """True when instructions ask for a scrollbar percent or raw-Value drag."""
    if _scroll_value_goals_for_drag(
        start_instruction, destination_instruction
    ) is not None:
        return True
    if extract_scrollbar_drag_scroll_percents(start_instruction) is not None:
        return True
    start_pct = extract_track_percent(start_instruction)
    end_pct = extract_track_percent(destination_instruction)
    return start_pct is not None and end_pct is not None


def _destination_track_percent_on_pinned_scrollbar(
    start_instruction: str,
    destination_instruction: str,
    start_meta: dict[str, Any],
) -> float | None:
    """Geometry-only destination pin. ``None`` when closed-loop scroll drag applies."""
    if start_meta.get("class_name") != "scrollbar":
        return None
    if _bbox_tuple_from_meta(start_meta) is None:
        return None
    if _scroll_value_goals_for_drag(
        start_instruction, destination_instruction
    ) is not None:
        return None
    if _scroll_percent_goals_for_drag(
        start_instruction, destination_instruction, start_meta
    ) is not None:
        return None
    if extract_track_percent(start_instruction) is None:
        return None
    dest_percent = extract_track_percent(destination_instruction)
    if dest_percent is None:
        return None
    return dest_percent


def _pinned_scrollbar_destination_meta(
    start_meta: dict[str, Any],
    *,
    destination_instruction: str,
    destination_nearby_objects: list[str] | None,
    track_percent: float,
    x: int,
    y: int,
) -> dict[str, Any]:
    end_meta = dict(start_meta)
    end_meta["anchor_instruction"] = destination_instruction
    end_meta["nearby_objects"] = list(destination_nearby_objects or [])
    end_meta["track_percent"] = track_percent
    end_meta["resolved_center"] = {"x": x, "y": y}
    return end_meta


def _consume_pinned_scrollbar_end_repair(
    start_meta: dict[str, Any],
    pinned_bbox: tuple[int, int, int, int],
    track_percent: float,
) -> None:
    """Pop the unused end repair slot after pin; persist UIA end without YOLO/OCR."""
    try:
        from src.recorder.uia_replay_repair import (
            landmarks_to_labeled_boxes,
            persist_pinned_scrollbar_end_repair,
            take_uia_replay_repair,
        )
    except Exception:
        return
    end_request = take_uia_replay_repair()
    if end_request is None:
        return
    if str(end_request.recorded_text or "").strip() != "滾動條":
        return
    try:
        persist_pinned_scrollbar_end_repair(
            end_request,
            bbox=pinned_bbox,
            track_percent=int(round(float(track_percent))),
            others=landmarks_to_labeled_boxes(start_meta.get("landmarks")),
        )
    except Exception as exc:
        try:
            from cua_mcp.select_mouse_target import _log_info

            _log_info(
                "uia replay repair pinned end persist failed "
                f"{type(exc).__name__}: {exc}"
            )
        except Exception:
            pass


def _hwnd_for_scrollbar_drag_start(
    start_click_window: dict | None,
    x: int,
    y: int,
) -> int | None:
    """Resolve a live hwnd for thumb lookup from click_window or cursor point."""
    try:
        from src.recorder.window_snapshot import (
            find_matching_click_window,
            window_at_point,
        )
    except Exception:
        find_matching_click_window = None  # type: ignore[assignment]
        window_at_point = None  # type: ignore[assignment]
    if find_matching_click_window is not None and start_click_window is not None:
        try:
            live = find_matching_click_window(start_click_window)
            if live is not None and int(live.hwnd or 0):
                return int(live.hwnd)
        except Exception:
            pass
        try:
            hwnd = int(start_click_window.get("hwnd") or 0)
            if hwnd:
                return hwnd
        except Exception:
            pass
    if window_at_point is not None:
        try:
            win = window_at_point(int(x), int(y))
            if win is not None and int(win.hwnd or 0):
                return int(win.hwnd)
        except Exception:
            pass
    return None


def _grab_scrollbar_region_bgr(
    scrollbar_xywh: tuple[int, int, int, int],
) -> tuple[Any, tuple[int, int]] | None:
    """Grab a padded screen crop covering ``scrollbar_xywh`` as BGR + origin."""
    try:
        import mss
        import numpy as np
    except Exception:
        return None
    sx, sy, sw, sh = (int(v) for v in scrollbar_xywh[:4])
    if sw <= 0 or sh <= 0:
        return None
    pad = 2
    left = sx - pad
    top = sy - pad
    width = sw + 2 * pad
    height = sh + 2 * pad
    try:
        with mss.mss() as sct:
            shot = sct.grab(
                {"left": left, "top": top, "width": width, "height": height}
            )
            # mss BGRA → BGR
            bgra = np.asarray(shot, dtype=np.uint8)
            if bgra.ndim != 3 or bgra.shape[2] < 3:
                return None
            bgr = bgra[:, :, :3].copy()
            return bgr, (left, top)
    except Exception:
        return None


def _override_scrollbar_drag_start_to_live_thumb(
    x1: int,
    y1: int,
    start_meta: dict[str, Any],
    *,
    start_instruction: str,
    start_click_window: dict | None,
) -> tuple[int, int, dict[str, Any]]:
    """Prefer live thumb center over recorded start track percent for drag press.

    Falls back to UIA thumb → pixel estimate → existing ``(x1, y1)``. The
    resolved start point remains the press when both thumb lookups fail. Keeps
    ``target_bbox`` as the full scrollbar track. Click/move_mouse paths are
    unchanged (this runs only from ``_drag``).
    """
    meta = dict(start_meta)
    if meta.get("class_name") != "scrollbar":
        return x1, y1, meta
    if (
        extract_track_percent(start_instruction) is None
        and extract_scroll_value(start_instruction) is None
    ):
        return x1, y1, meta
    pinned_bbox = _bbox_tuple_from_meta(meta)
    if pinned_bbox is None:
        return x1, y1, meta

    source = "track_percent"
    thumb_xy: tuple[int, int] | None = None
    hwnd = _hwnd_for_scrollbar_drag_start(start_click_window, x1, y1)
    if hwnd is not None:
        try:
            from src.recorder.uia_probe import find_uia_scrollbar_thumb_center

            thumb_xy = find_uia_scrollbar_thumb_center(hwnd, pinned_bbox)
            if thumb_xy is not None:
                source = "uia_thumb"
        except Exception:
            thumb_xy = None

    if thumb_xy is None:
        grabbed = _grab_scrollbar_region_bgr(pinned_bbox)
        if grabbed is not None:
            bgr, origin = grabbed
            try:
                thumb_xy = estimate_scrollbar_thumb_center_from_bgr(
                    bgr, pinned_bbox, screen_origin=origin
                )
                if thumb_xy is not None:
                    source = "pixel_thumb"
            except Exception:
                thumb_xy = None

    if thumb_xy is None:
        meta["start_point_source"] = source
        return x1, y1, meta

    nx, ny = int(thumb_xy[0]), int(thumb_xy[1])
    meta["resolved_center"] = {"x": nx, "y": ny}
    meta["start_point_source"] = source
    try:
        from cua_mcp.select_mouse_target import _log_info

        _log_info(
            "drag scrollbar start overridden to live thumb "
            f"source={source} from=[{x1},{y1}] to=[{nx},{ny}] "
            f"bbox={list(pinned_bbox)}"
        )
    except Exception:
        pass
    return nx, ny, meta


async def _drag(
    start_instruction: str,
    destination_instruction: str,
    start_nearby_objects: list[str] | None = None,
    destination_nearby_objects: list[str] | None = None,
    start_click_window: dict | None = None,
    destination_click_window: dict | None = None,
    duration: float = 0.5,
    button: str = "left",
    start_hub_source: str | None = None,
    start_landmark_geometry: dict[str, Any] | None = None,
    start_control_type: str | None = None,
    start_name: str | None = None,
    start_value: str | None = None,
    start_parents: list | None = None,
) -> dict[str, Any]:
    if is_smart_mode():
        # Smart mode: one-pass multimodal selection (same path as move_mouse_visual).
        x1, y1, start_meta = await resolve_visual_mouse_point(start_instruction)
        x1, y1, start_meta = _override_scrollbar_drag_start_to_live_thumb(
            x1,
            y1,
            start_meta,
            start_instruction=start_instruction,
            start_click_window=start_click_window,
        )
        default_kind = "visual_mouse_target"
        resolve_dest = resolve_visual_mouse_point
        resolve_dest_kwargs: dict[str, Any] = {}
    else:
        x1, y1, start_meta = await resolve_mouse_point(
            start_instruction,
            nearby_objects=start_nearby_objects,
            click_window=start_click_window,
            landmark_geometry=start_landmark_geometry,
            control_type=start_control_type,
            recorded_efp_name=start_name,
            recorded_efp_value=start_value,
            hub_source=start_hub_source,
            recorded_efp_parents=start_parents,
        )
        x1, y1, start_meta = _override_scrollbar_drag_start_to_live_thumb(
            x1,
            y1,
            start_meta,
            start_instruction=start_instruction,
            start_click_window=start_click_window,
        )
        default_kind = "mouse_target"
        resolve_dest = resolve_mouse_point
        resolve_dest_kwargs = {
            "nearby_objects": destination_nearby_objects,
            "click_window": destination_click_window,
        }

    if _scrollbar_metric_drag_requested(
        start_instruction, destination_instruction
    ) and start_meta.get("class_name") != "scrollbar":
        raise ValueError(
            "Scrollbar percent/value drag start did not resolve to a scrollbar "
            f"(got class_name={start_meta.get('class_name')!r})."
        )

    value_goals = None
    if start_meta.get("class_name") == "scrollbar" and _bbox_tuple_from_meta(
        start_meta
    ) is not None:
        value_goals = _scroll_value_goals_for_drag(
            start_instruction, destination_instruction
        )
    scroll_goals = _scroll_percent_goals_for_drag(
        start_instruction,
        destination_instruction,
        start_meta,
    )
    pinned_bbox = _bbox_tuple_from_meta(start_meta)
    x2 = x1
    y2 = y1
    end_meta = dict(start_meta)
    if value_goals is not None and pinned_bbox is not None:
        start_pct, end_pct = value_goals
        pin_xy = _scrollbar_track_pin_xy(pinned_bbox)
        result = hand_tools.drag_scrollbar_to_scroll_percent(
            x1,
            y1,
            track_bbox=pinned_bbox,
            start_percent=start_pct,
            end_percent=end_pct,
            pin_xy=pin_xy,
            duration=duration,
            button=button,
            absolute_range_value=True,
        )
        x2 = int(result.get("x2", x1))
        y2 = int(result.get("y2", y1))
        end_meta = _pinned_scrollbar_destination_meta(
            start_meta,
            destination_instruction=destination_instruction,
            destination_nearby_objects=destination_nearby_objects,
            track_percent=end_pct,
            x=x2,
            y=y2,
        )
        end_meta["scroll_percent_drag"] = True
        end_meta["scroll_value_drag"] = True
        end_meta["scroll_percent_target"] = end_pct
        _consume_pinned_scrollbar_end_repair(start_meta, pinned_bbox, end_pct)
    elif scroll_goals is not None and pinned_bbox is not None:
        start_pct, end_pct = scroll_goals
        pin_xy = _scrollbar_track_pin_xy(pinned_bbox)
        result = hand_tools.drag_scrollbar_to_scroll_percent(
            x1,
            y1,
            track_bbox=pinned_bbox,
            start_percent=start_pct,
            end_percent=end_pct,
            pin_xy=pin_xy,
            duration=duration,
            button=button,
        )
        x2 = int(result.get("x2", x1))
        y2 = int(result.get("y2", y1))
        end_meta = _pinned_scrollbar_destination_meta(
            start_meta,
            destination_instruction=destination_instruction,
            destination_nearby_objects=destination_nearby_objects,
            track_percent=end_pct,
            x=x2,
            y=y2,
        )
        end_meta["scroll_percent_drag"] = True
        end_meta["scroll_percent_target"] = end_pct
        _consume_pinned_scrollbar_end_repair(start_meta, pinned_bbox, end_pct)
    else:
        dest_track_percent = _destination_track_percent_on_pinned_scrollbar(
            start_instruction,
            destination_instruction,
            start_meta,
        )
        if dest_track_percent is not None and pinned_bbox is not None:
            x2, y2 = point_from_scrollbar_percent(pinned_bbox, dest_track_percent)
            end_meta = _pinned_scrollbar_destination_meta(
                start_meta,
                destination_instruction=destination_instruction,
                destination_nearby_objects=destination_nearby_objects,
                track_percent=dest_track_percent,
                x=x2,
                y=y2,
            )
            _consume_pinned_scrollbar_end_repair(
                start_meta, pinned_bbox, dest_track_percent
            )
        else:
            x2, y2, end_meta = await resolve_dest(
                destination_instruction,
                **resolve_dest_kwargs,
            )
        result = _drag_at_points(x1, y1, x2, y2, duration=duration, button=button)

    merged: dict[str, Any] = dict(result)
    merged["start_instruction"] = start_instruction
    merged["destination_instruction"] = destination_instruction
    if start_nearby_objects is not None:
        merged["start_nearby_objects_arg"] = list(start_nearby_objects)
    if destination_nearby_objects is not None:
        merged["destination_nearby_objects_arg"] = list(destination_nearby_objects)
    if start_click_window is not None:
        merged["start_click_window"] = start_click_window
    if destination_click_window is not None:
        merged["destination_click_window"] = destination_click_window
    merged["start_target"] = dict(start_meta)
    merged["destination_target"] = dict(end_meta)
    return _with_unified_target_metadata(
        merged,
        target_kind=str(end_meta.get("target_kind", default_kind)),
        target_text=str(end_meta.get("target_text", "")),
        target_icons=end_meta.get("target_icons", []),
        target_bbox=end_meta.get("target_bbox"),
    )


def _screenshot(path: str = "", instruction: str = "") -> dict[str, Any]:
    p = path.strip() if path else ""
    storage_dir, _ = _current_run_paths()
    if not p:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        p = str(storage_dir / f"screenshot_{stamp}.png")
    else:
        candidate = Path(p)
        if not candidate.is_absolute():
            p = str(storage_dir / candidate.name)
    return hand_tools.screenshot_to_file(p)


def _cursor_position(instruction: str = "") -> dict[str, Any]:
    return hand_tools.cursor_position()


def _left_mouse_down() -> dict[str, Any]:
    return hand_tools.mouse_down(button="left")


def _left_mouse_up() -> dict[str, Any]:
    return hand_tools.mouse_up(button="left")


def _scroll(clicks: int) -> dict[str, Any]:
    return hand_tools.scroll_at(clicks)


def _hold_key(key: str, seconds: float) -> dict[str, Any]:
    return hand_tools.hold_key_down(key, seconds)


def _hold_mouse(
    seconds: float,
    button: str = "left",
    modifiers: list[str] | None = None,
) -> dict[str, Any]:
    return hand_tools.hold_mouse(seconds=seconds, button=button, modifiers=modifiers)


def _zoom(scroll_clicks: int) -> dict[str, Any]:
    return hand_tools.zoom_scroll(scroll_clicks)


async def _maximize_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
) -> dict[str, Any]:
    return await hand_tools.maximize_windows(
        window_title_contains=window_title_contains,
        instruction=instruction,
        process_name=process_name,
    )


async def _close_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
) -> dict[str, Any]:
    return await hand_tools.close_windows(
        window_title_contains=window_title_contains,
        instruction=instruction,
        process_name=process_name,
    )


async def _minimize_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
) -> dict[str, Any]:
    return await hand_tools.minimize_windows(
        window_title_contains=window_title_contains,
        instruction=instruction,
        process_name=process_name,
    )


def _store_text(
    text: str,
    title: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    return store_text(text=text, title=title, tags=tags)


def _store_clipboard_text(
    title: str = "",
    tags: list[str] | None = None,
    file_name: str = "",
) -> dict[str, Any]:
    return store_clipboard_text(title=title, tags=tags, file_name=file_name)


def _store_image(
    image_path: str,
    summary: str = "",
    alias: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    return store_image(image_path=image_path, summary=summary, alias=alias, tags=tags)


def _list_storage_files(
    pattern: str = "*",
    max_results: int = 200,
) -> dict[str, Any]:
    storage_dir, storage_json = _current_run_paths()
    pat = (pattern or "*").strip() or "*"
    limit = int(max_results)
    if limit <= 0:
        raise ValueError("max_results must be a positive integer")

    rows: list[dict[str, Any]] = []
    for p in sorted(storage_dir.iterdir(), key=lambda x: x.name.casefold()):
        if not p.is_file():
            continue
        if not fnmatch(p.name, pat):
            continue
        st = p.stat()
        rows.append(
            {
                "file_name": p.name,
                "stored_path": str(p),
                "size_bytes": int(st.st_size),
                "modified_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
        if len(rows) >= limit:
            break

    return {
        "storage_dir": str(storage_dir),
        "storage_index_path": str(storage_json),
        "pattern": pat,
        "max_results": limit,
        "count": len(rows),
        "files": rows,
    }


def _read_storage_text(
    file_name: str,
    max_chars: int = 20000,
    encoding: str = "utf-8",
) -> dict[str, Any]:
    storage_dir, _ = _current_run_paths()
    base = Path((file_name or "").strip()).name
    if not base:
        raise ValueError("file_name must be a non-empty basename (e.g. 'notes.txt')")

    p = (storage_dir / base).resolve()
    # Ensure the resolved path is still within storage_dir to avoid traversal.
    if storage_dir.resolve() not in p.parents:
        raise ValueError("file_name must resolve under this run's storage directory")
    if not p.exists():
        raise FileNotFoundError(f"storage file not found: {base}")
    if not p.is_file():
        raise ValueError(f"storage path is not a file: {base}")
    if p.suffix.lower() != ".txt":
        raise ValueError("only .txt storage files can be opened with this tool")

    limit = int(max_chars)
    if limit <= 0:
        raise ValueError("max_chars must be a positive integer")

    text = p.read_text(encoding=encoding, errors="replace")
    truncated = len(text) > limit
    out = text[:limit]
    return {
        "file_name": base,
        "stored_path": str(p),
        "encoding": encoding,
        "max_chars": limit,
        "truncated": truncated,
        "content": out,
        "content_chars": len(out),
        "total_chars": len(text),
    }
