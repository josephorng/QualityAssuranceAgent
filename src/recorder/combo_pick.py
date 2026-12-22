"""Collapse combobox open → dropdown scrolls → item pick into one value set.

A recorded pick is: a press on the combobox's drop button, any scrolls/drags/
holds inside the dropdown popup, then a click on a ``list_item`` there. Replay
sets the combobox value directly instead of re-driving the popup, whose
scrollbar may be owner-drawn and invisible to UIA.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from src.recorder.models import RecordedEvent

COMBO_PICK_KEY = "combo_pick"

_CLICK_KINDS = frozenset({"click", "double_click", "triple_click"})
_POPUP_GESTURE_KINDS = frozenset({"scroll", "drag", "hold"}) | _CLICK_KINDS
_OPEN_BUTTON_TYPES = frozenset({"split_button", "button"})
# Popup edge may sit a few px off the combobox edge (border / drop shadow).
_POPUP_EDGE_SLACK_PX = 6


def _xywh(raw: Any) -> tuple[int, int, int, int] | None:
    if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
        return None
    try:
        return int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])
    except (TypeError, ValueError):
        return None


def combo_host_from_open_press(event: RecordedEvent) -> dict[str, Any] | None:
    """Combobox ``{name, automation_id, bbox}`` when ``event`` presses its drop button."""
    if event.kind not in _CLICK_KINDS or (event.button or "left") != "left":
        return None
    efp = event.element_from_point
    if not isinstance(efp, dict):
        return None
    if str(efp.get("control_type") or "").strip().casefold() not in _OPEN_BUTTON_TYPES:
        return None
    for parent in efp.get("parents") or []:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "").strip().casefold() != "combo_box":
            continue
        name = str(parent.get("name") or "").strip()
        bbox = _xywh(parent.get("bbox"))
        if name and bbox is not None:
            return {
                "name": name,
                "automation_id": str(parent.get("automation_id") or "").strip(),
                "bbox": list(bbox),
            }
    return None


def _popup_hwnd_for(event: RecordedEvent, combo_bbox: list[int], process: str) -> int | None:
    """Hwnd of an untitled same-process window docked above/below the combobox."""
    window = event.click_window
    if not isinstance(window, dict):
        return None
    if str(window.get("title") or "").strip():
        return None
    if process and str(window.get("process_name") or "") != process:
        return None
    rect = _xywh(window.get("rect"))
    if rect is None:
        return None
    cx, cy, cw, ch = combo_bbox
    rx, ry, rw, rh = rect
    if rx + rw <= cx or rx >= cx + cw:
        return None
    below = abs(ry - (cy + ch)) <= _POPUP_EDGE_SLACK_PX
    above = abs((ry + rh) - cy) <= _POPUP_EDGE_SLACK_PX
    if not (below or above):
        return None
    try:
        return int(window.get("hwnd"))
    except (TypeError, ValueError):
        return None


def _is_item_pick(event: RecordedEvent) -> bool:
    if event.kind not in _CLICK_KINDS or (event.button or "left") != "left":
        return False
    efp = event.element_from_point
    return (
        isinstance(efp, dict)
        and str(efp.get("control_type") or "").strip().casefold() == "list_item"
        and bool(str(efp.get("name") or "").strip())
    )


def _picked_value(
    pick: RecordedEvent,
    combo_name: str,
    after: dict[str, Any] | None,
) -> str:
    """Committed text after the pick, else the picked item's Name."""
    if isinstance(after, dict):
        focused = after.get("focused")
        if isinstance(focused, dict) and str(focused.get("name") or "").strip() == combo_name:
            value = str(focused.get("value") or "").strip()
            if value:
                return value
        combo_value = str(after.get("combo_value") or "").strip()
        if combo_value:
            return combo_value
    efp = pick.element_from_point if isinstance(pick.element_from_point, dict) else {}
    return str(efp.get("name") or "").strip()


def _merge_debug(
    open_debug: dict[str, Any] | None,
    pick_debug: dict[str, Any] | None,
    pick_after: dict[str, Any] | None,
    marker: dict[str, Any],
) -> dict[str, Any]:
    base = dict(open_debug) if isinstance(open_debug, dict) else {}
    pick = pick_debug if isinstance(pick_debug, dict) else {}
    for key in ("windows_after", "windows_after_count"):
        if key in pick:
            base[key] = pick[key]
    if isinstance(pick_after, dict):
        base["signals_after"] = pick_after
    base[COMBO_PICK_KEY] = marker
    return base


def combo_pick_marker(event: RecordedEvent) -> dict[str, Any] | None:
    debug = event.window_snapshot_debug
    if not isinstance(debug, dict):
        return None
    marker = debug.get(COMBO_PICK_KEY)
    return marker if isinstance(marker, dict) and marker.get("value") else None


def collapse_combo_dropdown_picks(
    events: list[RecordedEvent],
    run_dir: Path | None,
) -> list[RecordedEvent]:
    """Merge open press + popup gestures + item pick into the open press.

    The merged event keeps the open press's index and before-state, takes the
    pick's after-state, and carries :data:`COMBO_PICK_KEY`. Runs without a pick
    in the same popup are left alone.
    """
    from src.recorder.analyze import _event_signal_samples

    out: list[RecordedEvent] = []
    i = 0
    while i < len(events):
        opener = events[i]
        host = combo_host_from_open_press(opener)
        if host is None:
            out.append(opener)
            i += 1
            continue
        process = str((opener.click_window or {}).get("process_name") or "")
        popup_hwnd: int | None = None
        pick_at: int | None = None
        j = i + 1
        while j < len(events):
            ev = events[j]
            if ev.kind not in _POPUP_GESTURE_KINDS:
                break
            hwnd = _popup_hwnd_for(ev, host["bbox"], process)
            if hwnd is None or (popup_hwnd is not None and hwnd != popup_hwnd):
                break
            popup_hwnd = hwnd
            if _is_item_pick(ev):
                pick_at = j
                break
            j += 1
        if pick_at is None:
            out.append(opener)
            i += 1
            continue
        pick = events[pick_at]
        _, pick_after = _event_signal_samples(run_dir, pick)
        value = _picked_value(pick, host["name"], pick_after)
        if not value:
            out.append(opener)
            i += 1
            continue
        marker = {
            "combo_name": host["name"],
            "combo_automation_id": host["automation_id"],
            "combo_bbox": host["bbox"],
            "value": value,
            "list_item_name": str((pick.element_from_point or {}).get("name") or "").strip(),
            "absorbed_indices": [int(ev.index) for ev in events[i + 1 : pick_at + 1]],
        }
        out.append(
            replace(
                opener,
                end_screenshot_path=pick.end_screenshot_path or opener.end_screenshot_path,
                end_monitor_index=(
                    pick.end_monitor_index
                    if pick.end_monitor_index is not None
                    else opener.end_monitor_index
                ),
                end_monitor_offset=(
                    pick.end_monitor_offset
                    if pick.end_monitor_offset is not None
                    else opener.end_monitor_offset
                ),
                window_snapshot_debug=_merge_debug(
                    opener.window_snapshot_debug,
                    pick.window_snapshot_debug,
                    pick_after,
                    marker,
                ),
            )
        )
        i = pick_at + 1
    return out


def combo_display_name(combo_name: str) -> str:
    """Label part of WinForms ``label|ComboBox|field`` names."""
    return str(combo_name or "").split("|", 1)[0].strip()


def instruction_for_combo_pick(marker: dict[str, Any]) -> str:
    label = combo_display_name(str(marker.get("combo_name") or ""))
    return f"（UIA）將「{label}」下拉選單設為「{marker['value']}」"


def combo_pick_window_verify(marker: dict[str, Any]) -> dict[str, Any]:
    """Assert the combobox holds the picked value (focus lands on it after a pick)."""
    return {
        "focused": {
            "name": str(marker.get("combo_name") or ""),
            "value": str(marker.get("value") or ""),
        }
    }
