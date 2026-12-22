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

_CLICK_KINDS = frozenset({"click", "double_click", "triple_click", "hold"})
_POPUP_GESTURE_KINDS = frozenset({"scroll", "drag", "hold"}) | _CLICK_KINDS
# Popup gestures that only move the list. An open → browse → close run with no
# pick leaves the combobox unchanged, so it is dropped rather than replayed.
_POPUP_BROWSE_KINDS = frozenset({"scroll", "drag"})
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
    """Combobox ``{name, automation_id, bbox, shown}`` when ``event`` opens its dropdown.

    WinForms opens via the ``Open`` split button; HTML ``<select>`` via a press
    on the (often unnamed) combobox itself, whose shown text labels it.
    """
    if event.kind not in _CLICK_KINDS or (event.button or "left") != "left":
        return None
    efp = event.element_from_point
    if not isinstance(efp, dict):
        return None
    control_type = str(efp.get("control_type") or "").strip().casefold()
    if control_type == "combo_box":
        bbox = _xywh(efp.get("bbox"))
        name = str(efp.get("name") or "").strip()
        shown = str(efp.get("value") or "").strip()
        if bbox is None or not (name or shown):
            return None
        return {
            "name": name,
            "automation_id": str(efp.get("automation_id") or "").strip(),
            "bbox": list(bbox),
            "shown": shown,
        }
    if control_type not in _OPEN_BUTTON_TYPES:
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
                "shown": "",
            }
    return None


def _pick_combo_parent(event: RecordedEvent) -> dict[str, Any] | None:
    efp = event.element_from_point if isinstance(event.element_from_point, dict) else {}
    for parent in efp.get("parents") or []:
        if (
            isinstance(parent, dict)
            and str(parent.get("control_type") or "").strip().casefold() == "combo_box"
            and _xywh(parent.get("bbox")) is not None
        ):
            return parent
    return None


def _host_from_press_inside_next_pick_combo(
    events: list[RecordedEvent],
    i: int,
    run_dir: Path | None,
) -> dict[str, Any] | None:
    """Host for a press whose EFP was stale but which landed on the combobox the next pick names."""
    opener = events[i]
    if opener.kind not in _CLICK_KINDS or (opener.button or "left") != "left":
        return None
    if opener.cursor_xy is None:
        return None
    nxt = events[i + 1] if i + 1 < len(events) else None
    if nxt is None or not _is_item_pick(nxt):
        return None
    parent = _pick_combo_parent(nxt)
    if parent is None:
        return None
    bbox = _xywh(parent.get("bbox"))
    if bbox is None or not _point_in_rect(int(opener.cursor_xy[0]), int(opener.cursor_xy[1]), bbox):
        return None
    from src.recorder.analyze import _event_signal_samples

    before, _ = _event_signal_samples(run_dir, opener)
    shown = str((before or {}).get("combo_value") or "").strip()
    name = str(parent.get("name") or "").strip()
    if not (name or shown):
        return None
    return {
        "name": name,
        "automation_id": str(parent.get("automation_id") or "").strip(),
        "bbox": list(bbox),
        "shown": shown,
    }


def _opener_combo_value(after: dict[str, Any] | None, host: dict[str, Any]) -> str:
    """New value the recorder re-read on the opener combobox after a popup press."""
    opener = (after or {}).get("opener_combo")
    if not isinstance(opener, dict):
        return ""
    xy = opener.get("xy")
    if not (isinstance(xy, (list, tuple)) and len(xy) == 2):
        return ""
    bbox = _xywh(host.get("bbox"))
    if bbox is None or not _point_in_rect(int(xy[0]), int(xy[1]), bbox):
        return ""
    value = str(opener.get("value") or "").strip()
    return value if value != str(host.get("shown") or "").strip() else ""


def _host_from_press_inside_seen_combo(
    opener: RecordedEvent,
    seen_combos: dict[tuple[Any, tuple[int, ...]], dict[str, Any]],
    run_dir: Path | None,
) -> dict[str, Any] | None:
    """Host for a press whose EFP was stale but which landed on a combobox opened earlier."""
    if opener.kind not in _CLICK_KINDS or (opener.button or "left") != "left":
        return None
    if opener.cursor_xy is None or not seen_combos:
        return None
    x, y = int(opener.cursor_xy[0]), int(opener.cursor_xy[1])
    hwnd = (opener.click_window or {}).get("hwnd")
    for (seen_hwnd, bbox), host in seen_combos.items():
        if seen_hwnd != hwnd or not _point_in_rect(x, y, bbox):
            continue
        from src.recorder.analyze import _event_signal_samples

        before, _ = _event_signal_samples(run_dir, opener)
        shown = str((before or {}).get("combo_value") or "").strip()
        if not (host["name"] or shown):
            return None
        return {**host, "shown": shown}
    return None


def _committed_in_popup(
    event: RecordedEvent,
    host: dict[str, Any],
    run_dir: Path | None,
) -> bool:
    """Press in the popup after which the opener combobox shows a new value."""
    if event.kind not in _CLICK_KINDS or (event.button or "left") != "left":
        return False
    from src.recorder.analyze import _event_signal_samples

    _, after = _event_signal_samples(run_dir, event)
    if _opener_combo_value(after, host):
        return True
    focused = (after or {}).get("focused")
    if not isinstance(focused, dict):
        return False
    if str(focused.get("control_type") or "").strip().casefold() != "combo_box":
        return False
    if str(focused.get("name") or "").strip() != host["name"]:
        return False
    value = str(focused.get("value") or "").strip()
    return bool(value) and value != host["shown"]


def _window_rect(event: RecordedEvent) -> tuple[int, int, int, int] | None:
    """``click_window`` rect in screen coords (it is stored monitor-relative)."""
    rect = _xywh((event.click_window or {}).get("rect"))
    if rect is None:
        return None
    offset = event.monitor_offset
    if not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        return rect
    return rect[0] + int(offset[0]), rect[1] + int(offset[1]), rect[2], rect[3]


def _rect_docked_to(rect: tuple[int, int, int, int], combo_bbox: list[int]) -> bool:
    cx, cy, cw, ch = combo_bbox
    rx, ry, rw, rh = rect
    if rx + rw <= cx or rx >= cx + cw:
        return False
    below = abs(ry - (cy + ch)) <= _POPUP_EDGE_SLACK_PX
    above = abs((ry + rh) - cy) <= _POPUP_EDGE_SLACK_PX
    return below or above


def _popup_hwnd_for(event: RecordedEvent, combo_bbox: list[int], process: str) -> int | None:
    """Hwnd of an untitled same-process window docked above/below the combobox."""
    window = event.click_window
    if not isinstance(window, dict):
        return None
    if str(window.get("title") or "").strip():
        return None
    if process and str(window.get("process_name") or "") != process:
        return None
    rect = _window_rect(event)
    if rect is None or not _rect_docked_to(rect, combo_bbox):
        return None
    try:
        return int(window.get("hwnd"))
    except (TypeError, ValueError):
        return None


def _efp_list_rect(event: RecordedEvent) -> tuple[int, int, int, int] | None:
    """Popup rect from the pick EFP's ``list`` parent bbox."""
    efp = event.element_from_point
    if not isinstance(efp, dict):
        return None
    for parent in efp.get("parents") or []:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "").strip().casefold() == "list":
            return _xywh(parent.get("bbox"))
    return None


def _point_in_rect(x: int, y: int, rect: tuple[int, int, int, int]) -> bool:
    rx, ry, rw, rh = rect
    return rx <= x < rx + rw and ry <= y < ry + rh


def _pick_inside_popup(
    event: RecordedEvent,
    popup_rect: tuple[int, int, int, int] | None,
    combo_bbox: list[int],
) -> bool:
    """Pick landed inside the dropdown even when its window resolved to the owner."""
    efp = event.element_from_point if isinstance(event.element_from_point, dict) else {}
    for parent in efp.get("parents") or []:
        if (
            isinstance(parent, dict)
            and str(parent.get("control_type") or "").strip().casefold() == "combo_box"
            and _xywh(parent.get("bbox")) == tuple(combo_bbox)
        ):
            return True
    if event.cursor_xy is None:
        return False
    x, y = int(event.cursor_xy[0]), int(event.cursor_xy[1])
    if popup_rect is not None and _point_in_rect(x, y, popup_rect):
        return True
    list_rect = _efp_list_rect(event)
    return (
        list_rect is not None
        and _rect_docked_to(list_rect, combo_bbox)
        and _point_in_rect(x, y, list_rect)
    )


def _is_phantom_text_input(event: RecordedEvent, run_dir: Path | None) -> bool:
    """Synthesized typing whose before/after focused value never changed."""
    text = str(event.text or "").strip()
    if not text:
        return False
    try:
        from src.recorder.analyze import _event_signal_samples

        before, after = _event_signal_samples(run_dir, event)
    except Exception:
        return False
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    b_focused = before.get("focused") if isinstance(before.get("focused"), dict) else {}
    a_focused = after.get("focused") if isinstance(after.get("focused"), dict) else {}
    b_value = str(b_focused.get("value") or "").strip()
    a_value = str(a_focused.get("value") or "").strip()
    return bool(
        b_focused.get("name")
        and b_focused.get("name") == a_focused.get("name")
        and b_value == a_value == text
    )


def _is_item_pick(event: RecordedEvent) -> bool:
    if event.kind not in _CLICK_KINDS or (event.button or "left") != "left":
        return False
    efp = event.element_from_point
    return (
        isinstance(efp, dict)
        and str(efp.get("control_type") or "").strip().casefold() == "list_item"
        and bool(str(efp.get("name") or "").strip())
    )


def _combo_text(signals: dict[str, Any] | None, combo_name: str) -> str:
    if not isinstance(signals, dict):
        return ""
    focused = signals.get("focused")
    if isinstance(focused, dict) and str(focused.get("name") or "").strip() == combo_name:
        value = str(focused.get("value") or "").strip()
        if value:
            return value
    return str(signals.get("combo_value") or "").strip()


def _picked_value(
    pick: RecordedEvent,
    combo_name: str,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> str:
    """Committed text after the pick, else the picked item's Name.

    Some WinForms combos commit only after the popup closes, so an after-sample
    still holding the pre-pick text is stale and the item Name wins.
    """
    efp = pick.element_from_point if isinstance(pick.element_from_point, dict) else {}
    item_name = str(efp.get("name") or "").strip()
    committed = _combo_text(after, combo_name)
    if committed and (committed != _combo_text(before, combo_name) or not item_name):
        return committed
    return item_name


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
    seen_combos: dict[tuple[Any, tuple[int, ...]], dict[str, Any]] = {}
    i = 0
    while i < len(events):
        opener = events[i]
        host = (
            combo_host_from_open_press(opener)
            or _host_from_press_inside_next_pick_combo(events, i, run_dir)
            or _host_from_press_inside_seen_combo(opener, seen_combos, run_dir)
        )
        if host is not None and _xywh(host.get("bbox")) is not None:
            hwnd_key = (opener.click_window or {}).get("hwnd")
            seen_combos[(hwnd_key, tuple(host["bbox"]))] = host
        if host is None:
            out.append(opener)
            i += 1
            continue
        process = str((opener.click_window or {}).get("process_name") or "")
        popup_hwnd: int | None = None
        popup_rect: tuple[int, int, int, int] | None = None
        pick_at: int | None = None
        j = i + 1
        while j < len(events):
            ev = events[j]
            if ev.kind == "text_input" and _is_phantom_text_input(ev, run_dir):
                j += 1
                continue
            if ev.kind not in _POPUP_GESTURE_KINDS:
                break
            hwnd = _popup_hwnd_for(ev, host["bbox"], process)
            # Chrome can report the page under the popup as the press window/EFP;
            # the opener combobox taking a new value still proves the pick.
            committed = bool(host["shown"]) and _committed_in_popup(ev, host, run_dir)
            if hwnd is not None:
                if popup_hwnd is not None and hwnd != popup_hwnd:
                    break
                popup_hwnd = hwnd
                popup_rect = _window_rect(ev)
            elif not (
                committed
                or (_is_item_pick(ev) and _pick_inside_popup(ev, popup_rect, host["bbox"]))
            ):
                break
            if _is_item_pick(ev) or committed:
                pick_at = j
                break
            j += 1
        if pick_at is None:
            browsed = events[i + 1 : j]
            closer = events[j] if j < len(events) else None
            if (
                popup_hwnd is not None
                and browsed
                and all(ev.kind in _POPUP_BROWSE_KINDS for ev in browsed)
                # Keys after the browse may type into the open list and pick.
                and (closer is None or closer.kind in _POPUP_GESTURE_KINDS)
            ):
                i = j
                continue
            out.append(opener)
            i += 1
            continue
        pick = events[pick_at]
        pick_before, pick_after = _event_signal_samples(run_dir, pick)
        value = _opener_combo_value(pick_after, host) or _picked_value(
            pick, host["name"], pick_before, pick_after
        )
        if not value:
            out.append(opener)
            i += 1
            continue
        marker = {
            "combo_name": host["name"],
            "combo_automation_id": host["automation_id"],
            "combo_bbox": host["bbox"],
            "combo_shown": host["shown"],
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
    from src.recorder.date_pick import is_date_pick

    label = combo_display_name(str(marker.get("combo_name") or "")) or str(
        marker.get("combo_shown") or ""
    ).strip()
    if is_date_pick(marker):
        return f"（UIA）將「{label}」日期欄位設為「{marker['value']}」"
    return f"（UIA）將「{label}」下拉選單設為「{marker['value']}」"


def combo_pick_window_verify(marker: dict[str, Any]) -> dict[str, Any]:
    """Assert the combobox holds the picked value (focus lands on it after a pick).

    Date inputs are checked by the set tool's own readback: focus after a
    direct set stays wherever it was, so a ``focused`` predicate would miss.
    """
    from src.recorder.date_pick import is_date_pick

    if is_date_pick(marker):
        return {}
    return {
        "focused": {
            "name": str(marker.get("combo_name") or ""),
            "value": str(marker.get("value") or ""),
        }
    }
