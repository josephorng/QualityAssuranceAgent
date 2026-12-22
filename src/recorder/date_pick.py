"""Collapse date input open → picker presses → close into one value set.

A recorded pick is: a press on an ``<input type=date|datetime-local|time|…>``
that opens Chrome's untitled picker popup, presses inside that popup, then an
optional close (press on blank page, Enter, Escape). Replay sets the input's
value directly instead of re-driving the popup, whose day cells are not in UIA
and whose layout shifts with the month.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.recorder.combo_pick import COMBO_PICK_KEY, _xywh
from src.recorder.models import RecordedEvent

DATE_INPUT_KIND = "date_input"

_CLICK_KINDS = frozenset({"click", "double_click", "triple_click", "hold"})
_POPUP_GESTURE_KINDS = frozenset({"scroll", "drag"}) | _CLICK_KINDS
_CLOSE_KEYS = frozenset({"enter", "return", "escape", "esc"})
# Blank page under the pointer: closing the picker there changes nothing else.
_BLANK_CLOSE_TYPES = frozenset({"group", "pane", "document", ""})

_HTML_DATE_VALUE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?"
    r"|\d{2}:\d{2}(:\d{2}(\.\d+)?)?"
    r"|\d{4}-\d{2}"
    r"|\d{4}-W\d{2})$"
)
_CALENDAR_DAY_NAME = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def is_html_date_value(value: str) -> bool:
    return bool(_HTML_DATE_VALUE.match(str(value or "").strip()))


def _is_left_press(event: RecordedEvent) -> bool:
    return event.kind in _CLICK_KINDS and (event.button or "left") == "left"


def _focused(signals: dict[str, Any] | None) -> dict[str, Any]:
    focused = (signals or {}).get("focused")
    return focused if isinstance(focused, dict) else {}


def _calendar_day(signals: dict[str, Any] | None) -> str:
    """``YYYY-MM-DD`` from a focused picker day cell (``2027年1月7日星期四``)."""
    focused = _focused(signals)
    if str(focused.get("control_type") or "").strip().casefold() != "data_item":
        return ""
    match = _CALENDAR_DAY_NAME.search(str(focused.get("name") or ""))
    if match is None:
        return ""
    year, month, day = (int(g) for g in match.groups())
    return f"{year:04d}-{month:02d}-{day:02d}"


def date_host_from_open_press(
    event: RecordedEvent,
    run_dir: Path | None,
) -> dict[str, Any] | None:
    """Date input ``{name, bbox, shown}`` when ``event`` opens its picker."""
    if not _is_left_press(event):
        return None
    efp = event.element_from_point
    if not isinstance(efp, dict):
        return None
    if str(efp.get("control_type") or "").strip().casefold() != "input":
        return None
    name = str(efp.get("name") or "").strip()
    bbox = _xywh(efp.get("bbox"))
    shown = str(efp.get("value") or "").strip()
    if not name or bbox is None:
        return None
    if not is_html_date_value(shown):
        from src.recorder.analyze import _event_signal_samples

        _, after = _event_signal_samples(run_dir, event)
        if not _calendar_day(after):
            return None
    return {"name": name, "bbox": list(bbox), "shown": shown}


def _in_picker_popup(event: RecordedEvent, process: str) -> bool:
    """Press in an untitled same-process window (Chrome's picker popup)."""
    window = event.click_window
    if not isinstance(window, dict) or str(window.get("title") or "").strip():
        return False
    return not process or str(window.get("process_name") or "") == process


def _is_close(event: RecordedEvent, opener_hwnd: Any) -> bool:
    if event.kind in {"key_press", "hotkey"}:
        return str(event.key or "").strip().casefold() in _CLOSE_KEYS
    if not _is_left_press(event) or event.window_change:
        return False
    if (event.click_window or {}).get("hwnd") != opener_hwnd:
        return False
    efp = event.element_from_point if isinstance(event.element_from_point, dict) else {}
    return (
        str(efp.get("control_type") or "").strip().casefold() in _BLANK_CLOSE_TYPES
        and not str(efp.get("name") or "").strip()
    )


def _opener_date_value(after: dict[str, Any] | None, host: dict[str, Any]) -> str:
    """Opener input value the recorder re-read after a picker press."""
    opener = (after or {}).get("opener_date")
    if not isinstance(opener, dict):
        return ""
    if str(opener.get("name") or "").strip() != host["name"]:
        return ""
    return str(opener.get("value") or "").strip()


def _derived_value(host: dict[str, Any], day: str) -> str:
    """Picked day merged into the opener's time part (``YYYY-MM-DDTHH:MM``)."""
    if not day:
        return ""
    shown = host["shown"]
    if "T" in shown and is_html_date_value(shown):
        return f"{day}T{shown.split('T', 1)[1]}"
    return day


def collapse_date_picker_picks(
    events: list[RecordedEvent],
    run_dir: Path | None,
) -> list[RecordedEvent]:
    """Merge date input open press + picker presses + close into the open press.

    The merged event keeps the open press's index and before-state, takes the
    last absorbed event's after-state, and carries :data:`COMBO_PICK_KEY` with
    ``kind=date_input``. Runs that leave the value unchanged are left alone.
    """
    from src.recorder.analyze import _event_signal_samples
    from src.recorder.combo_pick import _merge_debug

    out: list[RecordedEvent] = []
    i = 0
    while i < len(events):
        opener = events[i]
        host = date_host_from_open_press(opener, run_dir)
        if host is None:
            out.append(opener)
            i += 1
            continue
        process = str((opener.click_window or {}).get("process_name") or "")
        opener_hwnd = (opener.click_window or {}).get("hwnd")
        _, opener_after = _event_signal_samples(run_dir, opener)
        value = _opener_date_value(opener_after, host)
        day = _calendar_day(opener_after)
        last = i
        j = i + 1
        while j < len(events) and events[j].kind in _POPUP_GESTURE_KINDS:
            ev = events[j]
            if not _in_picker_popup(ev, process):
                break
            _, after = _event_signal_samples(run_dir, ev)
            value = _opener_date_value(after, host) or value
            day = _calendar_day(after) or day
            last = j
            j += 1
        if last == i:
            out.append(opener)
            i += 1
            continue
        if j < len(events) and _is_close(events[j], opener_hwnd):
            last = j
        final = value or _derived_value(host, day)
        if not final or final == host["shown"]:
            out.append(opener)
            i += 1
            continue
        end = events[last]
        _, end_after = _event_signal_samples(run_dir, end)
        marker = {
            "kind": DATE_INPUT_KIND,
            "combo_name": host["name"],
            "combo_automation_id": "",
            "combo_bbox": host["bbox"],
            "combo_shown": host["shown"],
            "value": final,
            "list_item_name": "",
            "absorbed_indices": [int(ev.index) for ev in events[i + 1 : last + 1]],
        }
        out.append(
            replace(
                opener,
                end_screenshot_path=end.end_screenshot_path or opener.end_screenshot_path,
                end_monitor_index=(
                    end.end_monitor_index
                    if end.end_monitor_index is not None
                    else opener.end_monitor_index
                ),
                end_monitor_offset=(
                    end.end_monitor_offset
                    if end.end_monitor_offset is not None
                    else opener.end_monitor_offset
                ),
                window_snapshot_debug=_merge_debug(
                    opener.window_snapshot_debug,
                    end.window_snapshot_debug,
                    end_after,
                    marker,
                ),
            )
        )
        i = last + 1
    return out


def is_date_pick(marker: dict[str, Any]) -> bool:
    return str(marker.get("kind") or "") == DATE_INPUT_KIND
