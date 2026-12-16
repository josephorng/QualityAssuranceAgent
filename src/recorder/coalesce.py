from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from typing import Any

from src.recorder.models import RecordedEvent
from src.recorder.window_snapshot import should_ignore_window_change

_MULTI_CLICK_MAX_GAP_S = 1.0
_MULTI_CLICK_MAX_DIST_PX = 8
# Match capture._DRAG_THRESHOLD_PX: start/end within this → treat drag as click.
_NEGLIGIBLE_DRAG_DIST_PX = 8
# Follow-up flyout pick may land a few px off the drag end (menu item targeting).
_FLYOUT_PICK_MAX_DIST_PX = 16
# Wheel bursts without UIA owning-bar identity: allow wrist drift inside a pane.
# Consecutive same-direction scrolls are not time-gated. When both events resolve
# the same owning scrollbar from ``uia_snapshot``, distance is skipped.
_SCROLL_MAX_DIST_PX = 64
_COALESCABLE_CLICK_KINDS = frozenset({"click", "double_click", "triple_click"})
_IME_CANDIDATE_KEYS = frozenset({"up", "down", "left", "right", "enter"})
_TEXT_EDIT_BRIDGE_KEYS = frozenset({"backspace", "delete"})


def text_contains_cjk(text: str | None) -> bool:
    """True when ``text`` includes CJK ideographs (common Chinese/Japanese/Korean Han)."""
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0x3400 <= code <= 0x4DBF  # Extension A
            or 0xF900 <= code <= 0xFAFF  # Compatibility Ideographs
        ):
            return True
    return False


def _is_unmodified_edit_key_press(event: RecordedEvent) -> bool:
    """True for unmodified Backspace/Delete key_press events."""
    if event.kind != "key_press":
        return False
    if event.modifiers:
        return False
    key = str(event.key or "").strip().lower()
    return key in _TEXT_EDIT_BRIDGE_KEYS


def _focused_after_value(debug: dict[str, Any] | None) -> str:
    """Non-empty ``signals_after.focused.value`` from a window debug blob."""
    if not isinstance(debug, dict):
        return ""
    after = debug.get("signals_after")
    if not isinstance(after, dict):
        return ""
    focused = after.get("focused")
    if not isinstance(focused, dict):
        return ""
    return str(focused.get("value") or "").strip()


def _prefer_window_snapshot_debug(
    earlier: dict[str, Any] | None,
    later: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Prefer later debug when its after-UIA is non-empty; else keep earlier.

    Trailing bursts flushed at stop (e.g. ``?``) often have empty
    ``signals_after.focused.value`` while an earlier Chinese commit still has
    a usable UIA string.
    """
    if later is None:
        return earlier
    if _focused_after_value(later):
        return later
    if earlier is not None and _focused_after_value(earlier):
        return earlier
    return later if later is not None else earlier


def _merge_ime(
    first: dict[str, Any] | None,
    second: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge typing-burst IME summaries; ``chinese`` is true if either burst saw 中."""
    a = first if isinstance(first, dict) else None
    b = second if isinstance(second, dict) else None
    if a is None and b is None:
        return None
    chinese: bool | None = None
    for blob in (a, b):
        if blob is None or "chinese" not in blob:
            continue
        raw = blob.get("chinese")
        if isinstance(raw, bool):
            chinese = True if raw else bool(chinese)
    lang_id = None
    for blob in (b, a):
        if blob is None:
            continue
        raw_lang = blob.get("lang_id")
        if isinstance(raw_lang, int) and not isinstance(raw_lang, bool):
            lang_id = raw_lang
            break
    payload: dict[str, Any] = {}
    if chinese is not None:
        payload["chinese"] = chinese
    if lang_id is not None:
        payload["lang_id"] = lang_id
    return payload or None


def _merge_bridged_text_inputs(first: RecordedEvent, last: RecordedEvent) -> RecordedEvent:
    """Keep first before-frame; last committed text / after-frame / window debug."""
    return RecordedEvent(
        index=first.index,
        timestamp_utc=first.timestamp_utc,
        kind="text_input",
        cursor_xy=first.cursor_xy,
        text=last.text if last.text is not None else first.text,
        screenshot_path=first.screenshot_path or last.screenshot_path,
        monitor_index=(
            first.monitor_index if first.monitor_index is not None else last.monitor_index
        ),
        monitor_offset=(
            first.monitor_offset if first.monitor_offset is not None else last.monitor_offset
        ),
        end_screenshot_path=last.end_screenshot_path or first.end_screenshot_path,
        end_monitor_index=(
            last.end_monitor_index
            if last.end_monitor_index is not None
            else first.end_monitor_index
        ),
        end_monitor_offset=(
            last.end_monitor_offset
            if last.end_monitor_offset is not None
            else first.end_monitor_offset
        ),
        anchor_click_xy=first.anchor_click_xy or last.anchor_click_xy,
        focus_rect=first.focus_rect or last.focus_rect,
        ocr_clip_rect=first.ocr_clip_rect or last.ocr_clip_rect,
        window_change=last.window_change
        if last.window_change is not None
        else first.window_change,
        target_window_title=(
            last.target_window_title
            if last.target_window_title is not None
            else first.target_window_title
        ),
        window_snapshot_debug=_prefer_window_snapshot_debug(
            first.window_snapshot_debug
            if isinstance(first.window_snapshot_debug, dict)
            else None,
            last.window_snapshot_debug
            if isinstance(last.window_snapshot_debug, dict)
            else None,
        ),
        ime=_merge_ime(
            first.ime if isinstance(first.ime, dict) else None,
            last.ime if isinstance(last.ime, dict) else None,
        ),
    )


def coalesce_text_inputs_bridged_by_edit_keys(
    events: list[RecordedEvent],
) -> list[RecordedEvent]:
    """Merge ``text_input`` bursts separated only by Backspace/Delete key_presses.

    Post–Chinese-Enter Backspaces cannot edit ``pending_text``, so they become
    ``key_press`` steps between typing bursts. Fold those into one typing step:
    first before-screenshot, last text / end-screenshot / window debug. Trailing
    edit keys after the last ``text_input`` (no following type) are kept.
    """
    if not events:
        return []

    merged: list[RecordedEvent] = []
    i = 0
    while i < len(events):
        event = events[i]
        if event.kind != "text_input":
            merged.append(event)
            i += 1
            continue

        first = event
        last = event
        j = i + 1
        while j < len(events):
            nxt = events[j]
            if _is_unmodified_edit_key_press(nxt):
                # Peek past a bridge; only consume if a later text_input closes it.
                k = j + 1
                while k < len(events) and _is_unmodified_edit_key_press(events[k]):
                    k += 1
                if k < len(events) and events[k].kind == "text_input":
                    last = events[k]
                    j = k + 1
                    continue
                break
            if nxt.kind == "text_input":
                # Adjacent text_input without an edit bridge — leave for
                # coalesce_consecutive_text_inputs.
                break
            break

        merged.append(_merge_bridged_text_inputs(first, last) if last is not first else first)
        i = j if last is not first else i + 1

    return merged


def coalesce_consecutive_text_inputs(events: list[RecordedEvent]) -> list[RecordedEvent]:
    """Merge adjacent ``text_input`` events into one event with concatenated text.

    Keep the first burst's before-screenshot and the last burst's after-screenshot.
    """
    if not events:
        return []

    merged: list[RecordedEvent] = []
    for event in events:
        if (
            merged
            and event.kind == "text_input"
            and merged[-1].kind == "text_input"
            and event.text
        ):
            prev = merged[-1]
            merged[-1] = RecordedEvent(
                index=prev.index,
                timestamp_utc=prev.timestamp_utc,
                kind="text_input",
                cursor_xy=prev.cursor_xy,
                text=(prev.text or "") + event.text,
                screenshot_path=prev.screenshot_path or event.screenshot_path,
                monitor_index=(
                    prev.monitor_index if prev.monitor_index is not None else event.monitor_index
                ),
                monitor_offset=(
                    prev.monitor_offset if prev.monitor_offset is not None else event.monitor_offset
                ),
                end_screenshot_path=event.end_screenshot_path or prev.end_screenshot_path,
                end_monitor_index=(
                    event.end_monitor_index
                    if event.end_monitor_index is not None
                    else prev.end_monitor_index
                ),
                end_monitor_offset=(
                    event.end_monitor_offset
                    if event.end_monitor_offset is not None
                    else prev.end_monitor_offset
                ),
                anchor_click_xy=prev.anchor_click_xy or event.anchor_click_xy,
                focus_rect=prev.focus_rect or event.focus_rect,
                ocr_clip_rect=prev.ocr_clip_rect or event.ocr_clip_rect,
                # Prefer later after-UIA when non-empty; else keep earlier.
                window_change=(
                    event.window_change
                    if event.window_change is not None
                    else prev.window_change
                ),
                target_window_title=(
                    event.target_window_title
                    if event.target_window_title is not None
                    else prev.target_window_title
                ),
                window_snapshot_debug=_prefer_window_snapshot_debug(
                    prev.window_snapshot_debug
                    if isinstance(prev.window_snapshot_debug, dict)
                    else None,
                    event.window_snapshot_debug
                    if isinstance(event.window_snapshot_debug, dict)
                    else None,
                ),
                ime=_merge_ime(
                    prev.ime if isinstance(prev.ime, dict) else None,
                    event.ime if isinstance(event.ime, dict) else None,
                ),
            )
            continue
        merged.append(event)
    return merged


def _ime_candidate_run_end(events: list[RecordedEvent], text_pos: int) -> int:
    """Return exclusive end index of an IME candidate key run after ``text_pos``."""
    j = text_pos + 1
    while j < len(events):
        nxt = events[j]
        if nxt.kind != "key_press":
            break
        key = str(nxt.key or "").strip().lower()
        if key not in _IME_CANDIDATE_KEYS or nxt.modifiers:
            break
        j += 1
    return j


def _run_has_vertical_nav(events: list[RecordedEvent], start: int, end: int) -> bool:
    return any(
        str(item.key or "").strip().lower() in ("up", "down") for item in events[start:end]
    )


def _end_shot_fields_from_event(
    event: RecordedEvent,
) -> tuple[str, int | None, tuple[int, int] | None]:
    if event.end_screenshot_path:
        return (
            event.end_screenshot_path,
            event.end_monitor_index,
            event.end_monitor_offset,
        )
    if event.screenshot_path:
        return event.screenshot_path, event.monitor_index, event.monitor_offset
    return "", None, None


def retarget_ime_candidate_end_screenshots(
    events: list[RecordedEvent],
) -> list[RecordedEvent]:
    """Point ``text_input`` end shots at the last following IME-nav key frame.

    Does not drop keys. Used before OCR so Chinese commit is visible in the
    typing end frame when a vertical candidate-nav run follows typing.
    """
    if not events:
        return []

    out: list[RecordedEvent] = []
    i = 0
    while i < len(events):
        event = events[i]
        if event.kind != "text_input":
            out.append(event)
            i += 1
            continue
        run_end = _ime_candidate_run_end(events, i)
        if run_end > i + 1 and _run_has_vertical_nav(events, i + 1, run_end):
            end_path, end_mon_idx, end_mon_off = _end_shot_fields_from_event(
                events[run_end - 1]
            )
            if end_path:
                out.append(
                    RecordedEvent(
                        index=event.index,
                        timestamp_utc=event.timestamp_utc,
                        kind="text_input",
                        cursor_xy=event.cursor_xy,
                        text=event.text,
                        screenshot_path=event.screenshot_path,
                        monitor_index=event.monitor_index,
                        monitor_offset=event.monitor_offset,
                        end_screenshot_path=end_path,
                        end_monitor_index=end_mon_idx,
                        end_monitor_offset=end_mon_off,
                        anchor_click_xy=event.anchor_click_xy,
                        focus_rect=event.focus_rect,
                        ocr_clip_rect=event.ocr_clip_rect,
                        window_change=event.window_change,
                        target_window_title=event.target_window_title,
                        window_snapshot_debug=event.window_snapshot_debug,
                        ime=event.ime if isinstance(event.ime, dict) else None,
                    )
                )
            else:
                out.append(event)
            out.extend(events[i + 1 : run_end])
            i = run_end
            continue
        out.append(event)
        i += 1
    return out


def coalesce_chinese_ime_candidate_keys(
    events: list[RecordedEvent],
    chinese_event_indexes: set[int],
) -> list[RecordedEvent]:
    """Drop IME candidate nav keys after Chinese ``text_input`` events.

    Merges a following Up/Down/Left/Right/Enter run into the typing step only when
    that step's index is in ``chinese_event_indexes`` and the run includes ≥1
    Up/Down (so English type+Enter submit stays intact).
    """
    if not events:
        return []

    merged: list[RecordedEvent] = []
    i = 0
    while i < len(events):
        event = events[i]
        if event.kind != "text_input" or event.index not in chinese_event_indexes:
            merged.append(event)
            i += 1
            continue

        run_end = _ime_candidate_run_end(events, i)
        run = events[i + 1 : run_end]
        if run and _run_has_vertical_nav(events, i + 1, run_end):
            end_path, end_mon_idx, end_mon_off = _end_shot_fields_from_event(run[-1])
            if not end_path:
                end_path = event.end_screenshot_path
                end_mon_idx = event.end_monitor_index
                end_mon_off = event.end_monitor_offset
            merged.append(
                RecordedEvent(
                    index=event.index,
                    timestamp_utc=event.timestamp_utc,
                    kind="text_input",
                    cursor_xy=event.cursor_xy,
                    text=event.text,
                    screenshot_path=event.screenshot_path,
                    monitor_index=event.monitor_index,
                    monitor_offset=event.monitor_offset,
                    end_screenshot_path=end_path,
                    end_monitor_index=end_mon_idx,
                    end_monitor_offset=end_mon_off,
                    anchor_click_xy=event.anchor_click_xy,
                    focus_rect=event.focus_rect,
                    ocr_clip_rect=event.ocr_clip_rect,
                    window_change=event.window_change,
                    target_window_title=event.target_window_title,
                    window_snapshot_debug=event.window_snapshot_debug,
                    ime=event.ime if isinstance(event.ime, dict) else None,
                )
            )
            i = run_end
            continue

        merged.append(event)
        i += 1

    return merged


def _click_weight(event: RecordedEvent) -> int:
    if event.click_count is not None and int(event.click_count) > 0:
        return int(event.click_count)
    if event.kind == "double_click":
        return 2
    if event.kind == "triple_click":
        return 3
    return 1


def _modifiers_key(modifiers: list[str] | None) -> tuple[str, ...]:
    if not modifiers:
        return ()
    return tuple(sorted(str(m).strip().lower() for m in modifiers if str(m).strip()))


def _elapsed_seconds(previous_timestamp_utc: str, current_timestamp_utc: str) -> float | None:
    try:
        previous = datetime.fromisoformat(previous_timestamp_utc.replace("Z", "+00:00"))
        current = datetime.fromisoformat(current_timestamp_utc.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if previous.tzinfo is None or current.tzinfo is None:
        return None
    elapsed = (current - previous).total_seconds()
    return elapsed if elapsed >= 0 else None


def _is_left_button(button: str | None) -> bool:
    return button in (None, "left")


def _can_merge_same_location_clicks(prev: RecordedEvent, event: RecordedEvent) -> bool:
    if prev.kind not in _COALESCABLE_CLICK_KINDS or event.kind not in _COALESCABLE_CLICK_KINDS:
        return False
    if not _is_left_button(prev.button) or not _is_left_button(event.button):
        return False
    if _modifiers_key(prev.modifiers) != _modifiers_key(event.modifiers):
        return False
    if prev.cursor_xy is None or event.cursor_xy is None:
        return False
    px, py = prev.cursor_xy
    cx, cy = event.cursor_xy
    if abs(px - cx) > _MULTI_CLICK_MAX_DIST_PX or abs(py - cy) > _MULTI_CLICK_MAX_DIST_PX:
        return False
    elapsed = _elapsed_seconds(prev.timestamp_utc, event.timestamp_utc)
    if elapsed is None or elapsed > _MULTI_CLICK_MAX_GAP_S:
        return False
    return True


def _kind_and_count_for_total(total: int) -> tuple[str, int | None]:
    if total <= 1:
        return "click", None
    if total == 2:
        return "double_click", None
    if total == 3:
        return "triple_click", None
    return "click", total


def _merge_click_group(group: list[RecordedEvent]) -> RecordedEvent:
    """Merge same-spot clicks; keep the first event's press UIA / window fields."""
    first = group[0]
    total = sum(_click_weight(event) for event in group)
    kind, click_count = _kind_and_count_for_total(total)
    return replace(
        first,
        kind=kind,
        button=first.button or "left",
        modifiers=list(first.modifiers) if first.modifiers else None,
        click_count=click_count,
    )


def _drag_start_end_too_close(event: RecordedEvent) -> bool:
    """True when a drag's release is within the negligible-distance threshold of press."""
    if event.kind != "drag":
        return False
    # A scrollbar thumb drag promoted from a hold is short by nature; the scroll
    # value change is what makes it a drag.
    debug = event.window_snapshot_debug
    if isinstance(debug, dict) and debug.get("scroll_drag_promoted"):
        return False
    if event.cursor_xy is None or event.end_xy is None:
        return False
    sx, sy = event.cursor_xy
    ex, ey = event.end_xy
    return (
        abs(sx - ex) <= _NEGLIGIBLE_DRAG_DIST_PX
        and abs(sy - ey) <= _NEGLIGIBLE_DRAG_DIST_PX
    )


def _drag_as_click(event: RecordedEvent) -> RecordedEvent:
    """Convert a negligible drag into a left click at the press point."""
    return RecordedEvent(
        index=event.index,
        timestamp_utc=event.timestamp_utc,
        kind="click",
        cursor_xy=event.cursor_xy,
        button=event.button or "left",
        modifiers=list(event.modifiers) if event.modifiers else None,
        screenshot_path=event.screenshot_path,
        monitor_index=event.monitor_index,
        monitor_offset=event.monitor_offset,
        anchor_click_xy=event.anchor_click_xy,
        window_change=event.window_change,
        target_window_title=event.target_window_title,
        window_snapshot_debug=event.window_snapshot_debug,
    )


def reclassify_negligible_drags_as_clicks(
    events: list[RecordedEvent],
) -> list[RecordedEvent]:
    """Turn drag events whose start and end are too close into clicks.

    Capture may mark a press as a drag after interim movement, then release near
    the press point. During analyze those should be treated as clicks.
    """
    if not events:
        return []
    return [
        _drag_as_click(event) if _drag_start_end_too_close(event) else event
        for event in events
    ]


def _debug_window_entries(debug: dict[str, Any] | None, key: str) -> list[dict[str, Any]]:
    if not isinstance(debug, dict):
        return []
    raw = debug.get(key)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _flyout_hwnds(entries: list[dict[str, Any]]) -> set[int]:
    hwnds: set[int] = set()
    for item in entries:
        if not should_ignore_window_change(item):
            continue
        try:
            hwnds.add(int(item["hwnd"]))
        except (KeyError, TypeError, ValueError):
            continue
    return hwnds


def _flyout_appeared(debug: dict[str, Any] | None) -> bool:
    """True when a shell flyout hwnd is present after but not before."""
    before = _flyout_hwnds(_debug_window_entries(debug, "windows_before"))
    after = _flyout_hwnds(_debug_window_entries(debug, "windows_after"))
    return bool(after - before)


def _flyout_dismissed(debug: dict[str, Any] | None) -> bool:
    """True when a shell flyout hwnd is present before but not after."""
    before = _flyout_hwnds(_debug_window_entries(debug, "windows_before"))
    after = _flyout_hwnds(_debug_window_entries(debug, "windows_after"))
    return bool(before - after)


def _points_within(a: tuple[int, int], b: tuple[int, int], max_dist: int) -> bool:
    return abs(a[0] - b[0]) <= max_dist and abs(a[1] - b[1]) <= max_dist


def _is_flyout_pick_false_drag(drag: RecordedEvent, pick: RecordedEvent) -> bool:
    """Toolbar click → flyout pick mis-recorded as one drag, then a real pick click."""
    if drag.kind != "drag" or pick.kind not in _COALESCABLE_CLICK_KINDS:
        return False
    if (pick.button or "left") != "left":
        return False
    if drag.cursor_xy is None or drag.end_xy is None or pick.cursor_xy is None:
        return False
    if not _points_within(drag.end_xy, pick.cursor_xy, _FLYOUT_PICK_MAX_DIST_PX):
        return False
    if not _flyout_appeared(drag.window_snapshot_debug):
        return False
    if not _flyout_dismissed(pick.window_snapshot_debug):
        return False
    return True


def reclassify_flyout_pick_drags_as_clicks(
    events: list[RecordedEvent],
) -> list[RecordedEvent]:
    """Split false toolbar→flyout drags into a click at the press point.

    Pattern: drag opens a shell flyout and leaves it open; the next left click
    near the drag end dismisses that flyout (the real menu pick). Convert the
    drag to a click at ``cursor_xy`` and keep the pick click.
    """
    if not events:
        return []
    out: list[RecordedEvent] = []
    i = 0
    while i < len(events):
        cur = events[i]
        if i + 1 < len(events) and _is_flyout_pick_false_drag(cur, events[i + 1]):
            out.append(_drag_as_click(cur))
            i += 1
            continue
        out.append(cur)
        i += 1
    return out


def coalesce_consecutive_same_location_clicks(
    events: list[RecordedEvent],
) -> list[RecordedEvent]:
    """Merge nearby left-clicks at the same spot into one multi-click event.

    Consecutive ``click`` / ``double_click`` / ``triple_click`` events that share
    modifiers, fall within a short time gap, and stay within a few pixels are
    combined (e.g. double_click + click → triple_click, or three clicks →
    triple_click). Counts above three become ``click`` with ``click_count`` set.
    """
    if not events:
        return []

    merged: list[RecordedEvent] = []
    group: list[RecordedEvent] = []

    def flush() -> None:
        nonlocal group
        if not group:
            return
        merged.append(group[0] if len(group) == 1 else _merge_click_group(group))
        group = []

    for event in events:
        if group and _can_merge_same_location_clicks(group[-1], event):
            group.append(event)
            continue
        flush()
        if event.kind in _COALESCABLE_CLICK_KINDS and _is_left_button(event.button):
            group = [event]
        else:
            merged.append(event)
    flush()
    return merged


def _scroll_delta_int(delta: Any) -> int | None:
    """Non-zero integer scroll delta, or None when missing/invalid/zero."""
    if delta is None or isinstance(delta, bool):
        return None
    try:
        value = int(delta)
    except (TypeError, ValueError):
        return None
    return value if value != 0 else None


def _can_merge_consecutive_scrolls(prev: RecordedEvent, event: RecordedEvent) -> bool:
    if prev.kind != "scroll" or event.kind != "scroll":
        return False
    prev_delta = _scroll_delta_int(prev.scroll_delta)
    event_delta = _scroll_delta_int(event.scroll_delta)
    if prev_delta is None or event_delta is None:
        return False
    if (prev_delta > 0) != (event_delta > 0):
        return False
    if _modifiers_key(prev.modifiers) != _modifiers_key(event.modifiers):
        return False
    if prev.cursor_xy is None or event.cursor_xy is None:
        return False
    from src.recorder.vision_context import owning_scrollbar_screen_xyxy

    prev_owner = owning_scrollbar_screen_xyxy(prev)
    event_owner = owning_scrollbar_screen_xyxy(event)
    if prev_owner is not None and event_owner is not None:
        # Same viewport (owning bar) merges; different owners never merge via
        # the distance fallback (avoids gluing nested panes that sit nearby).
        return prev_owner == event_owner
    return _points_within(prev.cursor_xy, event.cursor_xy, _SCROLL_MAX_DIST_PX)


def _merge_scroll_window_debug(
    first_debug: dict[str, Any] | None,
    last_debug: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Combine first before-state with last after-state for a scroll burst."""
    first = first_debug if isinstance(first_debug, dict) else None
    last = last_debug if isinstance(last_debug, dict) else None
    if first is None and last is None:
        return None
    if first is None:
        base = dict(last or {})
        base["signal_kind"] = base.get("signal_kind") or "scroll"
        return base
    if last is None:
        base = dict(first)
        base["signal_kind"] = base.get("signal_kind") or "scroll"
        return base
    base = dict(first)
    for key in ("windows_before", "windows_before_count", "signals_before"):
        if key in first:
            base[key] = first[key]
    for key in ("windows_after", "windows_after_count", "signals_after"):
        if key in last:
            base[key] = last[key]
        elif key in first:
            base[key] = first[key]
    base["signal_kind"] = first.get("signal_kind") or last.get("signal_kind") or "scroll"
    return base


def _merge_scroll_group(group: list[RecordedEvent]) -> RecordedEvent:
    """Merge same-direction scrolls; keep first before-frame, last after-frame."""
    first = group[0]
    last = group[-1]
    total_delta = sum(int(event.scroll_delta) for event in group if event.scroll_delta)
    end_screenshot = last.end_screenshot_path or first.end_screenshot_path
    end_monitor_index = (
        last.end_monitor_index
        if last.end_monitor_index is not None
        else first.end_monitor_index
    )
    end_monitor_offset = (
        last.end_monitor_offset
        if last.end_monitor_offset is not None
        else first.end_monitor_offset
    )
    return replace(
        first,
        scroll_delta=total_delta,
        end_screenshot_path=end_screenshot,
        end_monitor_index=end_monitor_index,
        end_monitor_offset=end_monitor_offset,
        window_change=(
            last.window_change
            if last.window_change is not None
            else first.window_change
        ),
        target_window_title=(
            last.target_window_title
            if last.target_window_title is not None
            else first.target_window_title
        ),
        window_snapshot_debug=_merge_scroll_window_debug(
            first.window_snapshot_debug
            if isinstance(first.window_snapshot_debug, dict)
            else None,
            last.window_snapshot_debug
            if isinstance(last.window_snapshot_debug, dict)
            else None,
        ),
    )


def coalesce_consecutive_scrolls(
    events: list[RecordedEvent],
) -> list[RecordedEvent]:
    """Merge consecutive same-direction wheel notches into one scroll event.

    Consecutive ``scroll`` events that share direction and modifiers are combined
    by summing ``scroll_delta`` when they share the same UIA owning scrollbar
    (same viewport), or — when ownership is unavailable — when cursors stay
    within ``_SCROLL_MAX_DIST_PX``. Opposite directions never merge or cancel.
    There is no pairwise time-gap limit.
    """
    if not events:
        return []

    merged: list[RecordedEvent] = []
    group: list[RecordedEvent] = []

    def flush() -> None:
        nonlocal group
        if not group:
            return
        merged.append(group[0] if len(group) == 1 else _merge_scroll_group(group))
        group = []

    for event in events:
        if group and _can_merge_consecutive_scrolls(group[-1], event):
            group.append(event)
            continue
        flush()
        if event.kind == "scroll" and _scroll_delta_int(event.scroll_delta) is not None:
            group = [event]
        else:
            merged.append(event)
    flush()
    return merged
