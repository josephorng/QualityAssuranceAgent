"""Promote a short scrollbar-thumb hold to a drag.

Capture decides drag vs. hold from pointer distance alone (``> 8 px``). A thumb
drag across a small scroll range can stay under that threshold, so it is
recorded as ``hold``. The scroll before/after samples are only known after the
gesture, so the promotion happens at analysis time, next to the other
``reclassify_*`` passes in :mod:`src.recorder.coalesce`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from src.recorder.models import RecordedEvent
from src.recorder.verify_signals._constants import _SCROLL_CHANGE_PERCENT
from src.recorder.verify_signals.scroll_format import _scroll_axis_percents

# Marker kept in ``window_snapshot_debug`` so later passes (and re-analysis of
# the persisted events) do not turn the promoted drag back into a click.
SCROLL_DRAG_PROMOTED_KEY = "scroll_drag_promoted"

# The release must move at least this far along the bar axis.
MIN_AXIS_MOVE_PX = 2

_PROMOTABLE_KINDS = frozenset({"hold"})


def is_promoted_scroll_drag(event: RecordedEvent) -> bool:
    """True for a drag created by :func:`promote_scrollbar_holds_to_drags`."""
    debug = event.window_snapshot_debug
    return isinstance(debug, dict) and bool(debug.get(SCROLL_DRAG_PROMOTED_KEY))


def _press_scrollbar_axis(efp: dict[str, Any] | None) -> str | None:
    """Axis of the scrollbar whose thumb was pressed, else ``None``.

    Only a thumb press counts: arrow buttons and the empty track auto-repeat
    and change the value without any drag.
    """
    if not isinstance(efp, dict):
        return None
    if str(efp.get("control_type") or "") != "thumb":
        return None
    parents = efp.get("parents")
    if not isinstance(parents, list):
        return None
    for parent in parents:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "") != "scrollbar":
            continue
        name = str(parent.get("name") or "").casefold()
        if "vertical" in name or "垂直" in name:
            return "vertical"
        if "horizontal" in name or "水平" in name:
            return "horizontal"
        bbox = parent.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                width, height = int(bbox[2]), int(bbox[3])
            except (TypeError, ValueError):
                continue
            if width > 0 and height > 0:
                return "vertical" if height >= width else "horizontal"
    return None


def _moved_along_axis(event: RecordedEvent, axis: str) -> bool:
    if event.cursor_xy is None or event.end_xy is None:
        return False
    index = 1 if axis == "vertical" else 0
    return abs(int(event.cursor_xy[index]) - int(event.end_xy[index])) >= MIN_AXIS_MOVE_PX


def _scroll_source(sample: dict[str, Any] | None) -> str | None:
    if not isinstance(sample, dict):
        return None
    raw = sample.get("scroll_source")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _scroll_value_changed(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    axis: str,
) -> bool:
    """True when ``axis`` moved between two samples taken with the same source."""
    before_source = _scroll_source(before)
    after_source = _scroll_source(after)
    if before_source is None or before_source != after_source:
        return False
    before_axes = _scroll_axis_percents(before)
    after_axes = _scroll_axis_percents(after)
    if axis not in before_axes or axis not in after_axes:
        return False
    return abs(before_axes[axis] - after_axes[axis]) > _SCROLL_CHANGE_PERCENT


def promote_scrollbar_holds_to_drags(
    events: list[RecordedEvent],
    run_dir: Path | None = None,
) -> list[RecordedEvent]:
    """Turn a left hold on a scrollbar thumb into a drag when the bar moved.

    Requires all of: the press hit the thumb, the release moved at least
    ``MIN_AXIS_MOVE_PX`` along the bar axis, and the scroll value on that axis
    changed between same-source before/after samples.
    """
    if not events:
        return []
    from src.recorder.analyze import _event_signal_samples

    out: list[RecordedEvent] = []
    for event in events:
        if (
            event.kind not in _PROMOTABLE_KINDS
            or (event.button or "left") != "left"
            or event.cursor_xy is None
            or event.end_xy is None
        ):
            out.append(event)
            continue
        axis = _press_scrollbar_axis(event.element_from_point)
        if axis is None or not _moved_along_axis(event, axis):
            out.append(event)
            continue
        before, after = _event_signal_samples(run_dir, event)
        if not _scroll_value_changed(before, after, axis):
            out.append(event)
            continue
        debug = dict(event.window_snapshot_debug or {})
        debug[SCROLL_DRAG_PROMOTED_KEY] = True
        out.append(
            replace(
                event,
                kind="drag",
                duration_seconds=None,
                # Same monitor and pixels as the press frame, as capture does
                # for a same-monitor drag.
                end_screenshot_path=event.screenshot_path,
                end_monitor_index=event.monitor_index,
                end_monitor_offset=event.monitor_offset,
                end_click_window=event.click_window,
                window_snapshot_debug=debug,
            )
        )
    return out
