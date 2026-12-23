"""Resolve and patch window changes and persist queued events."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from src.common.io_utils import read_json
from src.recorder.focus_point import (
    sample_debug_focus_rect,
    sample_focused_element,
)
from src.recorder.models import (
    RecordedEvent,
    event_json_path,
    write_event_json,
)
from src.recorder.verify_signals import (
    CLICK_KINDS,
    capture_step_signals,
    identity_from_click_window,
    note_committed_combo_from_signals,
    read_combo_sample,
    read_uia_for_kind,
    strip_combo_if_combolbox,
)
from src.recorder.window_snapshot import (
    close_click_is_title_bar,
    diff_snapshots_with_debug,
    settle_delay_for_click,
    snapshot_top_level_windows,
)
from src.recorder.capture._constants import (
    _WINDOW_UIA_TIMEOUT_S,
    _WINDOW_STEP_JOIN_TIMEOUT_S,
    _UIA_STATUS_PULSE_KINDS,
)
from src.recorder.capture.records import (
    _QueuedEvent,
)
from src.recorder.capture.scroll_signals import (
    _window_resolve_failure_debug,
    _apply_next_before_to_debug,
    _without_scroll_fields,
    _needs_scroll_reread,
    _scroll_gesture_debug,
    _signals_scroll_matches_event,
    _replace_scroll_from_reread,
    _merge_combo_into_signals,
    _canonicalize_signals_scroll,
)


class WindowStepMixin:
    """Resolve and patch window changes and persist queued events."""


    def _sleep_remaining_window_settle(self, item: _QueuedEvent) -> None:
        """Sleep only the settle time still left since the gesture."""
        delay = settle_delay_for_click(item.cursor_xy, item.windows_before)
        started = item.action_monotonic
        if started is None:
            time.sleep(delay)
            return
        remaining = delay - (time.monotonic() - float(started))
        if remaining > 0:
            time.sleep(remaining)

    def _uia_reader_or_timeout(self) -> tuple[Callable[..., dict[str, Any]], dict[str, bool]]:
        """Run UI Automation on a side thread and report when it exceeds the timeout."""
        timed_out = {"value": False}

        def reader(kind: str | None, cursor_xy: tuple[int, int] | None) -> dict[str, Any]:
            done = threading.Event()
            box: dict[str, Any] = {}

            def _run() -> None:
                try:
                    value = read_uia_for_kind(kind, cursor_xy)
                except Exception:
                    value = {}
                box["value"] = value if isinstance(value, dict) else {}
                done.set()

            thread = threading.Thread(target=_run, name="window-step-uia", daemon=True)
            thread.start()
            if not done.wait(_WINDOW_UIA_TIMEOUT_S):
                timed_out["value"] = True
                return {}
            value = box.get("value", {})
            return value if isinstance(value, dict) else {}

        return reader, timed_out

    def _with_opener_combo(
        self,
        item: _QueuedEvent,
        signals_after: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Add the opener combobox's live value after a press inside its popup.

        Chrome can leave UIA focus on a stale popup option after a ``<select>``
        pick, and the combobox under the pick point is a different one, so
        neither ``focused`` nor ``combo_value`` carries the committed value.
        Window-step items resolve in event order, so the last combobox press
        seen here is the popup's opener.
        """
        if item.kind not in CLICK_KINDS or item.cursor_xy is None:
            return signals_after
        window = item.click_window
        opener_xy = self._popup_opener_combo_xy
        # Popup presses first: their EFP can be the combobox under the popup.
        in_popup = window is not None and not str(window.title or "").strip()
        if not in_popup:
            efp = item.element_from_point if isinstance(item.element_from_point, dict) else {}
            if str(efp.get("control_type") or "").strip().casefold() == "combo_box":
                self._popup_opener_combo_xy = (int(item.cursor_xy[0]), int(item.cursor_xy[1]))
            return signals_after
        if opener_xy is None:
            return signals_after
        try:
            sample = read_combo_sample(cursor_xy=opener_xy)
        except Exception:
            sample = {}
        value = str((sample or {}).get("combo_value") or "").strip()
        if not value:
            return signals_after
        out = dict(signals_after or {})
        out["opener_combo"] = {"xy": list(opener_xy), "value": value}
        return out

    def _with_opener_date(
        self,
        item: _QueuedEvent,
        signals_after: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Add the opener date input's live value after a press inside its picker.

        UIA focus inside Chrome's picker is a day cell, so neither ``focused``
        nor the press point carries the input's committed value.
        """
        if item.kind not in CLICK_KINDS or item.cursor_xy is None:
            return signals_after
        window = item.click_window
        in_popup = window is not None and not str(window.title or "").strip()
        if not in_popup:
            efp = item.element_from_point if isinstance(item.element_from_point, dict) else {}
            name = str(efp.get("name") or "").strip()
            if (
                str(efp.get("control_type") or "").strip().casefold() == "input"
                and name
            ):
                self._popup_opener_date = (
                    (int(item.cursor_xy[0]), int(item.cursor_xy[1])),
                    name,
                )
            return signals_after
        if self._popup_opener_date is None:
            return signals_after
        opener_xy, opener_name = self._popup_opener_date
        from src.recorder.verify_signals import edit_value_at

        sample = edit_value_at(cursor_xy=opener_xy)
        value = str(sample.get("value") or "").strip()
        if str(sample.get("name") or "").strip() != opener_name or not value:
            return signals_after
        out = dict(signals_after or {})
        out["opener_date"] = {"xy": list(opener_xy), "name": opener_name, "value": value}
        return out

    def _resolve_window_change(
        self,
        item: _QueuedEvent,
    ) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
        if not item.windows_before and not item.signals_before:
            # Still keep a sealed after-sample (e.g. delayed IME Enter commit).
            if item.window_after_sealed:
                debug = _window_resolve_failure_debug("missing_before_cache")
                debug["signals_before"] = {}
                debug["signals_after"] = dict(item.signals_after or {})
                debug["signal_kind"] = item.kind
                return None, None, debug
            return None, None, _window_resolve_failure_debug("missing_before_cache")
        signals_before = dict(item.signals_before or {})
        point_before = identity_from_click_window(item.click_window)
        if point_before is not None:
            signals_before["point_window"] = point_before
        uia_after_timed_out = False
        if item.window_after_sealed:
            # The next gesture already happened. Use the cache copied before it
            # instead of enumerating windows now.
            windows_after = list(item.windows_after or [])
            signals_after = dict(item.signals_after or {})
            signals_after = strip_combo_if_combolbox(signals_after) or signals_after
            # Settle seal often omits combo_value; re-sample at the press pin
            # when after is not still an open ComboLBox (hover text is stripped).
            if item.kind in CLICK_KINDS and "combo_value" not in signals_after:
                pin_xy = (
                    (int(item.cursor_xy[0]), int(item.cursor_xy[1]))
                    if (
                        isinstance(item.cursor_xy, (list, tuple))
                        and len(item.cursor_xy) >= 2
                        and item.cursor_xy[0] is not None
                        and item.cursor_xy[1] is not None
                    )
                    else None
                )
                if pin_xy is not None:
                    try:
                        combo_sample = read_combo_sample(cursor_xy=pin_xy)
                    except Exception:
                        combo_sample = {}
                    signals_after = (
                        _merge_combo_into_signals(signals_after, combo_sample)
                        or signals_after
                    )
                    signals_after = (
                        strip_combo_if_combolbox(signals_after) or signals_after
                    )
                    note_committed_combo_from_signals(signals_after)
            if _needs_scroll_reread(item) and not _signals_scroll_matches_event(
                signals_after, item
            ):
                signals_after = _replace_scroll_from_reread(
                    _without_scroll_fields(
                        signals_after if isinstance(signals_after, dict) else {}
                    ),
                    item,
                    **self._after_read_limits(item, item.event_index),
                ) or signals_after
        else:
            self._sleep_remaining_window_settle(item)
            windows_after = []
            if item.windows_before:
                try:
                    windows_after = snapshot_top_level_windows()
                except Exception as exc:
                    return None, None, _window_resolve_failure_debug(
                        "snapshot_error",
                        detail=f"{type(exc).__name__}: {exc}",
                    )
            uia_reader, uia_timed_out = self._uia_reader_or_timeout()
            try:
                # Drag/scroll: read the press point first. A matching axis is
                # canonicalized there. A miss, timeout, or other bar is reread
                # at release and at the press-time bar center.
                signal_xy = item.cursor_xy
                signals_after = capture_step_signals(
                    cursor_xy=signal_xy,
                    kind=item.kind,
                    uia_reader=uia_reader,
                )
            except Exception:
                signals_after = {}
            # Keep the window enum + fast signals even when UIA stalls; only
            # the UIA fields are missing (timed-out reader returned {}).
            uia_after_timed_out = bool(uia_timed_out["value"])
            if _needs_scroll_reread(item):
                same_bar = _signals_scroll_matches_event(signals_after, item)
                if same_bar and not uia_after_timed_out:
                    signals_after = _canonicalize_signals_scroll(
                        signals_after, cursor_xy=signal_xy
                    ) or signals_after
                else:
                    # Window-step UIA shares a 1.0s cut. Retry on its own
                    # budget so drag instructions can still use ScrollPercent
                    # / 值N from the bar that was dragged.
                    signals_after = _replace_scroll_from_reread(
                        _without_scroll_fields(
                            signals_after
                            if isinstance(signals_after, dict)
                            else {}
                        ),
                        item,
                        **self._after_read_limits(item, item.event_index),
                    ) or signals_after
        signals_after = self._with_opener_combo(item, signals_after)
        signals_after = self._with_opener_date(item, signals_after)
        change: dict[str, Any] | None = None
        title: str | None = None
        debug: dict[str, Any] = {}
        if item.windows_before:
            result = diff_snapshots_with_debug(
                list(item.windows_before),
                windows_after,
                click_xy=item.cursor_xy,
            )
            debug = dict(result.debug)
            if result.change is not None:
                change = result.change.to_dict()
                title = result.change.title or None
                if (
                    isinstance(change, dict)
                    and str(change.get("action") or "") == "close"
                    and not change.get("from_title_bar_close")
                    and close_click_is_title_bar(
                        change,
                        click_xy=item.cursor_xy,
                        element_from_point=(
                            item.element_from_point
                            if isinstance(item.element_from_point, dict)
                            else None
                        ),
                        windows_before=item.windows_before,
                        target_hwnd=debug.get("target_hwnd"),
                    )
                ):
                    change["from_title_bar_close"] = True
        debug["signals_before"] = signals_before
        debug["signals_after"] = signals_after
        debug["signal_kind"] = item.kind
        debug.update(_scroll_gesture_debug(item))
        if uia_after_timed_out:
            debug["uia_timed_out"] = True
        return change, title, debug

    def _persist_queued_event(self, item: _QueuedEvent) -> None:
        with self._lock:
            if self._run_dir is None:
                return
            run_dir = self._run_dir

        click_window_payload: dict[str, Any] | None = None
        if item.click_window is not None:
            offset = item.monitor_offset if item.monitor_offset is not None else (0, 0)
            click_window_payload = item.click_window.to_local_payload(offset)
        end_click_window_payload: dict[str, Any] | None = None
        if item.end_click_window is not None:
            end_offset = (
                item.end_monitor_offset if item.end_monitor_offset is not None else (0, 0)
            )
            end_click_window_payload = item.end_click_window.to_local_payload(end_offset)

        event = RecordedEvent(
            index=item.event_index,
            timestamp_utc=item.timestamp_utc,
            kind=item.kind,
            cursor_xy=item.cursor_xy,
            end_xy=item.end_xy,
            button=item.button,
            modifiers=item.modifiers,
            key=item.key,
            keys=item.keys,
            text=item.text,
            scroll_delta=item.scroll_delta,
            duration_seconds=item.duration_seconds,
            screenshot_path=item.screenshot_path,
            monitor_index=item.monitor_index,
            monitor_offset=item.monitor_offset,
            end_screenshot_path=item.end_screenshot_path,
            end_monitor_index=item.end_monitor_index,
            end_monitor_offset=item.end_monitor_offset,
            anchor_click_xy=item.anchor_click_xy,
            focus_rect=item.focus_rect,
            ocr_clip_rect=item.ocr_clip_rect,
            click_window=click_window_payload,
            end_click_window=end_click_window_payload,
            uia_snapshot=item.uia_snapshot if isinstance(item.uia_snapshot, dict) else None,
            end_uia_snapshot=(
                item.end_uia_snapshot if isinstance(item.end_uia_snapshot, dict) else None
            ),
            element_from_point=(
                item.element_from_point
                if isinstance(item.element_from_point, dict)
                else None
            ),
            ime=item.ime if isinstance(item.ime, dict) else None,
        )
        with self._event_json_lock():
            write_event_json(run_dir, event.to_dict())
        with self._lock:
            if self._run_dir is None:
                return
            self._events.append(event)
            if event.kind == "text_input":
                # Resolve must see signals_after.focused.value; notify after patch.
                self._pending_text_notify.add(event.index)
            uia_waiting = self._uia_notify_wait.get(event.index, 0)
        if event.kind != "text_input" and uia_waiting == 0:
            self._notify_event(event)
        if event.kind in _UIA_STATUS_PULSE_KINDS:
            pulse = (
                "attach"
                if isinstance(event.uia_snapshot, dict)
                else "miss"
            )
            # Pulse then red until idle EFP re-greens from a UIA-hub-openable leaf.
            self._emit_uia_status(
                state="red",
                pulse=pulse,
                after_index=int(event.index),
            )
        self._start_window_step(item)

    def _start_window_step(self, item: _QueuedEvent) -> None:
        """Diff windows and sample debug focus_rect off the fast lane."""
        thread = threading.Thread(
            target=self._window_step_body,
            args=(item,),
            name=f"window-step-{item.event_index}",
            daemon=True,
        )
        with self._lock:
            self._window_step_threads = [
                running for running in self._window_step_threads if running.is_alive()
            ]
            self._window_step_threads.append(thread)
        thread.start()

    def _sample_debug_focus_for_item(
        self,
        item: _QueuedEvent,
    ) -> tuple[tuple[int, int, int, int] | None, dict[str, Any] | None]:
        """Post-settle focused snapshot + overlay rect for pointer steps.

        Prefers GetFocusedElement name/value/bbox/type/automationId. Falls back
        to caret/UIA bounds-only sampling when the rich snapshot is unavailable.
        """
        from src.recorder.uia_probe import focused_element_focus_rect

        focused = sample_focused_element()
        if isinstance(focused, dict):
            rect = focused_element_focus_rect(focused)
            if rect is not None:
                return rect, focused
        return (
            sample_debug_focus_rect(
                last_click_xy=item.cursor_xy,
                mouse_xy=item.cursor_xy,
            ),
            None,
        )

    def _sample_debug_focus_rect_for_item(
        self,
        item: _QueuedEvent,
    ) -> tuple[int, int, int, int] | None:
        """Focused-element bounds after settle, for screenshot overlays only."""
        rect, _focused = self._sample_debug_focus_for_item(item)
        return rect

    def _window_step_body(self, item: _QueuedEvent) -> None:
        change: dict[str, Any] | None = None
        title: str | None = None
        debug: dict[str, Any] | None = None
        focus_rect: tuple[int, int, int, int] | None = None
        focused_element: dict[str, Any] | None = None
        need_window = bool(
            item.windows_before or item.signals_before or item.window_after_sealed
        )
        if need_window:
            change, title, debug = self._resolve_window_change(item)
            # Sealed after-cache means the next gesture already ran; sampling
            # focus now would describe that later gesture, not this one.
            if not item.window_after_sealed:
                focus_rect, focused_element = self._sample_debug_focus_for_item(item)
        else:
            self._sleep_remaining_window_settle(item)
            focus_rect, focused_element = self._sample_debug_focus_for_item(item)
            # Same outcome as ``_resolve_window_change`` with an empty before-cache.
            debug = _window_resolve_failure_debug("missing_before_cache")
        # Phase 2: no settle/seed FindAll; drag end_uia stays absent.
        if (
            change is None
            and title is None
            and debug is None
            and focus_rect is None
            and focused_element is None
        ):
            # Still release deferred text_input / drag vision notify.
            self._notify_pending_text_input(item.event_index)
            self._release_drag_uia_notify(item)
            return
        self._patch_window_change(
            item.event_index,
            change,
            title,
            debug,
            focus_rect=focus_rect,
            focused_element=focused_element,
        )
        self._release_drag_uia_notify(item)

    def _patch_window_change(
        self,
        event_index: int,
        change: dict[str, Any] | None,
        title: str | None,
        debug: dict[str, Any] | None,
        *,
        focus_rect: tuple[int, int, int, int] | None = None,
        focused_element: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None:
            self._notify_pending_text_input(event_index)
            return
        path = event_json_path(run_dir, event_index)
        with self._event_json_lock():
            with self._lock:
                seal = self._after_seals.pop(event_index, None)
                sealed_event = next(
                    (ev for ev in self._events if ev.index == event_index), None
                )
            if seal is not None and isinstance(debug, dict):
                if sealed_event is None:
                    raw_event = read_json(path, None)
                    if isinstance(raw_event, dict):
                        try:
                            sealed_event = RecordedEvent.from_dict(raw_event)
                        except Exception:
                            sealed_event = None
                if sealed_event is not None and _needs_scroll_reread(sealed_event):
                    # The seal can land before the event existed, when the
                    # hook could not tell a scrollbar drag. Its scroll is the
                    # next gesture's settle value; keep this step's own.
                    seal = (
                        seal[0],
                        _replace_scroll_from_reread(
                            _without_scroll_fields(seal[1]),
                            sealed_event,
                            allow_uia=False,
                            **self._after_read_limits(sealed_event, event_index),
                        ),
                    )
                elif sealed_event is not None and sealed_event.kind in CLICK_KINDS:
                    # Same rule as at seal time: the next gesture's scroll is
                    # not this click's after.
                    seal = (seal[0], _without_scroll_fields(seal[1]))
                _apply_next_before_to_debug(debug, seal[0], seal[1])
            raw = read_json(path, None)
            if not isinstance(raw, dict):
                if seal is not None:
                    with self._lock:
                        self._after_seals.setdefault(event_index, seal)
            else:
                if change is not None or title is not None or debug is not None:
                    raw["window_change"] = change
                    raw["target_window_title"] = title
                    raw["window_snapshot_debug"] = debug
                # Keep typing-time focus_rect when already set; fill clicks/keys here.
                if focus_rect is not None and raw.get("focus_rect") is None:
                    raw["focus_rect"] = [
                        int(focus_rect[0]),
                        int(focus_rect[1]),
                        int(focus_rect[2]),
                        int(focus_rect[3]),
                    ]
                if (
                    isinstance(focused_element, dict)
                    and raw.get("focused_element") is None
                ):
                    raw["focused_element"] = dict(focused_element)
                write_event_json(run_dir, raw)
                with self._lock:
                    events = self._events
                    for index, event in enumerate(events):
                        if event.index == event_index:
                            events[index] = RecordedEvent.from_dict(raw)
                            break
        # Outside the JSON lock so vision prefetch cannot deadlock on event I/O.
        self._notify_pending_text_input(event_index)

    def _join_window_step_threads(self) -> None:
        with self._lock:
            threads = list(self._window_step_threads)
        deadline = time.monotonic() + _WINDOW_STEP_JOIN_TIMEOUT_S
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)
