"""Ignore rects, cached before data, and sealing after data."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pyautogui

from src.common.io_utils import read_json
from src.recorder.models import (
    RecordedEvent,
    event_json_path,
    hydrate_window_snapshot_debug,
    screenshot_path_for_event,
    write_event_json,
)
from src.recorder.verify_signals import (
    CLICK_KINDS,
    capture_fast_signals,
    capture_slow_signals,
    note_committed_combo_from_signals,
    read_combo_sample,
    strip_combo_if_combolbox,
)
from src.recorder.window_snapshot import (
    WindowInfo,
    snapshot_top_level_windows,
)
from src.recorder.capture.records import (
    IgnoreRect,
    _QueuedEvent,
    _normalize_ignore_rects,
    _point_in_any_rect,
)
from src.recorder.capture.screenshots import (
    _capture_screenshot_at_point,
)
from src.recorder.capture.scroll_signals import (
    _apply_next_before_to_debug,
    _without_scroll_fields,
    _press_pin_xy_for_control_state,
    _control_state_at_press_pin,
    _needs_scroll_reread,
    _event_press_epoch,
    _replace_scroll_from_reread,
    _click_pin_xy_for_event,
    _merge_combo_into_signals,
    _normalize_scroll_axes,
    _merge_scroll_into_signals,
)


class EventCacheMixin:
    """Ignore rects, cached before data, and sealing after data."""


    def _notify_pending_text_input(self, event_index: int) -> None:
        """Fire deferred vision notify once the window step has patched (or failed)."""
        with self._lock:
            if event_index not in self._pending_text_notify:
                return
            self._pending_text_notify.discard(event_index)
            event: RecordedEvent | None = None
            for candidate in self._events:
                if candidate.index == event_index:
                    event = candidate
                    break
        if event is not None:
            self._notify_event(event)

    def _flush_pending_text_notifies(self) -> None:
        """Notify any text_input still waiting after window-step threads join."""
        with self._lock:
            pending = sorted(self._pending_text_notify)
        for event_index in pending:
            self._notify_pending_text_input(event_index)

    def _current_ignore_rects(self) -> list[IgnoreRect]:
        provider = self._ignore_rect_provider
        if provider is None:
            return []
        try:
            return _normalize_ignore_rects(provider())
        except Exception:
            return []

    def _should_ignore_mouse_point(self, x: int, y: int) -> bool:
        with self._lock:
            if not self._accepting_input:
                return True
        return _point_in_any_rect(x, y, self._current_ignore_rects())

    def _enqueue(self, item: _QueuedEvent) -> None:
        self._event_queue.put(item)

    def _capture_immediate_screenshot(
        self,
        run_dir: Path,
        index: int,
        cursor_xy: tuple[int, int],
        *,
        dest: Path | None = None,
    ) -> tuple[str, int, tuple[int, int]]:
        target = dest if dest is not None else screenshot_path_for_event(run_dir, index)
        try:
            return _capture_screenshot_at_point(cursor_xy[0], cursor_xy[1], target)
        except Exception:
            return str(target), 0, (0, 0)

    def _refresh_last_settle_windows(self) -> None:
        """Store the current top-level window list next to the settle frame.

        Called from the context loop, the settle loop, and once at recording
        start (worker thread), never from the mouse hook or the grab loop.
        Light verify signals are sampled here too. Clipboard and UI Automation
        stay on ``_refresh_slow_verify_signals``.
        """
        with self._lock:
            run_dir = self._run_dir
            epoch = self._context_epoch
        with self._window_refresh_lock:
            try:
                windows = tuple(snapshot_top_level_windows())
            except Exception:
                return
            try:
                signals = capture_fast_signals()
            except Exception:
                signals = {}
            with self._lock:
                if self._run_dir is not run_dir or epoch != self._context_epoch:
                    return
                self._last_settle_windows = windows
                merged = dict(self._last_settle_signals or {})
                merged.update(signals)
                # Opening ComboLBox must drop a prior closed-host combo_value.
                self._last_settle_signals = strip_combo_if_combolbox(merged) or merged

    def _refresh_slow_verify_signals(self) -> None:
        """Refresh clipboard and UI Automation at most once a second.

        A clipboard owner or a wedged UI Automation provider can stall. This
        runs on the context thread, so that stall cannot block a settle-probe grab.
        """
        now = time.monotonic()
        with self._lock:
            if now - self._slow_signal_mono < 1.0:
                return
            self._slow_signal_mono = now
            cursor = self._last_pointer_cursor_xy
            run_dir = self._run_dir
            epoch = self._context_epoch
        if cursor is None:
            try:
                pos = pyautogui.position()
                cursor = (int(pos.x), int(pos.y))
            except Exception:
                cursor = None
        try:
            from src.recorder.uia_thread import uia_call

            slow = uia_call(capture_slow_signals, cursor, timeout_s=2.5)
        except Exception:
            return
        if not isinstance(slow, dict) or not slow:
            return
        with self._lock:
            if self._run_dir is not run_dir or epoch != self._context_epoch:
                return
            merged = dict(self._last_settle_signals or {})
            if cursor is not None and "scroll" not in slow:
                # This read asked for scroll under the current pointer. A
                # value from an earlier pointer position names another
                # element and must not become the next press's before.
                merged = _without_scroll_fields(merged) or {}
            merged.update(slow)
            merged = strip_combo_if_combolbox(merged) or merged
            note_committed_combo_from_signals(merged)
            self._last_settle_signals = merged

    def _cached_windows_before(self) -> tuple[WindowInfo, ...] | None:
        """Pre-click window list from the last settle sample (or the start seed)."""
        with self._lock:
            cached = self._last_settle_windows
        if not cached:
            return None
        return cached

    def _cached_signals_before(self) -> dict[str, Any] | None:
        """Pre-click signal sample. The hook only copies this dict."""
        with self._lock:
            cached = self._last_settle_signals
        if not cached:
            return None
        return dict(cached)

    def _next_recorded_event(self, event_index: Any) -> Any:
        """The next recorded gesture after ``event_index``, if it exists yet."""
        if not isinstance(event_index, int):
            return None
        with self._lock:
            later = [
                ev
                for ev in self._events
                if isinstance(ev.index, int) and ev.index > event_index
            ]
        return min(later, key=lambda ev: ev.index) if later else None

    def _after_read_limits(self, event: Any, event_index: Any) -> dict[str, Any]:
        """Keyword limits for an after-read: nothing from the next gesture on.

        The next step may not be recorded yet, so also bound by the wall time
        of the next left press.
        """
        limits: dict[str, Any] = {
            "next_event": self._next_recorded_event(event_index)
        }
        press = _event_press_epoch(event)
        if press is not None:
            with self._lock:
                walls = sorted(self._left_press_walls)
            # The hook can run a few hundred ms after the event's own
            # timestamp, so find this step's own press by proximity, then take
            # the press after it.
            if walls:
                own = min(range(len(walls)), key=lambda i: abs(walls[i] - press))
                if abs(walls[own] - press) < 5.0 and own + 1 < len(walls):
                    limits["not_after"] = walls[own + 1]
        return limits

    def _claim_after_owner(self, event_index: int) -> None:
        """This event's after-cache is the 0.25s sample until a later gesture seals it.

        A newer owner is left in place. The last event is sealed at stop with a
        fresh EnumWindows sample (see ``_seal_last_event_after_on_stop``).
        """
        with self._lock:
            if event_index in self._after_seals:
                return
            owner = self._after_owner_index
            if owner is None or owner == event_index:
                self._after_owner_index = event_index

    def _fill_missing_last_scroll_after(self, run_dir: Path, last: Any) -> None:
        """Read the last scrollbar gesture's end value live when it has none.

        Nothing follows the last gesture, so a live read now is its end state.
        """
        if not _needs_scroll_reread(last) or not isinstance(last.index, int):
            return
        path = event_json_path(run_dir, last.index)
        raw = read_json(path, None)
        debug = raw.get("window_snapshot_debug") if isinstance(raw, dict) else None
        if not isinstance(debug, dict):
            return
        debug = hydrate_window_snapshot_debug(run_dir, last.index, debug) or debug
        existing = debug.get("signals_after")
        existing = existing if isinstance(existing, dict) else {}
        if _normalize_scroll_axes(existing.get("scroll")):
            return
        merged = _replace_scroll_from_reread(_without_scroll_fields(existing), last)
        if not isinstance(merged, dict) or not _normalize_scroll_axes(merged.get("scroll")):
            return
        with self._event_json_lock():
            raw = read_json(path, None)
            if not isinstance(raw, dict) or not isinstance(
                raw.get("window_snapshot_debug"), dict
            ):
                return
            raw["window_snapshot_debug"] = {**debug, "signals_after": merged}
            write_event_json(run_dir, raw)

    def _chain_missing_scroll_before(self, run_dir: Path, events: list[Any]) -> None:
        """Start a bar gesture from the previous gesture's end value.

        A press can land while the UIA queue is backed up, so no read of the bar
        exists at that time. When the immediately preceding step was a gesture
        on the same axis, nothing else moved the bar, so its end value is this
        step's start value.
        """
        ordered = sorted(
            (ev for ev in events if isinstance(getattr(ev, "index", None), int)),
            key=lambda ev: int(ev.index),
        )
        prev_after: dict[str, float] = {}
        prev_source: str | None = None
        prev_kind: str | None = None
        for event in ordered:
            path = event_json_path(run_dir, int(event.index))
            raw = read_json(path, None)
            debug = raw.get("window_snapshot_debug") if isinstance(raw, dict) else None
            if not isinstance(debug, dict):
                prev_after, prev_source, prev_kind = {}, None, None
                continue
            debug = hydrate_window_snapshot_debug(run_dir, int(event.index), debug) or debug
            before = debug.get("signals_before")
            before = before if isinstance(before, dict) else {}
            after = debug.get("signals_after")
            after = after if isinstance(after, dict) else {}
            before_axes = _normalize_scroll_axes(before.get("scroll"))
            after_axes = _normalize_scroll_axes(after.get("scroll"))
            if (
                _needs_scroll_reread(event)
                and after_axes
                and prev_kind in {"drag", "click", "hold"}
                and not any(axis in before_axes for axis in after_axes)
            ):
                chained = {
                    axis: prev_after[axis] for axis in after_axes if axis in prev_after
                }
                if chained:
                    merged = _merge_scroll_into_signals(
                        _without_scroll_fields(before),
                        chained,
                        scroll_source=prev_source,
                    )
                    with self._event_json_lock():
                        raw = read_json(path, None)
                        if isinstance(raw, dict) and isinstance(
                            raw.get("window_snapshot_debug"), dict
                        ):
                            raw["window_snapshot_debug"] = {
                                **debug,
                                "signals_before": merged,
                            }
                            write_event_json(run_dir, raw)
            prev_after = after_axes
            prev_source = (
                after.get("scroll_source")
                if isinstance(after.get("scroll_source"), str)
                else None
            )
            prev_kind = event.kind if _needs_scroll_reread(event) else None

    def _seal_last_event_after_on_stop(self) -> None:
        """Replace the last event's 0.25s after-cache with a stop-time snapshot.

        Mid-script steps get a later after from the next gesture's before-cache.
        The final gesture has no next press, so closes that finish after 0.25s
        would otherwise leave ``windows_after`` still listing the dialog and
        ``window_verify`` empty. Sample before the hub restores.

        For drag/scroll, also re-read UIA ScrollPercent at the press pin so
        stop's fast FG/windows seal does not drop the scrollbar after-sample.
        For clicks, re-read combo ValuePattern at the press pin the same way.
        """
        with self._lock:
            owner = self._after_owner_index
            run_dir = self._run_dir
            events = list(self._events)
        if owner is None and run_dir is not None and events:
            # A press after the last gesture (the Stop click) already sealed its
            # after-cache from reads that had completed, with no UIA call on the
            # press path. If none had, the scroll end value is still missing.
            self._fill_missing_last_scroll_after(run_dir, events[-1])
        if owner is None or run_dir is None:
            return
        windows: tuple[WindowInfo, ...] | None = None
        signals: dict[str, Any] | None = None
        try:
            windows = tuple(snapshot_top_level_windows())
        except Exception:
            windows = None
        try:
            signals = capture_fast_signals()
        except Exception:
            signals = None
        owner_event = next((ev for ev in events if ev.index == owner), None)
        if owner_event is not None and _needs_scroll_reread(owner_event):
            # Stop's fast sample has no scroll. Reread the dragged bar (press,
            # then release, then the bar center). Do not keep another axis.
            signals = _replace_scroll_from_reread(
                _without_scroll_fields(signals),
                owner_event,
            )
        click_pin = (
            _click_pin_xy_for_event(owner_event) if owner_event is not None else None
        )
        if click_pin is not None:
            try:
                combo_sample = read_combo_sample(cursor_xy=click_pin)
            except Exception:
                combo_sample = {}
            signals = _merge_combo_into_signals(signals, combo_sample)
        signals = strip_combo_if_combolbox(signals) if isinstance(signals, dict) else signals
        if isinstance(signals, dict):
            note_committed_combo_from_signals(signals)
        if not windows and not signals:
            return
        seal = (
            windows if windows else None,
            dict(signals) if signals else None,
        )
        with self._lock:
            if self._after_owner_index != owner:
                return
            self._after_owner_index = None
            self._after_seals[owner] = seal
        with self._event_json_lock():
            if self._patch_sealed_after_cache(run_dir, owner, seal):
                with self._lock:
                    if self._after_seals.get(owner) == seal:
                        self._after_seals.pop(owner, None)

    def _seal_open_after_cache(
        self,
        windows: tuple[WindowInfo, ...] | None,
        signals: dict[str, Any] | None,
    ) -> None:
        """Write this gesture's before-cache as the previous event's after-cache."""
        if not windows and not signals:
            return
        with self._lock:
            owner = self._after_owner_index
            events = list(self._events)
        seal_signals = dict(signals) if signals else None
        if owner is not None:
            owner_event = next((ev for ev in events if ev.index == owner), None)
            if owner_event is not None and _needs_scroll_reread(owner_event):
                # The settle cache may already be the next bar under the
                # pointer. Drop that scroll and take this drag's bar from reads
                # that already completed. No UIA call here: this runs on the
                # press path, and a timed-out call would stall the next press.
                seal_signals = _replace_scroll_from_reread(
                    _without_scroll_fields(seal_signals),
                    owner_event,
                    allow_uia=False,
                )
            elif owner_event is not None and owner_event.kind in CLICK_KINDS:
                # The next gesture's scroll was read under the next pointer, so
                # it can be another window's bar (a dialog the click opened).
                # Keep this click's own settled scroll instead.
                seal_signals = _without_scroll_fields(seal_signals)
            click_pin = (
                _click_pin_xy_for_event(owner_event)
                if owner_event is not None
                else None
            )
            if click_pin is not None:
                try:
                    combo_sample = read_combo_sample(cursor_xy=click_pin)
                except Exception:
                    combo_sample = {}
                seal_signals = _merge_combo_into_signals(seal_signals, combo_sample)
            state_pin = _press_pin_xy_for_control_state(owner_event)
            if state_pin is not None:
                seal_signals = _control_state_at_press_pin(seal_signals, state_pin)
            # Next-before under an open ComboLBox must not poison prior after.
            seal_signals = (
                strip_combo_if_combolbox(seal_signals)
                if isinstance(seal_signals, dict)
                else seal_signals
            )
            if isinstance(seal_signals, dict):
                note_committed_combo_from_signals(seal_signals)
        if not windows and not seal_signals:
            return
        seal = (
            tuple(windows) if windows else None,
            dict(seal_signals) if seal_signals else None,
        )
        with self._lock:
            if self._after_owner_index != owner or owner is None:
                return
            self._after_owner_index = None
            self._after_seals[owner] = seal
            run_dir = self._run_dir
        if run_dir is None:
            return
        # The hook must not rewrite event JSON. A window step that has not
        # finished applies the seal itself; this thread patches one that has.
        thread = threading.Thread(
            target=self._apply_stored_after_seal,
            args=(run_dir, owner),
            name=f"window-after-seal-{owner}",
            daemon=True,
        )
        thread.start()
        with self._lock:
            self._window_step_threads.append(thread)

    def _apply_stored_after_seal(self, run_dir: Path, event_index: int) -> None:
        """Patch an after-cache that the window step already wrote."""
        with self._event_json_lock():
            with self._lock:
                seal = self._after_seals.get(event_index)
            if seal is None:
                return
            if not self._patch_sealed_after_cache(run_dir, event_index, seal):
                return
            with self._lock:
                if self._after_seals.get(event_index) == seal:
                    self._after_seals.pop(event_index, None)

    def _patch_sealed_after_cache(
        self,
        run_dir: Path,
        event_index: int,
        seal: tuple[tuple[WindowInfo, ...] | None, dict[str, Any] | None],
    ) -> bool:
        """Patch a finished window debug. Caller holds the event JSON lock."""
        path = event_json_path(run_dir, event_index)
        raw = read_json(path, None)
        if not isinstance(raw, dict):
            return False
        debug = raw.get("window_snapshot_debug")
        if not isinstance(debug, dict):
            return False
        # Sidecar peels leave signals_* as paths; hydrate so point_window survives.
        hydrated = hydrate_window_snapshot_debug(run_dir, event_index, debug)
        if isinstance(hydrated, dict):
            debug = hydrated
        _apply_next_before_to_debug(debug, seal[0], seal[1])
        raw["window_snapshot_debug"] = debug
        write_event_json(run_dir, raw)
        with self._lock:
            events = self._events
            for index, event in enumerate(events):
                if event.index == event_index:
                    events[index] = RecordedEvent.from_dict(raw)
                    break
        return True

    def _start_windows_before(self) -> tuple[WindowInfo, ...] | None:
        """Window list from the recording-start scan, if that scan has finished."""
        with self._lock:
            cached = self._start_windows
        if not cached:
            return None
        return cached

    def _start_signals_before(self) -> dict[str, Any] | None:
        with self._lock:
            cached = self._start_signals
        if not cached:
            return None
        return dict(cached)
