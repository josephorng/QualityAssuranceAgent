"""Pending press captures, the pre-click pump, and monitor lookups."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import mss

from src.recorder.window_snapshot import (
    WindowInfo,
)
from src.recorder.capture._constants import (
    _PRE_CLICK_CONTEXT_INTERVAL_S,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
)
from src.recorder.capture.screenshots import (
    _discard_pending_drag_end_capture_files,
    _monitor_at_point,
)
from src.recorder.capture.scroll_signals import (
    _merge_idle_efp_scroll_into_signals,
)


class PressCaptureMixin:
    """Pending press captures, the pre-click pump, and monitor lookups."""


    def _discard_press_capture_entry(
        self,
        entry: tuple[
            tuple[str, int, tuple[int, int]] | None,
            tuple[WindowInfo, ...] | None,
        ]
        | None,
    ) -> None:
        if entry is None:
            return
        shot = entry[0]
        if shot is None:
            return
        path = Path(shot[0])
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def _discard_drag_end_capture_entry(
        self,
        captures: dict[int, tuple[str, int, tuple[int, int]]] | None,
    ) -> None:
        _discard_pending_drag_end_capture_files(captures)

    def _capture_pending_left_press(
        self,
        run_dir: Path,
        x: int,
        y: int,
        *,
        text_event_index: int | None = None,
        text_meta: dict[str, Any] | None = None,
    ) -> None:
        """Reuse the settle-loop window cache; defer only the before-shot off the hook.

        ``windows_before`` is the last settle snapshot (seeded at recording start),
        so title-bar close still diffs against the pre-click window list without
        enumerating windows inside ``WH_MOUSE_LL``.
        """
        settle_frame, settle_latch_note = self._latch_settle_frame(x, y)
        _ = run_dir
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        # Seal the previous event's after from settle cache before latching this
        # press's idle-EFP scroll onto signals_before.
        self._seal_open_after_cache(windows_before, signals_before)
        click_window = self._click_window_payload_at(x, y)
        with self._lock:
            self._left_press_seq += 1
            seq = self._left_press_seq
            self._left_press_walls.append(time.time())
            self._pending_screenshot = None
            self._pending_windows_before = windows_before or None
            self._pending_click_window = click_window
            self._left_press_captures[seq] = (None, windows_before or None)
            self._left_press_click_windows[seq] = click_window
            self._left_press_uia[seq] = None
            # Hook-safe memcpy of already-probed idle EFP (no live UIA here).
            idle = self._idle_efp_payload_near_press_locked(x, y)
            self._left_press_efp_idle[seq] = idle
            self._last_press_list_item_name = (
                str(idle.get("name") or "").strip() or None
                if isinstance(idle, dict)
                and str(idle.get("control_type") or "").strip().casefold() == "list_item"
                else None
            )
            # True drag-before scroll comes from idle LED probe, not post-release
            # pin re-read. Latch after sealing the prior after-cache.
            signals_before = _merge_idle_efp_scroll_into_signals(signals_before, idle)
            self._pending_signals_before = signals_before
            self._left_press_signals[seq] = signals_before
        self._enqueue(
            _DeferredCaptureJob(
                action="pending_left_press",
                cursor_xy=(x, y),
                press_seq=seq,
                action_monotonic=time.monotonic(),
                text_event_index=text_event_index,
                flush_meta=text_meta,
                settle_frame=settle_frame,
                settle_latch_note=settle_latch_note,
            )
        )
        # Other monitors, captured now so a later cross-monitor drop is pre-drag.
        self._capture_pending_drag_end_screens()

    def _capture_pending_right_press(self, run_dir: Path, x: int, y: int) -> None:
        """Reuse the settle-loop window cache; defer only the right-press before-shot."""
        settle_frame, settle_latch_note = self._latch_settle_frame(x, y)
        _ = run_dir
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        self._seal_open_after_cache(windows_before, signals_before)
        click_window = self._click_window_payload_at(x, y)
        with self._lock:
            self._right_press_seq += 1
            seq = self._right_press_seq
            self._pending_right_screenshot = None
            self._pending_right_windows_before = windows_before or None
            self._pending_right_signals_before = signals_before
            self._pending_right_click_window = click_window
            self._right_press_captures[seq] = (None, windows_before or None)
            self._right_press_signals[seq] = signals_before
            self._right_press_click_windows[seq] = click_window
            self._right_press_uia[seq] = None
            self._right_press_efp_idle[seq] = self._idle_efp_payload_near_press_locked(
                x, y
            )
        self._enqueue(
            _DeferredCaptureJob(
                action="pending_right_press",
                cursor_xy=(x, y),
                press_seq=seq,
                settle_frame=settle_frame,
                settle_latch_note=settle_latch_note,
            )
        )

    def _start_pre_click_pump(self) -> None:
        """Refresh windows and UI Automation off the mouse hook."""
        self._stop_pre_click_pump()
        self._pre_click_stop.clear()
        context = threading.Thread(
            target=self._pre_click_context_loop,
            name="screen-recorder-preclick-context",
            daemon=True,
        )
        with self._lock:
            self._pre_click_context_thread = context
        self._refresh_pre_click_monitors()
        context.start()

    def _stop_pre_click_pump(self, *, invalidate_context: bool = False) -> None:
        self._pre_click_stop.set()
        with self._lock:
            if invalidate_context:
                self._context_epoch += 1
            context = self._pre_click_context_thread
            self._pre_click_context_thread = None
        if (
            context is not None
            and context.is_alive()
            and context is not threading.current_thread()
        ):
            context.join(timeout=1.0)

    def _pre_click_context_loop(self) -> None:
        """Refresh the window list and UI Automation until stop.

        Never runs on the hook or the grab thread. Waits for the recording-start
        scan so a second EnumWindows cannot replace that list before an early
        click records it.
        """
        me = threading.current_thread()
        while not self._pre_click_stop.is_set():
            if not self._settle_windows_ready.is_set():
                if self._pre_click_stop.wait(0.02):
                    return
                continue
            with self._lock:
                if self._pre_click_context_thread is not me:
                    return
                run_dir = self._run_dir
                accepting = self._accepting_input
            if run_dir is None or not accepting:
                if self._pre_click_stop.wait(_PRE_CLICK_CONTEXT_INTERVAL_S):
                    return
                continue
            self._refresh_last_settle_windows()
            self._refresh_slow_verify_signals()
            self._refresh_pre_click_monitors()
            if self._pre_click_stop.wait(_PRE_CLICK_CONTEXT_INTERVAL_S):
                return

    def _refresh_pre_click_monitors(self) -> None:
        """Cache monitor rectangles so a click can match a frame without grabbing."""
        try:
            with mss.mss() as sct:
                monitors = tuple(
                    (
                        idx,
                        int(sct.monitors[idx]["left"]),
                        int(sct.monitors[idx]["top"]),
                        int(sct.monitors[idx]["width"]),
                        int(sct.monitors[idx]["height"]),
                    )
                    for idx in range(1, len(sct.monitors))
                )
        except Exception:
            return
        with self._lock:
            self._pre_click_monitors = monitors

    def _monitor_index_for_point(self, x: int, y: int) -> int | None:
        with self._lock:
            monitors = self._pre_click_monitors
        for index, left, top, width, height in monitors:
            if left <= int(x) < left + width and top <= int(y) < top + height:
                return int(index)
        try:
            return int(_monitor_at_point(x, y)[0])
        except Exception:
            return None

    def _monitor_fields_at_point(
        self,
        x: int,
        y: int,
    ) -> tuple[int | None, tuple[int, int] | None]:
        """Return ``(monitor_index, (left, top))`` for a global point."""
        with self._lock:
            monitors = self._pre_click_monitors
        for index, left, top, width, height in monitors:
            if left <= int(x) < left + width and top <= int(y) < top + height:
                return int(index), (int(left), int(top))
        try:
            mon_idx, left, top, _, _ = _monitor_at_point(x, y)
            return int(mon_idx), (int(left), int(top))
        except Exception:
            return None, None
