"""The deferred-work loop, screenshots, and the before-shot loop."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import mss
import pyautogui

from src.eye.capture import capture_all_screens_to_file, resolve_monitor_index
from src.recorder.capture._constants import (
    _BEFORE_SHOT_INTERVAL_S,
    _QUEUE_SENTINEL,
    _DRAIN_MARKER,
)
from src.recorder.capture.records import (
    _PendingPreTypeShot,
    _RawBeforeShot,
    _DeferredCaptureJob,
    _QueuedEvent,
)
from src.recorder.capture.screenshots import (
    _monitor_at_point,
    _capture_screenshot_at_point,
)


class DeferredWorkMixin:
    """The deferred-work loop, screenshots, and the before-shot loop."""


    def _worker_loop(self) -> None:
        while True:
            item = self._event_queue.get()
            if item is _QUEUE_SENTINEL:
                return
            if isinstance(item, tuple) and len(item) == 2 and item[0] is _DRAIN_MARKER:
                done = item[1]
                if isinstance(done, threading.Event):
                    done.set()
                continue
            if isinstance(item, _DeferredCaptureJob):
                self._process_deferred_capture_job(item)
            elif isinstance(item, _QueuedEvent):
                self._persist_queued_event(item)

    def wait_for_deferred_work(self, timeout: float = 2.0) -> None:
        """Block until previously enqueued capture jobs/events are processed.

        Used by tests; production stop path drains via the worker sentinel.
        """
        done = threading.Event()
        self._event_queue.put((_DRAIN_MARKER, done))
        if not done.wait(timeout):
            raise TimeoutError(f"deferred capture work did not finish within {timeout:.1f}s")

    def _process_deferred_capture_job(self, job: _DeferredCaptureJob) -> None:
        if job.action == "begin_text_input":
            self._worker_begin_text_input(job)
        elif job.action == "flush_text_input":
            self._worker_flush_text_input(job)
        elif job.action == "flush_ime_commit_text":
            self._flush_ime_commit_with_sealed_sample()
        elif job.action == "keyboard_event":
            self._worker_keyboard_event(job)
        elif job.action == "settle_pre_key":
            self._refresh_pending_pre_key()
        elif job.action == "pending_left_press":
            self._worker_pending_left_press(job)
        elif job.action == "pending_right_press":
            self._worker_pending_right_press(job)
        elif job.action == "pending_drag_end":
            self._worker_pending_drag_end(job)
        elif job.action == "emit_left_gesture":
            self._worker_emit_left_gesture(job)
        elif job.action == "emit_right_gesture":
            self._worker_emit_right_gesture(job)
        elif job.action == "mouse_pointer_event":
            self._worker_mouse_pointer_event(job)
        elif job.action == "seed_settle_windows":
            try:
                self._refresh_last_settle_windows()
                with self._lock:
                    self._start_windows = self._last_settle_windows
                    self._start_signals = (
                        dict(self._last_settle_signals) if self._last_settle_signals else None
                    )
            finally:
                self._settle_windows_ready.set()
                done = (job.meta or {}).get("done")
                if isinstance(done, threading.Event):
                    done.set()
        elif job.action == "read_clipboard_paste":
            self._worker_read_clipboard_paste(job)
        elif job.action == "idle_efp":
            self._worker_idle_efp(job)
        elif job.action == "append_record_log":
            meta = job.meta if isinstance(job.meta, dict) else {}
            text = meta.get("text")
            with self._lock:
                run_dir = self._run_dir
            if run_dir is not None and isinstance(text, str) and text:
                try:
                    self._log(run_dir, text)
                except Exception:
                    pass
        elif job.action == "restart_keyboard_listener":
            meta = job.meta if isinstance(job.meta, dict) else {}
            reason = str(meta.get("reason") or "")
            self._restart_keyboard_listener(reason=reason)
        # Window settle and UI Automation run on a per-step thread started
        # after the event is saved.

    def _event_json_lock(self) -> threading.Lock:
        """Lock for event JSON. Sessions built without ``__init__`` get one on first use."""
        lock = getattr(self, "_event_file_lock", None)
        if lock is not None:
            return lock
        lock = threading.Lock()
        self._event_file_lock = lock
        return lock


    def _pointer_cursor_for_capture(self) -> tuple[int, int] | None:
        with self._lock:
            cursor = self._last_pointer_cursor_xy
        if cursor is not None:
            return cursor
        try:
            pos = pyautogui.position()
            return (int(pos.x), int(pos.y))
        except Exception:
            return None

    def _grab_screenshot(
        self,
        cursor: tuple[int, int] | None,
        dest: Path,
        *,
        monitor_index: int | None = None,
    ) -> tuple[int, tuple[int, int]]:
        """Capture one frame for before-shot or settle (separate mss contexts)."""
        if monitor_index is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with mss.mss() as sct:
                mon_idx = resolve_monitor_index(sct, int(monitor_index))
                monitor = sct.monitors[mon_idx]
                shot = sct.grab(monitor)
                from PIL import Image

                img = Image.frombytes("RGB", shot.size, shot.rgb)
                img.save(dest, format="JPEG")
                return int(mon_idx), (int(monitor["left"]), int(monitor["top"]))
        if cursor is not None:
            _, mon_idx, mon_offset = _capture_screenshot_at_point(
                int(cursor[0]), int(cursor[1]), dest
            )
            return int(mon_idx), (int(mon_offset[0]), int(mon_offset[1]))
        capture_all_screens_to_file(dest)
        return 0, (0, 0)

    def _start_before_shot_loop(self) -> None:
        """Grab fresh per-monitor raw frames for the whole recording.

        Round-robins each physical monitor into in-memory RGB. Mouse-down pins
        that monitor's latest finished frame; the worker JPEG-encodes on adopt.
        Continuously refreshes so the next action can pin a recent frame.
        """
        self._before_shot_stop.clear()
        thread = threading.Thread(
            target=self._before_shot_loop,
            name="screen-recorder-before-shot",
            daemon=True,
        )
        with self._lock:
            self._before_shot_thread = thread
            run_dir = self._run_dir
        thread.start()
        if run_dir is not None:
            self._log(run_dir, "before-shot loop start")

    def _stop_before_shot_loop(self) -> None:
        stop = getattr(self, "_before_shot_stop", None)
        if stop is not None:
            stop.set()
        with self._lock:
            thread = getattr(self, "_before_shot_thread", None)
            self._before_shot_thread = None
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)

    def _before_shot_monitor_targets(
        self,
    ) -> tuple[tuple[int, int, int, int, int], ...]:
        """Physical monitors to round-robin (mss index 1..N)."""
        with self._lock:
            monitors = self._pre_click_monitors
        if monitors:
            return monitors
        self._refresh_pre_click_monitors()
        with self._lock:
            return self._pre_click_monitors

    def _next_before_shot_monitor(
        self,
        monitors: tuple[tuple[int, int, int, int, int], ...],
    ) -> int | None:
        if not monitors:
            return None
        with self._lock:
            rr = self._before_shot_rr_index % len(monitors)
            self._before_shot_rr_index = rr + 1
        return int(monitors[rr][0])

    def _before_shot_loop(self) -> None:
        try:
            with mss.mss() as sct:
                while not self._before_shot_stop.is_set():
                    self._capture_and_publish_before_shot(sct)
                    if self._before_shot_stop.is_set():
                        return
                    if self._before_shot_stop.wait(_BEFORE_SHOT_INTERVAL_S):
                        return
        except Exception as exc:
            with self._lock:
                run_dir = self._run_dir
            if run_dir is not None:
                self._log(run_dir, f"before-shot loop failed: {exc}")

    def _grab_raw_before_shot(
        self,
        sct: Any,
        monitor_index: int,
    ) -> _RawBeforeShot:
        """Grab one monitor into an in-memory RGB frame (no JPEG)."""
        mon_idx = resolve_monitor_index(sct, int(monitor_index))
        monitor = sct.monitors[mon_idx]
        shot = sct.grab(monitor)
        return _RawBeforeShot(
            frame_id=self._alloc_before_shot_frame_id(),
            rgb=bytes(shot.rgb),
            size=(int(shot.width), int(shot.height)),
            monitor_index=int(mon_idx),
            monitor_offset=(int(monitor["left"]), int(monitor["top"])),
        )

    def _capture_and_publish_before_shot(self, sct: Any | None = None) -> bool:
        """Grab the next round-robin monitor into the in-memory before-shot slot."""
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None or self._before_shot_stop.is_set():
            return False
        monitors = self._before_shot_monitor_targets()
        mon_target = self._next_before_shot_monitor(monitors)
        try:
            if mon_target is None:
                cursor = self._pointer_cursor_for_capture()
                if cursor is None:
                    return False
                mon_target = self._monitor_index_for_point(int(cursor[0]), int(cursor[1]))
                if mon_target is None:
                    try:
                        mon_target, _, _, _, _ = _monitor_at_point(
                            int(cursor[0]), int(cursor[1])
                        )
                    except Exception:
                        return False
            if sct is None:
                with mss.mss() as owned:
                    frame = self._grab_raw_before_shot(owned, int(mon_target))
            else:
                frame = self._grab_raw_before_shot(sct, int(mon_target))
        except Exception as exc:
            self._log(run_dir, f"before-shot capture failed: {exc}")
            return False
        if self._before_shot_stop.is_set():
            return False
        return self._install_raw_before_shot(frame)

    def _discard_pending_pre_type_file(
        self,
        pending: _PendingPreTypeShot | None,
    ) -> None:
        if pending is None:
            return
        path = Path(pending.path)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass
