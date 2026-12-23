"""Start, stop, and finalize a recording session."""

from __future__ import annotations

import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

from pynput import keyboard, mouse

from src.common.io_utils import read_json, write_json
from src.common.run_state import unique_run_folder_name
from src.recorder.models import (
    SessionManifest,
    next_recording_event_index,
    recording_event_paths,
    utc_now_iso,
)
from src.recorder.capture._constants import (
    _DRAG_THRESHOLD_PX,
    _HOLD_THRESHOLD_S,
    _QUEUE_SENTINEL,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
    IgnoreRectProvider,
)
from src.recorder.capture.screenshots import (
    _discard_pending_drag_end_capture_files,
    capture_final_after_screenshot,
)
from src.recorder.capture.listeners import (
    _build_input_listener_error,
    _wait_for_input_listeners,
)


class LifecycleMixin:
    """Start, stop, and finalize a recording session."""


    def start(
        self,
        *,
        ignore_rect: tuple[int, int, int, int] | None = None,
        ignore_rect_provider: IgnoreRectProvider | None = None,
        existing_run_dir: Path | None = None,
    ) -> Path:
        if ignore_rect_provider is not None:
            provider = ignore_rect_provider
        elif ignore_rect is not None:
            provider = lambda rect=ignore_rect: rect
        else:
            provider = lambda: None

        with self._lock:
            if self._accepting_input:
                raise RuntimeError("Recording is already active")
            if existing_run_dir is not None:
                run_dir = Path(existing_run_dir)
                if not run_dir.is_dir():
                    raise RuntimeError(f"Recording folder not found: {run_dir}")
                run_id = run_dir.name
                (run_dir / "events").mkdir(exist_ok=True)
                (run_dir / "screenshots").mkdir(exist_ok=True)
                (run_dir / "yolo_ocr").mkdir(exist_ok=True)
                next_index = next_recording_event_index(run_dir)
                session = read_json(run_dir / "session.json", {})
                started_at = utc_now_iso()
                if isinstance(session, dict):
                    raw_started = session.get("started_at_utc")
                    if isinstance(raw_started, str) and raw_started.strip():
                        started_at = raw_started.strip()
                    raw_run_id = session.get("run_id")
                    if isinstance(raw_run_id, str) and raw_run_id.strip():
                        run_id = raw_run_id.strip()
                created_run_dir = False
            else:
                run_id = unique_run_folder_name("recording")
                run_dir = self._runs_root / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "events").mkdir(exist_ok=True)
                (run_dir / "screenshots").mkdir(exist_ok=True)
                (run_dir / "yolo_ocr").mkdir(exist_ok=True)
                next_index = 1
                started_at = utc_now_iso()
                created_run_dir = True
            self._run_dir = run_dir
            self._run_id = run_id
            self._events = []
            self._next_index = next_index
            self._started_at = started_at
            self._created_run_dir = created_run_dir
            self._ignore_rect_provider = provider
            self._accepting_input = False
            self._pressed_modifiers = set()
            self._hardware_key_presses.clear()
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._pending_click_event_index = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            self._pending_screenshot = None
            self._pending_drag_end_captures = None
            self._pending_windows_before = None
            self._pending_click_window = None
            self._left_press_seq = 0
            self._right_press_seq = 0
            self._left_press_captures = {}
            self._right_press_captures = {}
            self._left_press_click_windows = {}
            self._right_press_click_windows = {}
            self._left_press_uia = {}
            self._right_press_uia = {}
            self._left_press_efp = {}
            self._right_press_efp = {}
            self._left_press_efp_idle = {}
            self._right_press_efp_idle = {}
            self._uia_notify_wait = {}
            self._drag_end_captures = {}
            self._pending_right_coords = None
            self._pending_right_down_at = None
            self._pending_right_timestamp_utc = None
            self._pending_right_modifiers = None
            self._pending_right_screenshot = None
            self._pending_right_windows_before = None
            self._pending_right_click_window = None
            self._pending_text_chars = []
            self._pending_text_caret = 0
            self._pending_text_meta = None
            self._pending_ime_saw_chinese = None
            self._pending_ime_lang_id = None
            self._last_ime_chinese = None
            self._last_ime_lang_id = None
            self._paste_seq = 0
            self._pending_pre_type_screenshot = None
            self._pending_pre_key_screenshot = None
            self._cancel_pre_key_settle_timer_locked()
            self._cancel_ime_commit_timer_locked()
            self._before_shot_stop.clear()
            self._before_shot_thread = None
            self._window_step_threads = []
            self._pending_text_notify = set()
            self._last_settle_frames = {}
            self._last_settle_frame = None
            self._before_shot_rr_index = 0
            self._settle_pins = {}
            self._before_shot_frame_id = 0
            self._last_settle_windows = None
            self._last_settle_signals = None
            self._start_windows = None
            self._start_signals = None
            self._settle_windows_ready.clear()
            self._slow_signal_mono = 0.0
            self._left_press_signals = {}
            self._left_press_walls = []
            self._left_release_walls = []
            self._right_press_signals = {}
            self._pending_signals_before = None
            self._pending_right_signals_before = None
            self._pre_click_monitors = ()
            self._last_pointer_cursor_xy = None
            self._uia_status_state = "red"
            self._uia_status_after_index = None
            self._uia_status_efp_name = ""
            self._uia_status_efp_value = ""
            self._uia_status_efp_control_type = ""
            self._uia_status_efp_scroll = ""
            self._uia_status_efp_pending = False
            self._uia_status_efp_parent = ""
            self._uia_bg_active = {}
            self._idle_efp_generation = 0
            self._idle_efp_cursor_xy = None
            self._idle_efp_probed_name = ""
            self._idle_efp_probed_value = ""
            self._idle_efp_probed_control_type = ""
            self._idle_efp_payload = None
            idle_timer = self._idle_efp_timer
            self._idle_efp_timer = None
            pending = self._pending_click_timer
            self._pending_click_timer = None
            self._event_queue = queue.Queue()

        if idle_timer is not None:
            idle_timer.cancel()
        if pending is not None:
            pending.cancel()

        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="screen-recorder-worker",
            daemon=True,
        )
        self._worker_thread.start()
        self._emit_uia_status(state="red", bg_clear=True)

        # Snapshot stays the first worker job. Hooks do not wait for it.
        self._enqueue(_DeferredCaptureJob(action="seed_settle_windows"))
        with self._lock:
            self._accepting_input = True

        self._start_pre_click_pump()
        self._start_before_shot_loop()

        self._mouse_listener = mouse.Listener(
            on_click=self._on_mouse_click,
            on_scroll=self._on_mouse_scroll,
            on_move=self._on_mouse_move,
        )
        self._keyboard_listener = keyboard.Listener(
            on_press=self._on_key_press,
            on_release=self._on_key_release,
            win32_event_filter=self._on_win32_key_filter,
        )
        self._mouse_listener.start()
        self._keyboard_listener.start()

        listener_issues = _wait_for_input_listeners(
            self._mouse_listener,
            self._keyboard_listener,
        )
        if listener_issues:
            error_message = _build_input_listener_error(listener_issues)
            self.stop()
            raise RuntimeError(error_message)

        self._log(
            run_dir,
            "recording continued" if existing_run_dir is not None else "recording started",
        )
        return run_dir

    def begin_stop(self) -> Path | None:
        """Stop capturing input and return promptly; call ``finalize_stop`` to finish."""
        listeners: list[mouse.Listener | keyboard.Listener] = []
        with self._lock:
            if self._finalizing:
                return self._run_dir
            if not self._accepting_input and self._run_dir is None:
                return None
            self._accepting_input = False
            self._finalizing = True
            self._on_escape_cancel = None
            if self._mouse_listener is not None:
                listeners.append(self._mouse_listener)
                self._mouse_listener = None
            if self._keyboard_listener is not None:
                listeners.append(self._keyboard_listener)
                self._keyboard_listener = None
            run_dir = self._run_dir
            pending = self._pending_click_timer
            pending_coords = self._pending_click_coords
            pending_down_at = self._pending_click_down_at
            left_press_dragging = self._left_press_dragging
            last_move_xy = self._last_move_xy
            pending_right_coords = self._pending_right_coords
            pending_right_down_at = self._pending_right_down_at
            if pending_coords is not None:
                press_windows = self._pending_windows_before
                press_signals = self._pending_signals_before
            else:
                press_windows = self._pending_right_windows_before
                press_signals = self._pending_right_signals_before
            self._pending_click_timer = None
            self._cancel_idle_efp_timer_locked()
            self._bump_idle_efp_generation_locked()

        self._stop_pre_click_pump(invalidate_context=True)
        self._stop_before_shot_loop()

        # A pending click/drag/right-click is flushed next and has already been
        # delivered. Seal the text after-sample from that press copy so a cache
        # refresh cannot give the typing step a different foreground.
        following_gesture = pending_coords is not None or pending_right_coords is not None
        # Drop a pending Chinese-IME Enter delay; stop must not leave text hanging.
        self._cancel_ime_commit_timer()
        stop_signals = press_signals if following_gesture else self._cached_signals_before()
        self._recover_missed_text_before_flush(stop_signals)
        self._flush_pending_text_input(
            seal_after_to_cache=following_gesture,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=following_gesture,
        )
        if pending is not None:
            pending.cancel()
        if left_press_dragging and pending_coords is not None and last_move_xy is not None:
            sx, sy, button = pending_coords
            ex, ey = last_move_xy
            if abs(sx - ex) > _DRAG_THRESHOLD_PX or abs(sy - ey) > _DRAG_THRESHOLD_PX:
                self._flush_pending_drag(sx, sy, ex, ey, button)
            else:
                hold_duration = (
                    time.monotonic() - pending_down_at if pending_down_at is not None else 0.0
                )
                if hold_duration >= _HOLD_THRESHOLD_S:
                    self._flush_pending_hold(
                        sx, sy, button, hold_duration, release_xy=(ex, ey)
                    )
                else:
                    self._flush_pending_click(sx, sy, button)
        elif pending_coords is not None:
            x, y, button = pending_coords
            hold_duration = (
                time.monotonic() - pending_down_at if pending_down_at is not None else 0.0
            )
            if hold_duration >= _HOLD_THRESHOLD_S:
                self._flush_pending_hold(x, y, button, hold_duration)
            else:
                self._flush_pending_click(x, y, button)

        if pending_right_coords is not None:
            rx, ry = pending_right_coords
            right_hold = (
                time.monotonic() - pending_right_down_at
                if pending_right_down_at is not None
                else 0.0
            )
            if right_hold >= _HOLD_THRESHOLD_S:
                self._flush_pending_right(rx, ry, kind="hold", duration_seconds=right_hold)
            else:
                self._flush_pending_right(rx, ry, kind="right_click")

        with self._lock:
            leftover_drag_end = self._pending_drag_end_captures
            self._pending_drag_end_captures = None
            stale_right, pending_right_shot = self._clear_pending_right_gesture_locked(
                discard_capture=True,
            )
            self._pending_screenshot = None
            self._pending_windows_before = None
            self._pending_signals_before = None
            self._pending_click_window = None
            self._pending_click_event_index = None
            leftover_pre_type = self._pending_pre_type_screenshot
            self._pending_pre_type_screenshot = None
            leftover_pre_key = self._pending_pre_key_screenshot
            self._pending_pre_key_screenshot = None
            self._cancel_pre_key_settle_timer_locked()
            self._cancel_ime_commit_timer_locked()
        _discard_pending_drag_end_capture_files(leftover_drag_end)
        self._discard_press_capture_entry(stale_right)
        if pending_right_shot is not None:
            right_pending = Path(pending_right_shot[0])
            if right_pending.is_file():
                try:
                    right_pending.unlink()
                except OSError:
                    pass
        if leftover_pre_type is not None:
            pending_pre = Path(leftover_pre_type.path)
            if pending_pre.is_file():
                try:
                    pending_pre.unlink()
                except OSError:
                    pass
        if leftover_pre_key is not None:
            pending_key = Path(leftover_pre_key.path)
            if pending_key.is_file():
                try:
                    pending_key.unlink()
                except OSError:
                    pass

        for listener in listeners:
            try:
                listener.stop()
            except Exception:
                pass

        # Keep the settle probe running through finalize so the last action can
        # match samples against ``final_after`` (do not cancel here).
        self._event_queue.put(_QUEUE_SENTINEL)
        return run_dir

    def finalize_stop(
        self,
        *,
        on_after_screenshot: Callable[[], None] | None = None,
    ) -> Path | None:
        """Wait for queued events, capture final screenshot, and write session artifacts.

        ``on_after_screenshot`` runs on this thread immediately after the final-after
        frame is captured (or capture fails), before slower session HTML / cleanup work.
        """
        with self._lock:
            if not self._finalizing:
                return self._run_dir
            run_dir = self._run_dir
            run_id = self._run_id
            started_at = self._started_at
            created_run_dir = self._created_run_dir
            worker = self._worker_thread

        if worker is not None and worker.is_alive():
            worker.join(timeout=15)
        self._join_window_step_threads()
        self._flush_pending_text_notifies()
        # Last gesture has no next before-seal; replace its 0.25s after with a
        # live EnumWindows sample before the hub restores.
        self._seal_last_event_after_on_stop()

        with self._lock:
            events = list(self._events)
        if run_dir is not None and events:
            self._chain_missing_scroll_before(run_dir, events)

        if run_dir is None or run_id is None or started_at is None:
            with self._lock:
                self._finalizing = False
            if on_after_screenshot is not None:
                try:
                    on_after_screenshot()
                except Exception:
                    pass
            return None

        event_paths = recording_event_paths(run_dir)
        # Fresh recording with no steps: drop the folder instead of keeping an
        # empty shell (session.json / HTML / index entry).
        if created_run_dir and not event_paths and not events:
            if on_after_screenshot is not None:
                try:
                    on_after_screenshot()
                except Exception:
                    pass
            try:
                shutil.rmtree(run_dir)
            except OSError:
                pass
            with self._lock:
                self._finalizing = False
                self._run_dir = None
                self._run_id = None
                self._started_at = None
                self._created_run_dir = False
                self._events = []
            return None

        # Capture settled UI before the hub restores (caller deiconifies after this).
        final_after = capture_final_after_screenshot(run_dir, events)
        if final_after is not None:
            self._log(run_dir, f"final after screenshot saved path={final_after}")
        else:
            self._log(run_dir, "final after screenshot capture failed")
        if on_after_screenshot is not None:
            try:
                on_after_screenshot()
            except Exception:
                pass

        event_paths = recording_event_paths(run_dir)
        manifest = SessionManifest(
            run_id=run_id,
            started_at_utc=started_at,
            stopped_at_utc=utc_now_iso(),
            event_count=len(event_paths),
            events=[path.relative_to(run_dir).as_posix() for path in event_paths],
            final_after_screenshot=(
                "screenshots/final_after.jpeg" if final_after is not None else None
            ),
        )
        write_json(run_dir / "session.json", manifest.to_dict())
        self._log(run_dir, f"recording stopped events={len(event_paths)}")
        try:
            from src.common.session_html import write_recording_html_from_run

            write_recording_html_from_run(run_dir)
        except Exception as exc:
            self._log(run_dir, f"recording html write failed: {exc}")

        with self._lock:
            self._finalizing = False
            self._created_run_dir = False
        return run_dir

    def stop(self) -> Path | None:
        """Synchronously stop and finalize a recording session."""
        self.begin_stop()
        if not self.is_finalizing():
            return None
        return self.finalize_stop()

    def set_suppress_hotkey_keys(self, suppress: bool) -> None:
        with self._lock:
            self._suppress_hotkey_keys = suppress
