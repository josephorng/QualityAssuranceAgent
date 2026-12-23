"""Pre-type/pre-key shots and IME commit/pre-key settle timers."""

from __future__ import annotations

import threading
from pathlib import Path

import pyautogui

from src.recorder.focus_point import (
    resolve_typing_focus,
)
from src.recorder.verify_signals import (
    capture_step_signals,
)
from src.recorder.capture._constants import (
    _PRE_KEY_SETTLE_S,
    _IME_COMMIT_SETTLE_S,
)
from src.recorder.capture.records import (
    _PendingPreTypeShot,
    _DeferredCaptureJob,
)
from src.recorder.capture.screenshots import (
    _pending_pre_type_capture_path,
    _pending_pre_key_capture_path,
    _capture_screenshot_at_point,
)


class PreKeyMixin:
    """Pre-type/pre-key shots and IME commit/pre-key settle timers."""


    def _discard_pending_pre_type_locked(self) -> None:
        pending = self._pending_pre_type_screenshot
        self._pending_pre_type_screenshot = None
        if pending is None:
            return
        path = Path(pending.path)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def _discard_pending_pre_key_locked(self) -> None:
        pending = self._pending_pre_key_screenshot
        self._pending_pre_key_screenshot = None
        if pending is None:
            return
        path = Path(pending.path)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def _cancel_pre_key_settle_timer_locked(self) -> None:
        pending = self._pending_pre_key_timer
        self._pending_pre_key_timer = None
        if pending is not None:
            pending.cancel()

    def _cancel_ime_commit_timer_locked(self) -> None:
        pending = self._pending_ime_commit_timer
        self._pending_ime_commit_timer = None
        if pending is not None:
            pending.cancel()

    def _cancel_ime_commit_timer(self) -> None:
        with self._lock:
            self._cancel_ime_commit_timer_locked()

    def _schedule_ime_commit_flush(self) -> None:
        """After Chinese IME Enter, flush once composition has time to commit."""
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            self._cancel_ime_commit_timer_locked()
            timer = threading.Timer(
                _IME_COMMIT_SETTLE_S, self._on_ime_commit_settle_timer
            )
            timer.daemon = True
            self._pending_ime_commit_timer = timer
            timer.start()

    def _on_ime_commit_settle_timer(self) -> None:
        with self._lock:
            self._pending_ime_commit_timer = None
            if (
                self._run_dir is None
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            run_dir = self._run_dir
        try:
            self._log(
                run_dir,
                "key action=ime_commit_flush_scheduled "
                f"delay_s={_IME_COMMIT_SETTLE_S}",
            )
        except Exception:
            pass
        self._enqueue(_DeferredCaptureJob(action="flush_ime_commit_text"))

    def _flush_ime_commit_with_sealed_sample(self) -> None:
        """Live-sample committed UIA and seal it onto the pending text_input.

        Used by the delayed IME Enter worker job and by stop when no following
        gesture already supplied an after-sample.
        """
        with self._lock:
            if not self._pending_text_chars or self._pending_text_meta is None:
                return
            meta = self._pending_text_meta
            cursor = meta.get("cursor_xy")
        cursor_xy: tuple[int, int] | None = None
        if isinstance(cursor, (tuple, list)) and len(cursor) == 2:
            try:
                cursor_xy = (int(cursor[0]), int(cursor[1]))
            except (TypeError, ValueError):
                cursor_xy = None
        try:
            signals = capture_step_signals(
                cursor_xy=cursor_xy,
                kind="text_input",
            )
        except Exception:
            signals = {}
        if not isinstance(signals, dict):
            signals = {}
        windows = self._cached_windows_before() or ()
        self._flush_pending_text_input(
            seal_after_to_cache=True,
            sealed_windows=windows,
            sealed_signals=signals,
            seal_sample_supplied=True,
        )

    def _schedule_pre_key_settle(self) -> None:
        """After typing pauses, capture a before-shot for the next Tab/Enter/etc."""
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            self._cancel_pre_key_settle_timer_locked()
            timer = threading.Timer(_PRE_KEY_SETTLE_S, self._on_pre_key_settle_timer)
            timer.daemon = True
            self._pending_pre_key_timer = timer
            timer.start()

    def _on_pre_key_settle_timer(self) -> None:
        with self._lock:
            self._pending_pre_key_timer = None
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
        self._enqueue(
            _DeferredCaptureJob(
                action="settle_pre_key",
            )
        )

    def _mirror_shot_to_pre_key(
        self,
        shot: _PendingPreTypeShot,
        run_dir: Path,
    ) -> None:
        """Copy a settled frame into the pre-key slot for the next key_press."""
        with self._lock:
            self._discard_pending_pre_key_locked()
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
            ):
                return
        dest = _pending_pre_key_capture_path(run_dir)
        src = Path(shot.path)
        try:
            if src.resolve() != dest.resolve():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(src.read_bytes())
            elif not dest.is_file():
                return
        except OSError:
            return
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
            ):
                if dest.is_file():
                    try:
                        dest.unlink()
                    except OSError:
                        pass
                return
            self._pending_pre_key_screenshot = _PendingPreTypeShot(
                path=str(dest),
                monitor_index=shot.monitor_index,
                monitor_offset=shot.monitor_offset,
                focus_xy=shot.focus_xy,
            )

    def _refresh_pending_pre_key(self) -> None:
        """Capture the current typing UI as the next key_press before-shot."""
        with self._lock:
            run_dir = self._run_dir
            if (
                run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            last_click_xy = self._last_pointer_cursor_xy
            text_meta = self._pending_text_meta
            self._discard_pending_pre_key_locked()

        mouse_xy = None
        try:
            pos = pyautogui.position()
            mouse_xy = (int(pos.x), int(pos.y))
        except Exception:
            pass

        focus_xy = None
        if isinstance(text_meta, dict):
            raw_focus = text_meta.get("cursor_xy")
            if isinstance(raw_focus, (tuple, list)) and len(raw_focus) == 2:
                focus_xy = (int(raw_focus[0]), int(raw_focus[1]))
        if focus_xy is None:
            typing_focus = resolve_typing_focus(
                last_click_xy=last_click_xy,
                mouse_xy=mouse_xy,
            )
            focus_xy = typing_focus.point
        if focus_xy is None:
            return

        pending_dest = _pending_pre_key_capture_path(run_dir)
        try:
            path, mon_idx, mon_offset = _capture_screenshot_at_point(
                focus_xy[0],
                focus_xy[1],
                pending_dest,
            )
        except Exception:
            return

        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                stale = Path(path)
                if stale.is_file():
                    try:
                        stale.unlink()
                    except OSError:
                        pass
                return
            self._pending_pre_key_screenshot = _PendingPreTypeShot(
                path=path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                focus_xy=(int(focus_xy[0]), int(focus_xy[1])),
            )

    def _refresh_pending_pre_type(
        self,
        cursor_xy: tuple[int, int] | None = None,
    ) -> None:
        """Capture an empty-field frame after focus settles for the next text_input."""
        with self._lock:
            run_dir = self._run_dir
            if (
                run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is not None
            ):
                return
            last_click_xy = self._last_pointer_cursor_xy
            self._discard_pending_pre_type_locked()

        mouse_xy = cursor_xy or last_click_xy
        try:
            pos = pyautogui.position()
            mouse_xy = (int(pos.x), int(pos.y))
        except Exception:
            pass

        typing_focus = resolve_typing_focus(
            last_click_xy=last_click_xy,
            mouse_xy=mouse_xy,
        )
        focus_xy = typing_focus.point
        if focus_xy is None:
            return

        pending_dest = _pending_pre_type_capture_path(run_dir)
        try:
            path, mon_idx, mon_offset = _capture_screenshot_at_point(
                focus_xy[0],
                focus_xy[1],
                pending_dest,
            )
        except Exception:
            return

        shot = _PendingPreTypeShot(
            path=path,
            monitor_index=mon_idx,
            monitor_offset=mon_offset,
            focus_xy=(int(focus_xy[0]), int(focus_xy[1])),
        )
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is not None
            ):
                stale = Path(path)
                if stale.is_file():
                    try:
                        stale.unlink()
                    except OSError:
                        pass
                return
            self._pending_pre_type_screenshot = shot
        # Same settled UI is the best before-shot for a following Tab/Enter.
        self._mirror_shot_to_pre_key(shot, run_dir)
