"""Mouse listener callbacks."""

from __future__ import annotations

import time

from pynput import mouse

from src.recorder.models import (
    utc_now_iso,
)
from src.recorder.capture._constants import (
    _DOUBLE_CLICK_INTERVAL_S,
    _DOUBLE_CLICK_MAX_DIST_PX,
    _DRAG_THRESHOLD_PX,
    _HOLD_THRESHOLD_S,
    _STICKY_PRESS_OS_TRUST_AFTER_S,
)
from src.recorder.capture.keys import (
    _VK_LBUTTON,
    _normalize_button,
    _os_mouse_button_down,
    _ordered_modifiers,
)


class MouseCallbacksMixin:
    """Mouse listener callbacks."""


    def _emit_pending_click(self, x: int, y: int, button: str) -> None:
        self._flush_pending_click(x, y, button)

    def _reconcile_sticky_left_press_from_os(self) -> bool:
        """Close a tracked left press when the OS already reports the button up.

        Missed pynput mouse-ups leave ``_left_button_down`` stuck. Recover by
        synthesizing release at the press point. Returns True when a press was
        closed.
        """
        with self._lock:
            if not self._left_button_down or self._pending_click_coords is None:
                return False
            sx, sy, _btn = self._pending_click_coords
            down_at = self._pending_click_down_at
        os_down = _os_mouse_button_down(_VK_LBUTTON)
        if os_down is not False:
            return False
        if (
            down_at is not None
            and time.monotonic() - down_at < _STICKY_PRESS_OS_TRUST_AFTER_S
        ):
            return False
        self._on_left_mouse_up(sx, sy, synthesized=True)
        return True

    def _on_mouse_move(self, x: int, y: int) -> None:
        ix, iy = int(x), int(y)
        with self._lock:
            self._last_move_xy = (ix, iy)
            self._last_pointer_cursor_xy = (ix, iy)
            accepting = self._accepting_input and not self._finalizing
            left_down = self._left_button_down
            pending_coords = self._pending_click_coords
            dragging = self._left_press_dragging
            sx = sy = 0
            if pending_coords is not None:
                sx, sy, _btn = pending_coords
        if accepting:
            # Debounce idle ElementFromPoint for the LED Name/Value label.
            self._schedule_idle_efp(ix, iy)
        if not left_down or pending_coords is None:
            return
        # Missed mouse-up: OS says released but we still track a press. Synthesize
        # up at the press point so a later far move cannot become a false drag
        # (toolbar click → flyout pick).
        if self._reconcile_sticky_left_press_from_os():
            return
        if dragging:
            return
        if abs(sx - ix) > _DRAG_THRESHOLD_PX or abs(sy - iy) > _DRAG_THRESHOLD_PX:
            with self._lock:
                self._left_press_dragging = True
            self._cancel_pending_click_timer()

    def _on_left_mouse_down(
        self,
        ix: int,
        iy: int,
        btn: str,
        *,
        timestamp_utc: str | None = None,
    ) -> None:
        # A click will flush pending text after the double-click window; cancel
        # a delayed Chinese IME Enter flush so it cannot race and seal first.
        self._cancel_ime_commit_timer()
        now = time.monotonic()
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        with self._lock:
            pending_coords = self._pending_click_coords
            down_at = self._pending_click_down_at
            pending_timer = self._pending_click_timer
        if (
            pending_coords is not None
            and down_at is not None
            and now - down_at <= _DOUBLE_CLICK_INTERVAL_S
        ):
            px, py, pbtn = pending_coords
            if (
                pbtn == "left"
                and abs(px - ix) <= _DOUBLE_CLICK_MAX_DIST_PX
                and abs(py - iy) <= _DOUBLE_CLICK_MAX_DIST_PX
            ):
                if pending_timer is not None:
                    pending_timer.cancel()
                # Reuse the first press (capture / UIA / EFP) via emit_left_gesture.
                # Do not clear press maps or go through mouse_pointer_event (no UIA).
                self._emit_pending_left_gesture(
                    kind="double_click",
                    x=px,
                    y=py,
                    button=pbtn,
                    timestamp_utc=action_timestamp_utc,
                )
                return

        # Not a double-click: keep any deferred first click instead of dropping it.
        if pending_coords is not None:
            self._flush_superseded_pending_left_gesture()
            now = time.monotonic()
        else:
            self._cancel_pending_click_timer()
        with self._lock:
            run_dir = self._run_dir
            has_pending_text = bool(self._pending_text_chars)
            text_meta = self._pending_text_meta
            self._pending_click_coords = (ix, iy, btn)
            self._pending_click_down_at = now
            self._pending_click_timestamp_utc = action_timestamp_utc
            self._pending_click_modifiers = _ordered_modifiers(self._pressed_modifiers)
            self._pending_click_event_index = self._next_index
            self._next_index += 1
            self._left_button_down = True
            self._left_press_dragging = False
            self._last_move_xy = (ix, iy)
        if (
            run_dir is not None
            and has_pending_text
            and text_meta is not None
        ):
            self._capture_pending_left_press(
                run_dir,
                ix,
                iy,
                text_event_index=int(text_meta["index"]),
                text_meta=text_meta,
            )
        elif run_dir is not None:
            self._capture_pending_left_press(run_dir, ix, iy)

    def _on_left_mouse_up(
        self,
        ix: int,
        iy: int,
        *,
        synthesized: bool = False,
    ) -> None:
        with self._lock:
            pending_coords = self._pending_click_coords
            down_at = self._pending_click_down_at
            dragging = self._left_press_dragging
            self._left_button_down = False
            self._last_move_xy = (ix, iy)
            if pending_coords is not None:
                self._left_release_walls.append(time.time())
        if pending_coords is None:
            return
        sx, sy, button = pending_coords
        if dragging:
            # Interim movement may arm drag, but a release near the press point
            # is a click (or hold), not a drag.
            if (
                abs(sx - ix) > _DRAG_THRESHOLD_PX
                or abs(sy - iy) > _DRAG_THRESHOLD_PX
            ):
                self._flush_pending_drag(sx, sy, ix, iy, button)
                return
            with self._lock:
                self._left_press_dragging = False
        # OS/key recovery for a missed up: wall-clock since down is "how long we
        # were stuck", not how long the user held — never promote to hold.
        # Flush immediately (no double-click deferral): a recovered press is not
        # awaiting a second click, and deferral can race with stop into a hold.
        if synthesized:
            self._flush_pending_click(sx, sy, button)
            return
        hold_duration = time.monotonic() - down_at if down_at is not None else 0.0
        if hold_duration >= _HOLD_THRESHOLD_S:
            self._flush_pending_hold(
                sx, sy, button, hold_duration, release_xy=(ix, iy)
            )
            return
        if down_at is None:
            self._flush_pending_click(sx, sy, button)
            return
        self._schedule_deferred_click(sx, sy, button, down_at)

    def _on_right_mouse_down(
        self,
        ix: int,
        iy: int,
        *,
        timestamp_utc: str | None = None,
    ) -> None:
        self._cancel_ime_commit_timer()
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        self._clear_pending_right_gesture()
        with self._lock:
            run_dir = self._run_dir
            has_pending_text = bool(self._pending_text_chars)
            text_meta = self._pending_text_meta
            self._pending_right_coords = (ix, iy)
            self._pending_right_down_at = time.monotonic()
            self._pending_right_timestamp_utc = action_timestamp_utc
            self._pending_right_modifiers = _ordered_modifiers(self._pressed_modifiers)
        if (
            run_dir is not None
            and has_pending_text
            and text_meta is not None
        ):
            # OCR end-shot for the prior text burst is handled when left-click
            # also flushes; right-click only starts a new gesture off-hook.
            pass
        if run_dir is not None:
            self._capture_pending_right_press(run_dir, ix, iy)

    def _on_right_mouse_up(self, ix: int, iy: int) -> None:
        with self._lock:
            pending_coords = self._pending_right_coords
            down_at = self._pending_right_down_at
        if pending_coords is None:
            return
        sx, sy = pending_coords
        hold_duration = time.monotonic() - down_at if down_at is not None else 0.0
        if hold_duration >= _HOLD_THRESHOLD_S:
            self._flush_pending_right(sx, sy, kind="hold", duration_seconds=hold_duration)
            return
        self._flush_pending_right(sx, sy, kind="right_click")

    def _on_mouse_click(self, x: int, y: int, button: mouse.Button, pressed: bool) -> None:
        timestamp_utc = utc_now_iso()
        btn = _normalize_button(button)
        ix, iy = int(x), int(y)
        # Never drop a release while we already track that button as down —
        # ignore_rect must not swallow the matching up (sticky press → false drag).
        if not pressed:
            if btn == "left":
                with self._lock:
                    tracking_left = self._left_button_down
                if tracking_left:
                    self._on_left_mouse_up(ix, iy)
                    return
            elif btn == "right":
                with self._lock:
                    tracking_right = self._pending_right_coords is not None
                if tracking_right:
                    self._on_right_mouse_up(ix, iy)
                    return
        if self._should_ignore_mouse_point(ix, iy):
            return
        if btn == "left":
            if pressed:
                self._on_left_mouse_down(ix, iy, btn, timestamp_utc=timestamp_utc)
            else:
                self._on_left_mouse_up(ix, iy)
            return
        if btn == "right":
            if pressed:
                self._on_right_mouse_down(ix, iy, timestamp_utc=timestamp_utc)
            else:
                self._on_right_mouse_up(ix, iy)
            return
        if not pressed:
            return
        kind = "middle_click" if btn == "middle" else "click"
        self._queue_pointer_event_immediate(
            kind=kind,
            cursor_xy=(ix, iy),
            button=btn,
            modifiers=self._snapshot_pressed_modifiers(),
            timestamp_utc=timestamp_utc,
        )

    def _on_mouse_scroll(self, x: int, y: int, _dx: int, dy: int) -> None:
        timestamp_utc = utc_now_iso()
        if self._should_ignore_mouse_point(int(x), int(y)):
            return
        clicks = int(dy)
        if clicks == 0:
            clicks = -1 if dy < 0 else 1
        self._queue_pointer_event_immediate(
            kind="scroll",
            cursor_xy=(int(x), int(y)),
            scroll_delta=clicks,
            timestamp_utc=timestamp_utc,
        )
