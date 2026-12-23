"""Recorder timings, thresholds, and queue markers."""

from __future__ import annotations





_DOUBLE_CLICK_INTERVAL_S = 0.35
_DOUBLE_CLICK_MAX_DIST_PX = 8
_DRAG_THRESHOLD_PX = 8
# Distinct from None, which means mouse-up reserved the drag-end slot
# before the mouse-down monitor grab finished.
_DRAG_END_UNCLAIMED = object()
# Must exceed the double-click window so short presses still defer for double-click.
_HOLD_THRESHOLD_S = 0.5
# GetAsyncKeyState lags the low-level mouse hook, so a move delivered right after a
# press (e.g. after a hook stall) can read "button up" while the button is held. Only
# trust an OS "up" reading for a tracked press once the press is at least this old.
_STICKY_PRESS_OS_TRUST_AFTER_S = 0.5
# Pre-type frames are only reused when typing focus is still near the capture point.
# Enter→app launch→type into a new dialog moves focus far away; reuse would keep a
# stale Search/desktop frame as the text_input before-shot.
_PRE_TYPE_FOCUS_MAX_DIST_PX = 48
# After typing pauses, capture a settled frame for the next key_press before-shot.
# LL hooks cannot screenshot before Tab/Enter is delivered; reuse this frame instead.
_PRE_KEY_SETTLE_S = 0.3
# After Chinese IME Enter, wait for composition to commit before sealing
# ``signals_after`` (avoid mid-zhuyin settle cache and late unsealed live samples).
_IME_COMMIT_SETTLE_S = 0.3
# Before-shot loop round-robins each physical monitor and keeps the latest
# raw RGB frame per monitor in memory. A click pins that raw frame; the worker
# JPEG-encodes it only when the frame is adopted.
# Window list and UI Automation refresh interval.
_PRE_CLICK_CONTEXT_INTERVAL_S = 0.5
# Pace before-shot monitor grabs so continuous mss does not saturate CPU.
_BEFORE_SHOT_INTERVAL_S = 0.5
# UI Automation on a closing window can stall. The per-step thread gives up
# after this many seconds, keeps the already-enumerated window list + fast
# signals, and sets ``uia_timed_out`` on ``window_snapshot_debug``.
_WINDOW_UIA_TIMEOUT_S = 1.0
# Stop waits this long for in-flight window-step threads to patch event JSON.
_WINDOW_STEP_JOIN_TIMEOUT_S = 2.0
# Pointer kinds that pulse attach/miss on the UIA status LED when persisted.
_UIA_STATUS_PULSE_KINDS = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "drag",
        "hold",
    }
)
# Idle ElementFromPoint for the recording LED label (never on the mouse hook).
_IDLE_EFP_DEBOUNCE_S = 0.45
# Faster refresh while the LED is already green (cache ready at cursor).
_IDLE_EFP_DEBOUNCE_GREEN_S = 0.15
_IDLE_EFP_LABEL_MAX_CHARS = 48
# Max distance (px) between idle probe xy and press xy to latch idle for EFP.
_IDLE_EFP_PRESS_MAX_DIST_PX = 12
_QUEUE_SENTINEL = object()
_DRAIN_MARKER = object()
_EFP_UNSET = object()



_LISTENER_STARTUP_TIMEOUT_S = 2.0
