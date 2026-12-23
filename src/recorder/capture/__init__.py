"""Recorder capture session (``RecordingSession``). The implementation is split across this package."""

from __future__ import annotations

from src.recorder.capture._constants import (
    _DOUBLE_CLICK_INTERVAL_S,
    _HOLD_THRESHOLD_S,
    _IDLE_EFP_DEBOUNCE_GREEN_S,
    _IDLE_EFP_DEBOUNCE_S,
    _IDLE_EFP_PRESS_MAX_DIST_PX,
    _IME_COMMIT_SETTLE_S,
    _PRE_KEY_SETTLE_S,
)
from src.recorder.capture.deferred_work import DeferredWorkMixin
from src.recorder.capture.event_cache import EventCacheMixin
from src.recorder.capture.event_queue import EventQueueMixin
from src.recorder.capture.idle_efp import IdleEfpMixin
from src.recorder.capture.key_callbacks import KeyCallbacksMixin
from src.recorder.capture.key_recovery import KeyRecoveryMixin
from src.recorder.capture.lifecycle import LifecycleMixin
from src.recorder.capture.listeners import (
    _LL_HOOKPROC,
    _probe_low_level_hook,
    _WH_MOUSE_LL,
)
from src.recorder.capture.mouse_callbacks import MouseCallbacksMixin
from src.recorder.capture.mouse_workers import MouseWorkersMixin
from src.recorder.capture.pending_gestures import PendingGesturesMixin
from src.recorder.capture.pre_key import PreKeyMixin
from src.recorder.capture.press_capture import PressCaptureMixin
from src.recorder.capture.press_efp import PressEfpMixin
from src.recorder.capture.recording_session import RecordingSession
from src.recorder.capture.records import (
    _DeferredCaptureJob,
    IgnoreRect,
    IgnoreRectProvider,
    _QueuedEvent,
    _RawBeforeShot,
)
from src.recorder.capture.screenshots import (
    capture_final_after_screenshot,
    _capture_screenshot_at_point,
    _finalize_drag_end_screenshot,
    _pending_capture_path,
)
from src.recorder.capture.scroll_signals import (
    _apply_next_before_to_debug,
    _known_scroll_axes_for_event,
    _merge_combo_into_signals,
    _merge_idle_efp_scroll_into_signals,
    _merge_scroll_into_signals,
    _needs_scroll_reread,
    _normalize_scroll_axes,
    _replace_scroll_from_reread,
    _reread_event_scroll,
    _scroll_gesture_debug,
    _signals_have_scroll,
    _without_scroll_fields,
)
from src.recorder.capture.settle_frames import SettleFramesMixin
from src.recorder.capture.text_input import TextInputMixin
from src.recorder.capture.typing_focus import _missed_typing_from_uia_delta
from src.recorder.capture.typing_workers import TypingWorkersMixin
from src.recorder.capture.uia_status import UiaStatusMixin
from src.recorder.capture.window_step import WindowStepMixin

__all__ = [
    "_apply_next_before_to_debug",
    "capture_final_after_screenshot",
    "_capture_screenshot_at_point",
    "_DeferredCaptureJob",
    "DeferredWorkMixin",
    "_DOUBLE_CLICK_INTERVAL_S",
    "EventCacheMixin",
    "EventQueueMixin",
    "_finalize_drag_end_screenshot",
    "_HOLD_THRESHOLD_S",
    "_IDLE_EFP_DEBOUNCE_GREEN_S",
    "_IDLE_EFP_DEBOUNCE_S",
    "_IDLE_EFP_PRESS_MAX_DIST_PX",
    "IdleEfpMixin",
    "IgnoreRect",
    "IgnoreRectProvider",
    "_IME_COMMIT_SETTLE_S",
    "KeyCallbacksMixin",
    "KeyRecoveryMixin",
    "_known_scroll_axes_for_event",
    "LifecycleMixin",
    "_LL_HOOKPROC",
    "_merge_combo_into_signals",
    "_merge_idle_efp_scroll_into_signals",
    "_merge_scroll_into_signals",
    "_missed_typing_from_uia_delta",
    "MouseCallbacksMixin",
    "MouseWorkersMixin",
    "_needs_scroll_reread",
    "_normalize_scroll_axes",
    "_pending_capture_path",
    "PendingGesturesMixin",
    "_PRE_KEY_SETTLE_S",
    "PreKeyMixin",
    "PressCaptureMixin",
    "PressEfpMixin",
    "_probe_low_level_hook",
    "_QueuedEvent",
    "_RawBeforeShot",
    "RecordingSession",
    "_replace_scroll_from_reread",
    "_reread_event_scroll",
    "_scroll_gesture_debug",
    "SettleFramesMixin",
    "_signals_have_scroll",
    "TextInputMixin",
    "TypingWorkersMixin",
    "UiaStatusMixin",
    "_WH_MOUSE_LL",
    "WindowStepMixin",
    "_without_scroll_fields",
]
