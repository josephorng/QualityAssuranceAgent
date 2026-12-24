"""Brain: scripted-task orchestration (``BrainModule``). The implementation is split across this package."""

from __future__ import annotations

from src.brain.module._constants import (
    _APPEARED_POLL_MIN_SECONDS,
    _DISAPPEARED_CLOSE_RETRY_INTERVAL_SECONDS,
    _DISAPPEARED_CLOSE_RETRY_MIN_SECONDS,
    _DISAPPEARED_POLL_MIN_SECONDS,
    _FIXED_STEP_GAP_SECONDS,
    _WINDOW_VERIFY_POLL_INTERVAL_SECONDS,
)
from src.brain.module.brain_module import BrainModule
from src.brain.module.helpers import (
    _close_retry_due,
    _reason_is_combo_value_miss,
    _reason_is_scroll_miss,
    _scroll_host_rescue_eligible,
    _SIGNAL_POLL_MIN_SECONDS,
    stamp_message,
)
from src.brain.module.step_types import BrainStepResult, DeferredWindowVerify

__all__ = [
    "_APPEARED_POLL_MIN_SECONDS",
    "BrainModule",
    "BrainStepResult",
    "_close_retry_due",
    "DeferredWindowVerify",
    "_DISAPPEARED_CLOSE_RETRY_INTERVAL_SECONDS",
    "_DISAPPEARED_CLOSE_RETRY_MIN_SECONDS",
    "_DISAPPEARED_POLL_MIN_SECONDS",
    "_FIXED_STEP_GAP_SECONDS",
    "_reason_is_combo_value_miss",
    "_reason_is_scroll_miss",
    "_scroll_host_rescue_eligible",
    "_SIGNAL_POLL_MIN_SECONDS",
    "stamp_message",
    "_WINDOW_VERIFY_POLL_INTERVAL_SECONDS",
]
