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
from src.brain.module.cached_replay import CachedReplayMixin
from src.brain.module.deferred_verify import DeferredVerifyMixin
from src.brain.module.helpers import (
    _close_retry_due,
    prune_nulls,
    _reason_is_combo_value_miss,
    _reason_is_scroll_miss,
    ROLE_ASSISTANT,
    ROLE_THINKING,
    ROLE_TOOL,
    ROLE_USER,
    _scroll_host_rescue_eligible,
    _SIGNAL_POLL_MIN_SECONDS,
    stamp_message,
)
from src.brain.module.loop import LoopMixin
from src.brain.module.process_step import ProcessStepMixin
from src.brain.module.repairs import RepairsMixin
from src.brain.module.runtime_steps import RuntimeStepsMixin
from src.brain.module.script_seed import ScriptSeedMixin
from src.brain.module.skip_on_fail import SkipOnFailMixin
from src.brain.module.step_records import StepRecordsMixin
from src.brain.module.step_types import (
    BrainRuntime,
    BrainStepResult,
    DeferredWindowVerify,
)
from src.brain.module.tool_parsing import ToolParsingMixin
from src.brain.module.window_verify import WindowVerifyMixin

__all__ = [
    "_APPEARED_POLL_MIN_SECONDS",
    "BrainModule",
    "BrainRuntime",
    "BrainStepResult",
    "CachedReplayMixin",
    "_close_retry_due",
    "DeferredVerifyMixin",
    "DeferredWindowVerify",
    "_DISAPPEARED_CLOSE_RETRY_INTERVAL_SECONDS",
    "_DISAPPEARED_CLOSE_RETRY_MIN_SECONDS",
    "_DISAPPEARED_POLL_MIN_SECONDS",
    "_FIXED_STEP_GAP_SECONDS",
    "LoopMixin",
    "ProcessStepMixin",
    "prune_nulls",
    "_reason_is_combo_value_miss",
    "_reason_is_scroll_miss",
    "RepairsMixin",
    "ROLE_ASSISTANT",
    "ROLE_THINKING",
    "ROLE_TOOL",
    "ROLE_USER",
    "RuntimeStepsMixin",
    "ScriptSeedMixin",
    "_scroll_host_rescue_eligible",
    "_SIGNAL_POLL_MIN_SECONDS",
    "SkipOnFailMixin",
    "stamp_message",
    "StepRecordsMixin",
    "ToolParsingMixin",
    "_WINDOW_VERIFY_POLL_INTERVAL_SECONDS",
    "WindowVerifyMixin",
]
