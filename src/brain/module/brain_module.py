"""``BrainModule``: state and construction; behavior lives in the mixins."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.common.llm_factory import get_llm_client
from src.common.run_state import (
    get_run_state_manager,
)
from src.common.runtime_context import (
    get_runtime_env,
    is_runtime_command_mode,
    is_smart_mode,
)
from src.common.settings import load_settings

if TYPE_CHECKING:
    from src.eye.module import EyeModule
    from src.hand.module import HandModule
from src.brain.module.step_types import (
    BrainRuntime,
    DeferredWindowVerify,
)
from src.brain.module.step_records import StepRecordsMixin
from src.brain.module.script_seed import ScriptSeedMixin
from src.brain.module.skip_on_fail import SkipOnFailMixin
from src.brain.module.runtime_steps import RuntimeStepsMixin
from src.brain.module.tool_parsing import ToolParsingMixin
from src.brain.module.cached_replay import CachedReplayMixin
from src.brain.module.loop import LoopMixin
from src.brain.module.deferred_verify import DeferredVerifyMixin
from src.brain.module.window_verify import WindowVerifyMixin
from src.brain.module.repairs import RepairsMixin
from src.brain.module.process_step import ProcessStepMixin


class BrainModule(
    StepRecordsMixin,
    ScriptSeedMixin,
    SkipOnFailMixin,
    RuntimeStepsMixin,
    ToolParsingMixin,
    CachedReplayMixin,
    LoopMixin,
    DeferredVerifyMixin,
    WindowVerifyMixin,
    RepairsMixin,
    ProcessStepMixin,
):
    """Orchestrates scripted tasks: vision + LLM tool loop, then window/signal verification and script branching."""

    def __init__(
        self,
        hand: HandModule | None = None,
        eye: EyeModule | None = None,
    ) -> None:
        """Initialize run state, load script lines from the environment, and retain hand/eye modules."""
        self.settings = load_settings()
        self.ollama = get_llm_client()
        self.run_root, self.run_id = get_runtime_env()
        self.manager = get_run_state_manager()
        self.manager.init_run(self.run_id, self.run_root.name)
        self.runtime = BrainRuntime()
        self.script_lines = (
            []
            if is_runtime_command_mode() or is_smart_mode()
            else self._script_seed_steps()
        )
        self.script_expected_outcomes = (
            []
            if is_runtime_command_mode() or is_smart_mode()
            else self._script_seed_outcomes(len(self.script_lines))
        )
        self.script_baseline_after_paths = (
            []
            if is_runtime_command_mode() or is_smart_mode()
            else self._script_seed_baseline_after_paths(len(self.script_lines))
        )
        self.script_window_verifies = (
            []
            if is_runtime_command_mode() or is_smart_mode()
            else self._script_seed_window_verifies(len(self.script_lines))
        )
        self._script_step_index = 0
        # Recording event id for each script step (seeded from env; refreshed on dirty reload).
        self._script_event_indices: list[int | None] = (
            []
            if is_runtime_command_mode() or is_smart_mode()
            else self._script_seed_event_indices(len(self.script_lines))
        )
        self._hand = hand
        self._eye = eye
        # Last-tool after-screenshot pending until the next step's before seals it
        # (or a final capture at run end / failure).
        self._pending_after_capture: bool = False
        self._replay_press_point_window: dict[str, Any] | None = None
        # Set when cache-replay move_mouse fails. process_step holds the step
        # so the overlay can count down and retry, instead of ending the run.
        self._hold_step_retry_reason: str | None = None
        # Tools-ok verify miss: re-check once after overlay countdown before re-acting.
        self._deferred_window_verify: DeferredWindowVerify | None = None
        # Set when this step's close_windows succeeded, so a disappeared miss
        # can re-close that window during verify.
        self._step_close_windows_ok = False
        self._step_transcript_counter = (
            self._resume_step_transcript_counter()
            if is_runtime_command_mode() or is_smart_mode()
            else 0
        )
        self.manager.log_info(f"Brain module initialized run_id={self.run_id}")



