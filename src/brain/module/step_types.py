"""Brain runtime flags, step results, and the deferred window verify record."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.common.models import (
    BrainTaskState,
)
from src.recorder.window_snapshot import (
    WindowInfo,
)



@dataclass
class BrainRuntime:
    """Lightweight flags for brain task lifecycle (reserved for future use)."""

    active: BrainTaskState | None = None
    finished: bool = False
    processing: bool = False


@dataclass
class BrainStepResult:
    """Outcome of one `BrainModule.process_step()` call."""

    reason: str = ""
    step_finished: bool = False
    run_complete: bool = False
    step_index: int | None = None


@dataclass
class DeferredWindowVerify:
    """One-shot window/signal re-check after the overlay countdown.

    Stashed when tools succeeded but verify missed, so the next ``process_step``
    can advance without re-acting if the UI settled during the pause.
    """

    script_step_index: int
    windows_before: list[WindowInfo] | None
    recorded: dict[str, Any]
    replay_press_point_window: dict[str, Any] | None
    step_close_windows_ok: bool = False
