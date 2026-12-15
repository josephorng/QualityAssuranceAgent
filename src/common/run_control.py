"""Thread-safe pause/resume gate for agent runs (hub UI ↔ coordinator / queue worker)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable

_PAUSE_POLL_S = 0.05

# Set = paused; clear = running.
_paused = threading.Event()
_logged_pause = False
_log_lock = threading.Lock()

# Optional hub callback: (script_step_index, "ok"|"fail") from the coordinator thread.
_StepStatusCallback = Callable[[int, str], None]
_step_status_callback: _StepStatusCallback | None = None
_step_status_lock = threading.Lock()
_step_errors: dict[int, str] = {}

# In-progress script step (0-based). None before the first step or after reset.
_ActiveStepCallback = Callable[[int | None], None]
_active_step_index: int | None = None
_active_step_instruction: str | None = None
_active_step_event_index: int | None = None
_active_step_callback: _ActiveStepCallback | None = None
_pending_step_jump: int | None = None
# One-shot: pause before executing this 0-based script step.
_pause_at_step: int | None = None
_PauseAtStepCallback = Callable[[int], None]
_pause_at_step_callback: _PauseAtStepCallback | None = None
_script_step_lines: list[str] = []
_script_step_event_indices: list[int | None] = []
_ScriptStepsCallback = Callable[[list[str], list[int | None]], None]
_script_steps_callback: _ScriptStepsCallback | None = None
# Coarse live phase for the replay「重播中」badge (FindAll / YOLO / 驗證…).
_StepProgressCallback = Callable[[str], None]
_step_progress_phase: str = ""
_step_progress_callback: _StepProgressCallback | None = None
# Live resolve path for the amber badge (UIA / YOLO+OCR).
_StepVisionPathCallback = Callable[[str], None]
_step_vision_path: str = ""
_step_vision_path_callback: _StepVisionPathCallback | None = None
# Live primary targets (EFP, YOLO+OCR) for the amber badge.
_StepTargetsCallback = Callable[[str, str], None]
_step_efp_target: str = ""
_step_yolo_ocr_target: str = ""
_step_targets_callback: _StepTargetsCallback | None = None
# Screen point the replay mouse is about to move/click.
_PointerTargetCallback = Callable[[int, int], None]
_pointer_target_callback: _PointerTargetCallback | None = None
_active_step_lock = threading.Lock()

# Recording replay script on disk may have changed (hub edits). Cleared when brain reloads.
_recording_replay_dirty = True
_recording_replay_dirty_lock = threading.Lock()


def mark_recording_replay_dirty() -> None:
    """Signal that ``reload_pending_recording_steps`` should re-read the recording."""
    global _recording_replay_dirty
    with _recording_replay_dirty_lock:
        _recording_replay_dirty = True


def take_recording_replay_dirty() -> bool:
    """Return and clear the recording-replay dirty flag (clear-on-read)."""
    global _recording_replay_dirty
    with _recording_replay_dirty_lock:
        dirty = _recording_replay_dirty
        _recording_replay_dirty = False
        return dirty


def pause_run() -> None:
    global _logged_pause
    _paused.set()
    with _log_lock:
        _logged_pause = False


def resume_run() -> None:
    global _logged_pause
    _paused.clear()
    with _log_lock:
        _logged_pause = False


def set_step_status_callback(callback: _StepStatusCallback | None) -> None:
    """Register or clear the per-step status callback used by the single-script hub UI."""
    global _step_status_callback
    with _step_status_lock:
        _step_status_callback = callback


def clear_step_status_callback() -> None:
    """Drop the per-step status callback (also called from ``reset_run_control``)."""
    global _step_errors
    set_step_status_callback(None)
    with _step_status_lock:
        _step_errors = {}


def notify_step_status(
    step_index: int,
    status: str,
    reason: str | None = None,
    *,
    retry: bool = False,
) -> None:
    """Notify the hub that script step ``step_index`` finished with ``ok`` or ``fail``.

    ``retry=True`` keeps ``reason`` on the overlay while the same step runs again.
    A later ``ok`` without ``retry`` clears it.
    """
    text = reason.strip() if isinstance(reason, str) else ""
    with _step_status_lock:
        if text and (status == "fail" or retry):
            _step_errors[step_index] = text
        elif status == "ok":
            _step_errors.pop(step_index, None)
        callback = _step_status_callback
    if callback is not None:
        callback(step_index, status)


def step_error(step_index: int) -> str | None:
    """Return the failure text for ``step_index``, if that step failed."""
    with _step_status_lock:
        return _step_errors.get(step_index)


def step_errors() -> dict[int, str]:
    """Return failure text for every step that has failed in this run."""
    with _step_status_lock:
        return dict(_step_errors)


def set_active_step_callback(callback: _ActiveStepCallback | None) -> None:
    """Register or clear the in-progress step callback used by the replay overlay."""
    global _active_step_callback
    with _active_step_lock:
        _active_step_callback = callback


def clear_active_step() -> None:
    """Drop the in-progress step index and its callback."""
    global _active_step_index, _active_step_instruction, _active_step_event_index
    global _active_step_callback, _pending_step_jump, _script_steps_callback
    global _script_step_lines, _script_step_event_indices
    global _pause_at_step, _pause_at_step_callback
    global _step_progress_phase, _step_progress_callback
    global _step_vision_path, _step_vision_path_callback
    global _step_efp_target, _step_yolo_ocr_target, _step_targets_callback
    global _pointer_target_callback
    with _active_step_lock:
        _active_step_index = None
        _active_step_instruction = None
        _active_step_event_index = None
        _active_step_callback = None
        _pending_step_jump = None
        _pause_at_step = None
        _pause_at_step_callback = None
        _script_steps_callback = None
        _script_step_lines = []
        _script_step_event_indices = []
        _step_progress_phase = ""
        _step_progress_callback = None
        _step_vision_path = ""
        _step_vision_path_callback = None
        _step_efp_target = ""
        _step_yolo_ocr_target = ""
        _step_targets_callback = None
        _pointer_target_callback = None


def set_step_progress_callback(callback: _StepProgressCallback | None) -> None:
    """Register or clear the coarse live-phase callback for the replay badge."""
    global _step_progress_callback
    with _active_step_lock:
        _step_progress_callback = callback


def notify_step_progress(phase: str) -> None:
    """Publish a coarse live phase for the in-progress script step.

    Empty ``phase`` clears the stored label. Late UI attach can read the last
    value via :func:`step_progress_phase`.
    """
    global _step_progress_phase
    cleaned = str(phase or "").strip()
    with _active_step_lock:
        _step_progress_phase = cleaned
        callback = _step_progress_callback
    if callback is not None:
        callback(cleaned)


def step_progress_phase() -> str:
    """Return the latest coarse live phase, or ``\"\"`` when none is set."""
    with _active_step_lock:
        return _step_progress_phase


def set_step_vision_path_callback(callback: _StepVisionPathCallback | None) -> None:
    """Register or clear the live vision-path callback for the replay badge."""
    global _step_vision_path_callback
    with _active_step_lock:
        _step_vision_path_callback = callback


def notify_step_vision_path(path: str) -> None:
    """Publish the live resolve path (``UIA`` / ``YOLO+OCR``) for the amber badge.

    Empty ``path`` clears the stored label. Late UI attach can read the last
    value via :func:`step_vision_path`.
    """
    global _step_vision_path
    cleaned = str(path or "").strip()
    with _active_step_lock:
        _step_vision_path = cleaned
        callback = _step_vision_path_callback
    if callback is not None:
        callback(cleaned)


def step_vision_path() -> str:
    """Return the latest live resolve path label, or ``\"\"`` when none is set."""
    with _active_step_lock:
        return _step_vision_path


def set_step_targets_callback(callback: _StepTargetsCallback | None) -> None:
    """Register or clear the live primary-targets callback for the replay badge."""
    global _step_targets_callback
    with _active_step_lock:
        _step_targets_callback = callback


def notify_step_targets(efp_target: str, yolo_ocr_target: str) -> None:
    """Publish EFP and YOLO+OCR primary target labels for the amber badge."""
    global _step_efp_target, _step_yolo_ocr_target
    efp_cleaned = str(efp_target or "").strip()
    yolo_cleaned = str(yolo_ocr_target or "").strip()
    with _active_step_lock:
        _step_efp_target = efp_cleaned
        _step_yolo_ocr_target = yolo_cleaned
        callback = _step_targets_callback
    if callback is not None:
        callback(efp_cleaned, yolo_cleaned)


def step_targets() -> tuple[str, str]:
    """Return ``(efp_target, yolo_ocr_target)`` for the in-progress step."""
    with _active_step_lock:
        return _step_efp_target, _step_yolo_ocr_target


def set_pointer_target_callback(callback: _PointerTargetCallback | None) -> None:
    """Register or clear the pre-move/click callback used to dodge replay overlays."""
    global _pointer_target_callback
    with _active_step_lock:
        _pointer_target_callback = callback


def notify_pointer_target(x: int, y: int) -> None:
    """Tell the hub the replay mouse is about to act at screen ``(x, y)``."""
    with _active_step_lock:
        callback = _pointer_target_callback
    if callback is None:
        return
    try:
        callback(int(x), int(y))
    except Exception:
        return


def notify_active_step(
    step_index: int | None,
    *,
    instruction: str | None = None,
    event_index: int | None = None,
) -> None:
    """Publish the script step the agent is currently running."""
    global _active_step_index, _active_step_instruction, _active_step_event_index
    global _step_progress_phase, _step_vision_path
    global _step_efp_target, _step_yolo_ocr_target
    with _active_step_lock:
        _active_step_index = step_index
        _active_step_instruction = instruction
        _active_step_event_index = event_index if isinstance(event_index, int) else None
        # New / cleared step: drop previous path & targets so the badge does not linger.
        _step_vision_path = ""
        _step_efp_target = ""
        _step_yolo_ocr_target = ""
        if step_index is None:
            _step_progress_phase = ""
        callback = _active_step_callback
    if callback is not None:
        callback(step_index)


def active_step_index() -> int | None:
    """Return the in-progress script step, or None when no step has started."""
    with _active_step_lock:
        return _active_step_index


def active_step_instruction() -> str | None:
    """Return the in-progress step text after the latest recording reload."""
    with _active_step_lock:
        return _active_step_instruction


def active_step_event_index() -> int | None:
    """Return the recording event id for the in-progress step, when known."""
    with _active_step_lock:
        return _active_step_event_index


def request_step_jump(index: int) -> None:
    """Ask the coordinator to run ``index`` on the next step boundary."""
    global _pending_step_jump
    with _active_step_lock:
        _pending_step_jump = index


def take_pending_step_jump() -> int | None:
    """Return and clear a queued step jump, if the user chose one."""
    global _pending_step_jump
    with _active_step_lock:
        index = _pending_step_jump
        _pending_step_jump = None
        return index


def peek_pending_step_jump() -> int | None:
    """Return a queued step jump without clearing it."""
    with _active_step_lock:
        return _pending_step_jump


def set_pause_at_step(index: int | None) -> None:
    """Pause once before the coordinator executes 0-based script step ``index``.

    Pass ``None`` to clear. Cleared automatically by ``consume_pause_at_step``
    or ``reset_run_control``.
    """
    global _pause_at_step
    with _active_step_lock:
        if index is None:
            _pause_at_step = None
            return
        _pause_at_step = int(index)


def peek_pause_at_step() -> int | None:
    """Return the pending pause-at step without consuming it."""
    with _active_step_lock:
        return _pause_at_step


def consume_pause_at_step(current_index: int) -> bool:
    """If ``current_index`` matches the pause-at target, clear it and return True."""
    global _pause_at_step
    with _active_step_lock:
        if _pause_at_step is None:
            return False
        if int(current_index) != int(_pause_at_step):
            return False
        _pause_at_step = None
        return True


def set_pause_at_step_callback(callback: _PauseAtStepCallback | None) -> None:
    """Register or clear the hub callback invoked when pause-at-step fires."""
    global _pause_at_step_callback
    with _active_step_lock:
        _pause_at_step_callback = callback


def notify_paused_at_step(step_index: int) -> None:
    """Tell the hub the run paused before ``step_index`` (0-based)."""
    with _active_step_lock:
        callback = _pause_at_step_callback
    if callback is not None:
        callback(int(step_index))


def set_script_steps_callback(callback: _ScriptStepsCallback | None) -> None:
    """Register or clear the callback that receives the live script step list."""
    global _script_steps_callback
    with _active_step_lock:
        _script_steps_callback = callback


def publish_script_steps(
    lines: list[str],
    event_indices: list[int | None] | None = None,
) -> None:
    """Publish the script the run will execute, including recording edits."""
    global _script_step_lines, _script_step_event_indices
    copied_lines = [line for line in lines if isinstance(line, str)]
    copied_events: list[int | None] = []
    raw_events = event_indices or []
    for index in range(len(copied_lines)):
        event_index = raw_events[index] if index < len(raw_events) else None
        copied_events.append(event_index if isinstance(event_index, int) else None)
    with _active_step_lock:
        _script_step_lines = copied_lines
        _script_step_event_indices = copied_events
        callback = _script_steps_callback
    if callback is not None:
        callback(list(copied_lines), list(copied_events))


def script_step_lines() -> list[str]:
    """Return the latest published script lines."""
    with _active_step_lock:
        return list(_script_step_lines)


def script_step_event_indices() -> list[int | None]:
    """Return recording event ids aligned with ``script_step_lines``."""
    with _active_step_lock:
        return list(_script_step_event_indices)


_step_busy = False
_step_busy_lock = threading.Lock()


def set_step_busy(busy: bool) -> None:
    """Mark whether a script step is inside ``process_step``."""
    global _step_busy
    with _step_busy_lock:
        _step_busy = bool(busy)


def step_is_busy() -> bool:
    """True while the current step is still executing."""
    with _step_busy_lock:
        return _step_busy


def reset_run_control() -> None:
    """Clear pause state, step-status callback, and the in-progress step at run start/end."""
    resume_run()
    clear_step_status_callback()
    clear_active_step()
    set_step_busy(False)
    # Next recording replay must load steps once before the dirty-skip path applies.
    mark_recording_replay_dirty()


def is_paused() -> bool:
    return _paused.is_set()


def take_pause_log() -> bool:
    """Return True once per pause episode (for coordinator audit logging)."""
    global _logged_pause
    if not _paused.is_set():
        return False
    with _log_lock:
        if _logged_pause:
            return False
        _logged_pause = True
        return True


async def wait_while_paused() -> None:
    """Block the event loop cooperatively while paused; cancel still interrupts sleep."""
    while _paused.is_set():
        await asyncio.sleep(_PAUSE_POLL_S)


def wait_while_paused_blocking() -> None:
    """Block the calling thread while paused (queue worker between scripts)."""
    while _paused.is_set():
        time.sleep(_PAUSE_POLL_S)
