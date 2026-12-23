"""Recorder stack (capture, hotkeys, overlays, vision prefetch), imported on first use."""

from __future__ import annotations

_recorder_imports_ready = False


def _ensure_recorder_imports() -> None:
    """Load recorder modules on first hub construction (not at app_main_hub import)."""
    global _recorder_imports_ready
    global RecordingSession, RECORDING_HOTKEY_DISPLAY, RecordingHotkeyManager
    global EmptyRerecordError, RerecordMode, StepRerecordSession, event_kind_is_rerecordable
    global RecordingStopOverlay, RecordingUiaStatusOverlay
    global ReplayControlOverlay, ReplayMonitorFrameOverlay
    global RecordedEvent, VisionPrefetchWorker
    if _recorder_imports_ready:
        return
    from src.recorder.capture import RecordingSession as _RecordingSession
    from src.recorder.hotkey import (
        RECORDING_HOTKEY_DISPLAY as _RECORDING_HOTKEY_DISPLAY,
        RecordingHotkeyManager as _RecordingHotkeyManager,
    )
    from src.recorder.rerecord_step import (
        EmptyRerecordError as _EmptyRerecordError,
        RerecordMode as _RerecordMode,
        StepRerecordSession as _StepRerecordSession,
        event_kind_is_rerecordable as _event_kind_is_rerecordable,
    )
    from src.recorder.stop_overlay import (
        RecordingStopOverlay as _RecordingStopOverlay,
        RecordingUiaStatusOverlay as _RecordingUiaStatusOverlay,
        ReplayControlOverlay as _ReplayControlOverlay,
        ReplayMonitorFrameOverlay as _ReplayMonitorFrameOverlay,
    )
    from src.recorder.models import RecordedEvent as _RecordedEvent
    from src.recorder.vision_prefetch import VisionPrefetchWorker as _VisionPrefetchWorker

    RecordingSession = _RecordingSession
    RECORDING_HOTKEY_DISPLAY = _RECORDING_HOTKEY_DISPLAY
    RecordingHotkeyManager = _RecordingHotkeyManager
    EmptyRerecordError = _EmptyRerecordError
    RerecordMode = _RerecordMode
    StepRerecordSession = _StepRerecordSession
    event_kind_is_rerecordable = _event_kind_is_rerecordable
    RecordingStopOverlay = _RecordingStopOverlay
    RecordingUiaStatusOverlay = _RecordingUiaStatusOverlay
    ReplayControlOverlay = _ReplayControlOverlay
    ReplayMonitorFrameOverlay = _ReplayMonitorFrameOverlay
    RecordedEvent = _RecordedEvent
    VisionPrefetchWorker = _VisionPrefetchWorker
    _recorder_imports_ready = True
