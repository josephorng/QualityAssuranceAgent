"""Edge-reveal controls: hidden until the cursor hits the top screen border."""

from __future__ import annotations

from src.recorder.stop_overlay._constants import (
    _EDGE_TRIGGER_PX,
    _ERROR_SHOW_MS,
    _OVERLAY_MARGIN,
    _REPLAY_FRAME_BADGE_MARGIN,
    _REPLAY_FRAME_BADGE_MIN_WIDTH,
    _REPLAY_FRAME_THICKNESS,
)
from src.recorder.stop_overlay.geometry import (
    clip_step_snippet,
    replay_badge_slot_for_point,
    replay_control_geometry,
    replay_control_slot_for_point,
    replay_frame_badge_origin,
    replay_frame_strip_geometries,
    resolve_replay_frame_monitors,
)
from src.recorder.stop_overlay.recording_stop import RecordingStopOverlay
from src.recorder.stop_overlay.replay_control import ReplayControlOverlay
from src.recorder.stop_overlay.replay_frame import (
    ReplayMonitorFrameOverlay,
    replay_frame_color_for_path,
)
from src.recorder.stop_overlay.uia_status import RecordingUiaStatusOverlay

__all__ = [
    "RecordingStopOverlay",
    "RecordingUiaStatusOverlay",
    "ReplayControlOverlay",
    "ReplayMonitorFrameOverlay",
    "_EDGE_TRIGGER_PX",
    "_ERROR_SHOW_MS",
    "_OVERLAY_MARGIN",
    "_REPLAY_FRAME_BADGE_MARGIN",
    "_REPLAY_FRAME_BADGE_MIN_WIDTH",
    "_REPLAY_FRAME_THICKNESS",
    "clip_step_snippet",
    "replay_badge_slot_for_point",
    "replay_control_geometry",
    "replay_control_slot_for_point",
    "replay_frame_badge_origin",
    "replay_frame_color_for_path",
    "replay_frame_strip_geometries",
    "resolve_replay_frame_monitors",
]
