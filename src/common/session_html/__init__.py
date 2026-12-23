"""Static HTML reports for session runs, recordings, and the runs index."""

from __future__ import annotations

from src.common.script_helper import recording_event_json_paths
from src.common.session_html.formatting import (
    recording_html_path,
    runs_index_html_path,
    session_html_path,
    _timestamp_clock,
)
from src.common.session_html.pages import (
    refresh_session_html_if_stale,
    write_recording_html_from_run,
    write_runs_index_html,
    write_session_html_from_run,
)
from src.common.session_html.recording_editor import _render_recording_event_html
from src.common.session_html.recording_panels import _typed_text_candidates
from src.common.session_html.session_render import _render_instruction_group_html
from src.common.session_html.verify_conditions import window_verify_check_rows

__all__ = [
    "recording_event_json_paths",
    "recording_html_path",
    "refresh_session_html_if_stale",
    "_render_instruction_group_html",
    "_render_recording_event_html",
    "runs_index_html_path",
    "session_html_path",
    "_timestamp_clock",
    "_typed_text_candidates",
    "window_verify_check_rows",
    "write_recording_html_from_run",
    "write_runs_index_html",
    "write_session_html_from_run",
]
