"""Localhost HTTP server for browsing/deleting run reports under ``runs_dir``.

Browsers cannot delete folders from a ``file://`` page, so the hub opens the
reports index via this loopback server and the page POSTs to ``/api/runs/<id>/delete``.
Bug reports POST to ``/api/runs/<id>/bug`` to zip a run folder onto a network share.
Recording landmark edits POST to ``/api/runs/<id>/events/<n>/landmarks``
(also accepts optional primary-target index swaps).
Recording typed-text edits POST to ``/api/runs/<id>/events/<n>/text``.
Recording expected-outcome edits POST to ``/api/runs/<id>/events/<n>/expected_outcome``.
Recording verify-condition toggles POST to ``/api/runs/<id>/events/<n>/verify_conditions``.
Recording bulk verification toggles POST to ``/api/runs/<id>/verifications``
with ``{"enabled": false}`` to uncheck every step, or ``true`` to check them.
Recording event deletes POST to ``/api/runs/<id>/events/<n>/delete``.
Recording bulk event deletes POST to ``/api/runs/<id>/events/delete`` with
``{"event_indices": [1, 2, ...]}``.
Recording event inserts POST to ``/api/runs/<id>/events/add``.
Recording instruction edits POST to ``/api/runs/<id>/events/<n>/instruction``.
Recording character-target edits POST to ``/api/runs/<id>/events/<n>/char_target``.
Recording step fail-policy edits POST to ``/api/runs/<id>/events/<n>/step_fail_policy``.
Recording YOLO/OCR retry POST to ``/api/runs/<id>/events/<n>/yolo_ocr``.
Recording click-target pick POST to ``/api/runs/<id>/events/<n>/pick_target``.
Recording folder rename POST to ``/api/runs/<id>/rename``.
Recording HTML rebuild POST to ``/api/runs/<id>/rebuild``.
"""

from __future__ import annotations

from src.common.runs_report_server._constants import BUG_REPORT_SHARE_DIR
from src.common.runs_report_server.event_add import add_recording_event
from src.common.runs_report_server.event_delete import (
    delete_recording_event,
    _delete_recording_event_files,
    delete_recording_events,
    purge_recording_event_from_session,
    purge_recording_events_from_session,
    sync_recording_events,
)
from src.common.runs_report_server.event_edits import (
    apply_recording_event_char_target,
    apply_recording_event_expected_outcome,
    apply_recording_event_instruction,
    apply_recording_event_landmarks,
    apply_recording_event_step_fail_policy,
    apply_recording_event_text,
    apply_recording_event_verify_conditions,
    apply_recording_verifications,
)
from src.common.runs_report_server.event_targets import (
    pick_recording_event_target,
    rerun_recording_event_yolo_ocr,
)
from src.common.runs_report_server.run_folders import (
    delete_run_report_folder,
    rebuild_recording_html_report,
    rename_recording_folder,
    resolve_deletable_run_folder,
    zip_run_report_to_bug_share,
)
from src.common.runs_report_server.server import (
    ensure_runs_report_server,
    RunsReportServer,
    stop_runs_report_server,
)

__all__ = [
    "add_recording_event",
    "apply_recording_event_char_target",
    "apply_recording_event_expected_outcome",
    "apply_recording_event_instruction",
    "apply_recording_event_landmarks",
    "apply_recording_event_step_fail_policy",
    "apply_recording_event_text",
    "apply_recording_event_verify_conditions",
    "apply_recording_verifications",
    "BUG_REPORT_SHARE_DIR",
    "delete_recording_event",
    "_delete_recording_event_files",
    "delete_recording_events",
    "delete_run_report_folder",
    "ensure_runs_report_server",
    "pick_recording_event_target",
    "purge_recording_event_from_session",
    "purge_recording_events_from_session",
    "rebuild_recording_html_report",
    "rename_recording_folder",
    "rerun_recording_event_yolo_ocr",
    "resolve_deletable_run_folder",
    "RunsReportServer",
    "stop_runs_report_server",
    "sync_recording_events",
    "zip_run_report_to_bug_share",
]
