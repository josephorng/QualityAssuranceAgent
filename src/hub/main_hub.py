"""``MainHub`` window class and ``run_main_hub``."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import customtkinter as ctk

from main import dismiss_nuitka_onefile_splash
from src.common.agent_settings_dialog import clamp_script_font_size
from src.common.runtime_command_dialog import (
    RuntimeCommandHubBridge,
)
# Heavy recorder stack (uia_probe / mss / pynput / vision) is imported lazily in
# ``_ensure_recorder_imports`` so hub window + splash dismiss are not blocked by it.
if TYPE_CHECKING:
    from src.recorder.stop_overlay import (
        RecordingStopOverlay,
        RecordingUiaStatusOverlay,
        ReplayControlOverlay,
        ReplayMonitorFrameOverlay,
    )
from src.hub.state import (
    _read_hub_ui_state,
)
from src.hub.startup import StartupMixin
from src.hub.script_editor import ScriptEditorMixin
from src.hub.smart_mode import SmartModeMixin
from src.hub.layout import LayoutMixin
from src.hub.queue_panel import QueuePanelMixin
from src.hub.step_picker import StepPickerMixin
from src.hub.status import StatusMixin
from src.hub.run_buttons import RunButtonsMixin
from src.hub.recording import RecordingMixin
from src.hub.recording_analysis import RecordingAnalysisMixin
from src.hub.replay_overlay import ReplayOverlayMixin
from src.hub.replay_edit import ReplayEditMixin
from src.hub.worker_runs import WorkerRunsMixin


class MainHub(
    StartupMixin,
    ScriptEditorMixin,
    SmartModeMixin,
    LayoutMixin,
    QueuePanelMixin,
    StepPickerMixin,
    StatusMixin,
    RunButtonsMixin,
    RecordingMixin,
    RecordingAnalysisMixin,
    ReplayOverlayMixin,
    ReplayEditMixin,
    WorkerRunsMixin,
    ctk.CTk,
):
    def __init__(self) -> None:
        super().__init__()
        self.title("電腦使用代理")
        self.geometry("960x620")
        self.minsize(880, 680)
        # Show a real window ASAP, then dismiss Nuitka splash. Heavy recorder imports
        # and saved-script restore are deferred until after mainloop starts.
        self.update_idletasks()
        try:
            dismiss_nuitka_onefile_splash()
        except Exception:
            pass

        hub = _read_hub_ui_state()
        self._pending_hub_restore = hub
        self._remember_monitor_indices: list[int] = list(hub["selected_monitor_indices"])
        self._appearance_dark = bool(hub["appearance_dark"])
        self._script_font_size = clamp_script_font_size(hub.get("script_font_size", 14))
        self._use_tool_cache = bool(hub.get("use_tool_cache", False))
        self._skip_verification = bool(hub.get("skip_verification", False))
        self._recording_hotkey_enabled = bool(hub.get("recording_hotkey_enabled", True))
        ctk.set_appearance_mode("dark" if self._appearance_dark else "light")
        ctk.set_default_color_theme("dark-blue")
        # Undo any previously saved whole-app widget scaling from the old setting.
        ctk.set_widget_scaling(1.0)

        self._script_path: Path | None = None
        self._smart_goal_path: Path | None = None
        # When set, Save writes here (step-mode transcript under runs_dir); not a user-opened script.
        self._runtime_commands_cache_path: Path | None = None
        self._worker_thread: threading.Thread | None = None
        self._bridge: RuntimeCommandHubBridge | None = None
        self._worker_outcome: tuple[str, str] = ("ok", "")
        self._user_requested_stop = False
        self._stop_cancel_remaining = 0


        self._post_run_unlink: Path | None = None
        self._script_controls: list[Any] = []
        self._smart_controls: list[Any] = []
        self._queue_controls: list[Any] = []
        self._queue_item_controls: list[Any] = []
        self._queue_paths: list[Path] = []
        self._queue_enabled: list[bool] = []
        self._queue_selected: int | None = None
        self._queue_mode_active = False
        self._queue_results: list[tuple[str, str]] = []
        self._queue_status_by_index: dict[int, str] = {}
        self._queue_run_root_by_index: dict[int, Path] = {}
        self._script_step_status_by_line: dict[int, str] = {}
        self._script_step_line_numbers: list[int] = []
        self._script_step_status_baseline = "\n"
        self._last_report_html: Path | None = None
        self._last_run_was_script_mode = False
        self._last_script_run_folder: str | None = None
        self._active_run_root: Path | None = None
        self._report_write_threads: list[threading.Thread] = []
        self._smart_baseline = "\n"

        # Recorder stack is filled in ``_finish_deferred_recorder_init`` (after mainloop).
        self._recorder_ready = False
        self._recording_session: Any = None
        self._recording_hotkey: Any = None
        self._recording_stop_overlay: RecordingStopOverlay | None = None
        self._recording_uia_status_overlay: RecordingUiaStatusOverlay | None = None
        self._replay_overlay: ReplayControlOverlay | None = None
        self._replay_monitor_frames: ReplayMonitorFrameOverlay | None = None
        self._step_rerecord: Any = None
        self._active_recording_dir: Path | None = None
        self._replay_step_instructions: list[str] = []
        self._replay_event_indices: list[int | None] = []
        self._replay_nav_index: int | None = None
        self._replay_nav_held = False
        self._replay_step_errors: dict[int, str] = {}
        self._replay_hold_for_error = False
        self._replay_run_index = 0
        self._pending_replay_delete: tuple[int, int] | None = None
        self._retry_countdown_after_id: str | None = None
        self._retry_countdown_left = 0
        self._track_script_step_status = False
        self._active_replay_event_index: int | None = None
        self._replay_progress_phase = ""
        self._replay_progress_phase_before_pause = ""
        self._replay_progress_path = ""
        self._replay_progress_efp_target = ""
        self._replay_progress_yolo_ocr_target = ""
        self._replay_elapsed_base_s = 0.0
        self._replay_elapsed_segment_started_at: float | None = None
        self._replay_elapsed_after_id: str | None = None
        self._replay_progress_step_index: int | None = None
        self._recording_analysis_thread: threading.Thread | None = None
        self._recording_finalize_thread: threading.Thread | None = None
        self._vision_prefetch: Any = None
        self._analysis_cancel_event = threading.Event()
        self._suppress_script_cache_sync = False
        self._sync_cache_after_id: str | None = None
        self._suppress_smart_cache_sync = False
        self._smart_sync_cache_after_id: str | None = None
        self._script_baseline = "\n"
        self._record_btn: ctk.CTkButton | None = None
        self._recording_report_btn: ctk.CTkButton | None = None
        self._analyze_recording_btn: ctk.CTkButton | None = None
        self._analysis_progress_frame: ctk.CTkFrame | None = None
        self._analysis_progress: ctk.CTkProgressBar | None = None
        self._analysis_elapsed_label: ctk.CTkLabel | None = None
        self._analysis_elapsed_after_id: str | None = None
        self._analysis_elapsed_started_at: float | None = None
        # Combined post-recording bar: vision prefetch + analysis as one 0→100%.
        self._post_rec_prefetch_weight = 0
        self._post_rec_prefetch_done = 0
        self._post_rec_analysis_weight = 0
        self._post_rec_analysis_done = 0

        self._build_header()
        # Pack bottom chrome first so the expanding script section cannot clip it
        # when the window is restored (not maximized).
        self._build_status()
        self._build_actions_row()
        self._build_script_section()

        # Saved script/queue/smart restore + recorder import after first paint.
        self._mark_script_clean()
        self._apply_script_editor_lock()
        if self._record_btn is not None:
            self._record_btn.configure(state="disabled")
        self._status.configure(text="正在載入…")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(1, self._finish_deferred_hub_startup)


def run_main_hub() -> None:
    app = MainHub()
    app.update_idletasks()
    dismiss_nuitka_onefile_splash()
    # Retry hide after the Tk loop is live — parent may recreate/repaint layered splash.
    app.after(200, dismiss_nuitka_onefile_splash)
    app.after(1000, dismiss_nuitka_onefile_splash)
    app.mainloop()
