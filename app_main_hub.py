"""CustomTkinter hub: runs from an opened script file or step-by-step when no file is set."""

from __future__ import annotations

import asyncio
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import customtkinter as ctk
from tkinter import filedialog
import tkinter as tk

from main import analyze_screen_recording, dismiss_nuitka_onefile_splash, prepare_run_session, run_coordinator_sync
from src.common.agent_settings_dialog import clamp_script_font_size, open_agent_settings_dialog
from src.common.ctk_dialogs import (
    collect_recording_analysis_timing_rows,
    confirm_ctk_message,
    format_recording_analysis_done_message,
    prompt_append_recording_instructions,
    prompt_script_continue_or_end,
    prompt_unsaved_script_changes,
    show_ctk_message,
)
from src.common.folder_dialogs import ask_directories
from src.common.io_utils import append_text, pop_last_nonempty_line, read_json, write_json
from src.common.run_control import (
    active_step_event_index,
    active_step_index,
    active_step_instruction,
    is_paused,
    notify_active_step,
    pause_run,
    peek_pending_step_jump,
    request_step_jump,
    set_pause_at_step,
    set_pause_at_step_callback,
    set_pointer_target_callback,
    set_step_progress_callback,
    set_step_targets_callback,
    set_step_vision_path_callback,
    step_is_busy,
    step_progress_phase,
    step_targets,
    step_vision_path,
    take_pending_step_jump,
    reset_run_control,
    resume_run,
    set_active_step_callback,
    set_script_steps_callback,
    set_step_status_callback,
    step_error,
    step_errors,
    wait_while_paused_blocking,
)
from src.common.run_state import (
    get_run_state_manager,
    unique_named_run_folder,
    unique_run_folder_name,
)
from src.common.session_html import write_runs_index_html
from src.common.runs_report_server import (
    apply_recording_event_instruction,
    apply_recording_event_step_fail_policy,
    apply_recording_event_verify_conditions,
    delete_recording_event,
    ensure_runs_report_server,
    rename_recording_folder,
    stop_runs_report_server,
)
from src.common.session_report import should_write_session_report, write_session_report
from src.common.runtime_command_dialog import (
    RuntimeCommandHubBridge,
    consume_runtime_user_ended_at_prompt,
    reset_runtime_user_ended_at_prompt,
)
from src.common.runtime_context import SKIP_VERIFICATION_ENV, USE_TOOL_CACHE_ENV
from src.common.script_helper import (
    collect_recording_instruction_event_indices,
    collect_recording_instructions,
    collect_recording_script_text,
    executable_source_line_numbers,
    format_script_lines_with_outcomes,
    is_recording_script_path,
    is_runnable_script_path,
    load_runnable_script_text,
    parse_executable_lines_from_text,
    partition_recording_dirs,
    recording_run_dir,
    resolve_runnable_script_path,
    script_display_name,
    step_1based_from_source_line,
)
from src.common.smart_mode import normalize_smart_goal, resolve_hub_run_mode
from src.common.settings import (
    ROOT_DIR,
    apply_startup_triton_probe,
    apply_startup_vllm_host_probe,
    load_settings,
    reports_serve_root,
)
# Heavy recorder stack (uia_probe / mss / pynput / vision) is imported lazily in
# ``_ensure_recorder_imports`` so hub window + splash dismiss are not blocked by it.
if TYPE_CHECKING:
    from src.recorder.capture import RecordingSession
    from src.recorder.hotkey import RECORDING_HOTKEY_DISPLAY, RecordingHotkeyManager
    from src.recorder.rerecord_step import (
        EmptyRerecordError,
        RerecordMode,
        StepRerecordSession,
        event_kind_is_rerecordable,
    )
    from src.recorder.stop_overlay import (
        RecordingStopOverlay,
        RecordingUiaStatusOverlay,
        ReplayControlOverlay,
        ReplayMonitorFrameOverlay,
    )
    from src.recorder.models import RecordedEvent
    from src.recorder.vision_prefetch import VisionPrefetchWorker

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

# Step-mode runtime command transcript (append during run); not hub UI preferences.
_RUNTIME_COMMAND_TRANSCRIPT_NAME = "runtime_commands_cache.txt"
_RUNTIME_COMMAND_LABEL = "逐步執行命令"
_SMART_GOAL_CACHE_NAME = "smart_goal_cache.txt"
_SMART_GOAL_CACHE_LABEL = "智能模式目標暫存"
_HUB_UI_STATE_NAME = "hub_ui.json"
_HUB_UI_VERSION = 3
_MODE_TAB_SINGLE = "單一腳本"
_MODE_TAB_QUEUE = "佇列執行"
_MODE_TAB_SMART = "智能模式"
_HUB_HIDE_SETTLE_SECONDS = 0.4

_RECORDING_FOLDER_RENAME_ERRORS = {
    "invalid run name": "資料夾名稱無效（不可為空白，也不可含 \\ / : * ? \" < > |）。",
    "a folder with that name already exists": "已有相同名稱的資料夾。",
    "run folder not found": "找不到錄製資料夾。",
    "invalid run id": "找不到錄製資料夾。",
    "name must be a string": "資料夾名稱無效。",
}


def _recording_folder_rename_error_text(exc: BaseException) -> str:
    text = str(exc).strip()
    return _RECORDING_FOLDER_RENAME_ERRORS.get(text, f"無法重新命名資料夾：{text}")


def _resolved_path_key(path: Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def _path_is_recording_folder(path: Path, folder_key: str) -> bool:
    """True when ``path`` is the recording folder (or legacy script.txt inside it)."""
    key = _resolved_path_key(path)
    if key == folder_key:
        return True
    resolved = Path(key)
    return resolved.name == "script.txt" and str(resolved.parent) == folder_key


def _default_hub_ui_dict() -> dict[str, Any]:
    return {
        "version": _HUB_UI_VERSION,
        "appearance_dark": True,
        "script_font_size": 14,
        "selected_monitor_indices": [],
        "last_script_path": None,
        "last_smart_goal_path": None,
        "selected_mode": _MODE_TAB_SINGLE,
        "use_tool_cache": False,
        "recording_hotkey_enabled": True,
        "skip_verification": False,
        "queue_script_paths": [],
        "queue_script_enabled": [],
    }


def _coerce_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [x for x in value if isinstance(x, str) and x.strip()]


def _coerce_bool_list(value: Any) -> list[bool]:
    if not isinstance(value, list):
        return []
    return [bool(x) for x in value]


def _coerce_int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    out: list[int] = []
    for x in value:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def _normalize_hub_ui_state(raw: Any) -> dict[str, Any]:
    base = _default_hub_ui_dict()
    if not isinstance(raw, dict):
        return base
    base["version"] = int(raw.get("version", _HUB_UI_VERSION))
    base["appearance_dark"] = bool(raw.get("appearance_dark", True))
    if "script_font_size" in raw:
        base["script_font_size"] = clamp_script_font_size(raw.get("script_font_size"))
    elif "ui_scale" in raw:
        # Migrate legacy whole-app scale into editor point size (base 14).
        try:
            legacy_scale = float(raw.get("ui_scale") or 1.0)
        except (TypeError, ValueError):
            legacy_scale = 1.0
        base["script_font_size"] = clamp_script_font_size(14 * legacy_scale)
    else:
        base["script_font_size"] = 14
    base["selected_monitor_indices"] = _coerce_int_list(raw.get("selected_monitor_indices"))
    lsp = raw.get("last_script_path")
    base["last_script_path"] = lsp if isinstance(lsp, str) or lsp is None else None
    lsg = raw.get("last_smart_goal_path")
    base["last_smart_goal_path"] = lsg if isinstance(lsg, str) or lsg is None else None
    selected_mode = raw.get("selected_mode")
    if selected_mode in (_MODE_TAB_SINGLE, _MODE_TAB_QUEUE, _MODE_TAB_SMART):
        base["selected_mode"] = selected_mode
    base["use_tool_cache"] = bool(raw.get("use_tool_cache", False))
    base["recording_hotkey_enabled"] = bool(raw.get("recording_hotkey_enabled", True))
    base["skip_verification"] = bool(
        raw.get("skip_verification", raw.get("queue_skip_verification", False))
    )
    base["queue_script_paths"] = _coerce_str_list(raw.get("queue_script_paths"))
    enabled = _coerce_bool_list(raw.get("queue_script_enabled"))
    if len(enabled) != len(base["queue_script_paths"]):
        enabled = [True] * len(base["queue_script_paths"])
    base["queue_script_enabled"] = enabled
    return base


def _read_hub_ui_state() -> dict[str, Any]:
    try:
        path = Path(load_settings().runs_dir) / _HUB_UI_STATE_NAME
        return _normalize_hub_ui_state(read_json(path, {}))
    except (OSError, ValueError, TypeError):
        return _default_hub_ui_dict()


def _hub_ui_state_path() -> Path:
    return Path(load_settings().runs_dir) / _HUB_UI_STATE_NAME


@dataclass
class _WorkerArgs:
    run_mode: str
    eye_monitor_indices: list[int]
    script_raw: str
    script_disk_path: Path | None
    run_folder_name: str | None = None
    use_tool_cache: bool = False
    skip_verification: bool = False
    queue_paths: list[Path] | None = None
    # Original UI indices aligned with queue_paths (for mid-queue starts / status icons).
    queue_path_indices: list[int] | None = None
    smart_goal: str = ""
    # 0-based script step to jump to before the first process_step.
    start_step_index: int = 0
    # 0-based script step to pause before (one-shot); None = no breakpoint.
    pause_at_step_index: int | None = None

    @property
    def step_mode(self) -> bool:
        """Backward-compatible alias for runtime command mode."""
        return self.run_mode == "runtime"


def _path_is_runnable_with_timeout(path: Path, timeout_s: float = 2.0) -> tuple[bool, float]:
    """Check runnable path without hanging the UI on dead UNC / slow disks."""
    box: list[bool] = [False]

    def _work() -> None:
        try:
            box[0] = bool(is_runnable_script_path(path))
        except Exception:
            box[0] = False

    t0 = time.perf_counter()
    thread = threading.Thread(target=_work, daemon=True, name="path-runnable-check")
    thread.start()
    thread.join(timeout_s)
    elapsed = time.perf_counter() - t0
    if thread.is_alive():
        return False, elapsed
    return box[0], elapsed


class MainHub(ctk.CTk):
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

    def _finish_deferred_hub_startup(self) -> None:
        """Kick off restore I/O + recorder init without blocking first paint."""
        hub = getattr(self, "_pending_hub_restore", None) or _default_hub_ui_dict()
        self._pending_hub_restore = None
        self._status.configure(text="正在載入錄製元件…")
        self._start_startup_probes()
        # Recorder stack on a worker so GlobalHotKeys / session setup cannot freeze Tk.
        threading.Thread(
            target=self._build_recorder_stack_worker,
            daemon=True,
            name="hub-recorder-init",
        ).start()
        # Path checks + recording script text load can take minutes on slow VM disks.
        threading.Thread(
            target=self._prepare_hub_restore_worker,
            args=(hub,),
            daemon=True,
            name="hub-restore",
        ).start()

    def _prepare_hub_restore_worker(self, hub: dict[str, Any]) -> None:
        """Resolve saved paths and load script text off the UI thread."""
        payload: dict[str, Any] = {
            "selected_mode": hub.get("selected_mode"),
            "script_path": None,
            "script_text": None,
            "smart_path": None,
            "smart_text": None,
            "queue_paths": [],
            "queue_enabled": [],
            "queue_missing": [],
        }

        last_script = hub.get("last_script_path")
        if isinstance(last_script, str) and last_script.strip():
            p = resolve_runnable_script_path(Path(last_script))
            ok, _check_s = _path_is_runnable_with_timeout(p, timeout_s=2.0)
            if ok:
                try:
                    text = load_runnable_script_text(p)
                except OSError:
                    text = ""
                payload["script_path"] = p
                payload["script_text"] = text

        last_smart = hub.get("last_smart_goal_path")
        if isinstance(last_smart, str) and last_smart.strip():
            sp = Path(last_smart)
            smart_box: list[bool] = [False]

            def _smart_file() -> None:
                try:
                    smart_box[0] = sp.is_file()
                except OSError:
                    smart_box[0] = False

            th = threading.Thread(target=_smart_file, daemon=True)
            th.start()
            th.join(2.0)
            smart_ok = (not th.is_alive()) and smart_box[0]
            if smart_ok:
                try:
                    payload["smart_path"] = sp
                    payload["smart_text"] = sp.read_text(encoding="utf-8")
                except OSError:
                    pass

        restored_queue: list[Path] = []
        restored_enabled: list[bool] = []
        restored_missing: list[bool] = []
        saved_enabled = hub.get("queue_script_enabled", [])
        for i, raw_path in enumerate(hub.get("queue_script_paths", [])):
            if not str(raw_path).strip():
                continue
            p = resolve_runnable_script_path(Path(raw_path))
            ok, _check_s = _path_is_runnable_with_timeout(p, timeout_s=1.0)
            # Keep the path even when the check times out so the user can retry later.
            restored_queue.append(p)
            restored_missing.append(not ok)
            if isinstance(saved_enabled, list) and i < len(saved_enabled):
                restored_enabled.append(bool(saved_enabled[i]))
            else:
                restored_enabled.append(True)
        payload["queue_paths"] = restored_queue
        payload["queue_enabled"] = restored_enabled
        payload["queue_missing"] = restored_missing
        try:
            self.after(0, lambda: self._apply_prepared_hub_restore(payload))
        except Exception:
            pass

    def _apply_prepared_hub_restore(self, payload: dict[str, Any]) -> None:
        """Apply background-prepared restore data on the Tk thread."""
        script_path = payload.get("script_path")
        script_text = payload.get("script_text")
        if isinstance(script_path, Path) and isinstance(script_text, str):
            self._apply_script_editor_content(script_path, script_text)
        elif self._script_path is None:
            self._try_load_last_runtime_command_cache()
        self._mark_script_clean()
        self._apply_script_editor_lock()

        smart_path = payload.get("smart_path")
        smart_text = payload.get("smart_text")
        if isinstance(smart_path, Path) and isinstance(smart_text, str):
            self._smart_goal_path = smart_path
            self._suppress_smart_cache_sync = True
            try:
                self._smart_text.delete("0.0", "end")
                self._smart_text.insert("0.0", smart_text)
                self._reset_textbox_undo(self._smart_text)
            finally:
                self._suppress_smart_cache_sync = False
            self._refresh_smart_path_label()
            self._mark_smart_clean()
        elif self._smart_goal_path is None:
            self._try_load_smart_goal_cache()

        queue_paths = payload.get("queue_paths") or []
        queue_enabled = payload.get("queue_enabled") or []
        queue_missing = payload.get("queue_missing")
        if isinstance(queue_paths, list):
            self._queue_paths = [Path(p) for p in queue_paths]
            self._queue_enabled = [bool(x) for x in queue_enabled]
            missing_flags = None
            if isinstance(queue_missing, list) and len(queue_missing) == len(self._queue_paths):
                missing_flags = [bool(x) for x in queue_missing]
            self._refresh_queue_list(missing_flags=missing_flags)

        selected_mode = payload.get("selected_mode")
        if selected_mode in (_MODE_TAB_SINGLE, _MODE_TAB_QUEUE, _MODE_TAB_SMART):
            try:
                self._mode_tabs.set(selected_mode)
            except Exception:
                pass
        self._sync_tool_cache_checkbox_for_mode()

    def _apply_script_editor_content(self, path: Path, text: str) -> None:
        """Set editor path + text without re-reading disk (used by async restore)."""
        p = resolve_runnable_script_path(Path(path))
        self._script_path = p
        self._runtime_commands_cache_path = None
        self._suppress_script_cache_sync = True
        try:
            self._script_text.configure(state="normal")
            self._script_text.delete("0.0", "end")
            self._script_text.insert("0.0", text)
            self._reset_textbox_undo(self._script_text)
        finally:
            self._suppress_script_cache_sync = False
        self._clear_script_step_statuses()
        self._refresh_script_line_numbers()
        self._refresh_script_path_label()
        self._mark_script_clean()
        self._apply_script_editor_lock()
        self._refresh_record_button_idle_label()
        self._reset_script_step_entry()
        self._persist_hub_ui_state()

    def _build_recorder_stack_worker(self) -> None:
        """Construct recorder objects off the UI thread; marshal attach via after()."""
        if self._recorder_ready:
            return
        _ensure_recorder_imports()
        session = RecordingSession()
        hotkey = RecordingHotkeyManager()
        step_rerecord = StepRerecordSession()
        vision_prefetch = VisionPrefetchWorker(max_workers=1)
        try:
            self.after(
                0,
                lambda: self._attach_recorder_stack(
                    session, hotkey, step_rerecord, vision_prefetch
                ),
            )
        except Exception:
            pass

    def _attach_recorder_stack(
        self,
        session: Any,
        hotkey: Any,
        step_rerecord: Any,
        vision_prefetch: Any,
    ) -> None:
        if self._recorder_ready:
            return
        self._recording_session = session
        self._recording_session.set_on_event(self._on_recording_event)
        self._recording_session.set_on_uia_status(self._on_recording_uia_status)
        self._recording_hotkey = hotkey
        self._step_rerecord = step_rerecord
        # Live capture must stay serial: parallel YOLO+OCR twins during scroll
        # bursts have hard-killed the process (exit 1, no Python crash log).
        self._vision_prefetch = vision_prefetch
        self._recorder_ready = True
        if self._recording_hotkey_enabled:
            self._recording_hotkey.register(self._schedule_toggle_recording)
        if self._record_btn is not None and self._worker_thread is None:
            self._record_btn.configure(state="normal")
        # Don't clobber an in-flight probe status string.
        current = ""
        try:
            current = str(self._status.cget("text") or "")
        except Exception:
            current = ""
        if current.startswith("正在載入"):
            self._status.configure(text="正在檢查 vLLM 與 Triton…")

    def _start_startup_probes(self) -> None:
        results: queue.SimpleQueue[tuple[bool, str, bool, str]] = queue.SimpleQueue()

        def work() -> None:
            vllm_ok, vllm_message = apply_startup_vllm_host_probe()
            triton_ok, triton_message = apply_startup_triton_probe()
            results.put(
                (vllm_ok, vllm_message, triton_ok, triton_message)
            )

        def poll_results() -> None:
            try:
                result = results.get_nowait()
            except queue.Empty:
                self.after(50, poll_results)
                return
            self._on_startup_probes_done(*result)

        threading.Thread(target=work, daemon=True).start()
        self.after(50, poll_results)

    def _on_startup_probes_done(
        self,
        vllm_ok: bool,
        vllm_message: str,
        triton_ok: bool,
        triton_message: str,
    ) -> None:
        message = f"{vllm_message} | {triton_message}"
        if not vllm_ok:
            self._status.configure(text=message, text_color=("#b91c1c", "#f87171"))
        elif not triton_ok:
            self._status.configure(text=message, text_color=("#b45309", "#fbbf24"))
        else:
            self._status.configure(text=message, text_color=("gray20", "gray65"))

    def _refresh_script_path_label(self) -> None:
        if self._script_path is not None:
            display = script_display_name(self._script_path)
            if is_recording_script_path(self._script_path):
                self._script_path_label.configure(
                    text=f"{display}（錄製，唯讀 — 請在錄製紀錄頁編輯）"
                )
            else:
                self._script_path_label.configure(text=str(self._script_path.resolve()))
        elif self._runtime_commands_cache_path is not None:
            self._script_path_label.configure(text=_RUNTIME_COMMAND_LABEL)
        else:
            self._script_path_label.configure(text="未載入檔案")

    def _is_recording_script_open(self) -> bool:
        return self._script_path is not None and is_recording_script_path(self._script_path)

    def _can_continue_recording(self) -> bool:
        """Append into the open recording only while on 單一腳本."""
        try:
            selected = self._mode_tabs.get()
        except Exception:
            selected = _MODE_TAB_SINGLE
        return selected == _MODE_TAB_SINGLE and self._is_recording_script_open()

    def _record_button_idle_label(self) -> str:
        return "繼續錄製" if self._can_continue_recording() else "開始錄製"

    def _refresh_record_button_idle_label(self) -> None:
        if self._record_btn is None:
            return
        session = self._recording_session
        if (session is not None and session.is_active()) or self._is_recording_finalizing():
            return
        if self._is_analysis_running():
            return
        try:
            self._record_btn.configure(text=self._record_button_idle_label())
        except Exception:
            pass

    def _apply_script_editor_lock(self) -> None:
        """Recording review HTML is the only editor; hub shows a read-only preview."""
        if not hasattr(self, "_script_text"):
            return
        read_only = self._is_recording_script_open()
        self._script_text.configure(state="disabled" if read_only else "normal")
        self._refresh_script_toolbar_for_recording()

    def _refresh_script_toolbar_for_recording(self) -> None:
        """Toggle save / report buttons for recording vs plain script."""
        recording = self._is_recording_script_open()
        clear_btn = getattr(self, "_script_clear_btn", None)
        save_btn = getattr(self, "_script_save_btn", None)
        save_as_btn = getattr(self, "_script_save_as_btn", None)
        report_btn = self._recording_report_btn

        def _pack_before_clear(btn: Any) -> None:
            if btn is None or btn.winfo_ismapped():
                return
            if clear_btn is not None:
                btn.pack(side="left", padx=(0, 8), before=clear_btn)
            else:
                btn.pack(side="left", padx=(0, 8))

        if recording:
            if save_btn is not None:
                save_btn.pack_forget()
            if save_as_btn is not None:
                save_as_btn.pack_forget()
            _pack_before_clear(report_btn)
        else:
            if report_btn is not None:
                report_btn.pack_forget()
            _pack_before_clear(save_btn)
            _pack_before_clear(save_as_btn)

    def _on_open_recording_report(self) -> None:
        if not self._is_recording_script_open() or self._script_path is None:
            return
        rec = recording_run_dir(self._script_path)
        if rec is None:
            return
        self._open_recording_review_html(rec, rec.name)

    def _load_script_into_editor(self, path: Path) -> None:
        """Load a script file or recording folder into the single-script editor."""
        p = resolve_runnable_script_path(Path(path))
        self._script_path = p
        self._runtime_commands_cache_path = None
        try:
            text = load_runnable_script_text(p)
        except OSError:
            text = ""
        self._suppress_script_cache_sync = True
        try:
            self._script_text.configure(state="normal")
            self._script_text.delete("0.0", "end")
            self._script_text.insert("0.0", text)
            self._reset_textbox_undo(self._script_text)
        finally:
            self._suppress_script_cache_sync = False
        self._clear_script_step_statuses()
        self._refresh_script_line_numbers()
        self._refresh_script_path_label()
        self._mark_script_clean()
        self._apply_script_editor_lock()
        self._refresh_record_button_idle_label()
        self._reset_script_step_entry()
        self._persist_hub_ui_state()

    def _refresh_open_recording_script_preview(
        self,
        *,
        prefer_step_1based: int | None = None,
    ) -> None:
        """Reload the 單一腳本 preview from disk after a recording repair.

        Keeps the open path and step picker; skips when the open script is not
        the recording being repaired.
        """
        try:
            textbox = object.__getattribute__(self, "_script_text")
            script_path = object.__getattribute__(self, "_script_path")
        except AttributeError:
            return
        if textbox is None or script_path is None:
            return
        if not self._is_recording_script_open():
            return
        rec = recording_run_dir(script_path)
        if rec is None:
            return
        try:
            active = object.__getattribute__(self, "_active_recording_dir")
        except AttributeError:
            active = None
        if active is not None:
            try:
                if _resolved_path_key(Path(active)) != _resolved_path_key(rec):
                    return
            except Exception:
                return
        try:
            text = load_runnable_script_text(rec)
        except OSError:
            return

        kept_step = prefer_step_1based
        if kept_step is None:
            try:
                entry = object.__getattribute__(self, "_script_step_entry")
            except AttributeError:
                entry = None
            if entry is not None:
                try:
                    raw = entry.get().strip()
                    if raw:
                        kept_step = int(raw)
                except ValueError:
                    kept_step = None
            try:
                nav = object.__getattribute__(self, "_replay_nav_index")
            except AttributeError:
                nav = None
            if kept_step is None and isinstance(nav, int):
                kept_step = int(nav) + 1

        self._suppress_script_cache_sync = True
        try:
            textbox.configure(state="normal")
            textbox.delete("0.0", "end")
            textbox.insert("0.0", text)
            self._reset_textbox_undo(textbox)
        finally:
            self._suppress_script_cache_sync = False
        self._apply_script_editor_lock()
        self._clear_script_step_statuses()
        if getattr(self, "_track_script_step_status", False):
            self._script_step_status_baseline = self._script_editor_normalized_text()
        self._refresh_script_line_numbers()
        self._mark_script_clean()
        if kept_step is not None and kept_step >= 1:
            self._set_script_step_entry_value(kept_step)
        else:
            self._highlight_script_step(1)

    def _validate_recording_folder_for_script(self, folder: Path) -> Path | None:
        """Return the recording folder if it is a valid recording, else None."""
        run_dir = Path(folder)
        if not self._is_recording_folder(run_dir):
            return None
        return run_dir

    def _ask_recording_directory(self, *, title: str) -> Path | None:
        folders = self._ask_recording_directories(title=title, allow_multiple=False)
        if not folders:
            return None
        return folders[0]

    def _ask_recording_directories(
        self, *, title: str, allow_multiple: bool = True
    ) -> list[Path]:
        settings = load_settings()
        initial = Path(settings.recordings_dir)
        initialdir = str(initial) if initial.is_dir() else str(ROOT_DIR)
        if allow_multiple:
            return ask_directories(parent=self, title=title, initialdir=initialdir)
        folder = filedialog.askdirectory(
            parent=self,
            title=title,
            initialdir=initialdir,
        )
        if not folder:
            return []
        return [Path(folder)]

    def _try_load_last_runtime_command_cache(self) -> None:
        """If no script file is open, show the last runtime command cache for editing and Save."""
        if self._script_path is not None:
            return
        settings = load_settings()
        cache_path = Path(settings.runs_dir) / _RUNTIME_COMMAND_TRANSCRIPT_NAME
        if not cache_path.is_file():
            return
        raw = cache_path.read_text(encoding="utf-8")
        if not raw.strip():
            return
        self._runtime_commands_cache_path = cache_path
        self._suppress_script_cache_sync = True
        try:
            self._script_text.delete("0.0", "end")
            self._script_text.insert("0.0", raw)
            self._reset_textbox_undo(self._script_text)
        finally:
            self._suppress_script_cache_sync = False
        self._refresh_script_path_label()
        self._mark_script_clean()

    def _append_runtime_command_to_script_view(self, cmd: str) -> None:
        """Underlying Tk Text ignores ``insert`` while the widget is ``disabled`` (as during a run)."""
        self._script_text.configure(state="normal")
        self._script_text.insert("end", cmd + "\n")
        self._script_text.configure(state="disabled")
        self._mark_script_clean()
        # Keep prior step icons; treat the appended runtime line as part of the status baseline.
        self._script_step_status_baseline = self._script_editor_normalized_text()
        self._refresh_script_line_numbers()

    def _pop_last_runtime_command_from_cache(self) -> None:
        p = self._runtime_commands_cache_path
        if p is None:
            return
        pop_last_nonempty_line(p)
        self._script_text.configure(state="normal")
        self._script_text.delete("0.0", "end")
        if p.is_file():
            self._script_text.insert("0.0", p.read_text(encoding="utf-8"))
        self._reset_textbox_undo(self._script_text)
        self._script_text.configure(state="disabled")
        self._mark_script_clean()
        self._prune_script_step_statuses_to_current_text()

    def _pop_last_runtime_command_from_script_file(self) -> None:
        p = self._script_path
        if p is None:
            return
        pop_last_nonempty_line(p)
        self._script_text.configure(state="normal")
        self._script_text.delete("0.0", "end")
        if p.is_file():
            self._script_text.insert("0.0", p.read_text(encoding="utf-8"))
        self._reset_textbox_undo(self._script_text)
        self._script_text.configure(state="disabled")
        self._mark_script_clean()
        self._prune_script_step_statuses_to_current_text()

    def _refresh_runtime_script_text_from_cache(self) -> None:
        """After a runtime-command run, reload the cache file into the script textbox (disk is source of truth)."""
        p = self._runtime_commands_cache_path
        if p is None or not p.is_file():
            return
        self._suppress_script_cache_sync = True
        try:
            self._script_text.delete("0.0", "end")
            self._script_text.insert("0.0", p.read_text(encoding="utf-8"))
            self._reset_textbox_undo(self._script_text)
        finally:
            self._suppress_script_cache_sync = False
        self._refresh_script_path_label()
        self._mark_script_clean()
        self._prune_script_step_statuses_to_current_text()

    def _sync_script_text_to_runtime_cache(self) -> bool:
        """Write the script textbox to runtime_commands_cache.txt when no script file is open."""
        if self._script_path is not None:
            return False
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return False
        cache_path = self._runtime_command_transcript_path()
        self._runtime_commands_cache_path = cache_path
        body = self._script_text.get("0.0", "end").rstrip() + "\n"
        cache_path.write_text(body, encoding="utf-8")
        self._refresh_script_path_label()
        self._mark_script_clean()
        return True

    def _script_editor_normalized_text(self) -> str:
        return self._script_text.get("0.0", "end").rstrip() + "\n"

    def _mark_script_clean(self) -> None:
        self._script_baseline = self._script_editor_normalized_text()

    def _is_script_dirty(self) -> bool:
        if self._is_recording_script_open():
            return False
        return self._script_editor_normalized_text() != self._script_baseline

    def _confirm_proceed_with_unsaved_script(self) -> bool:
        """If the script editor has unsaved edits, prompt; return True when the action may proceed."""
        if not self._is_script_dirty():
            return True
        choice = prompt_unsaved_script_changes(self)
        if choice == "cancel":
            return False
        if choice == "discard":
            return True
        return self._script_save()

    def _confirm_proceed_before_new_script(self) -> bool:
        """Before clearing the editor (開新檔案), confirm save when content is not on disk."""
        if not self._script_editor_normalized_text().strip():
            return True
        if self._script_path is not None:
            if not self._is_script_dirty():
                return True
            return self._confirm_proceed_with_unsaved_script()
        if self._is_script_dirty():
            message = "腳本尚未存成檔案，且內容已變更。要另存為檔案嗎？"
        else:
            message = "腳本尚未存成檔案（目前僅存在執行命令暫存）。要另存為檔案嗎？"
        choice = prompt_unsaved_script_changes(
            self, message=message, save_button_text="另存新檔"
        )
        if choice == "cancel":
            return False
        if choice == "discard":
            return True
        return self._script_save_as()

    def _on_mode_tab_changed(self) -> None:
        try:
            selected = self._mode_tabs.get()
        except Exception:
            return
        self._persist_hub_ui_state()
        self._sync_tool_cache_checkbox_for_mode()
        self._refresh_record_button_idle_label()
        if selected != _MODE_TAB_QUEUE:
            return
        if self._confirm_proceed_with_unsaved_script():
            return
        try:
            self._mode_tabs.set(_MODE_TAB_SINGLE)
        except Exception:
            pass
        self._refresh_record_button_idle_label()

    def _refresh_smart_path_label(self) -> None:
        if self._smart_goal_path is not None:
            self._smart_path_label.configure(text=str(self._smart_goal_path.resolve()))
        elif self._smart_editor_normalized_text().strip():
            self._smart_path_label.configure(text=_SMART_GOAL_CACHE_LABEL)
        else:
            self._smart_path_label.configure(text="未載入目標檔案")

    def _smart_goal_cache_path(self) -> Path:
        return Path(load_settings().runs_dir) / _SMART_GOAL_CACHE_NAME

    def _try_load_smart_goal_cache(self) -> None:
        cache_path = self._smart_goal_cache_path()
        if not cache_path.is_file():
            return
        raw = cache_path.read_text(encoding="utf-8")
        if not raw.strip():
            return
        self._suppress_smart_cache_sync = True
        try:
            self._smart_text.delete("0.0", "end")
            self._smart_text.insert("0.0", raw)
            self._reset_textbox_undo(self._smart_text)
        finally:
            self._suppress_smart_cache_sync = False
        self._refresh_smart_path_label()
        self._mark_smart_clean()

    def _sync_smart_text_to_cache(self) -> bool:
        """Persist an unsaved smart goal under runs_dir."""
        if self._smart_goal_path is not None:
            return False
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return False
        cache_path = self._smart_goal_cache_path()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(self._smart_editor_normalized_text(), encoding="utf-8")
        self._refresh_smart_path_label()
        self._mark_smart_clean()
        return True

    def _schedule_sync_smart_text_to_cache(self) -> None:
        if self._suppress_smart_cache_sync or self._smart_goal_path is not None:
            return
        if self._smart_sync_cache_after_id is not None:
            self.after_cancel(self._smart_sync_cache_after_id)
        self._smart_sync_cache_after_id = self.after(
            250, self._run_scheduled_sync_smart_text_to_cache
        )

    def _run_scheduled_sync_smart_text_to_cache(self) -> None:
        self._smart_sync_cache_after_id = None
        self._sync_smart_text_to_cache()

    def _on_smart_text_modified(self, _event: object = None) -> None:
        textbox = self._smart_text._textbox
        if textbox.edit_modified():
            textbox.edit_modified(False)
            self._schedule_sync_smart_text_to_cache()

    def _smart_editor_normalized_text(self) -> str:
        return self._smart_text.get("0.0", "end").rstrip() + "\n"

    def _mark_smart_clean(self) -> None:
        self._smart_baseline = self._smart_editor_normalized_text()

    def _is_smart_dirty(self) -> bool:
        return self._smart_editor_normalized_text() != self._smart_baseline

    def _confirm_proceed_with_unsaved_smart(self) -> bool:
        if not self._is_smart_dirty():
            return True
        choice = prompt_unsaved_script_changes(self, message="智能模式目標尚未儲存。要先儲存嗎？")
        if choice == "cancel":
            return False
        if choice == "discard":
            return True
        return self._smart_save()

    def _smart_open(self) -> None:
        if not self._confirm_proceed_with_unsaved_smart():
            return
        initial = ROOT_DIR / "scripts"
        path = filedialog.askopenfilename(
            parent=self,
            title="開啟智能模式目標",
            initialdir=str(initial) if initial.is_dir() else str(ROOT_DIR),
            filetypes=[("文字檔", "*.txt"), ("全部", "*.*")],
        )
        if not path:
            return
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        self._smart_goal_path = p
        self._suppress_smart_cache_sync = True
        try:
            self._smart_text.delete("0.0", "end")
            self._smart_text.insert("0.0", text)
            self._reset_textbox_undo(self._smart_text)
        finally:
            self._suppress_smart_cache_sync = False
        self._refresh_smart_path_label()
        self._mark_smart_clean()
        self._persist_hub_ui_state()

    def _smart_save(self) -> bool:
        if self._smart_goal_path is None:
            if self._sync_smart_text_to_cache():
                self._status.configure(text="已儲存智能模式目標")
                return True
            return self._smart_save_as()
        body = self._smart_editor_normalized_text()
        self._smart_goal_path.write_text(body, encoding="utf-8")
        self._mark_smart_clean()
        self._persist_hub_ui_state()
        return True

    def _smart_save_as(self) -> bool:
        initial = ROOT_DIR / "scripts"
        path = filedialog.asksaveasfilename(
            parent=self,
            title="另存智能模式目標",
            initialdir=str(initial) if initial.is_dir() else str(ROOT_DIR),
            defaultextension=".txt",
            filetypes=[("文字檔", "*.txt"), ("全部", "*.*")],
        )
        if not path:
            return False
        p = Path(path)
        p.write_text(self._smart_editor_normalized_text(), encoding="utf-8")
        self._smart_goal_path = p
        self._refresh_smart_path_label()
        self._mark_smart_clean()
        self._persist_hub_ui_state()
        return True

    def _confirm_proceed_before_new_smart(self) -> bool:
        """Before clearing the smart editor (開新檔案), confirm save when content is not on disk."""
        if not self._smart_editor_normalized_text().strip():
            return True
        if self._smart_goal_path is not None:
            if not self._is_smart_dirty():
                return True
            return self._confirm_proceed_with_unsaved_smart()
        if self._is_smart_dirty():
            message = "智能模式目標尚未存成檔案，且內容已變更。要另存為檔案嗎？"
        else:
            message = "智能模式目標尚未存成檔案（目前僅存在目標暫存）。要另存為檔案嗎？"
        choice = prompt_unsaved_script_changes(
            self, message=message, save_button_text="另存新檔"
        )
        if choice == "cancel":
            return False
        if choice == "discard":
            return True
        return self._smart_save_as()

    def _smart_clear(self) -> None:
        if not self._confirm_proceed_before_new_smart():
            return
        self._smart_goal_path = None
        self._suppress_smart_cache_sync = True
        try:
            self._smart_text.delete("0.0", "end")
            self._reset_textbox_undo(self._smart_text)
        finally:
            self._suppress_smart_cache_sync = False
        cache_path = self._smart_goal_cache_path()
        if cache_path.is_file():
            cache_path.write_text("", encoding="utf-8")
        self._refresh_smart_path_label()
        self._mark_smart_clean()
        self._persist_hub_ui_state()

    def _schedule_sync_script_text_to_runtime_cache(self) -> None:
        if self._suppress_script_cache_sync or self._script_path is not None:
            return
        if self._sync_cache_after_id is not None:
            self.after_cancel(self._sync_cache_after_id)
        self._sync_cache_after_id = self.after(250, self._run_scheduled_sync_script_text_to_runtime_cache)

    def _run_scheduled_sync_script_text_to_runtime_cache(self) -> None:
        self._sync_cache_after_id = None
        self._sync_script_text_to_runtime_cache()

    def _on_script_text_modified(self, _event: object = None) -> None:
        textbox = self._script_text._textbox
        if textbox.edit_modified():
            textbox.edit_modified(False)
            # Keep ✓/✗ until the next run, or until the script body actually changes.
            # Re-enabling the editor after a run can fire <<Modified>> without content changes.
            if (
                not self._suppress_script_cache_sync
                and self._script_step_status_by_line
                and self._script_editor_normalized_text() != self._script_step_status_baseline
            ):
                self._clear_script_step_statuses()
            self._refresh_script_line_numbers()
            self._schedule_sync_script_text_to_runtime_cache()

    def _script_line_count(self) -> int:
        """Return the number of logical lines in the script editor (at least 1)."""
        textbox = self._script_text._textbox
        return max(1, int(float(textbox.index("end-1c"))))

    def _clear_script_step_statuses(self) -> None:
        self._script_step_status_by_line = {}
        self._script_step_line_numbers = []
        self._script_step_status_baseline = "\n"

    def _reset_script_step_status_tracking(self, raw: str) -> None:
        """Clear icons and map executable step indices to 1-based source lines for a script run."""
        self._script_step_status_by_line = {}
        self._script_step_line_numbers = executable_source_line_numbers(raw)
        self._script_step_status_baseline = raw.rstrip() + "\n"
        self._refresh_script_line_numbers()

    def _prune_script_step_statuses_to_current_text(self) -> None:
        """Drop status icons for lines that are no longer executable (e.g. after runtime undo)."""
        raw = self._script_text.get("0.0", "end")
        keep = set(executable_source_line_numbers(raw))
        self._script_step_status_by_line = {
            line: status
            for line, status in self._script_step_status_by_line.items()
            if line in keep
        }
        self._script_step_status_baseline = self._script_editor_normalized_text()
        self._refresh_script_line_numbers()

    def _on_step_status_from_worker(self, step_index: int, status: str) -> None:
        """Apply a green check / red cross next to the matching script line (coordinator thread)."""
        if status not in ("ok", "fail"):
            return
        reason = step_error(step_index) or ""
        retry_pause = status == "ok" and bool(reason) and not is_paused()
        if retry_pause:
            pause_run()

        def apply() -> None:
            if status == "ok" and reason:
                self._replay_run_index = step_index
            elif status == "ok":
                self._replay_run_index = step_index + 1
            if not self._replay_hold_for_error:
                if reason:
                    self._replay_step_errors[step_index] = reason
                    if status == "fail":
                        self._replay_nav_held = False
                        self._replay_nav_index = step_index
                elif status == "ok":
                    self._replay_step_errors.pop(step_index, None)
                self._show_replay_step(self._replay_display_index())
                if retry_pause:
                    self._freeze_replay_progress_for_pause()
                    self._start_retry_countdown()
                elif status == "ok" and not reason:
                    self._stop_replay_elapsed_timer(clear_badge=True)
                elif status == "fail":
                    self._freeze_replay_progress_for_pause()
            self._commit_pending_replay_delete(
                keep_in_session=not (status == "ok" and bool(reason))
            )
            if not self._track_script_step_status:
                return
            line: int | None = None
            if self._script_step_line_numbers:
                if 0 <= step_index < len(self._script_step_line_numbers):
                    line = self._script_step_line_numbers[step_index]
            else:
                numbers = executable_source_line_numbers(self._script_text.get("0.0", "end"))
                if numbers:
                    line = numbers[-1]
            if line is None:
                return
            self._script_step_status_by_line[line] = status
            self._refresh_script_line_numbers()

        self.after(0, apply)

    def _refresh_script_line_numbers(self) -> None:
        """Rebuild the read-only gutter so line numbers stay aligned with script text."""
        textbox = self._script_text._textbox
        line_count = self._script_line_count()
        # One number per logical line; blank rows for soft-wrapped display continuations.
        rows: list[str] = []
        status_tags: list[tuple[str, int]] = []
        gutter_row = 1
        for i in range(1, line_count + 1):
            start = f"{i}.0"
            end = f"{i}.end"
            try:
                counted = textbox.count(start, end, "displaylines")
                display_lines = int(counted[0]) + 1 if counted else 1
            except (tk.TclError, TypeError, ValueError, IndexError):
                display_lines = 1
            status = self._script_step_status_by_line.get(i)
            if status == "ok":
                icon = "\u2713"
            elif status == "fail":
                icon = "\u2717"
            else:
                icon = " "
            rows.append(f"{icon} {i}")
            if status in ("ok", "fail"):
                status_tags.append((status, gutter_row))
            rows.extend("" for _ in range(max(0, display_lines - 1)))
            gutter_row += display_lines
        numbers = "\n".join(rows) if rows else "1"
        digit_width = max(2, len(str(line_count)))
        gutter_width = 28 + (digit_width + 2) * 10

        gutter = self._script_line_numbers
        gutter.configure(state="normal", width=gutter_width)
        gutter.delete("0.0", "end")
        gutter.insert("0.0", numbers)
        gutter_tb = gutter._textbox
        gutter_tb.tag_configure("linenum", justify="right")
        appearance = ctk.get_appearance_mode()
        ok_fg = "#22c55e" if appearance == "Dark" else "#16a34a"
        fail_fg = "#f87171" if appearance == "Dark" else "#b91c1c"
        gutter_tb.tag_configure("ok", foreground=ok_fg)
        gutter_tb.tag_configure("fail", foreground=fail_fg)
        gutter_tb.tag_add("linenum", "1.0", "end")
        for status, row in status_tags:
            gutter_tb.tag_add(status, f"{row}.0", f"{row}.1")
        gutter.configure(state="disabled")
        self._sync_script_line_number_scroll()

    def _sync_script_line_number_scroll(self, *_args: object) -> None:
        """Keep the gutter vertically scrolled with the script textbox."""
        try:
            first, _last = self._script_text._textbox.yview()
            self._script_line_numbers._textbox.yview_moveto(first)
        except tk.TclError:
            return

    def _on_script_text_configured(self, *_args: object) -> None:
        """Recompute gutter rows when wrap width changes, then re-sync scroll."""
        try:
            width = int(self._script_text._textbox.winfo_width())
        except (tk.TclError, TypeError, ValueError):
            self._sync_script_line_number_scroll()
            return
        if getattr(self, "_script_text_last_wrap_width", None) == width:
            self._sync_script_line_number_scroll()
            return
        self._script_text_last_wrap_width = width
        self._refresh_script_line_numbers()

    @staticmethod
    def _reset_textbox_undo(textbox: ctk.CTkTextbox) -> None:
        """Clear undo/redo stacks after programmatic content replacement."""
        try:
            textbox.edit_reset()
        except tk.TclError:
            return

    def _bind_textbox_undo_redo(self, textbox: ctk.CTkTextbox) -> None:
        """Enable Ctrl+Z undo and Ctrl+Shift+Z redo while the editor is editable."""
        tb = textbox._textbox

        def _undo(_event: object = None) -> str:
            if str(tb.cget("state")) != "normal":
                return "break"
            try:
                tb.edit_undo()
            except tk.TclError:
                pass
            return "break"

        def _redo(_event: object = None) -> str:
            if str(tb.cget("state")) != "normal":
                return "break"
            try:
                tb.edit_redo()
            except tk.TclError:
                pass
            return "break"

        # Windows: Ctrl+Z → undo; Ctrl+Shift+Z → redo (Tk default redo is Ctrl+Y only).
        tb.bind("<Control-z>", _undo)
        tb.bind("<Control-Shift-z>", _redo)
        tb.bind("<Control-Shift-Z>", _redo)

    def _bind_script_text_cache_sync(self) -> None:
        textbox = self._script_text._textbox
        textbox.bind("<<Modified>>", self._on_script_text_modified)
        textbox.bind(
            "<MouseWheel>",
            lambda _e: self.after_idle(self._sync_script_line_number_scroll),
            add="+",
        )
        textbox.bind(
            "<Button-4>",
            lambda _e: self.after_idle(self._sync_script_line_number_scroll),
            add="+",
        )
        textbox.bind(
            "<Button-5>",
            lambda _e: self.after_idle(self._sync_script_line_number_scroll),
            add="+",
        )
        textbox.bind(
            "<KeyRelease>",
            lambda _e: self.after_idle(self._sync_script_line_number_scroll),
            add="+",
        )
        textbox.bind(
            "<ButtonRelease-1>",
            lambda _e: self.after_idle(self._sync_script_line_number_scroll),
            add="+",
        )
        textbox.bind(
            "<Button-1>",
            self._on_script_text_click_select_step,
            add="+",
        )
        textbox.bind(
            "<Configure>",
            lambda _e: self.after_idle(self._on_script_text_configured),
            add="+",
        )

        gutter = self._script_line_numbers._textbox
        gutter.configure(takefocus=0, cursor="arrow")
        gutter.bind("<MouseWheel>", self._forward_script_scroll_from_gutter)
        gutter.bind("<Button-4>", self._forward_script_scroll_from_gutter)
        gutter.bind("<Button-5>", self._forward_script_scroll_from_gutter)
        gutter.bind("<Key>", lambda _e: "break")
        gutter.bind("<Button-1>", self._on_script_gutter_click_select_step)

        self._install_script_yscroll_hook()
        self._refresh_script_line_numbers()
        self._ensure_script_step_select_tag()

    def _forward_script_scroll_from_gutter(self, event: Any) -> str:
        textbox = self._script_text._textbox
        delta = getattr(event, "delta", 0)
        if delta:
            textbox.yview_scroll(int(-1 * (delta / 120)), "units")
        else:
            num = getattr(event, "num", 0)
            if num == 4:
                textbox.yview_scroll(-1, "units")
            elif num == 5:
                textbox.yview_scroll(1, "units")
        self._sync_script_line_number_scroll()
        return "break"

    def _install_script_yscroll_hook(self) -> None:
        """Attach yscrollcommand so gutter tracks CTkTextbox's built-in scrollbar."""
        textbox = self._script_text._textbox
        y_scrollbar = self._script_text._y_scrollbar

        def yscroll_set(first: str, last: str) -> None:
            y_scrollbar.set(first, last)
            self._sync_script_line_number_scroll()

        textbox.configure(yscrollcommand=yscroll_set)

    def _build_header(self) -> None:
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=24, pady=(20, 8))

        top_row = ctk.CTkFrame(head, fg_color="transparent")
        top_row.pack(fill="x")

        theme_row = ctk.CTkFrame(top_row, fg_color="transparent")
        theme_row.pack(side="right", anchor="ne")
        self._settings_btn = ctk.CTkButton(
            theme_row,
            text="\u2699",
            width=32,
            height=32,
            corner_radius=16,
            font=ctk.CTkFont(size=15),
            command=self._open_settings,
        )
        self._settings_btn.pack(side="left", padx=(0, 6))
        self._appearance_toggle_btn = ctk.CTkButton(
            theme_row,
            text="\u2600",
            width=32,
            height=32,
            corner_radius=16,
            font=ctk.CTkFont(size=15),
            command=self._toggle_appearance,
        )
        self._appearance_toggle_btn.pack(side="left")

        left_col = ctk.CTkFrame(top_row, fg_color="transparent")
        left_col.pack(side="left", fill="x", expand=True, padx=(0, 16))
        ctk.CTkLabel(
            left_col,
            text="電腦使用代理",
            font=ctk.CTkFont(size=26, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            left_col,
            text="設定一次執行，選擇螢幕畫面，然後開始。",
            font=ctk.CTkFont(size=14),
            text_color=("gray30", "gray70"),
        ).pack(anchor="w", pady=(4, 0))
        self._sync_appearance_toggle_button()

    def _persist_hub_ui_state(self) -> None:
        try:
            selected_mode = _MODE_TAB_SINGLE
            try:
                selected_mode = self._mode_tabs.get()
            except Exception:
                pass
            data = {
                "version": _HUB_UI_VERSION,
                "appearance_dark": self._appearance_dark,
                "script_font_size": self._script_font_size,
                "selected_monitor_indices": self._selected_monitor_indices(),
                "last_script_path": str(self._script_path.resolve())
                if self._script_path is not None
                else None,
                "last_smart_goal_path": str(self._smart_goal_path.resolve())
                if self._smart_goal_path is not None
                else None,
                "selected_mode": selected_mode,
                "use_tool_cache": bool(self._use_tool_cache),
                "recording_hotkey_enabled": self._recording_hotkey_enabled,
                "skip_verification": bool(self._skip_verification),
                "queue_script_paths": [str(p) for p in self._queue_paths],
                "queue_script_enabled": [
                    bool(self._queue_enabled[i]) if i < len(self._queue_enabled) else True
                    for i in range(len(self._queue_paths))
                ],
            }
            write_json(_hub_ui_state_path(), data)
            self._remember_monitor_indices = list(data["selected_monitor_indices"])
        except OSError:
            pass

    def _open_settings(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        def _on_monitors_changed(indices: list[int]) -> None:
            self._remember_monitor_indices = indices
            self._persist_hub_ui_state()

        def _on_script_font_size_changed(size: int) -> None:
            self._apply_script_font_size(size, persist=False)

        def _on_saved() -> None:
            self._persist_hub_ui_state()
            self._status.configure(text="設定已儲存")

        open_agent_settings_dialog(
            self,
            on_saved=_on_saved,
            monitor_indices=self._remember_monitor_indices,
            on_monitors_changed=_on_monitors_changed,
            script_font_size=self._script_font_size,
            on_script_font_size_changed=_on_script_font_size_changed,
        )

    def _apply_script_font_size(self, size: int, *, persist: bool = True) -> None:
        self._script_font_size = clamp_script_font_size(size)
        font = ctk.CTkFont(size=self._script_font_size)
        if getattr(self, "_script_text", None) is not None:
            self._script_text.configure(font=font)
        if getattr(self, "_script_line_numbers", None) is not None:
            self._script_line_numbers.configure(font=font)
        if getattr(self, "_smart_text", None) is not None:
            self._smart_text.configure(font=font)
        if persist:
            self._persist_hub_ui_state()

    def _toggle_appearance(self) -> None:
        self._appearance_dark = not self._appearance_dark
        ctk.set_appearance_mode("dark" if self._appearance_dark else "light")
        self._sync_appearance_toggle_button()
        self._persist_hub_ui_state()

    def _sync_appearance_toggle_button(self) -> None:
        self._appearance_toggle_btn.configure(
            text="\u2600" if self._appearance_dark else "\u263e"
        )

    def _selected_monitor_indices(self) -> list[int]:
        """Return currently remembered monitor indices (managed by settings dialog)."""
        return list(self._remember_monitor_indices)

    def _build_script_section(self) -> None:
        box = ctk.CTkFrame(self, corner_radius=12)
        box.pack(fill="both", expand=True, padx=24, pady=8)
        self._mode_tabs = ctk.CTkTabview(box, command=self._on_mode_tab_changed)
        self._mode_tabs.pack(fill="both", expand=True, padx=8, pady=8)
        self._tab_single = self._mode_tabs.add(_MODE_TAB_SINGLE)
        self._tab_smart = self._mode_tabs.add(_MODE_TAB_SMART)
        self._tab_queue = self._mode_tabs.add(_MODE_TAB_QUEUE)
        self._build_single_script_tab(self._tab_single)
        self._build_smart_mode_tab(self._tab_smart)
        self._build_queue_tab(self._tab_queue)

    def _build_single_script_tab(self, parent: Any) -> None:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=4)
        b_open = ctk.CTkButton(row, text="開啟", width=80, command=self._script_open)
        b_open.pack(side="left", padx=(0, 8))
        b_open_rec = ctk.CTkButton(
            row, text="開啟錄製", width=100, command=self._script_open_recording
        )
        b_open_rec.pack(side="left", padx=(0, 8))
        self._recording_report_btn = ctk.CTkButton(
            row, text="錄製報告", width=100, command=self._on_open_recording_report
        )
        # Shown only while a recording folder is the open script.
        b_save = ctk.CTkButton(row, text="儲存", width=80, command=self._script_save)
        b_save.pack(side="left", padx=(0, 8))
        self._script_save_btn = b_save
        b_sas = ctk.CTkButton(row, text="另存新檔", width=100, command=self._script_save_as)
        b_sas.pack(side="left", padx=(0, 8))
        self._script_save_as_btn = b_sas
        b_clear = ctk.CTkButton(row, text="開新檔案", width=100, command=self._script_clear)
        b_clear.pack(side="left", padx=(0, 8))
        self._script_clear_btn = b_clear
        self._analyze_recording_btn = ctk.CTkButton(
            row,
            text="分析錄製",
            width=110,
            command=self._on_analyze_recording_folder,
        )
        self._analyze_recording_btn.pack(side="left")
        self._script_path_label = ctk.CTkLabel(
            parent,
            text="未載入檔案",
            font=ctk.CTkFont(size=12),
            text_color=("gray20", "gray65"),
        )
        self._script_path_label.pack(anchor="w", padx=8, pady=(4, 8))

        editor = ctk.CTkFrame(parent, fg_color="transparent")
        editor.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        script_font = ctk.CTkFont(size=self._script_font_size)
        self._script_line_numbers = ctk.CTkTextbox(
            editor,
            font=script_font,
            width=44,
            activate_scrollbars=False,
            wrap="none",
            fg_color=("gray90", "gray20"),
            text_color=("gray40", "gray60"),
        )
        self._script_line_numbers.pack(side="left", fill="y", padx=(0, 4))
        self._script_line_numbers.insert("0.0", "1")
        self._script_line_numbers.configure(state="disabled")
        self._script_text = ctk.CTkTextbox(editor, font=script_font, wrap="word", undo=True)
        self._script_text.pack(side="left", fill="both", expand=True)
        self._bind_script_text_cache_sync()
        self._bind_textbox_undo_redo(self._script_text)
        self._script_controls.extend(
            [
                b_open,
                b_open_rec,
                self._recording_report_btn,
                b_save,
                b_sas,
                b_clear,
                self._analyze_recording_btn,
                self._script_text,
            ]
        )
        self._refresh_script_toolbar_for_recording()

    def _build_smart_mode_tab(self, parent: Any) -> None:
        ctk.CTkLabel(
            parent,
            text="將整段文字視為一個目標；執行時由多模態 LLM 規劃、執行並驗證每一步。",
            font=ctk.CTkFont(size=12),
            text_color=("gray30", "gray70"),
            wraplength=820,
            justify="left",
        ).pack(anchor="w", padx=8, pady=(4, 4))
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=4)
        b_open = ctk.CTkButton(row, text="開啟", width=80, command=self._smart_open)
        b_open.pack(side="left", padx=(0, 8))
        b_save = ctk.CTkButton(row, text="儲存", width=80, command=self._smart_save)
        b_save.pack(side="left", padx=(0, 8))
        b_sas = ctk.CTkButton(row, text="另存新檔", width=100, command=self._smart_save_as)
        b_sas.pack(side="left", padx=(0, 8))
        b_clear = ctk.CTkButton(row, text="開新檔案", width=100, command=self._smart_clear)
        b_clear.pack(side="left", padx=(0, 8))
        self._smart_path_label = ctk.CTkLabel(
            parent,
            text="未載入目標檔案",
            font=ctk.CTkFont(size=12),
            text_color=("gray20", "gray65"),
        )
        self._smart_path_label.pack(anchor="w", padx=8, pady=(4, 8))
        editor = ctk.CTkFrame(parent, fg_color="transparent")
        editor.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        smart_font = ctk.CTkFont(size=self._script_font_size)
        self._smart_text = ctk.CTkTextbox(editor, font=smart_font, wrap="word", undo=True)
        self._smart_text.pack(side="left", fill="both", expand=True)
        self._smart_text._textbox.bind("<<Modified>>", self._on_smart_text_modified)
        self._bind_textbox_undo_redo(self._smart_text)
        self._smart_controls.extend([b_open, b_save, b_sas, b_clear, self._smart_text])

    def _build_queue_tab(self, parent: Any) -> None:
        ctk.CTkLabel(
            parent,
            text="加入多個腳本檔案或錄製資料夾，依序執行；若某個腳本失敗，會繼續執行下一個。",
            font=ctk.CTkFont(size=12),
            text_color=("gray30", "gray70"),
            wraplength=820,
            justify="left",
        ).pack(anchor="w", padx=8, pady=(4, 8))
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=4)
        b_add = ctk.CTkButton(row, text="新增檔案…", width=100, command=self._queue_add_files)
        b_add.pack(side="left", padx=(0, 8))
        b_add_rec = ctk.CTkButton(
            row, text="加入錄製", width=100, command=self._queue_add_recording
        )
        b_add_rec.pack(side="left", padx=(0, 8))
        self._queue_select_all_btn = ctk.CTkButton(
            row, text="全選", width=96, command=self._queue_toggle_select_all
        )
        self._queue_select_all_btn.pack(side="left", padx=(0, 8))
        b_clear = ctk.CTkButton(row, text="清空", width=80, command=self._queue_clear)
        b_clear.pack(side="left")
        self._queue_warning_label = ctk.CTkLabel(
            parent,
            text="",
            font=ctk.CTkFont(size=12),
            text_color=("#b91c1c", "#f87171"),
            wraplength=820,
            justify="left",
        )
        self._queue_list_frame = ctk.CTkScrollableFrame(parent)
        self._queue_list_frame.pack(fill="both", expand=True, padx=8, pady=(8, 8))
        self._queue_controls.extend([b_add, b_add_rec, self._queue_select_all_btn, b_clear])
        self._update_queue_select_all_button()

    def _queue_controls_busy(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def _set_queue_control_widgets_state(self, state: str) -> None:
        for w in self._queue_controls:
            w.configure(state=state)
        if state == "normal":
            # Rebuild rows so first/last ↑/↓ stay correctly disabled.
            self._refresh_queue_list()
            return
        for w in self._queue_item_controls:
            try:
                w.configure(state=state)
            except Exception:
                pass

    def _update_queue_missing_warning(self, *, missing_flags: list[bool] | None = None) -> None:
        label = getattr(self, "_queue_warning_label", None)
        list_frame = getattr(self, "_queue_list_frame", None)
        if label is None or list_frame is None:
            return
        if missing_flags is not None and len(missing_flags) == len(self._queue_paths):
            missing = [p for p, flag in zip(self._queue_paths, missing_flags) if flag]
        else:
            missing = [p for p in self._queue_paths if not is_runnable_script_path(p)]
        if missing:
            names = "、".join(script_display_name(p) for p in missing)
            label.configure(
                text=f"警告：以下項目找不到檔案或資料夾（執行時將略過）：{names}"
            )
            if not label.winfo_ismapped():
                # CTkScrollableFrame.pack() targets _parent_frame; before= must match that sibling.
                list_container = getattr(list_frame, "_parent_frame", list_frame)
                label.pack(fill="x", padx=8, pady=(0, 4), before=list_container)
        else:
            label.configure(text="")
            if label.winfo_ismapped():
                label.pack_forget()

    def _sync_queue_enabled_length(self) -> None:
        """Keep ``_queue_enabled`` aligned with ``_queue_paths`` (default True)."""
        while len(self._queue_enabled) < len(self._queue_paths):
            self._queue_enabled.append(True)
        if len(self._queue_enabled) > len(self._queue_paths):
            self._queue_enabled = self._queue_enabled[: len(self._queue_paths)]

    def _queue_is_enabled(self, index: int) -> bool:
        self._sync_queue_enabled_length()
        if index < 0 or index >= len(self._queue_enabled):
            return True
        return bool(self._queue_enabled[index])

    def _queue_set_enabled_from_checkbox(self, index: int, checkbox: Any) -> None:
        self._sync_queue_enabled_length()
        if index < 0 or index >= len(self._queue_enabled):
            return
        self._queue_enabled[index] = checkbox.get() == 1
        self._update_queue_select_all_button()
        self._persist_hub_ui_state()

    def _queue_all_enabled(self) -> bool:
        self._sync_queue_enabled_length()
        if not self._queue_paths:
            return False
        return all(bool(flag) for flag in self._queue_enabled)

    def _update_queue_select_all_button(self) -> None:
        btn = getattr(self, "_queue_select_all_btn", None)
        if btn is None:
            return
        all_on = self._queue_all_enabled()
        btn.configure(text="取消全選" if all_on else "全選")
        busy = self._queue_controls_busy()
        btn.configure(state="disabled" if busy or not self._queue_paths else "normal")

    def _queue_toggle_select_all(self) -> None:
        if self._queue_controls_busy() or not self._queue_paths:
            return
        self._sync_queue_enabled_length()
        select_all = not self._queue_all_enabled()
        self._queue_enabled = [select_all] * len(self._queue_paths)
        self._refresh_queue_list()
        self._persist_hub_ui_state()

    def _refresh_queue_list(self, *, missing_flags: list[bool] | None = None) -> None:
        frame = getattr(self, "_queue_list_frame", None)
        if frame is None:
            return
        self._sync_queue_enabled_length()
        self._queue_item_controls = []
        for w in frame.winfo_children():
            w.destroy()
        self._update_queue_missing_warning(missing_flags=missing_flags)
        self._update_queue_select_all_button()
        if not self._queue_paths:
            ctk.CTkLabel(
                frame,
                text="尚未加入任何腳本檔案。",
                font=ctk.CTkFont(size=13),
                text_color=("gray40", "gray60"),
            ).pack(anchor="w", padx=6, pady=6)
            return
        busy = self._queue_controls_busy()
        item_state = "disabled" if busy else "normal"
        missing_color = ("#b91c1c", "#f87171")
        for i, p in enumerate(self._queue_paths):
            selected = i == self._queue_selected
            fg = ("gray75", "gray28") if selected else "transparent"
            if missing_flags is not None and i < len(missing_flags):
                missing = bool(missing_flags[i])
            else:
                missing = not is_runnable_script_path(p)
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", padx=4, pady=2)
            enable_cb = ctk.CTkCheckBox(
                row,
                text="",
                width=24,
                checkbox_width=20,
                checkbox_height=20,
                state=item_state,
            )
            if self._queue_is_enabled(i):
                enable_cb.select()
            else:
                enable_cb.deselect()
            enable_cb.configure(
                command=lambda idx=i, box=enable_cb: self._queue_set_enabled_from_checkbox(
                    idx, box
                )
            )
            enable_cb.pack(side="left", padx=(0, 4))
            self._queue_item_controls.append(enable_cb)
            status = self._queue_status_by_index.get(i)
            if status is None and missing:
                icon, icon_color = "\u26a0", missing_color
            else:
                icon, icon_color = self._queue_status_icon(status)
            ctk.CTkLabel(
                row,
                text=icon,
                width=20,
                font=ctk.CTkFont(size=15, weight="bold"),
                text_color=icon_color,
            ).pack(side="left", padx=(0, 2))
            icon_btn_kw = {
                "width": 28,
                "fg_color": "transparent",
                "hover_color": ("gray70", "gray35"),
                "text_color": ("gray10", "gray90"),
            }
            b_up = ctk.CTkButton(
                row,
                text="\u2191",
                command=lambda idx=i: self._queue_move_up(idx),
                state="disabled" if busy or i <= 0 else "normal",
                **icon_btn_kw,
            )
            b_up.pack(side="left", padx=(0, 2))
            b_down = ctk.CTkButton(
                row,
                text="\u2193",
                command=lambda idx=i: self._queue_move_down(idx),
                state="disabled" if busy or i >= len(self._queue_paths) - 1 else "normal",
                **icon_btn_kw,
            )
            b_down.pack(side="left", padx=(0, 2))
            b_remove = ctk.CTkButton(
                row,
                text="\u2715",
                command=lambda idx=i: self._queue_remove_at(idx),
                state=item_state,
                **icon_btn_kw,
            )
            b_remove.pack(side="left", padx=(0, 6))
            self._queue_item_controls.extend([b_up, b_down, b_remove])
            item_label = script_display_name(p)
            if missing:
                item_label += "（找不到）"
            btn = ctk.CTkButton(
                row,
                text=f"{i + 1}. {item_label}",
                anchor="w",
                fg_color=fg,
                # Neutral hover (not theme blue) so dark text stays readable in light mode.
                hover_color=("gray65", "gray35"),
                hover=not selected,
                text_color=missing_color if missing else ("gray10", "gray90"),
                command=lambda idx=i: self._queue_select(idx),
            )
            btn.pack(side="left", fill="x", expand=True)
            run_root = self._queue_run_root_by_index.get(i)
            if run_root is not None and (run_root / "session_steps.html").is_file():
                report_btn = ctk.CTkButton(
                    row,
                    text="報告",
                    width=56,
                    command=lambda root=run_root: self._open_report_html(root / "session_steps.html"),
                )
                report_btn.pack(side="left", padx=(6, 0))
            action_icon_font = ctk.CTkFont(family="Segoe MDL2 Assets", size=14)
            start_btn = ctk.CTkButton(
                row,
                text="\ue768",
                width=36,
                font=action_icon_font,
                command=lambda idx=i: self._queue_start_from(idx),
                state=item_state,
            )
            start_btn.pack(side="left", padx=(6, 0))
            edit_btn = ctk.CTkButton(
                row,
                text="\ue70f",
                width=36,
                font=action_icon_font,
                command=lambda idx=i: self._queue_edit_file(idx),
                state=item_state,
            )
            edit_btn.pack(side="left", padx=(6, 0))
            copy_btn = ctk.CTkButton(
                row,
                text="\ue8c8",
                width=36,
                font=action_icon_font,
                command=lambda idx=i: self._queue_duplicate_at(idx),
                state=item_state,
            )
            copy_btn.pack(side="left", padx=(6, 0))
            self._queue_item_controls.extend([start_btn, edit_btn, copy_btn])

    @staticmethod
    def _queue_status_icon(status: str | None) -> tuple[str, tuple[str, str]]:
        if status == "ok":
            return "\u2713", ("#16a34a", "#22c55e")
        if status == "fail":
            return "\u2717", ("#b91c1c", "#f87171")
        if status == "skipped":
            return "\u2013", ("gray40", "gray60")
        if status == "stopped":
            return "\u25a0", ("#b45309", "#fbbf24")
        return " ", ("gray40", "gray60")

    @staticmethod
    def _queue_status_from_session_end_reason(reason: str | None) -> str:
        """Map coordinator session_end_reason to a queue row status."""
        if reason == "step_failed":
            return "fail"
        return "ok"

    def _mark_queue_result(self, index: int, status: str, run_root: Path | None = None) -> None:
        def apply() -> None:
            self._queue_status_by_index[index] = status
            if run_root is not None:
                self._queue_run_root_by_index[index] = run_root
            self._refresh_queue_list()

        self.after(0, apply)

    def _queue_select(self, index: int) -> None:
        self._queue_selected = index
        self._refresh_queue_list()

    def _queue_start_from(self, index: int) -> None:
        """Start queue execution from the given list item through the end."""
        session = self._recording_session
        if session is not None and session.is_active():
            show_ctk_message(self, "執行", "請先停止錄製再開始執行。", kind="warning")
            return
        if self._is_recording_finalizing():
            show_ctk_message(self, "執行", "請等待錄製完成。", kind="warning")
            return
        if self._recording_analysis_thread and self._recording_analysis_thread.is_alive():
            show_ctk_message(self, "執行", "請等待錄製分析完成，或按「停止分析」。", kind="warning")
            return
        if self._worker_thread and self._worker_thread.is_alive():
            return
        if index < 0 or index >= len(self._queue_paths):
            return
        eye_indices = self._selected_monitor_indices()
        if not eye_indices:
            show_ctk_message(
                self,
                "顯示器",
                "請至少選擇一台要截取的顯示器。",
                kind="warning",
            )
            return
        self._queue_selected = index
        self._user_requested_stop = False
        self._post_run_unlink = None
        self._last_script_run_folder = None
        self._start_queue_run(eye_indices, start_index=index)

    def _queue_edit_file(self, index: int) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        if index < 0 or index >= len(self._queue_paths):
            return
        p = resolve_runnable_script_path(self._queue_paths[index])
        if not is_runnable_script_path(p):
            show_ctk_message(self, "編輯", f"找不到檔案：\n{p}", kind="error")
            return
        if is_recording_script_path(p):
            rec = recording_run_dir(p)
            if rec is None:
                show_ctk_message(self, "編輯", f"找不到檔案：\n{p}", kind="error")
                return
            self._open_recording_review_html(rec, rec.name)
            return
        if not self._confirm_proceed_with_unsaved_script():
            return
        self._load_script_into_editor(p)
        try:
            self._mode_tabs.set("單一腳本")
        except Exception:
            pass
        self._status.configure(text=f"已在單一腳本開啟 {script_display_name(p)}")

    def _queue_add_files(self) -> None:
        initial = ROOT_DIR / "scripts"
        paths = filedialog.askopenfilenames(
            parent=self,
            title="新增腳本檔案",
            initialdir=str(initial) if initial.is_dir() else str(ROOT_DIR),
            filetypes=[("文字檔", "*.txt"), ("全部", "*.*")],
        )
        if not paths:
            return
        for path in paths:
            self._queue_paths.append(Path(path))
            self._queue_enabled.append(True)
        self._queue_status_by_index = {}
        self._queue_run_root_by_index = {}
        self._refresh_queue_list()
        self._persist_hub_ui_state()

    def _queue_add_recording(self) -> None:
        folders = self._ask_recording_directories(
            title="選擇錄製資料夾（可按 Ctrl 選取多個）"
        )
        if not folders:
            return
        added, invalid = partition_recording_dirs(folders)
        for script in added:
            self._queue_paths.append(script)
            self._queue_enabled.append(True)
        if added:
            self._queue_status_by_index = {}
            self._queue_run_root_by_index = {}
            self._refresh_queue_list()
            self._persist_hub_ui_state()
            if len(added) == 1:
                self._status.configure(text=f"已加入錄製 {script_display_name(added[0])}")
            else:
                self._status.configure(text=f"已加入 {len(added)} 個錄製")
        if invalid and not added:
            show_ctk_message(
                self,
                "加入錄製",
                "所選資料夾不是有效的錄製（需有 session.json）。",
                kind="error",
            )
            return
        if invalid:
            skipped = "\n".join(p.name or str(p) for p in invalid)
            show_ctk_message(
                self,
                "加入錄製",
                f"已略過非錄製資料夾：\n{skipped}",
                kind="warning",
            )

    def _queue_move_up(self, index: int) -> None:
        if index <= 0 or index >= len(self._queue_paths):
            return
        self._sync_queue_enabled_length()
        self._queue_paths[index - 1], self._queue_paths[index] = (
            self._queue_paths[index],
            self._queue_paths[index - 1],
        )
        self._queue_enabled[index - 1], self._queue_enabled[index] = (
            self._queue_enabled[index],
            self._queue_enabled[index - 1],
        )
        self._queue_selected = index - 1
        self._queue_status_by_index = {}
        self._queue_run_root_by_index = {}
        self._refresh_queue_list()
        self._persist_hub_ui_state()

    def _queue_move_down(self, index: int) -> None:
        if index < 0 or index >= len(self._queue_paths) - 1:
            return
        self._sync_queue_enabled_length()
        self._queue_paths[index + 1], self._queue_paths[index] = (
            self._queue_paths[index],
            self._queue_paths[index + 1],
        )
        self._queue_enabled[index + 1], self._queue_enabled[index] = (
            self._queue_enabled[index],
            self._queue_enabled[index + 1],
        )
        self._queue_selected = index + 1
        self._queue_status_by_index = {}
        self._queue_run_root_by_index = {}
        self._refresh_queue_list()
        self._persist_hub_ui_state()

    def _queue_duplicate_at(self, index: int) -> None:
        """Insert another copy of the queue item right after the original."""
        if self._queue_controls_busy():
            return
        if index < 0 or index >= len(self._queue_paths):
            return
        self._sync_queue_enabled_length()
        path = self._queue_paths[index]
        enabled = self._queue_is_enabled(index)
        insert_at = index + 1
        self._queue_paths.insert(insert_at, path)
        self._queue_enabled.insert(insert_at, enabled)
        self._queue_selected = insert_at
        self._queue_status_by_index = {}
        self._queue_run_root_by_index = {}
        self._refresh_queue_list()
        self._persist_hub_ui_state()
        self._status.configure(text=f"已複製 {script_display_name(path)}")

    def _queue_remove_at(self, index: int) -> None:
        if index < 0 or index >= len(self._queue_paths):
            return
        self._sync_queue_enabled_length()
        del self._queue_paths[index]
        del self._queue_enabled[index]
        self._queue_status_by_index = {}
        self._queue_run_root_by_index = {}
        if not self._queue_paths:
            self._queue_selected = None
        elif self._queue_selected is not None:
            if self._queue_selected == index:
                self._queue_selected = min(index, len(self._queue_paths) - 1)
            elif self._queue_selected > index:
                self._queue_selected -= 1
        self._refresh_queue_list()
        self._persist_hub_ui_state()

    def _queue_clear(self) -> None:
        self._queue_paths = []
        self._queue_enabled = []
        self._queue_selected = None
        self._queue_status_by_index = {}
        self._queue_run_root_by_index = {}
        self._refresh_queue_list()
        self._persist_hub_ui_state()

    def _build_actions_row(self) -> None:
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(side="bottom", fill="x", padx=24, pady=(12, 8))
        self._run_options_row = ctk.CTkFrame(row, fg_color="transparent")
        self._run_options_row.pack(pady=(0, 10))
        self._use_tool_cache_checkbox = ctk.CTkCheckBox(
            self._run_options_row,
            text="使用快取工具（略過 LLM）",
            font=ctk.CTkFont(size=13),
            command=self._on_use_tool_cache_changed,
        )
        self._use_tool_cache_checkbox.pack(side="left")
        if self._use_tool_cache:
            self._use_tool_cache_checkbox.select()
        self._skip_verification_checkbox = ctk.CTkCheckBox(
            self._run_options_row,
            text="略過全部驗證",
            font=ctk.CTkFont(size=13),
            command=self._on_skip_verification_changed,
        )
        self._skip_verification_checkbox.pack(side="left", padx=(16, 0))
        if self._skip_verification:
            self._skip_verification_checkbox.select()
        self._step_picker_frame = ctk.CTkFrame(
            self._run_options_row, fg_color="transparent"
        )
        self._step_picker_frame.pack(side="left", padx=(16, 0))
        ctk.CTkLabel(
            self._step_picker_frame,
            text="步驟：",
            font=ctk.CTkFont(size=13),
        ).pack(side="left")
        self._step_minus_btn = ctk.CTkButton(
            self._step_picker_frame,
            text="−",
            width=28,
            height=28,
            command=lambda: self._nudge_script_step_entry(-1),
        )
        self._step_minus_btn.pack(side="left", padx=(4, 2))
        self._script_step_entry = ctk.CTkEntry(
            self._step_picker_frame,
            width=48,
            height=28,
            justify="center",
        )
        self._script_step_entry.insert(0, "1")
        self._script_step_entry.pack(side="left")
        self._script_step_entry.bind(
            "<KeyRelease>",
            lambda _e: self.after_idle(self._sync_script_step_highlight_from_entry),
            add="+",
        )
        self._step_plus_btn = ctk.CTkButton(
            self._step_picker_frame,
            text="+",
            width=28,
            height=28,
            command=lambda: self._nudge_script_step_entry(1),
        )
        self._step_plus_btn.pack(side="left", padx=(2, 0))
        self._actions_btn_row = ctk.CTkFrame(row, fg_color="transparent")
        btn_row = self._actions_btn_row
        btn_row.pack()
        btn_row.grid_columnconfigure(0, weight=1)
        btn_row.grid_columnconfigure(7, weight=1)
        self._pause_btn = ctk.CTkButton(
            btn_row,
            text="暫停",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
            width=120,
            command=self._on_pause_run,
        )
        self._run_btn = ctk.CTkButton(
            btn_row,
            text="開始執行",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
            width=120,
            command=self._on_start_run,
        )
        self._run_btn.grid(row=0, column=2)
        self._run_and_pause_btn = ctk.CTkButton(
            btn_row,
            text="執行並暫停於步驟",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
            width=160,
            command=self._on_start_run_and_pause_at_step,
        )
        self._run_and_pause_btn.grid(row=0, column=3, padx=(12, 0))
        self._record_btn = ctk.CTkButton(
            btn_row,
            text="開始錄製",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
            width=120,
            command=self._on_record_button,
        )
        self._record_btn.grid(row=0, column=4, padx=(12, 0))
        self._open_report_btn = ctk.CTkButton(
            btn_row,
            text="開啟報告",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
            width=120,
            command=self._open_last_report,
        )
        self._open_reports_index_btn = ctk.CTkButton(
            btn_row,
            text="報告列表",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=44,
            width=120,
            command=self._open_reports_index,
        )
        self._open_reports_index_btn.grid(row=0, column=6, padx=(12, 0), sticky="w")
        self._analysis_progress_frame = ctk.CTkFrame(row, fg_color="transparent")
        self._analysis_progress = ctk.CTkProgressBar(
            self._analysis_progress_frame,
            width=420,
            height=14,
        )
        self._analysis_progress.pack(fill="x")
        self._analysis_progress.set(0)
        self._analysis_elapsed_label = ctk.CTkLabel(
            self._analysis_progress_frame,
            text="已運行 00:00",
            font=ctk.CTkFont(size=12),
            text_color=("gray30", "gray65"),
            anchor="w",
        )
        self._analysis_elapsed_label.pack(fill="x", pady=(6, 0))
        self._analysis_progress_frame.pack(fill="x", pady=(20, 0))
        self._analysis_progress_frame.pack_forget()

    def _on_skip_verification_changed(self) -> None:
        checkbox = getattr(self, "_skip_verification_checkbox", None)
        self._skip_verification = checkbox is not None and checkbox.get() == 1
        self._persist_hub_ui_state()

    def _skip_verification_enabled(self) -> bool:
        checkbox = getattr(self, "_skip_verification_checkbox", None)
        if checkbox is None:
            return bool(self._skip_verification)
        return checkbox.get() == 1

    def _set_run_option_checkboxes_state(self, state: str) -> None:
        for checkbox in (
            getattr(self, "_use_tool_cache_checkbox", None),
            getattr(self, "_skip_verification_checkbox", None),
        ):
            if checkbox is not None:
                checkbox.configure(state=state)
        self._set_step_picker_state(state)

    def _set_step_picker_state(self, state: str) -> None:
        for widget in (
            getattr(self, "_script_step_entry", None),
            getattr(self, "_step_minus_btn", None),
            getattr(self, "_step_plus_btn", None),
            getattr(self, "_run_and_pause_btn", None),
        ):
            if widget is not None:
                try:
                    widget.configure(state=state)
                except Exception:
                    pass

    def _on_use_tool_cache_changed(self) -> None:
        self._use_tool_cache = self._use_tool_cache_checkbox.get() == 1
        self._persist_hub_ui_state()

    def _sync_tool_cache_checkbox_for_mode(self) -> None:
        """Hide run options in 智能模式; cache replay and skip-verify are not used there."""
        options = getattr(self, "_run_options_row", None)
        if options is None:
            return
        try:
            selected = self._mode_tabs.get()
        except Exception:
            return
        if selected == _MODE_TAB_SMART:
            options.pack_forget()
            self._sync_step_run_controls_for_mode(selected)
            return
        btn_row = getattr(self, "_actions_btn_row", None)
        if btn_row is not None:
            options.pack(pady=(0, 10), before=btn_row)
        else:
            options.pack(pady=(0, 10))
        self._sync_step_run_controls_for_mode(selected)

    def _sync_step_run_controls_for_mode(self, selected: str | None = None) -> None:
        """Show step picker / pause-at button only in 單一腳本 mode."""
        if selected is None:
            try:
                selected = self._mode_tabs.get()
            except Exception:
                selected = _MODE_TAB_SINGLE
        show = selected == _MODE_TAB_SINGLE
        picker = getattr(self, "_step_picker_frame", None)
        pause_btn = getattr(self, "_run_and_pause_btn", None)
        if picker is not None:
            try:
                if show:
                    if not picker.winfo_ismapped():
                        picker.pack(side="left", padx=(16, 0))
                else:
                    picker.pack_forget()
            except Exception:
                pass
        if pause_btn is not None:
            try:
                if show:
                    pause_btn.grid(row=0, column=3, padx=(12, 0))
                else:
                    pause_btn.grid_remove()
            except Exception:
                pass

    def _nudge_script_step_entry(self, delta: int) -> None:
        entry = getattr(self, "_script_step_entry", None)
        if entry is None:
            return
        try:
            raw = entry.get().strip()
            value = int(raw) if raw else 1
        except ValueError:
            value = 1
        value = max(1, value + int(delta))
        self._set_script_step_entry_value(value)

    def _reset_script_step_entry(self) -> None:
        self._set_script_step_entry_value(1)

    def _set_script_step_entry_value(self, step_1based: int) -> None:
        """Write the step entry and highlight the matching script line."""
        entry = getattr(self, "_script_step_entry", None)
        if entry is None:
            return
        value = max(1, int(step_1based))
        try:
            was = str(entry.cget("state"))
        except Exception:
            was = "normal"
        try:
            if was == "disabled":
                entry.configure(state="normal")
            entry.delete(0, "end")
            entry.insert(0, str(value))
            if was == "disabled":
                entry.configure(state="disabled")
        except Exception:
            return
        self._highlight_script_step(value)

    def _sync_script_step_highlight_from_entry(self) -> None:
        """Keep the script highlight aligned when the step field is typed."""
        entry = getattr(self, "_script_step_entry", None)
        if entry is None:
            return
        try:
            raw = entry.get().strip()
            if not raw:
                return
            value = int(raw)
        except ValueError:
            return
        if value < 1:
            return
        self._highlight_script_step(value)

    def _ensure_script_step_select_tag(self) -> None:
        textbox = getattr(self, "_script_text", None)
        if textbox is None:
            return
        tb = textbox._textbox
        appearance = ctk.get_appearance_mode()
        background = "#3a4a5c" if appearance == "Dark" else "#dbeafe"
        try:
            tb.tag_configure("step_select", background=background)
            # Keep selection highlight under the caret/selection visuals.
            tb.tag_lower("step_select")
        except Exception:
            pass

    def _highlight_script_step(self, step_1based: int) -> None:
        textbox = getattr(self, "_script_text", None)
        if textbox is None:
            return
        self._ensure_script_step_select_tag()
        tb = textbox._textbox
        try:
            tb.tag_remove("step_select", "1.0", "end")
        except Exception:
            return
        try:
            raw = textbox.get("0.0", "end")
        except Exception:
            return
        numbers = executable_source_line_numbers(raw)
        if step_1based < 1 or step_1based > len(numbers):
            return
        line = numbers[step_1based - 1]
        try:
            tb.tag_add("step_select", f"{line}.0", f"{line}.0 lineend + 1 chars")
        except Exception:
            pass

    def _select_script_step_from_source_line(self, source_line: int) -> None:
        try:
            raw = self._script_text.get("0.0", "end")
        except Exception:
            return
        step = step_1based_from_source_line(
            source_line,
            executable_source_line_numbers(raw),
        )
        if step is None:
            return
        self._set_script_step_entry_value(step)

    def _on_script_text_click_select_step(self, event: Any) -> None:
        """Clicking a script line fills the 步驟 entry (works while read-only)."""
        try:
            index = self._script_text._textbox.index(f"@{event.x},{event.y}")
            source_line = int(str(index).split(".", 1)[0])
        except Exception:
            return
        self._select_script_step_from_source_line(source_line)

    def _on_script_gutter_click_select_step(self, event: Any) -> str:
        """Line-number gutter click selects the aligned script step."""
        try:
            # Same viewport y as the script text (scrolls stay locked together).
            index = self._script_text._textbox.index(f"@2,{event.y}")
            source_line = int(str(index).split(".", 1)[0])
        except Exception:
            return "break"
        self._select_script_step_from_source_line(source_line)
        return "break"

    def _parse_script_step_entry_1based(self, *, step_count: int) -> int | None:
        """Return a valid 1-based step number, or None after showing a warning."""
        entry = getattr(self, "_script_step_entry", None)
        raw = entry.get().strip() if entry is not None else "1"
        if not raw:
            raw = "1"
        try:
            value = int(raw)
        except ValueError:
            show_ctk_message(
                self,
                "執行",
                "步驟必須是正整數。",
                kind="warning",
            )
            return None
        if step_count <= 0:
            show_ctk_message(
                self,
                "執行",
                "目前沒有可執行的步驟。",
                kind="warning",
            )
            return None
        if value < 1 or value > step_count:
            show_ctk_message(
                self,
                "執行",
                f"步驟必須介於 1 到 {step_count}。",
                kind="warning",
            )
            return None
        return value

    def _tool_cache_enabled_for_run(self) -> bool:
        try:
            if self._mode_tabs.get() == _MODE_TAB_SMART:
                return False
        except Exception:
            pass
        return self._use_tool_cache_checkbox.get() == 1

    def _show_report_button(self, html_path: Path) -> None:
        if not html_path.is_file():
            return
        self._last_report_html = html_path
        self._open_report_btn.grid(row=0, column=5, padx=(12, 0), sticky="w")

    def _hide_report_button(self) -> None:
        self._last_report_html = None
        self._open_report_btn.grid_remove()

    def _open_report_html(self, html_path: Path) -> None:
        if not html_path.is_file():
            show_ctk_message(self, "報告", f"找不到報告檔案：\n{html_path}", kind="error")
            return
        try:
            url = self._report_http_url(html_path)
            webbrowser.open(url)
        except Exception as e:
            show_ctk_message(self, "報告", f"無法開啟報告：\n{e}", kind="error")

    def _report_http_url(self, html_path: Path) -> str:
        """Serve reports over localhost so interactive report APIs work.

        Uses the common parent of ``runs_dir`` and ``recordings_dir`` when they are
        siblings so index links like ``../recordings/<id>/recording_steps.html``
        resolve instead of 404ing under a runs-only document root.
        """
        settings = load_settings()
        runs_root = Path(settings.runs_dir).resolve()
        recordings_root = Path(settings.recordings_dir).resolve()
        resolved = html_path.resolve()
        serve_root = reports_serve_root(runs_root, recordings_root)
        candidates: list[Path] = [serve_root]
        for extra in (runs_root, recordings_root):
            if extra not in candidates:
                candidates.append(extra)
        for root in candidates:
            try:
                relative = resolved.relative_to(root).as_posix()
            except ValueError:
                continue
            server = ensure_runs_report_server(root)
            return f"{server.base_url}/{relative}"
        return resolved.as_uri()

    def _open_last_report(self) -> None:
        if self._last_report_html is None:
            return
        self._open_report_html(self._last_report_html)

    def _open_reports_index(self) -> None:
        runs_root = Path(load_settings().runs_dir)
        try:
            # List existing pages only. Recording HTML is written when a recording
            # is saved or edited; rewriting it here blocks the window before the browser opens.
            index_path = write_runs_index_html(runs_root, backfill=False)
        except Exception as e:
            show_ctk_message(self, "報告", f"無法建立報告列表：\n{e}", kind="error")
            return
        self._open_report_html(index_path)

    def _set_run_button_idle(self) -> None:
        self._run_btn.configure(text="開始執行", command=self._on_start_run, state="normal")
        pause_at = getattr(self, "_run_and_pause_btn", None)
        if pause_at is not None:
            try:
                pause_at.configure(state="normal")
            except Exception:
                pass
        self._pause_btn.grid_remove()
        self._sync_step_run_controls_for_mode()

    def _set_run_button_running(self) -> None:
        self._run_btn.configure(text="停止執行", command=self._on_stop_run, state="normal")
        pause_at = getattr(self, "_run_and_pause_btn", None)
        if pause_at is not None:
            try:
                pause_at.configure(state="disabled")
            except Exception:
                pass
        self._pause_btn.configure(text="暫停", command=self._on_pause_run, state="normal")
        self._pause_btn.grid(row=0, column=1, padx=(0, 12))

    def _set_pause_button_paused(self) -> None:
        self._pause_btn.configure(text="繼續", command=self._on_resume_run, state="normal")
        self._pause_btn.grid(row=0, column=1, padx=(0, 12))

    def _build_status(self) -> None:
        self._status = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=13))
        self._status.pack(side="bottom", anchor="w", padx=28, pady=(0, 16))

    def _is_analysis_running(self) -> bool:
        thread = self._recording_analysis_thread
        return thread is not None and thread.is_alive()

    def _is_recording_finalizing(self) -> bool:
        thread = self._recording_finalize_thread
        session = self._recording_session
        return (
            (session is not None and session.is_finalizing())
            or (thread is not None and thread.is_alive())
        )

    def _is_recording_busy(self) -> bool:
        session = self._recording_session
        return (session is not None and session.is_active()) or self._is_recording_finalizing()

    def _show_analysis_progress(self, *, reset: bool = True) -> None:
        if self._analysis_progress_frame is not None:
            self._analysis_progress_frame.pack(fill="x", pady=(20, 0))
        if reset and self._analysis_progress is not None:
            self._analysis_progress.set(0)
        self._start_analysis_elapsed_timer()

    def _hide_analysis_progress(self) -> None:
        self._stop_analysis_elapsed_timer()
        if self._analysis_progress_frame is not None:
            self._analysis_progress_frame.pack_forget()
        if self._analysis_progress is not None:
            self._analysis_progress.set(0)
        self._post_rec_prefetch_weight = 0
        self._post_rec_prefetch_done = 0
        self._post_rec_analysis_weight = 0
        self._post_rec_analysis_done = 0

    def _post_recording_progress_active(self) -> bool:
        return (
            self._post_rec_prefetch_weight > 0 or self._post_rec_analysis_weight > 0
        )

    def _emit_combined_post_recording_progress(
        self, *, phase: str, detail: str = ""
    ) -> None:
        total = self._post_rec_prefetch_weight + self._post_rec_analysis_weight
        current = self._post_rec_prefetch_done + self._post_rec_analysis_done
        if total <= 0:
            return
        fraction = min(1.0, current / total)
        if self._analysis_progress is not None:
            self._analysis_progress.set(fraction)
        pct = int(round(100.0 * fraction))
        if phase == "prefetch":
            status = f"正在處理視覺資料 ({pct}%)…"
        else:
            status = f"分析錄製中 ({pct}%)…"
            detail_text = (detail or "").strip()
            if detail_text:
                status = f"{status} {detail_text}"
        self._status.configure(
            text=status,
            text_color=("gray20", "gray65"),
        )

    @staticmethod
    def _format_analysis_elapsed(elapsed_seconds: float) -> str:
        total = max(0, int(elapsed_seconds))
        hours, rem = divmod(total, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours > 0:
            return f"已運行 {hours:d}:{minutes:02d}:{seconds:02d}"
        return f"已運行 {minutes:02d}:{seconds:02d}"

    def _start_analysis_elapsed_timer(self) -> None:
        if self._analysis_elapsed_started_at is not None:
            return
        self._analysis_elapsed_started_at = time.monotonic()
        if self._analysis_elapsed_label is not None:
            self._analysis_elapsed_label.configure(text=self._format_analysis_elapsed(0))
        self._analysis_elapsed_after_id = self.after(1000, self._tick_analysis_elapsed)

    def _tick_analysis_elapsed(self) -> None:
        self._analysis_elapsed_after_id = None
        started_at = self._analysis_elapsed_started_at
        if started_at is None:
            return
        elapsed = time.monotonic() - started_at
        if self._analysis_elapsed_label is not None:
            self._analysis_elapsed_label.configure(
                text=self._format_analysis_elapsed(elapsed)
            )
        self._analysis_elapsed_after_id = self.after(1000, self._tick_analysis_elapsed)

    def _stop_analysis_elapsed_timer(self) -> None:
        after_id = self._analysis_elapsed_after_id
        self._analysis_elapsed_after_id = None
        self._analysis_elapsed_started_at = None
        if after_id is not None:
            try:
                self.after_cancel(after_id)
            except Exception:
                pass
        if self._analysis_elapsed_label is not None:
            self._analysis_elapsed_label.configure(text="已運行 00:00")

    def _set_hub_controls_idle(self) -> None:
        self._run_btn.configure(state="normal")
        self._settings_btn.configure(state="normal")
        for w in self._script_controls:
            w.configure(state="normal")
        for w in self._smart_controls:
            w.configure(state="normal")
        self._set_queue_control_widgets_state("normal")
        self._set_run_option_checkboxes_state("normal")
        if self._record_btn is not None:
            self._record_btn.configure(
                text=self._record_button_idle_label(),
                state="normal",
                command=self._on_record_button,
            )
        self._hide_analysis_progress()
        self._apply_script_editor_lock()

    def _set_hub_controls_recording(self) -> None:
        self._run_btn.configure(state="disabled")
        self._settings_btn.configure(state="disabled")
        for w in self._script_controls:
            if w is self._record_btn:
                continue
            w.configure(state="disabled")
        for w in self._smart_controls:
            w.configure(state="disabled")
        self._set_queue_control_widgets_state("disabled")
        self._set_run_option_checkboxes_state("disabled")
        if self._record_btn is not None:
            self._record_btn.configure(text="停止錄製", state="normal", command=self._on_record_button)
        self._hide_analysis_progress()

    def _set_hub_controls_finalizing(self) -> None:
        self._run_btn.configure(state="disabled")
        self._settings_btn.configure(state="disabled")
        for w in self._script_controls:
            if w is self._record_btn:
                continue
            w.configure(state="disabled")
        for w in self._smart_controls:
            w.configure(state="disabled")
        self._set_queue_control_widgets_state("disabled")
        self._set_run_option_checkboxes_state("disabled")
        if self._record_btn is not None:
            self._record_btn.configure(text="停止分析", state="normal", command=self._on_record_button)
        self._hide_analysis_progress()

    def _set_hub_controls_analyzing(self) -> None:
        self._analysis_cancel_event.clear()
        self._run_btn.configure(state="disabled")
        self._settings_btn.configure(state="disabled")
        for w in self._script_controls:
            if w is self._record_btn:
                continue
            w.configure(state="disabled")
        for w in self._smart_controls:
            w.configure(state="disabled")
        self._set_queue_control_widgets_state("disabled")
        self._set_run_option_checkboxes_state("disabled")
        if self._record_btn is not None:
            self._record_btn.configure(text="停止分析", state="normal", command=self._on_record_button)
        # Keep the bar when continuing from vision-prefetch into analysis.
        self._show_analysis_progress(reset=not self._post_recording_progress_active())

    def _update_analysis_progress(
        self, current: int, total: int, detail: str = ""
    ) -> None:
        if self._post_recording_progress_active():
            if total > 0:
                self._post_rec_analysis_weight = total
            self._post_rec_analysis_done = max(0, current)
            self._emit_combined_post_recording_progress(
                phase="analysis", detail=detail
            )
            return
        if self._analysis_progress is not None and total > 0:
            self._analysis_progress.set(current / total)
        if total > 0:
            pct = int(round(100.0 * current / total))
            status = f"分析錄製中 ({pct}%)…"
        else:
            status = "分析錄製中…"
        detail_text = (detail or "").strip()
        if detail_text:
            status = f"{status} {detail_text}"
        self._status.configure(
            text=status,
            text_color=("gray20", "gray65"),
        )

    def _begin_vision_prefetch_progress(
        self,
        total: int,
        *,
        event_count: int = 0,
        analyze: bool = False,
    ) -> None:
        if total <= 0:
            return
        # Reserve analysis weight up front so prefetch never lands on 100%
        # when a second analysis pass is still queued.
        self._post_rec_prefetch_weight = total
        self._post_rec_prefetch_done = 0
        if analyze and event_count > 0:
            # Matches orchestrator _PROGRESS_UNITS_PER_EVENT (vision + instruction).
            self._post_rec_analysis_weight = max(1, event_count * 2)
        else:
            self._post_rec_analysis_weight = 0
        self._post_rec_analysis_done = 0
        self._show_analysis_progress()
        self._update_vision_prefetch_progress(0, total)

    def _update_vision_prefetch_progress(self, current: int, total: int) -> None:
        if total <= 0:
            return
        self._post_rec_prefetch_weight = total
        self._post_rec_prefetch_done = max(0, min(current, total))
        if self._post_recording_progress_active():
            self._emit_combined_post_recording_progress(phase="prefetch")
            return
        if self._analysis_progress is not None:
            self._analysis_progress.set(current / total)
        pct = int(round(100.0 * current / total))
        self._status.configure(
            text=f"正在處理視覺資料 ({pct}%)…",
            text_color=("gray20", "gray65"),
        )

    def _request_cancel_analysis(self) -> None:
        if not self._is_analysis_running() and not self._is_recording_finalizing():
            return
        self._analysis_cancel_event.set()
        if self._record_btn is not None:
            self._record_btn.configure(state="disabled")
        self._status.configure(text="正在停止分析…", text_color=("gray20", "gray65"))

    def _script_open(self) -> None:
        if not self._confirm_proceed_with_unsaved_script():
            return
        initial = ROOT_DIR / "scripts"
        path = filedialog.askopenfilename(
            parent=self,
            title="開啟腳本",
            initialdir=str(initial) if initial.is_dir() else str(ROOT_DIR),
            filetypes=[("文字檔", "*.txt"), ("全部", "*.*")],
        )
        if not path:
            return
        self._load_script_into_editor(Path(path))

    def _script_open_recording(self) -> None:
        if not self._confirm_proceed_with_unsaved_script():
            return
        folder = self._ask_recording_directory(title="開啟錄製資料夾")
        if folder is None:
            return
        script = self._validate_recording_folder_for_script(folder)
        if script is None:
            show_ctk_message(
                self,
                "開啟錄製",
                f"所選資料夾不是有效的錄製（需有 session.json）。",
                kind="error",
            )
            return
        self._load_script_into_editor(script)
        self._status.configure(text=f"已開啟錄製 {script_display_name(script)}（唯讀）")

    def _script_save(self) -> bool:
        if self._is_recording_script_open():
            self._status.configure(
                text="錄製腳本請在「錄製紀錄」頁面編輯並儲存",
                text_color=("gray20", "gray65"),
            )
            return False
        if self._script_path is not None:
            body = self._script_text.get("0.0", "end").rstrip() + "\n"
            self._script_path.write_text(body, encoding="utf-8")
            self._mark_script_clean()
            self._status.configure(text=f"已儲存 {self._script_path.name}")
            self._persist_hub_ui_state()
            return True
        if self._sync_script_text_to_runtime_cache():
            self._status.configure(text="已儲存執行命令")
            return True
        return self._script_save_as()

    def _script_save_as(self) -> bool:
        if self._is_recording_script_open():
            self._status.configure(
                text="錄製腳本請在「錄製紀錄」頁面編輯並儲存",
                text_color=("gray20", "gray65"),
            )
            return False
        path = filedialog.asksaveasfilename(
            parent=self,
            title="腳本另存新檔",
            defaultextension=".txt",
            filetypes=[("文字檔", "*.txt"), ("全部", "*.*")],
            initialdir=str(ROOT_DIR / "scripts"),
        )
        if not path:
            return False
        p = Path(path)
        # Unlock temporarily if needed to read text (should already be editable for non-recording).
        body = self._script_text.get("0.0", "end").rstrip() + "\n"
        p.write_text(body, encoding="utf-8")
        self._load_script_into_editor(p)
        self._status.configure(text=f"已另存新檔 {p.name}")
        return True

    def _save_recording_instructions_as_new_script(self, lines: list[str]) -> bool:
        """Save analysis instructions to a new file and open it as the current script."""
        if not self._confirm_proceed_with_unsaved_script():
            return False
        path = filedialog.asksaveasfilename(
            parent=self,
            title="存成新檔",
            defaultextension=".txt",
            filetypes=[("文字檔", "*.txt"), ("全部", "*.*")],
            initialdir=str(ROOT_DIR / "scripts"),
        )
        if not path:
            return False
        body = "\n".join(lines).rstrip() + "\n"
        p = Path(path)
        p.write_text(body, encoding="utf-8")
        self._load_script_into_editor(p)
        self._status.configure(text=f"已存成新檔並開啟 {p.name}")
        return True

    def _script_clear(self) -> None:
        """Unload any opened path / cache binding and empty the script editor."""
        if not self._confirm_proceed_before_new_script():
            return
        self._script_path = None
        self._runtime_commands_cache_path = None
        self._script_text.configure(state="normal")
        self._suppress_script_cache_sync = True
        try:
            self._script_text.delete("0.0", "end")
            self._reset_textbox_undo(self._script_text)
        finally:
            self._suppress_script_cache_sync = False
        self._clear_script_step_statuses()
        self._refresh_script_line_numbers()
        self._refresh_script_path_label()
        self._mark_script_clean()
        self._apply_script_editor_lock()
        self._refresh_record_button_idle_label()
        self._reset_script_step_entry()
        self._status.configure(text="", text_color=("gray20", "gray65"))
        self._persist_hub_ui_state()

    def _on_pause_run(self) -> None:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        pause_run()
        self._set_pause_button_paused()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(True)
        self._freeze_replay_progress_for_pause()
        self._status.configure(text="已暫停（點繼續以恢復）")

    def _on_resume_run(self) -> None:
        self._close_replay_editor()
        self._cancel_replay_rerecord()
        self._cancel_retry_countdown()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        resume_run()
        self._set_run_button_running()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(False)
        self._unfreeze_replay_progress_after_resume()
        self._status.configure(text="執行中…")

    def _hold_retry_pause(self) -> None:
        """Cancel the retry countdown and leave the run paused."""
        self._cancel_retry_countdown()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        self._set_pause_button_paused()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(True)
        self._freeze_replay_progress_for_pause()
        self._status.configure(text="已暫停（點繼續以恢復）")

    def _start_retry_countdown(self) -> None:
        """Pause is already set. Show countdown, then resume unless 繼續 is clicked."""
        from src.common.settings import script_retry_wait_seconds

        self._cancel_retry_countdown()
        self._retry_countdown_left = script_retry_wait_seconds()
        self._set_pause_button_paused()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_paused(True)
            overlay.set_countdown(self._retry_countdown_left)
        self._status.configure(text=f"已暫停（{self._retry_countdown_left} 秒後繼續）")
        self._retry_countdown_after_id = self.after(1000, self._tick_retry_countdown)

    def _tick_retry_countdown(self) -> None:
        self._retry_countdown_after_id = None
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._cancel_retry_countdown()
            return
        self._retry_countdown_left -= 1
        overlay = self._replay_overlay
        if self._retry_countdown_left <= 0:
            if overlay is not None:
                overlay.set_countdown(None)
            self._on_resume_run()
            return
        if overlay is not None:
            overlay.set_countdown(self._retry_countdown_left)
        self._status.configure(text=f"已暫停（{self._retry_countdown_left} 秒後繼續）")
        self._retry_countdown_after_id = self.after(1000, self._tick_retry_countdown)

    def _cancel_retry_countdown(self) -> None:
        after_id = self._retry_countdown_after_id
        was_counting = after_id is not None or self._retry_countdown_left > 0
        self._retry_countdown_after_id = None
        self._retry_countdown_left = 0
        if after_id is not None:
            try:
                self.after_cancel(after_id)
            except Exception:
                pass
        if not was_counting:
            return
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_countdown(None)

    def _on_stop_run(self) -> None:
        from main import request_coordinator_cancel

        self._close_replay_editor()
        self._cancel_retry_countdown()

        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._release_replay_overlay()
            return
        self._user_requested_stop = True
        self._status.configure(text="正在停止…")
        # Unblock a paused wait so cancel can proceed promptly.
        resume_run()
        if self._bridge is not None:
            self._bridge.request_stop()
        if not request_coordinator_cancel():
            self._stop_cancel_remaining = 30
            self.after(50, self._try_coordinator_cancel)

    def _try_coordinator_cancel(self) -> None:
        from main import request_coordinator_cancel

        if self._worker_thread is None or not self._worker_thread.is_alive():
            return
        if request_coordinator_cancel():
            return
        self._stop_cancel_remaining -= 1
        if self._stop_cancel_remaining > 0:
            self.after(50, self._try_coordinator_cancel)

    def _on_close(self) -> None:
        if not self._confirm_proceed_with_unsaved_script():
            return
        if not self._confirm_proceed_with_unsaved_smart():
            return
        if self._is_analysis_running():
            self._analysis_cancel_event.set()
        self._destroy_recording_stop_overlay()
        self._destroy_replay_overlay()
        session = self._recording_session
        prefetch = self._vision_prefetch
        hotkey = self._recording_hotkey
        if session is not None and session.is_active():
            self._hide_hub_before_final_capture()
            session.stop()
            if prefetch is not None:
                prefetch.drain_and_stop(timeout=5.0)
        elif self._is_recording_finalizing():
            self._wait_for_recording_finalize()
            if prefetch is not None:
                prefetch.drain_and_stop(timeout=5.0)
        if hotkey is not None:
            hotkey.unregister()
        stop_runs_report_server()
        self._join_report_write_threads()
        self.destroy()

    def _hub_ignore_rect(self) -> tuple[int, int, int, int] | None:
        try:
            if not self.winfo_viewable():
                return None
        except Exception:
            return None
        self.update_idletasks()
        width = int(self.winfo_width())
        height = int(self.winfo_height())
        if width <= 0 or height <= 0:
            return None
        return (
            int(self.winfo_rootx()),
            int(self.winfo_rooty()),
            width,
            height,
        )

    def _recording_ignore_rect_provider(
        self,
    ) -> list[tuple[int, int, int, int]]:
        """Rects that must not become recorded mouse events (hub + stop overlay)."""
        rects: list[tuple[int, int, int, int]] = []
        hub = self._hub_ignore_rect()
        if hub is not None:
            rects.append(hub)
        overlay = self._recording_stop_overlay
        if overlay is not None:
            stop_rect = overlay.ignore_rect()
            if stop_rect is not None:
                rects.append(stop_rect)
        return rects

    def _replay_rerecord_ignore_rect_provider(
        self,
    ) -> list[tuple[int, int, int, int]]:
        """Rects ignored while mid-replay re-recording (hub + replay overlay)."""
        rects: list[tuple[int, int, int, int]] = []
        hub = self._hub_ignore_rect()
        if hub is not None:
            rects.append(hub)
        overlay = self._replay_overlay
        if overlay is not None:
            replay_rect = overlay.ignore_rect()
            if replay_rect is not None:
                rects.append(replay_rect)
        return rects

    def _recording_status_text(self, *, count: int, name: str, continuing: bool = False) -> str:
        verb = "繼續錄製中" if continuing else "錄製中"
        hint = f" · {RECORDING_HOTKEY_DISPLAY} 停止"
        if name:
            return f"{verb} ({count} 個事件){hint}… {name}"
        return f"{verb} ({count} 個事件){hint}…"

    def _show_recording_stop_overlay(self) -> None:
        self._destroy_recording_stop_overlay()
        self._recording_stop_overlay = RecordingStopOverlay(
            self,
            on_stop=self._on_record_button,
        )
        self._show_recording_uia_status_overlay()

    def _show_recording_uia_status_overlay(self) -> None:
        """Show the settle-UIA LED + EFP strip (recording or mid-replay re-record)."""
        self._destroy_recording_uia_status_overlay()
        overlay = RecordingUiaStatusOverlay(self)
        self._recording_uia_status_overlay = overlay
        overlay.set_state("red")
        try:
            self.after(0, overlay.ensure_visible)
            self.after(100, overlay.ensure_visible)
        except Exception:
            pass

    def _destroy_recording_uia_status_overlay(self) -> None:
        status = self._recording_uia_status_overlay
        self._recording_uia_status_overlay = None
        if status is not None:
            try:
                status.destroy()
            except Exception:
                pass

    def _on_recording_uia_status(self, payload: dict) -> None:
        """Settle-UIA LED + idle EFP label (capture threads → Tk)."""
        self.after(0, lambda p=dict(payload): self._apply_recording_uia_status(p))

    def _apply_recording_uia_status(self, payload: dict) -> None:
        overlay = self._recording_uia_status_overlay
        if overlay is None:
            return
        overlay.apply_status(payload)

    def _remember_replay_steps(self, raw: str, recording_dir: Path | None) -> None:
        """Cache step text for the overlay and enable edit only for a recording."""
        if recording_dir is not None:
            instructions, _outcomes = collect_recording_instructions(recording_dir)
            self._replay_step_instructions = instructions
        else:
            self._replay_step_instructions = parse_executable_lines_from_text(raw)
        self._active_recording_dir = recording_dir
        self._replay_event_indices = []
        self._replay_nav_held = False
        self._replay_step_errors = {}
        self._replay_hold_for_error = False
        take_pending_step_jump()
        self._replay_nav_index = 0 if self._replay_step_instructions else None
        self._replay_run_index = 0
        self._pending_replay_delete = None
        overlay = self._replay_overlay
        if overlay is None:
            return
        overlay.set_edit_enabled(recording_dir is not None)
        self._apply_active_step_to_overlay(overlay)

    def _replay_display_index(self) -> int | None:
        if self._replay_nav_index is not None:
            return self._replay_nav_index
        active = active_step_index()
        if active is not None:
            return active
        if self._replay_step_instructions:
            return 0
        return None

    def _show_replay_step(self, index: int | None) -> None:
        overlay = self._replay_overlay
        if overlay is None:
            return
        total = len(self._replay_step_instructions)
        snippet = ""
        if index is not None and 0 <= index < total:
            snippet = self._replay_step_instructions[index]
        error = self._replay_step_errors.get(index, "") if index is not None else ""
        overlay.set_step(index, snippet, total, error=error)

    def _apply_active_step_to_overlay(self, overlay: ReplayControlOverlay) -> None:
        del overlay
        self._show_replay_step(self._replay_display_index())

    def _on_replay_step_delta(self, delta: int) -> None:
        """Pause and queue a jump to an earlier or later step."""
        total = len(self._replay_step_instructions)
        if total <= 0:
            return
        current = self._replay_display_index()
        if current is None:
            current = 0
        target = max(0, min(total - 1, current + delta))
        if target == current and (
            (delta < 0 and current == 0) or (delta > 0 and current >= total - 1)
        ):
            return
        self._replay_nav_held = True
        self._replay_nav_index = target
        self._replay_run_index = target
        request_step_jump(target)
        self._on_pause_run()
        self._show_replay_step(target)

    def _on_script_steps_from_worker(
        self,
        lines: list[str],
        event_indices: list[int | None],
    ) -> None:
        """Keep the overlay step list aligned with the run, including recording edits."""

        def apply() -> None:
            if self._replay_hold_for_error:
                return
            self._replay_step_instructions = list(lines)
            self._replay_event_indices = list(event_indices)
            if self._replay_nav_index is not None and lines:
                self._replay_nav_index = min(self._replay_nav_index, len(lines) - 1)
            elif self._replay_nav_index is None and lines:
                active = active_step_index()
                self._replay_nav_index = active if active is not None else 0
            if self._replay_nav_held:
                self._show_replay_step(self._replay_nav_index)
                return
            self._show_replay_step(self._replay_display_index())

        try:
            self.after(0, apply)
        except Exception:
            return

    def _on_active_step_from_worker(self, step_index: int | None) -> None:
        """Refresh the replay overlay label from the coordinator thread."""
        instruction = active_step_instruction()
        event_index = active_step_event_index()
        phase = step_progress_phase()

        def apply() -> None:
            if self._replay_hold_for_error:
                return
            self._active_replay_event_index = event_index
            if step_index is not None and not step_error(step_index):
                self._replay_step_errors.pop(step_index, None)
            if step_index is not None and isinstance(instruction, str) and instruction:
                while len(self._replay_step_instructions) <= step_index:
                    self._replay_step_instructions.append("")
                self._replay_step_instructions[step_index] = instruction
            if self._replay_nav_held and step_index != self._replay_nav_index:
                return
            self._replay_nav_held = False
            if step_index is not None:
                self._replay_nav_index = step_index
            self._show_replay_step(self._replay_display_index())
            self._on_replay_active_step_progress(step_index, phase=phase)

        try:
            self.after(0, apply)
        except Exception:
            return

    @staticmethod
    def _format_replay_elapsed(elapsed_seconds: float) -> str:
        total = max(0, int(elapsed_seconds))
        minutes, seconds = divmod(total, 60)
        hours, minutes = divmod(minutes, 60)
        if hours > 0:
            return f"{hours:d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _replay_badge_step_text(self, step_index: int | None = None) -> str:
        index = step_index if step_index is not None else self._replay_progress_step_index
        total = len(self._replay_step_instructions)
        if index is None:
            return "重播中"
        if total > 0:
            return f"重播中 · 步驟 {index + 1}/{total}"
        return f"重播中 · 步驟 {index + 1}"

    def _replay_elapsed_seconds(self) -> float:
        elapsed = max(0.0, float(self._replay_elapsed_base_s))
        started = self._replay_elapsed_segment_started_at
        if started is not None:
            elapsed += max(0.0, time.monotonic() - started)
        return elapsed

    def _refresh_replay_monitor_progress(self) -> None:
        frames = self._replay_monitor_frames
        if frames is None:
            return
        phase = self._replay_progress_phase
        path = self._replay_progress_path
        elapsed_text = ""
        if self._replay_progress_step_index is not None or phase or path or self._replay_elapsed_segment_started_at is not None or self._replay_elapsed_base_s > 0:
            elapsed_text = self._format_replay_elapsed(self._replay_elapsed_seconds())
        frames.set_progress(
            step_text=self._replay_badge_step_text(),
            path_text=path,
            efp_target=self._replay_progress_efp_target,
            yolo_ocr_target=self._replay_progress_yolo_ocr_target,
            phase=phase,
            elapsed_text=elapsed_text,
        )

    def _stop_replay_elapsed_timer(self, *, clear_badge: bool = False) -> None:
        after_id = self._replay_elapsed_after_id
        self._replay_elapsed_after_id = None
        if after_id is not None:
            try:
                self.after_cancel(after_id)
            except Exception:
                pass
        self._replay_elapsed_segment_started_at = None
        self._replay_elapsed_base_s = 0.0
        self._replay_progress_phase = ""
        self._replay_progress_phase_before_pause = ""
        self._replay_progress_path = ""
        self._replay_progress_efp_target = ""
        self._replay_progress_yolo_ocr_target = ""
        self._replay_progress_step_index = None
        if clear_badge:
            frames = self._replay_monitor_frames
            if frames is not None:
                frames.clear_progress()

    def _schedule_replay_elapsed_tick(self) -> None:
        if self._replay_elapsed_after_id is not None:
            return
        if self._replay_monitor_frames is None:
            return
        self._replay_elapsed_after_id = self.after(1000, self._tick_replay_elapsed)

    def _tick_replay_elapsed(self) -> None:
        self._replay_elapsed_after_id = None
        if self._replay_monitor_frames is None:
            return
        if self._replay_progress_step_index is None and not self._replay_progress_phase:
            return
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _start_replay_step_elapsed(self, step_index: int, *, phase: str = "") -> None:
        self._replay_progress_step_index = step_index
        self._replay_elapsed_base_s = 0.0
        self._replay_elapsed_segment_started_at = None if is_paused() else time.monotonic()
        self._replay_progress_path = ""
        self._replay_progress_efp_target = ""
        self._replay_progress_yolo_ocr_target = ""
        cleaned = str(phase or "").strip()
        if is_paused():
            self._replay_progress_phase_before_pause = cleaned or "執行中"
            self._replay_progress_phase = "暫停"
        else:
            self._replay_progress_phase = cleaned or "執行中"
            self._replay_progress_phase_before_pause = self._replay_progress_phase
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_replay_active_step_progress(
        self,
        step_index: int | None,
        *,
        phase: str = "",
    ) -> None:
        if step_index is None:
            self._stop_replay_elapsed_timer(clear_badge=True)
            return
        if self._replay_progress_step_index != step_index:
            self._start_replay_step_elapsed(step_index, phase=phase)
            return
        cleaned = str(phase or "").strip()
        if cleaned:
            self._set_replay_progress_phase(cleaned)
        else:
            self._refresh_replay_monitor_progress()

    def _set_replay_progress_phase(self, phase: str) -> None:
        cleaned = str(phase or "").strip()
        if is_paused():
            if cleaned and cleaned != "暫停":
                self._replay_progress_phase_before_pause = cleaned
            self._replay_progress_phase = "暫停"
        else:
            self._replay_progress_phase = cleaned or self._replay_progress_phase or "執行中"
            if cleaned:
                self._replay_progress_phase_before_pause = cleaned
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_step_progress_from_worker(self, phase: str) -> None:
        """Update the「重播中」badge phase from a worker/tool thread."""

        def apply() -> None:
            self._set_replay_progress_phase(phase)

        try:
            self.after(0, apply)
        except Exception:
            return

    def _set_replay_progress_path(self, path: str) -> None:
        self._replay_progress_path = str(path or "").strip()
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_step_vision_path_from_worker(self, path: str) -> None:
        """Update the「重播中」badge resolve path from a worker/tool thread."""

        def apply() -> None:
            self._set_replay_progress_path(path)

        try:
            self.after(0, apply)
        except Exception:
            return

    def _set_replay_progress_targets(
        self, efp_target: str, yolo_ocr_target: str
    ) -> None:
        self._replay_progress_efp_target = str(efp_target or "").strip()
        self._replay_progress_yolo_ocr_target = str(yolo_ocr_target or "").strip()
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _on_pointer_target_from_worker(self, x: int, y: int) -> None:
        """Move replay overlays off ``(x, y)`` before the worker clicks there."""
        applied = threading.Event()

        def apply() -> None:
            try:
                overlay = self._replay_overlay
                if overlay is not None:
                    overlay.avoid_pointer(int(x), int(y))
                frames = self._replay_monitor_frames
                if frames is not None:
                    frames.avoid_pointer(int(x), int(y))
            finally:
                applied.set()

        if threading.current_thread() is threading.main_thread():
            apply()
            return
        try:
            self.after(0, apply)
        except Exception:
            return
        applied.wait(timeout=0.25)

    def _on_step_targets_from_worker(
        self, efp_target: str, yolo_ocr_target: str
    ) -> None:
        """Update the「重播中」badge EFP & YOLO+OCR targets from a worker/tool thread."""

        def apply() -> None:
            self._set_replay_progress_targets(efp_target, yolo_ocr_target)

        try:
            self.after(0, apply)
        except Exception:
            return

    def _freeze_replay_progress_for_pause(self) -> None:
        started = self._replay_elapsed_segment_started_at
        if started is not None:
            self._replay_elapsed_base_s += max(0.0, time.monotonic() - started)
            self._replay_elapsed_segment_started_at = None
        if self._replay_progress_phase and self._replay_progress_phase != "暫停":
            self._replay_progress_phase_before_pause = self._replay_progress_phase
        if self._replay_progress_step_index is not None or self._replay_progress_phase:
            self._replay_progress_phase = "暫停"
            self._refresh_replay_monitor_progress()

    def _unfreeze_replay_progress_after_resume(self) -> None:
        if self._replay_progress_step_index is None and not self._replay_progress_phase:
            return
        restored = self._replay_progress_phase_before_pause.strip() or "執行中"
        self._replay_progress_phase = restored
        if self._replay_elapsed_segment_started_at is None:
            self._replay_elapsed_segment_started_at = time.monotonic()
        self._refresh_replay_monitor_progress()
        self._schedule_replay_elapsed_tick()

    def _sync_replay_steps_from_worker(self, raw: str, script_path: Path) -> None:
        """Publish the queue item's steps on the Tk thread before that script starts."""
        recording_dir = recording_run_dir(script_path)
        applied = threading.Event()

        def apply() -> None:
            try:
                self._remember_replay_steps(raw, recording_dir)
            finally:
                applied.set()

        try:
            self.after(0, apply)
        except Exception:
            self._remember_replay_steps(raw, recording_dir)
            return
        applied.wait(timeout=5.0)

    def _show_replay_overlay(self) -> None:
        self._destroy_replay_overlay()
        overlay = ReplayControlOverlay(
            self,
            on_pause=self._on_pause_run,
            on_resume=self._on_resume_run,
            on_hold_pause=self._hold_retry_pause,
            on_stop=self._on_stop_run,
            on_edit=self._on_edit_replay_step,
            on_delete=self._on_delete_replay_step,
            on_rerecord=self._on_rerecord_replay_step,
            on_insert_rerecord=self._on_insert_rerecord_replay_step,
            on_cancel_rerecord=self._cancel_replay_rerecord,
            on_finish_rerecord=self._on_finish_replay_rerecord,
            on_save_edit=self._on_save_replay_step_edit,
            on_open_report=self._on_open_replay_step_report,
            on_previous=lambda: self._on_replay_step_delta(-1),
            on_next=lambda: self._on_replay_step_delta(1),
            edit_enabled=self._active_recording_dir is not None,
        )
        self._replay_overlay = overlay
        self._apply_active_step_to_overlay(overlay)
        self._replay_monitor_frames = ReplayMonitorFrameOverlay(
            self,
            monitor_indices=self._selected_monitor_indices(),
        )
        set_pointer_target_callback(self._on_pointer_target_from_worker)
        set_step_progress_callback(self._on_step_progress_from_worker)
        set_step_vision_path_callback(self._on_step_vision_path_from_worker)
        set_step_targets_callback(self._on_step_targets_from_worker)
        existing_phase = step_progress_phase()
        existing_path = step_vision_path()
        existing_efp, existing_yolo = step_targets()
        if existing_path:
            self._replay_progress_path = existing_path
        if existing_efp or existing_yolo:
            self._replay_progress_efp_target = existing_efp
            self._replay_progress_yolo_ocr_target = existing_yolo
        active = active_step_index()
        if active is not None:
            self._on_replay_active_step_progress(active, phase=existing_phase)
            if existing_path:
                self._set_replay_progress_path(existing_path)
            if existing_efp or existing_yolo:
                self._set_replay_progress_targets(existing_efp, existing_yolo)

    def _destroy_replay_monitor_frames(self) -> None:
        self._stop_replay_elapsed_timer(clear_badge=False)
        frames = self._replay_monitor_frames
        self._replay_monitor_frames = None
        if frames is not None:
            frames.destroy()

    def _destroy_replay_overlay(self) -> None:
        set_pointer_target_callback(None)
        set_step_progress_callback(None)
        set_step_vision_path_callback(None)
        set_step_targets_callback(None)
        self._destroy_replay_monitor_frames()
        self._cancel_retry_countdown()
        self._cancel_replay_rerecord()
        overlay = self._replay_overlay
        self._replay_overlay = None
        if overlay is not None:
            overlay.destroy()

    def _release_replay_overlay(self) -> None:
        """Drop the replay overlay and the step text it was showing."""
        worker = self._worker_thread
        if worker is None or not worker.is_alive():
            self._commit_pending_replay_delete(keep_in_session=True)
        self._replay_hold_for_error = False
        self._active_recording_dir = None
        self._replay_step_instructions = []
        self._replay_event_indices = []
        self._replay_nav_index = None
        self._replay_nav_held = False
        self._replay_step_errors = {}
        self._active_replay_event_index = None
        self._destroy_replay_overlay()

    def _close_replay_editor(self) -> None:
        overlay = self._replay_overlay
        if overlay is not None and overlay.is_editing():
            overlay.end_edit()

    def _cancel_replay_rerecord(self) -> None:
        """Disarm mid-replay re-record without writing."""
        if self._step_rerecord.is_active():
            self._step_rerecord.cancel()
        overlay = self._replay_overlay
        if overlay is not None and overlay.is_rerecording():
            overlay.end_rerecord()
        self._destroy_recording_uia_status_overlay()

    def _current_replay_event_kind(self) -> str | None:
        recording_dir = self._active_recording_dir
        event_index = self._current_replay_event_index()
        if recording_dir is None or event_index is None:
            return None
        payload = read_json(
            Path(recording_dir) / "events" / f"event_{event_index:03d}.json",
            None,
        )
        if not isinstance(payload, dict):
            return None
        kind = payload.get("kind")
        return kind if isinstance(kind, str) else None

    def _on_rerecord_replay_step(self) -> None:
        """Pause and arm multi-action capture that replaces the current event."""
        self._begin_replay_gesture_capture(mode="replace")

    def _on_insert_rerecord_replay_step(self) -> None:
        """Pause and arm multi-action capture that inserts after the current event."""
        self._begin_replay_gesture_capture(mode="insert_after")

    def _begin_replay_gesture_capture(self, *, mode: RerecordMode) -> None:
        """Shared arm path for 重新錄製 (replace) and 插入錄製 (insert after)."""
        title = "插入錄製" if mode == "insert_after" else "重新錄製"
        overlay = self._replay_overlay
        if overlay is None or overlay.is_editing() or overlay.is_rerecording():
            return
        if self._recording_session.is_active() or self._step_rerecord.is_active():
            show_ctk_message(
                self,
                title,
                f"目前已有錄製進行中，無法同時{title}。",
                kind="warning",
            )
            return
        if step_is_busy():
            show_ctk_message(
                self,
                title,
                f"這個步驟仍在執行中，請等到暫停後再{title}。",
                kind="warning",
            )
            return
        self._cancel_retry_countdown()
        self._on_pause_run()
        recording_dir = self._active_recording_dir
        if recording_dir is None:
            return
        event_index = self._current_replay_event_index()
        kind = self._current_replay_event_kind()
        if event_index is None:
            show_ctk_message(
                self,
                title,
                "找不到這個步驟的錄製內容。",
                kind="warning",
            )
            return
        if mode == "replace" and not event_kind_is_rerecordable(kind):
            show_ctk_message(
                self,
                title,
                "這個步驟類型目前不支援重新錄製。",
                kind="warning",
            )
            return
        display_index = self._replay_display_index()
        # LED/EFP strip before capture.start so the initial red emit is visible.
        self._show_recording_uia_status_overlay()
        try:
            self._step_rerecord.arm(
                run_dir=Path(recording_dir),
                event_index=event_index,
                mode=mode,
                ignore_rect_provider=self._replay_rerecord_ignore_rect_provider,
                on_uia_status=self._on_recording_uia_status,
                on_done=lambda result, step=display_index: self.after(
                    0,
                    lambda: self._on_replay_rerecord_done(result, step),
                ),
                on_error=lambda exc, capture_mode=mode: self.after(
                    0, lambda: self._on_replay_rerecord_error(exc, mode=capture_mode)
                ),
                on_cancelled=lambda capture_mode=mode: self.after(
                    0, lambda: self._on_replay_rerecord_cancelled(mode=capture_mode)
                ),
            )
        except Exception as exc:
            self._destroy_recording_uia_status_overlay()
            show_ctk_message(
                self,
                title,
                f"無法開始{title}：\n{exc}",
                kind="error",
            )
            return
        if mode == "insert_after":
            prompt = "請執行要插入的動作，完成後按「完成錄製」（Esc 取消）"
            status = "已暫停（插入錄製中：請執行動作後按完成錄製）"
        else:
            prompt = "請執行正確動作，完成後按「完成錄製」（Esc 取消）"
            status = "已暫停（重新錄製中：請執行動作後按完成錄製）"
        overlay.begin_rerecord(prompt)
        try:
            self._pause_btn.configure(state="disabled")
        except Exception:
            pass
        self._status.configure(text=status)

    def _restore_pause_button_after_rerecord(self) -> None:
        """Re-enable hub 繼續 after re-record ends (still paused)."""
        if not is_paused():
            return
        try:
            self._set_pause_button_paused()
        except Exception:
            pass

    def _on_finish_replay_rerecord(self) -> None:
        """Stop multi-action capture and splice the new gestures into the recording."""
        if not self._step_rerecord.is_armed():
            return
        mode = self._step_rerecord.capture_mode()
        label = "插入錄製" if mode == "insert_after" else "重新錄製"
        self._destroy_recording_uia_status_overlay()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.set_rerecord_message(f"正在處理{label}…")
        self._status.configure(text=f"已暫停（正在處理{label}…）")
        self._step_rerecord.finish()

    def _on_replay_rerecord_cancelled(self, *, mode: RerecordMode = "replace") -> None:
        self._destroy_recording_uia_status_overlay()
        overlay = self._replay_overlay
        if overlay is not None and overlay.is_rerecording():
            overlay.end_rerecord()
        self._restore_pause_button_after_rerecord()
        if is_paused():
            label = "插入錄製" if mode == "insert_after" else "重新錄製"
            self._status.configure(text=f"已暫停（已取消{label}）")

    def _on_replay_rerecord_error(
        self,
        exc: BaseException,
        *,
        mode: RerecordMode = "replace",
    ) -> None:
        title = "插入錄製" if mode == "insert_after" else "重新錄製"
        self._destroy_recording_uia_status_overlay()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.end_rerecord()
            overlay.set_rerecord_message("")
        self._restore_pause_button_after_rerecord()
        if isinstance(exc, EmptyRerecordError):
            empty_msg = (
                str(exc)
                or (
                    "沒有錄到任何動作，未插入步驟。"
                    if mode == "insert_after"
                    else "沒有錄到任何動作，原步驟未變更。"
                )
            )
            show_ctk_message(self, title, empty_msg, kind="warning")
            if is_paused():
                self._status.configure(text=f"已暫停（{title}未變更步驟）")
            return
        show_ctk_message(
            self,
            title,
            f"{title}失敗：\n{exc}",
            kind="error",
        )
        if is_paused():
            self._status.configure(text=f"已暫停（{title}失敗）")

    def _on_replay_rerecord_done(
        self,
        result: dict[str, Any],
        display_index: int | None,
    ) -> None:
        """Apply spliced steps, jump past the repair block, and stay paused."""
        self._destroy_recording_uia_status_overlay()
        overlay = self._replay_overlay
        if overlay is not None:
            overlay.end_rerecord()
        self._restore_pause_button_after_rerecord()
        mode_raw = result.get("mode")
        mode: RerecordMode = (
            "insert_after" if mode_raw == "insert_after" else "replace"
        )
        step = display_index if isinstance(display_index, int) else self._replay_display_index()
        instructions_raw = result.get("instructions")
        event_indices_raw = result.get("event_indices")
        placeholder = "(插入錄製步驟)" if mode == "insert_after" else "(重新錄製步驟)"
        instructions: list[str] = []
        if isinstance(instructions_raw, list):
            for item in instructions_raw:
                if isinstance(item, str) and item.strip():
                    instructions.append(item.strip())
                else:
                    instructions.append(str(item or "").strip() or placeholder)
        # Legacy single-instruction payload.
        if not instructions:
            single = result.get("instruction")
            if isinstance(single, str) and single.strip():
                instructions = [single.strip()]
        new_event_indices: list[int | None] = []
        if isinstance(event_indices_raw, list):
            for item in event_indices_raw:
                new_event_indices.append(item if isinstance(item, int) else None)
        while len(new_event_indices) < len(instructions):
            new_event_indices.append(None)
        new_event_indices = new_event_indices[: len(instructions)]

        resume_at: int | None = None
        if step is not None and instructions:
            if mode == "insert_after":
                block_start = step + 1
                count = len(instructions)
                shifted: dict[int, str] = {}
                for index, text in self._replay_step_errors.items():
                    if index >= block_start:
                        shifted[index + count] = text
                    else:
                        shifted[index] = text
                self._replay_step_errors = shifted
                while len(self._replay_step_instructions) < block_start:
                    self._replay_step_instructions.append("")
                while len(self._replay_event_indices) < len(self._replay_step_instructions):
                    self._replay_event_indices.append(None)
                self._replay_step_instructions[block_start:block_start] = instructions
                self._replay_event_indices[block_start:block_start] = new_event_indices
            else:
                block_start = step
                self._replay_step_errors.pop(step, None)
                # Shift errors for steps after the replaced index when inserting extras.
                extra = max(0, len(instructions) - 1)
                if extra:
                    shifted = {}
                    for index, text in self._replay_step_errors.items():
                        if index > step:
                            shifted[index + extra] = text
                        else:
                            shifted[index] = text
                    self._replay_step_errors = shifted
                while len(self._replay_step_instructions) <= step:
                    self._replay_step_instructions.append("")
                while len(self._replay_event_indices) < len(self._replay_step_instructions):
                    self._replay_event_indices.append(None)
                self._replay_step_instructions[step : step + 1] = instructions
                self._replay_event_indices[step : step + 1] = new_event_indices

            # Land after the whole repair block (not on the first new step).
            resume_at = block_start + len(instructions)
            total = len(self._replay_step_instructions)
            self._replay_nav_held = True
            if resume_at < total:
                self._replay_nav_index = resume_at
                self._replay_run_index = resume_at
                request_step_jump(resume_at)
                self._show_replay_step(resume_at)
            else:
                # No following step: brain past-end; overlay stays on last new step.
                focus = total - 1 if total > 0 else None
                self._replay_nav_index = focus
                self._replay_run_index = total
                request_step_jump(total)
                self._show_replay_step(focus)

        has_following = (
            isinstance(resume_at, int)
            and resume_at < len(self._replay_step_instructions)
        )
        if mode == "insert_after":
            status = (
                "已暫停（步驟已插入，請按「繼續」從下一個步驟執行）"
                if has_following
                else "已暫停（步驟已插入，已無後續步驟）"
            )
        else:
            status = (
                "已暫停（步驟已重新錄製，請按「繼續」從下一個步驟執行）"
                if has_following
                else "已暫停（步驟已重新錄製，已無後續步驟）"
            )
        self._status.configure(text=status)
        if overlay is not None:
            try:
                overlay.set_rerecord_message("")
            except Exception:
                pass
        prefer = (
            (self._replay_nav_index + 1)
            if isinstance(self._replay_nav_index, int)
            else None
        )
        self._refresh_open_recording_script_preview(prefer_step_1based=prefer)

    def _current_replay_event_index(self) -> int | None:
        """Recording event id for the step the overlay is showing."""
        recording_dir = self._active_recording_dir
        if recording_dir is None:
            return None
        event_index: int | None = None
        step = self._replay_display_index()
        if step is not None and 0 <= step < len(self._replay_event_indices):
            raw_event = self._replay_event_indices[step]
            if isinstance(raw_event, int):
                event_index = raw_event
        if event_index is None and step is not None and step == active_step_index():
            event_index = self._active_replay_event_index
        if event_index is None and step is not None:
            indices = collect_recording_instruction_event_indices(recording_dir)
            if 0 <= step < len(indices):
                event_index = indices[step]
        return event_index

    def _replay_reload_index(self) -> int:
        """Script index whose earlier steps stay in this run after a recording edit."""
        jump = peek_pending_step_jump()
        if isinstance(jump, int):
            return max(0, jump)
        return max(0, int(self._replay_run_index))

    def _on_delete_replay_step(self) -> None:
        """Pause, confirm, and delete the step the overlay is showing."""
        if self._replay_overlay is None or self._active_recording_dir is None:
            return
        self._cancel_retry_countdown()
        self._on_pause_run()
        display_index = self._replay_display_index()
        event_index = self._current_replay_event_index()
        if display_index is None or event_index is None:
            show_ctk_message(
                self,
                "刪除步驟",
                "找不到這個步驟的錄製內容。",
                kind="warning",
            )
            return
        snippet = ""
        if 0 <= display_index < len(self._replay_step_instructions):
            snippet = self._replay_step_instructions[display_index].strip()
        lines = ["確定刪除這個步驟？", "將從錄製中移除，且無法復原。"]
        if snippet:
            lines.insert(1, snippet)
        waiting = step_is_busy() and event_index == active_step_event_index()
        if waiting:
            lines.append("這個步驟會先做完，完成後才從錄製移除。")
        elif display_index < self._replay_reload_index():
            lines.append("這次執行會保留它的位置。下一輪重播不會再包含它。")
        else:
            lines.append("繼續後會從下一個步驟執行。")
        if not confirm_ctk_message(self, "刪除步驟", "\n".join(lines)):
            return
        self._close_replay_editor()
        if waiting:
            self._pending_replay_delete = (event_index, display_index)
            self._set_replay_delete_status("此步驟結束後會從錄製刪除")
            return
        self._finish_replay_step_delete(
            event_index,
            display_index,
            keep_in_session=display_index < self._replay_reload_index(),
        )

    def _commit_pending_replay_delete(self, *, keep_in_session: bool) -> None:
        pending = self._pending_replay_delete
        if pending is None:
            return
        self._pending_replay_delete = None
        event_index, display_index = pending
        self._finish_replay_step_delete(
            event_index,
            display_index,
            keep_in_session=keep_in_session,
        )

    def _finish_replay_step_delete(
        self,
        event_index: int,
        display_index: int,
        *,
        keep_in_session: bool,
    ) -> None:
        recording_dir = self._active_recording_dir
        if recording_dir is None:
            return
        try:
            delete_recording_event(
                Path(recording_dir).parent,
                Path(recording_dir).name,
                event_index,
            )
        except ValueError as exc:
            show_ctk_message(
                self,
                "刪除步驟",
                self._replay_edit_error_text(exc),
                kind="error",
            )
            return
        except Exception as exc:
            show_ctk_message(self, "刪除步驟", f"無法刪除：{exc}", kind="error")
            return
        if keep_in_session:
            self._set_replay_delete_status("已從錄製刪除，這次執行仍保留此步驟的位置")
            self._refresh_open_recording_script_preview()
            return
        self._drop_replay_step_from_overlay(display_index)
        if self._replay_step_instructions:
            self._set_replay_delete_status("已刪除步驟，繼續後會從下一個步驟執行")
        else:
            self._set_replay_delete_status("已刪除最後一個步驟")
        prefer = (
            (self._replay_nav_index + 1)
            if isinstance(self._replay_nav_index, int)
            else None
        )
        self._refresh_open_recording_script_preview(prefer_step_1based=prefer)

    def _drop_replay_step_from_overlay(self, display_index: int) -> None:
        """Remove one not-yet-started step from the overlay list."""
        if 0 <= display_index < len(self._replay_step_instructions):
            del self._replay_step_instructions[display_index]
        if 0 <= display_index < len(self._replay_event_indices):
            del self._replay_event_indices[display_index]
        shifted: dict[int, str] = {}
        for index, text in self._replay_step_errors.items():
            if index == display_index:
                continue
            shifted[index - 1 if index > display_index else index] = text
        self._replay_step_errors = shifted
        total = len(self._replay_step_instructions)
        jump = peek_pending_step_jump()
        if total <= 0:
            self._replay_nav_index = None
            self._replay_nav_held = False
            self._show_replay_step(None)
            return
        nav = self._replay_nav_index if self._replay_nav_index is not None else display_index
        if jump is not None:
            if jump > display_index:
                jump -= 1
            elif jump == display_index:
                jump = min(display_index, total - 1)
            request_step_jump(jump)
            nav = jump
            self._replay_nav_held = True
        elif nav > display_index:
            nav -= 1
        elif nav >= display_index:
            nav = min(display_index, total - 1)
        self._replay_nav_index = max(0, min(nav, total - 1))
        self._show_replay_step(self._replay_nav_index)

    def _set_replay_delete_status(self, text: str) -> None:
        if is_paused():
            text = f"已暫停（{text}）"
        try:
            self._status.configure(text=text)
        except Exception:
            pass

    def _on_open_replay_step_report(self) -> None:
        """Open the recording page for window checks and the baseline image."""
        recording_dir = self._active_recording_dir
        if recording_dir is None:
            return
        self._open_recording_step_report(recording_dir, self._current_replay_event_index())

    def _on_edit_replay_step(self) -> None:
        """Pause and edit this step's instruction and verification checks."""
        overlay = self._replay_overlay
        if overlay is None or overlay.is_editing():
            return
        self._cancel_retry_countdown()
        self._on_pause_run()
        recording_dir = self._active_recording_dir
        if recording_dir is None:
            return
        event_index = self._current_replay_event_index()
        fields = None if event_index is None else self._load_replay_step_fields(
            recording_dir, event_index
        )
        if event_index is None or fields is None:
            show_ctk_message(
                self,
                "編輯步驟",
                "找不到這個步驟的錄製內容。",
                kind="warning",
            )
            return
        instruction, checks, skip_on_fail, continue_only_on_fail = fields
        overlay.begin_edit(
            instruction,
            checks,
            skip_on_fail=skip_on_fail,
            continue_only_on_fail=continue_only_on_fail,
        )

    def _load_replay_step_fields(
        self,
        recording_dir: Path,
        event_index: int,
    ) -> tuple[str, list[tuple[str, int | None, str, str, bool]], bool, bool] | None:
        from src.common.session_html import window_verify_check_rows
        from src.recorder.analyze import (
            continue_only_on_fail_enabled,
            skip_on_fail_enabled,
        )

        analysis = read_json(
            Path(recording_dir) / "analysis" / f"event_{event_index:03d}.json",
            None,
        )
        if not isinstance(analysis, dict):
            return None
        instruction = analysis.get("instruction")
        if not isinstance(instruction, str):
            instruction = ""
        continue_only_on_fail = continue_only_on_fail_enabled(analysis)
        skip_on_fail = skip_on_fail_enabled(analysis) and not continue_only_on_fail
        return (
            instruction,
            window_verify_check_rows(analysis),
            skip_on_fail,
            continue_only_on_fail,
        )

    def _on_save_replay_step_edit(
        self,
        instruction: str,
        disabled: list[str],
        skip_on_fail: bool = False,
        continue_only_on_fail: bool = False,
    ) -> bool:
        """Write the overlay instruction, fail-policy flags, and unchecked checks."""
        overlay = self._replay_overlay
        recording_dir = self._active_recording_dir
        event_index = self._current_replay_event_index()
        if recording_dir is None or event_index is None:
            if overlay is not None:
                overlay.set_edit_message("找不到這個步驟的錄製內容。")
            return False
        try:
            self._persist_replay_step_edit(
                recording_dir,
                event_index,
                instruction=instruction,
                disabled=disabled,
                skip_on_fail=skip_on_fail,
                continue_only_on_fail=continue_only_on_fail,
            )
        except ValueError as exc:
            if overlay is not None:
                overlay.set_edit_message(self._replay_edit_error_text(exc))
            return False
        except Exception as exc:
            if overlay is not None:
                overlay.set_edit_message(f"無法儲存：{exc}")
            return False
        step = self._replay_display_index()
        cleaned = instruction.strip()
        if step is not None:
            while len(self._replay_step_instructions) <= step:
                self._replay_step_instructions.append("")
            self._replay_step_instructions[step] = cleaned
            self._show_replay_step(step)
        if is_paused():
            self._status.configure(text="已暫停（步驟內容已儲存）")
        else:
            self._status.configure(text="步驟內容已儲存")
        prefer = (step + 1) if isinstance(step, int) else None
        self._refresh_open_recording_script_preview(prefer_step_1based=prefer)
        return True

    def _persist_replay_step_edit(
        self,
        recording_dir: Path,
        event_index: int,
        *,
        instruction: str,
        disabled: list[str],
        skip_on_fail: bool = False,
        continue_only_on_fail: bool = False,
    ) -> None:
        from src.recorder.window_snapshot import (
            effective_window_verify_predicate,
            normalize_window_verify_disabled,
        )

        analysis = read_json(
            Path(recording_dir) / "analysis" / f"event_{event_index:03d}.json",
            {},
        )
        if not isinstance(analysis, dict):
            analysis = {}
        current_instruction = analysis.get("instruction")
        if not isinstance(current_instruction, str):
            current_instruction = ""
        if len(instruction) > 8192:
            raise ValueError("instruction is too long")
        if instruction.strip() != current_instruction.strip() and not instruction.strip():
            raise ValueError("instruction is empty")
        if skip_on_fail and continue_only_on_fail:
            raise ValueError("skip_on_fail and continue_only_on_fail are mutually exclusive")
        if continue_only_on_fail:
            skip_on_fail = False
        recorded = effective_window_verify_predicate(analysis)
        normalized = (
            normalize_window_verify_disabled(recorded, disabled, strict=True)
            if recorded
            else []
        )
        current_disabled = analysis.get("window_verify_disabled")
        previous = normalize_window_verify_disabled(
            recorded,
            current_disabled if isinstance(current_disabled, list) else [],
            strict=False,
        )
        previous_skip = bool(analysis.get("skip_on_fail"))
        previous_continue = bool(analysis.get("continue_only_on_fail"))
        runs_root = Path(recording_dir).parent
        run_id = Path(recording_dir).name
        if instruction.strip() != current_instruction.strip():
            apply_recording_event_instruction(
                runs_root,
                run_id,
                event_index,
                instruction=instruction,
            )
        if recorded and normalized != previous:
            apply_recording_event_verify_conditions(
                runs_root,
                run_id,
                event_index,
                disabled=normalized,
            )
        if (skip_on_fail, continue_only_on_fail) != (previous_skip, previous_continue):
            apply_recording_event_step_fail_policy(
                runs_root,
                run_id,
                event_index,
                skip_on_fail=skip_on_fail,
                continue_only_on_fail=continue_only_on_fail,
            )

    @staticmethod
    def _replay_edit_error_text(exc: ValueError) -> str:
        message = str(exc)
        if message == "instruction is empty":
            return "指令不可為空白"
        if message == "instruction is too long":
            return "指令過長"
        if message == "skip_on_fail and continue_only_on_fail are mutually exclusive":
            return "「失敗可跳過」與「失敗才繼續」不能同時啟用"
        if message in {"event not found", "analysis not found", "invalid event index"}:
            return "找不到這個步驟的錄製內容"
        return f"無法儲存：{message}"

    def _open_recording_step_report(
        self,
        recording_dir: Path,
        event_index: int | None,
    ) -> None:
        html_path = Path(recording_dir) / "recording_steps.html"
        if not html_path.is_file():
            try:
                from src.common.session_html import write_recording_html_from_run

                html_path = write_recording_html_from_run(
                    Path(recording_dir), update_index=False
                )
            except Exception as exc:
                show_ctk_message(
                    self,
                    "錄製報告",
                    f"無法建立錄製報告：\n{exc}",
                    kind="error",
                )
                return
        if not html_path.is_file():
            show_ctk_message(self, "錄製報告", "找不到錄製報告路徑。", kind="warning")
            return
        url = self._report_http_url(html_path)
        if event_index is not None:
            url = f"{url}#event-{event_index}"
        try:
            webbrowser.open(url)
        except Exception as exc:
            show_ctk_message(self, "錄製報告", f"無法開啟報告：\n{exc}", kind="error")

    def _destroy_recording_stop_overlay(self) -> None:
        overlay = self._recording_stop_overlay
        self._recording_stop_overlay = None
        if overlay is not None:
            overlay.destroy()
        self._destroy_recording_uia_status_overlay()

    def _schedule_toggle_recording(self) -> None:
        if not self._recorder_ready:
            return
        self.after(0, self._toggle_recording)

    @staticmethod
    def _is_recording_folder(run_dir: Path) -> bool:
        return run_dir.is_dir() and (
            (run_dir / "session.json").is_file() or (run_dir / "events").is_dir()
        )

    @staticmethod
    def _count_recording_events(run_dir: Path) -> int:
        manifest = read_json(run_dir / "session.json", {})
        if isinstance(manifest, dict):
            events = manifest.get("events")
            if isinstance(events, list):
                return len(events)
        events_dir = run_dir / "events"
        if events_dir.is_dir():
            return len(list(events_dir.glob("event_*.json")))
        return 0

    def _on_analyze_recording_folder(self) -> None:
        if self._is_analysis_running():
            return
        if not self._recorder_ready or self._recording_session is None:
            show_ctk_message(self, "錄製分析", "錄製元件仍在載入，請稍候。", kind="warning")
            return
        if self._worker_thread and self._worker_thread.is_alive():
            show_ctk_message(self, "錄製分析", "請先停止執行再分析錄製。", kind="warning")
            return
        if self._recording_session.is_active():
            show_ctk_message(self, "錄製分析", "請先停止錄製再分析。", kind="warning")
            return
        if self._is_recording_finalizing():
            show_ctk_message(self, "錄製分析", "請等待錄製完成。", kind="warning")
            return

        settings = load_settings()
        initial = Path(settings.recordings_dir)
        folder = filedialog.askdirectory(
            parent=self,
            title="選擇錄製資料夾",
            initialdir=str(initial) if initial.is_dir() else str(ROOT_DIR),
        )
        if not folder:
            return

        run_dir = Path(folder)
        if not self._is_recording_folder(run_dir):
            show_ctk_message(
                self,
                "錄製分析",
                "所選資料夾不是有效的錄製工作階段。",
                kind="error",
            )
            return

        event_count = self._count_recording_events(run_dir)
        if event_count <= 0:
            show_ctk_message(self, "錄製分析", "此錄製資料夾沒有事件可分析。", kind="warning")
            return

        self._start_recording_analysis(run_dir, event_count)

    def _on_record_button(self) -> None:
        if self._is_analysis_running() or self._is_recording_finalizing():
            self._request_cancel_analysis()
            return
        self._toggle_recording()

    def _toggle_recording(self) -> None:
        if self._is_analysis_running():
            return
        if self._is_recording_finalizing():
            return
        if not self._recorder_ready or self._recording_session is None:
            show_ctk_message(self, "錄製", "錄製元件仍在載入，請稍候。", kind="warning")
            return
        if self._worker_thread and self._worker_thread.is_alive():
            show_ctk_message(self, "錄製", "請先停止執行再開始錄製。", kind="warning")
            return
        if self._recording_session.is_active():
            self._stop_recording(analyze=True)
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            return
        if self._is_recording_finalizing():
            return
        if self._recording_session.is_active():
            return
        existing_run_dir: Path | None = None
        if self._can_continue_recording() and self._script_path is not None:
            existing_run_dir = Path(self._script_path)
        try:
            self._recording_session.set_suppress_hotkey_keys(True)
            run_dir = self._recording_session.start(
                ignore_rect_provider=self._recording_ignore_rect_provider,
                existing_run_dir=existing_run_dir,
            )
        except Exception as exc:
            self._recording_session.set_suppress_hotkey_keys(False)
            show_ctk_message(self, "錄製", f"無法開始錄製：{exc}", kind="error")
            return
        finally:
            self.after(400, lambda: self._recording_session.set_suppress_hotkey_keys(False))

        self._set_hub_controls_recording()
        self._vision_prefetch.start(run_dir)
        continuing = existing_run_dir is not None
        self._status.configure(
            text=self._recording_status_text(
                count=0,
                name=run_dir.name,
                continuing=continuing,
            ),
            text_color=("gray20", "gray65"),
        )
        # Create overlays before iconify so construction is not racing minimize.
        # Stop without restoring the hub: floating control + hotkey while minimized.
        self._show_recording_stop_overlay()
        try:
            self.iconify()
        except Exception:
            pass
        # Hub minimize must not hide the UIA LED (it is not transient); re-pin.
        status = self._recording_uia_status_overlay
        if status is not None:
            try:
                self.after(0, status.ensure_visible)
                self.after(100, status.ensure_visible)
            except Exception:
                pass

    def _on_recording_event(self, event: RecordedEvent) -> None:
        self._vision_prefetch.enqueue(event)
        count = self._recording_session.event_count()
        run_dir = self._recording_session.run_dir()
        name = run_dir.name if run_dir is not None else ""
        self.after(
            0,
            lambda: self._status.configure(
                text=self._recording_status_text(count=count, name=name),
                text_color=("gray20", "gray65"),
            ),
        )

    def _stop_recording(self, *, analyze: bool) -> None:
        if not self._recording_session.is_active() or self._is_recording_finalizing():
            return
        self._analysis_cancel_event.clear()
        # Cut input first so restore/minimize of the hub cannot become events.
        self._recording_session.begin_stop()
        self._destroy_recording_stop_overlay()
        try:
            self.update_idletasks()
        except Exception:
            pass
        # Let the floating stop control clear before final_after capture.
        time.sleep(_HUB_HIDE_SETTLE_SECONDS)
        self._set_hub_controls_finalizing()
        self._status.configure(text="正在完成錄製…", text_color=("gray20", "gray65"))
        # Happy path: hub stays minimized → capture final_after → restore after.
        # Fallback: if the user restored the hub to press Stop, hide it again so
        # the baseline is the recorded app, not the hub chrome.
        self._hide_hub_before_final_capture()
        self._start_recording_finalize_worker(analyze=analyze)

    def _hide_hub_before_final_capture(self) -> None:
        """Iconify the hub only when it is currently visible (stop-via-hub fallback).

        Preferred stop is hotkey / floating overlay while the hub stays minimized,
        so final_after can be captured without a hide/show cycle.
        """
        try:
            if not self.winfo_viewable():
                return
            self.iconify()
            self.update_idletasks()
        except Exception:
            return
        time.sleep(_HUB_HIDE_SETTLE_SECONDS)

    def _start_recording_finalize_worker(self, *, analyze: bool) -> None:
        if self._recording_finalize_thread is not None and self._recording_finalize_thread.is_alive():
            return

        def worker() -> None:
            restored = threading.Event()

            def restore_hub_soon() -> None:
                if restored.is_set():
                    return
                restored.set()
                self.after(0, self._restore_hub_after_final_capture)

            try:
                run_dir = self._recording_session.finalize_stop(
                    on_after_screenshot=restore_hub_soon,
                )
                event_count = self._recording_session.event_count()

                def on_prefetch_progress(current: int, total: int) -> None:
                    if total <= 0:
                        return
                    if current == 0:
                        self.after(
                            0,
                            lambda t=total, e=event_count, a=analyze: (
                                self._begin_vision_prefetch_progress(
                                    t, event_count=e, analyze=a
                                )
                            ),
                        )
                    else:
                        self.after(
                            0,
                            lambda c=current, t=total: self._update_vision_prefetch_progress(
                                c, t
                            ),
                        )

                # Vision prefetch can take a long time; hub already restored above.
                # Queued (not-started) jobs are cancelled: analysis recomputes uncached events.
                self._vision_prefetch.drain_and_stop(
                    on_progress=on_prefetch_progress,
                    cancel_queued=True,
                )
                self.after(
                    0,
                    lambda: self._on_recording_finalize_done(run_dir, event_count, analyze),
                )
            except Exception as exc:
                restore_hub_soon()
                self._vision_prefetch.drain_and_stop(timeout=5.0)
                self.after(0, lambda: self._on_recording_finalize_failed(exc))

        self._recording_finalize_thread = threading.Thread(
            target=worker,
            name="recording-finalize",
            daemon=True,
        )
        self._recording_finalize_thread.start()

    def _restore_hub_after_final_capture(self) -> None:
        """Show the hub as soon as final_after is captured (before vision prefetch)."""
        self._destroy_recording_stop_overlay()
        try:
            self.deiconify()
            self.lift()
        except Exception:
            pass

    def _wait_for_recording_finalize(self) -> None:
        thread = self._recording_finalize_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=20)

    def _on_recording_finalize_done(
        self,
        run_dir: Path | None,
        event_count: int,
        analyze: bool,
    ) -> None:
        self._recording_finalize_thread = None
        # Idempotent: usually already restored right after final_after capture.
        self._restore_hub_after_final_capture()
        if run_dir is None:
            self._set_hub_controls_idle()
            # Empty fresh recordings discard the folder in finalize_stop.
            self._status.configure(text="錄製已停止（無步驟，未建立資料夾）。")
            return
        if analyze and self._analysis_cancel_event.is_set():
            self._set_hub_controls_idle()
            deleted = self._discard_recording_folder_after_cancel(run_dir)
            if deleted:
                self._status.configure(text="分析已停止，已刪除錄製資料夾。")
                show_ctk_message(
                    self,
                    "錄製分析已停止",
                    "分析已停止，已刪除錄製資料夾。",
                    kind="warning",
                )
            else:
                self._status.configure(text="分析已停止。")
                show_ctk_message(self, "錄製分析已停止", "分析已停止。", kind="warning")
                if self._is_recording_script_open() and run_dir is not None:
                    self._load_script_into_editor(run_dir)
            return
        if analyze and event_count > 0:
            total_events = self._count_recording_events(run_dir)
            self._start_recording_analysis(run_dir, max(event_count, total_events))
        else:
            self._set_hub_controls_idle()
            self._status.configure(text=f"錄製已停止（{event_count} 個事件）。")
            if self._is_recording_script_open() and run_dir is not None:
                self._load_script_into_editor(run_dir)

    def _on_recording_finalize_failed(self, exc: Exception) -> None:
        self._recording_finalize_thread = None
        self._restore_hub_after_final_capture()
        self._set_hub_controls_idle()
        show_ctk_message(self, "錄製", f"完成錄製失敗：{exc}", kind="error")
        self._status.configure(text="完成錄製失敗。")

    def _start_recording_analysis(self, run_dir: Path, event_count: int) -> None:
        self._set_hub_controls_analyzing()
        analysis_total = max(1, event_count * 2)
        if self._post_recording_progress_active():
            # Continue the same bar after vision prefetch (do not snap back to 0%).
            self._post_rec_analysis_weight = analysis_total
            self._post_rec_analysis_done = 0
            self._emit_combined_post_recording_progress(phase="analysis")
        else:
            self._status.configure(
                text="分析錄製中 (0%)…",
                text_color=("gray20", "gray65"),
            )
            self._update_analysis_progress(0, analysis_total)
        self._recording_analysis_thread = threading.Thread(
            target=self._analyze_recording_worker,
            args=(run_dir,),
            daemon=True,
        )
        self._recording_analysis_thread.start()

    def _analyze_recording_worker(self, run_dir: Path) -> None:
        def on_progress(current: int, total: int, detail: str = "") -> None:
            self.after(
                0,
                lambda c=current, t=total, d=detail: self._update_analysis_progress(
                    c, t, d
                ),
            )

        def should_cancel() -> bool:
            return self._analysis_cancel_event.is_set()

        try:
            report = analyze_screen_recording(
                run_dir,
                on_progress=on_progress,
                should_cancel=should_cancel,
            )
        except Exception as exc:
            self.after(0, lambda: self._set_hub_controls_idle())
            self.after(0, lambda: setattr(self, "_recording_analysis_thread", None))
            self.after(
                0,
                lambda: show_ctk_message(
                    self,
                    "錄製分析",
                    f"分析失敗：{exc}",
                    kind="error",
                ),
            )
            self.after(0, lambda: self._status.configure(text="錄製分析失敗。"))
            return
        self.after(0, lambda: self._on_recording_analysis_done(report, run_dir))

    def _on_recording_analysis_done(
        self,
        report: dict[str, Any],
        run_dir: Path | None = None,
    ) -> None:
        self._recording_analysis_thread = None
        self._set_hub_controls_idle()
        cached = int(report.get("cached", 0))
        skipped = int(report.get("skipped", 0))
        recorded = int(report.get("recorded", 0))
        cancelled = bool(report.get("cancelled", False))
        instructions = report.get("instructions")
        expected_outcomes_raw = report.get("expected_outcomes")
        lines: list[str] = []
        if isinstance(instructions, list):
            instruction_lines = [str(x) for x in instructions if str(x).strip()]
            outcomes: list[str | None] = []
            if isinstance(expected_outcomes_raw, list):
                for item in expected_outcomes_raw:
                    if isinstance(item, str) and item.strip():
                        outcomes.append(item.strip())
                    else:
                        outcomes.append(None)
            while len(outcomes) < len(instruction_lines):
                outcomes.append(None)
            lines = format_script_lines_with_outcomes(instruction_lines, outcomes)
        if cancelled:
            processed = int(report.get("processed", 0))
            deleted = self._discard_recording_folder_after_cancel(run_dir)
            if deleted:
                msg = (
                    f"分析已停止（已完成 {processed}/{recorded} 個事件）。\n"
                    "已刪除錄製資料夾。"
                )
                self._status.configure(text="分析已停止，已刪除錄製資料夾。")
            else:
                msg = (
                    f"分析已停止（已完成 {processed}/{recorded} 個事件）。\n"
                    f"已寫入快取 {cached} 筆，略過 {skipped} 筆。"
                )
                self._status.configure(text=f"分析已停止（{processed}/{recorded}）。")
                if self._is_recording_script_open() and self._script_path is not None:
                    self._load_script_into_editor(self._script_path)
            show_ctk_message(self, "錄製分析已停止", msg, kind="warning")
            return
        yolo_failed = report.get("yolo_ocr_failed")
        msg = format_recording_analysis_done_message(
            recorded=recorded,
            cached=cached,
            skipped=skipped,
            yolo_ocr_failed=int(yolo_failed) if isinstance(yolo_failed, int) else None,
            yolo_ocr_retried=int(report.get("yolo_ocr_retried") or 0),
            yolo_ocr_recovered=int(report.get("yolo_ocr_recovered") or 0),
        )
        self._status.configure(
            text=(
                f"已寫入快取 {cached} 筆（略過 {skipped}）。"
                + (
                    f" YOLO/OCR 未偵測到目標：{yolo_failed}。"
                    if isinstance(yolo_failed, int)
                    else ""
                )
            )
        )
        run_id_raw = report.get("run_id")
        current_name = run_id_raw.strip() if isinstance(run_id_raw, str) else ""
        if not current_name and run_dir is not None:
            current_name = run_dir.name
        continue_open = self._is_recording_script_open()
        analysis_timing = report.get("analysis_timing")
        if not isinstance(analysis_timing, dict):
            analysis_timing = None
        event_timings: list[dict[str, Any]] = []
        if run_dir is not None and Path(run_dir).is_dir():
            event_timings = collect_recording_analysis_timing_rows(Path(run_dir))
        choice, folder_name = prompt_append_recording_instructions(
            self,
            msg,
            folder_name=current_name,
            allow_append=not continue_open and (
                (run_dir is not None and Path(run_dir).is_dir()) or bool(current_name)
            ),
            analysis_timing=analysis_timing,
            event_timings=event_timings or None,
        )
        if current_name:
            current_name = self._rename_recording_folder_from_dialog(
                current_name,
                folder_name,
                run_dir=run_dir,
            )
        folder = self._resolve_analyzed_recording_folder(current_name, run_dir)
        if continue_open:
            target = self._script_path
            if target is None:
                target = folder
            if target is not None and Path(target).is_dir():
                self._load_script_into_editor(Path(target))
            if choice == "open_review":
                self._open_recording_review_html(folder, current_name)
            elif choice == "add_queue":
                self._append_recording_to_queue(folder)
            return
        if choice == "append":
            if folder is not None and self._is_recording_folder(folder):
                self._load_script_into_editor(folder)
                self._status.configure(
                    text=f"已開啟錄製 {script_display_name(folder)}（唯讀）"
                )
            else:
                show_ctk_message(
                    self,
                    "錄製分析完成",
                    "找不到錄製資料夾，無法加入腳本。",
                    kind="warning",
                )
        elif choice == "open_review":
            self._open_recording_review_html(folder, current_name)
        elif choice == "add_queue":
            self._append_recording_to_queue(folder)

    def _append_recording_to_queue(self, folder: Path | None) -> None:
        """Add a recording folder to the queue and open the queue tab."""
        if folder is None or not self._is_recording_folder(folder):
            show_ctk_message(
                self,
                "錄製分析完成",
                "找不到錄製資料夾，無法加入佇列。",
                kind="warning",
            )
            return
        added, _invalid = partition_recording_dirs([folder])
        if added:
            for script in added:
                self._queue_paths.append(script)
                self._queue_enabled.append(True)
            self._queue_status_by_index = {}
            self._queue_run_root_by_index = {}
            self._refresh_queue_list()
            self._persist_hub_ui_state()
            self._status.configure(text=f"已加入錄製 {script_display_name(added[0])}")
        else:
            show_ctk_message(
                self,
                "錄製分析完成",
                "找不到錄製資料夾，無法加入佇列。",
                kind="warning",
            )
            return
        try:
            self._mode_tabs.set(_MODE_TAB_QUEUE)
        except Exception:
            pass

    def _resolve_analyzed_recording_folder(
        self,
        run_id: str,
        run_dir: Path | None,
    ) -> Path | None:
        """Return the on-disk folder for an analyzed recording after optional rename."""
        if self._script_path is not None and is_recording_script_path(self._script_path):
            if not run_id or Path(self._script_path).name == run_id:
                return Path(self._script_path)
        if run_dir is not None:
            candidate = Path(run_dir)
            if run_id and candidate.name != run_id:
                renamed = candidate.parent / run_id
                if renamed.is_dir():
                    return renamed
            if candidate.is_dir():
                return candidate
        if not run_id:
            return None
        settings = load_settings()
        for root in (Path(settings.runs_dir), Path(settings.recordings_dir)):
            candidate = root / run_id
            if candidate.is_dir():
                return candidate
        return None

    def _open_recording_review_html(
        self,
        folder: Path | None,
        run_id: str,
    ) -> None:
        html_path: Path | None = None
        if folder is not None and Path(folder).is_dir():
            # Always rebuild: pages written by older versions carry stale links.
            try:
                from src.common.session_html import write_recording_html_from_run

                html_path = write_recording_html_from_run(
                    Path(folder), update_index=False
                )
            except Exception:
                candidate = Path(folder) / "recording_steps.html"
                html_path = candidate if candidate.is_file() else None
        if html_path is None and run_id:
            settings = load_settings()
            for root in (Path(settings.runs_dir), Path(settings.recordings_dir)):
                candidate = root / run_id / "recording_steps.html"
                if candidate.is_file():
                    html_path = candidate
                    break
        if html_path is None or not html_path.is_file():
            show_ctk_message(self, "錄製報告", "找不到錄製報告路徑。", kind="warning")
            return
        self._open_report_html(html_path)

    def _rename_recording_folder_from_dialog(
        self,
        run_id: str,
        new_name: str,
        *,
        run_dir: Path | None = None,
    ) -> str:
        """Rename the recording folder if the dialog name differs. Returns the effective id."""
        cleaned = new_name.strip()
        if not cleaned or cleaned == run_id:
            return run_id
        if run_dir is not None and Path(run_dir).is_dir():
            runs_root = Path(run_dir).parent
            source_id = Path(run_dir).name
        else:
            runs_root = Path(load_settings().runs_dir)
            source_id = run_id
        try:
            result = rename_recording_folder(runs_root, source_id, cleaned)
        except ValueError as exc:
            show_ctk_message(
                self,
                "錄製分析完成",
                _recording_folder_rename_error_text(exc),
                kind="warning",
            )
            return run_id
        except OSError as exc:
            show_ctk_message(
                self,
                "錄製分析完成",
                f"無法重新命名資料夾：{exc}",
                kind="error",
            )
            return run_id
        new_id = str(result.get("new_id") or cleaned)
        self._retarget_recording_folder_refs(runs_root / source_id, runs_root / new_id)
        return new_id

    def _retarget_recording_folder_refs(self, old_dir: Path, new_dir: Path) -> None:
        """Update editor/queue paths after a recording folder rename."""
        old_key = _resolved_path_key(old_dir)
        try:
            new_resolved = new_dir.resolve()
        except OSError:
            new_resolved = new_dir

        changed = False
        if self._script_path is not None and _path_is_recording_folder(
            self._script_path, old_key
        ):
            self._script_path = new_resolved
            self._refresh_script_path_label()
            changed = True

        new_queue: list[Path] = []
        queue_changed = False
        for path in self._queue_paths:
            if _path_is_recording_folder(path, old_key):
                new_queue.append(new_resolved)
                queue_changed = True
            else:
                new_queue.append(path)
        if queue_changed:
            self._queue_paths = new_queue
            self._refresh_queue_list()
            changed = True

        if changed:
            self._persist_hub_ui_state()

    def _clear_recording_folder_refs(self, folder: Path) -> None:
        """Drop editor/queue references that pointed at a deleted recording folder."""
        folder_key = _resolved_path_key(folder)
        changed = False
        if self._script_path is not None and _path_is_recording_folder(
            self._script_path, folder_key
        ):
            self._script_path = None
            self._runtime_commands_cache_path = None
            self._script_text.configure(state="normal")
            self._suppress_script_cache_sync = True
            try:
                self._script_text.delete("0.0", "end")
                self._reset_textbox_undo(self._script_text)
            finally:
                self._suppress_script_cache_sync = False
            self._clear_script_step_statuses()
            self._refresh_script_line_numbers()
            self._refresh_script_path_label()
            self._mark_script_clean()
            self._apply_script_editor_lock()
            self._refresh_record_button_idle_label()
            changed = True

        self._sync_queue_enabled_length()
        kept_paths: list[Path] = []
        kept_enabled: list[bool] = []
        for path, enabled in zip(self._queue_paths, self._queue_enabled):
            if not _path_is_recording_folder(path, folder_key):
                kept_paths.append(path)
                kept_enabled.append(enabled)
        if len(kept_paths) != len(self._queue_paths):
            self._queue_paths = kept_paths
            self._queue_enabled = kept_enabled
            self._refresh_queue_list()
            changed = True

        if changed:
            self._persist_hub_ui_state()

    def _discard_recording_folder_after_cancel(self, run_dir: Path | None) -> bool:
        """Delete the recording folder after the user cancelled analysis.

        Returns True when the folder was removed.
        """
        if run_dir is None:
            return False
        folder = Path(run_dir)
        if not folder.is_dir():
            return False
        last_error: OSError | None = None
        for attempt in range(5):
            try:
                shutil.rmtree(folder)
                self._clear_recording_folder_refs(folder)
                return True
            except OSError as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(0.15 * (attempt + 1))
        show_ctk_message(
            self,
            "錄製分析已停止",
            f"分析已停止，但無法刪除錄製資料夾：{last_error}",
            kind="error",
        )
        return False

    def _begin_worker_run(self, args: _WorkerArgs) -> None:
        reset_run_control()
        set_active_step_callback(self._on_active_step_from_worker)
        set_script_steps_callback(self._on_script_steps_from_worker)
        set_pause_at_step_callback(self._on_paused_at_step_from_worker)
        set_step_progress_callback(self._on_step_progress_from_worker)
        set_step_vision_path_callback(self._on_step_vision_path_from_worker)
        set_step_targets_callback(self._on_step_targets_from_worker)
        self._track_script_step_status = args.run_mode in ("script", "runtime")
        set_step_status_callback(self._on_step_status_from_worker)
        self._set_run_button_running()
        self._hide_report_button()
        self._settings_btn.configure(state="disabled")
        for w in self._script_controls:
            w.configure(state="disabled")
        for w in self._smart_controls:
            w.configure(state="disabled")
        self._set_queue_control_widgets_state("disabled")
        self._set_run_option_checkboxes_state("disabled")
        if self._record_btn is not None:
            self._record_btn.configure(state="disabled")
        self._status.configure(text="執行中…")
        if args.run_mode == "queue":
            self._remember_replay_steps("", None)
        else:
            recording_dir = (
                recording_run_dir(args.script_disk_path)
                if args.script_disk_path is not None
                else None
            )
            self._remember_replay_steps(args.script_raw, recording_dir)
        # After remember (clears pending jump): queue start-at and pause-at.
        start_idx = max(0, int(args.start_step_index or 0))
        pause_idx: int | None = None
        if args.pause_at_step_index is not None:
            pause_idx = max(0, int(args.pause_at_step_index))
        if args.run_mode == "script" and self._replay_step_instructions:
            last = len(self._replay_step_instructions) - 1
            start_idx = min(start_idx, last)
            if pause_idx is not None:
                pause_idx = min(pause_idx, last)
            if start_idx > 0:
                request_step_jump(start_idx)
            show_idx = pause_idx if pause_idx is not None else start_idx
            self._replay_nav_index = show_idx
            self._replay_run_index = show_idx
            self._replay_nav_held = start_idx > 0 or pause_idx is not None
        if pause_idx is not None:
            set_pause_at_step(pause_idx)
        self._show_replay_overlay()
        if (
            args.run_mode == "script"
            and self._replay_overlay is not None
            and self._replay_step_instructions
            and (start_idx > 0 or pause_idx is not None)
        ):
            self._show_replay_step(
                pause_idx if pause_idx is not None else start_idx
            )
        self._worker_thread = threading.Thread(target=self._worker_main, args=(args,), daemon=True)
        self._worker_thread.start()
        self.after(80, self._poll_worker_finished)
        self.after_idle(self.iconify)

    def _on_paused_at_step_from_worker(self, step_index: int) -> None:
        """Coordinator paused before ``step_index``; sync overlay on the Tk thread."""

        def apply() -> None:
            self._replay_nav_held = False
            self._replay_nav_index = step_index
            self._replay_run_index = step_index
            self._set_pause_button_paused()
            overlay = self._replay_overlay
            if overlay is not None:
                try:
                    overlay.set_paused(True)
                except Exception:
                    pass
            self._show_replay_step(step_index)
            self._status.configure(
                text=f"已暫停於步驟 {step_index + 1}（可重新錄製／插入錄製或點繼續）"
            )

        try:
            self.after(0, apply)
        except Exception:
            apply()

    def _runtime_command_transcript_path(self) -> Path:
        settings = load_settings()
        runs_root = Path(settings.runs_dir)
        runs_root.mkdir(parents=True, exist_ok=True)
        return runs_root / _RUNTIME_COMMAND_TRANSCRIPT_NAME

    def _start_runtime_after_script(self, eye_indices: list[int]) -> None:
        """After a script run completes, enter runtime step mode and append to the open script or cache."""
        if self._worker_thread and self._worker_thread.is_alive():
            return
        if self._script_path is not None and not is_recording_script_path(self._script_path):
            transcript_path = self._script_path
            on_undo = self._pop_last_runtime_command_from_script_file
        else:
            if self._runtime_commands_cache_path is None:
                self._runtime_commands_cache_path = self._runtime_command_transcript_path()
            transcript_path = self._runtime_commands_cache_path
            on_undo = self._pop_last_runtime_command_from_cache
            if self._is_recording_script_open():
                # Do not append runtime steps into a recording folder.
                self._script_path = None
                self._apply_script_editor_lock()
                self._refresh_script_path_label()

        self._user_requested_stop = False
        self._post_run_unlink = None
        self._last_run_was_script_mode = False
        # Keep script-run icons; switch to last-line marking for new runtime commands.
        self._script_step_line_numbers = []

        def on_runtime_command(cmd: str) -> None:
            append_text(transcript_path, cmd + "\n")
            self._append_runtime_command_to_script_view(cmd)

        self._bridge = RuntimeCommandHubBridge(
            self,
            on_runtime_command=on_runtime_command,
            on_undo_last_runtime_command=on_undo,
        )
        self._bridge.start()
        args = _WorkerArgs(
            run_mode="runtime",
            eye_monitor_indices=eye_indices,
            script_raw="",
            script_disk_path=None,
            run_folder_name=self._last_script_run_folder,
            use_tool_cache=self._tool_cache_enabled_for_run(),
            skip_verification=self._skip_verification_enabled(),
        )
        self._begin_worker_run(args)

    def _start_queue_run(self, eye_indices: list[int], *, start_index: int = 0) -> None:
        self._sync_queue_enabled_length()
        indexed = [
            (i, p)
            for i, p in enumerate(self._queue_paths)
            if i >= start_index
            and self._queue_is_enabled(i)
            and is_runnable_script_path(p)
        ]
        if not indexed:
            has_checked = any(
                self._queue_is_enabled(i)
                for i in range(start_index, len(self._queue_paths))
            )
            if not self._queue_paths:
                msg = "請先新增至少一個存在的腳本檔案。"
            elif not has_checked:
                msg = "沒有勾選可執行的腳本。"
            else:
                msg = "從此項目起沒有可執行的腳本檔案。"
            show_ctk_message(self, "佇列執行", msg, kind="warning")
            return
        paths = [p for _, p in indexed]
        path_indices = [i for i, _ in indexed]
        self._queue_mode_active = True
        self._queue_results = []
        self._queue_status_by_index = {}
        self._queue_run_root_by_index = {}
        for i in range(start_index, len(self._queue_paths)):
            if not self._queue_is_enabled(i):
                self._queue_status_by_index[i] = "skipped"
        self._refresh_queue_list()
        self._last_run_was_script_mode = False
        self._bridge = None
        args = _WorkerArgs(
            run_mode="queue",
            eye_monitor_indices=eye_indices,
            script_raw="",
            script_disk_path=None,
            use_tool_cache=self._tool_cache_enabled_for_run(),
            skip_verification=self._skip_verification_enabled(),
            queue_paths=list(paths),
            queue_path_indices=list(path_indices),
        )
        self._begin_worker_run(args)

    def _start_smart_run(self, eye_indices: list[int]) -> None:
        goal = normalize_smart_goal(self._smart_text.get("0.0", "end"))
        if not goal:
            show_ctk_message(
                self,
                "智能模式",
                "請先輸入要達成的目標文字。",
                kind="warning",
            )
            return
        if self._smart_goal_path is not None and self._is_smart_dirty():
            self._smart_save()
        if self._smart_goal_path is not None:
            script_disk_path = self._smart_goal_path
        else:
            self._sync_smart_text_to_cache()
            script_disk_path = self._smart_goal_cache_path()
        self._last_run_was_script_mode = False
        self._bridge = None
        args = _WorkerArgs(
            run_mode="smart",
            eye_monitor_indices=eye_indices,
            script_raw="",
            script_disk_path=script_disk_path,
            use_tool_cache=False,
            smart_goal=goal,
        )
        self._begin_worker_run(args)

    def _on_start_run_and_pause_at_step(self) -> None:
        """Jump to the chosen step and pause before executing it (repair entry)."""
        self._on_start_run(pause_at_chosen_step=True)

    def _on_start_run(self, *, pause_at_chosen_step: bool = False) -> None:
        if self._recording_session.is_active():
            show_ctk_message(self, "執行", "請先停止錄製再開始執行。", kind="warning")
            return
        if self._is_recording_finalizing():
            show_ctk_message(self, "執行", "請等待錄製完成。", kind="warning")
            return
        if self._recording_analysis_thread and self._recording_analysis_thread.is_alive():
            show_ctk_message(self, "執行", "請等待錄製分析完成，或按「停止分析」。", kind="warning")
            return
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._user_requested_stop = False
        self._post_run_unlink = None
        self._last_script_run_folder = None
        eye_indices = self._selected_monitor_indices()
        if not eye_indices:
            show_ctk_message(
                self,
                "顯示器",
                "請至少選擇一台要截取的顯示器。",
                kind="warning",
            )
            return

        selected_tab = self._mode_tabs.get()
        raw = self._script_text.get("0.0", "end")
        if self._is_recording_script_open() and self._script_path is not None:
            rec = recording_run_dir(self._script_path)
            if rec is not None:
                raw = collect_recording_script_text(rec)
        steps = parse_executable_lines_from_text(raw)
        run_mode = resolve_hub_run_mode(
            selected_tab=selected_tab,
            script_has_steps=bool(steps),
        )

        if run_mode == "queue":
            if pause_at_chosen_step:
                show_ctk_message(
                    self,
                    "執行",
                    "「執行並暫停於步驟」僅適用於單一腳本模式。",
                    kind="warning",
                )
                return
            self._start_queue_run(eye_indices)
            return
        if run_mode == "smart":
            if pause_at_chosen_step:
                show_ctk_message(
                    self,
                    "執行",
                    "「執行並暫停於步驟」僅適用於單一腳本模式。",
                    kind="warning",
                )
                return
            self._start_smart_run(eye_indices)
            return

        if run_mode == "script":
            step_1based = self._parse_script_step_entry_1based(step_count=len(steps))
            if step_1based is None:
                return
            # Both buttons start at the chosen step. Pause-at also stops before
            # that step runs (skip earlier steps; ready for 重新錄製 / 插入錄製).
            start_step_index = step_1based - 1
            pause_at_step_index = (step_1based - 1) if pause_at_chosen_step else None
            # Opened script file, cache transcript, or typed commands → run as one script task.
            if self._script_path is not None:
                script_disk_path = self._script_path
            else:
                self._sync_script_text_to_runtime_cache()
                script_disk_path = self._runtime_commands_cache_path
            self._last_run_was_script_mode = True
            self._bridge = None
            self._reset_script_step_status_tracking(raw)
            args = _WorkerArgs(
                run_mode="script",
                eye_monitor_indices=eye_indices,
                script_raw=raw,
                script_disk_path=script_disk_path,
                use_tool_cache=self._tool_cache_enabled_for_run(),
                skip_verification=self._skip_verification_enabled(),
                start_step_index=start_step_index,
                pause_at_step_index=pause_at_step_index,
            )
        else:
            if pause_at_chosen_step:
                show_ctk_message(
                    self,
                    "執行",
                    "「執行並暫停於步驟」需要腳本中有步驟。",
                    kind="warning",
                )
                return
            # Empty script box → interactive step-by-step runtime commands.
            self._last_run_was_script_mode = False
            cache_path = self._runtime_command_transcript_path()
            self._runtime_commands_cache_path = cache_path
            cache_path.write_text("", encoding="utf-8")
            self._script_text.configure(state="normal")
            self._suppress_script_cache_sync = True
            try:
                self._script_text.delete("0.0", "end")
                self._reset_textbox_undo(self._script_text)
            finally:
                self._suppress_script_cache_sync = False
            self._refresh_script_path_label()
            self._clear_script_step_statuses()
            self._refresh_script_line_numbers()
            self._mark_script_clean()

            args = _WorkerArgs(
                run_mode="runtime",
                eye_monitor_indices=eye_indices,
                script_raw="",
                script_disk_path=None,
                use_tool_cache=self._tool_cache_enabled_for_run(),
                skip_verification=self._skip_verification_enabled(),
            )

            def on_runtime_command(cmd: str) -> None:
                append_text(cache_path, cmd + "\n")
                self._append_runtime_command_to_script_view(cmd)

            self._bridge = RuntimeCommandHubBridge(
                self,
                on_runtime_command=on_runtime_command,
                on_undo_last_runtime_command=self._pop_last_runtime_command_from_cache,
            )
            self._bridge.start()

        self._begin_worker_run(args)

    def _resolve_session_end_reason(self, *, kind: str, user_stopped: bool) -> str:
        if user_stopped:
            return "user_stopped"
        if kind == "err":
            return "error"
        try:
            reason = get_run_state_manager().session_end_reason
            if reason:
                return reason
        except RuntimeError:
            pass
        return "completed"

    def _join_report_write_threads(self, timeout: float = 30.0) -> None:
        """Wait briefly for in-flight session report writers before hub teardown."""
        for thread in list(self._report_write_threads):
            if thread.is_alive():
                thread.join(timeout=timeout)
        self._report_write_threads = [
            thread for thread in self._report_write_threads if thread.is_alive()
        ]

    def _write_session_report_async(
        self,
        run_root: Path,
        *,
        session_end_reason: str,
        refresh_queue: bool = False,
    ) -> None:
        """Write report.json / session HTML off the UI and worker critical paths."""

        def work() -> None:
            report_path: Path | None = None
            error: BaseException | None = None
            try:
                report_path = write_session_report(
                    run_root, session_end_reason=session_end_reason
                )
            except BaseException as exc:  # noqa: BLE001 - surface on UI thread
                error = exc

            def on_done() -> None:
                if error is not None:
                    try:
                        get_run_state_manager().log_error(
                            f"Report write failed for {run_root.name}: {error}"
                        )
                    except RuntimeError:
                        pass
                    return
                if report_path is not None:
                    try:
                        get_run_state_manager().log_info(f"Report written to {report_path}")
                    except RuntimeError:
                        pass
                html_path = run_root / "session_steps.html"
                if html_path.is_file():
                    self._show_report_button(html_path)
                if refresh_queue:
                    self._refresh_queue_list()

            try:
                self.after(0, on_done)
            except Exception:
                pass

        thread = threading.Thread(
            target=work,
            name=f"session-report-{run_root.name}",
            daemon=True,
        )
        self._report_write_threads = [
            t for t in self._report_write_threads if t.is_alive()
        ]
        self._report_write_threads.append(thread)
        thread.start()

    def _maybe_write_session_report(
        self,
        *,
        script_finished: bool,
        user_continues_runtime: bool,
        session_end_reason: str,
    ) -> None:
        if not should_write_session_report(
            script_finished=script_finished,
            user_continues_runtime=user_continues_runtime,
        ):
            return
        run_root = self._active_run_root
        if run_root is None:
            return
        self._active_run_root = None
        self._write_session_report_async(
            run_root, session_end_reason=session_end_reason
        )

    def _set_queue_status(self, text: str) -> None:
        self.after(0, lambda: self._status.configure(text=text, text_color=("gray20", "gray65")))

    def _run_queue_worker(self, args: _WorkerArgs) -> None:
        paths = args.queue_paths or []
        path_indices = args.queue_path_indices
        total = len(paths)
        results: list[tuple[str, str]] = []
        settings = load_settings()
        runs_root = Path(settings.runs_dir)
        try:
            for i, script_path in enumerate(paths, start=1):
                if self._user_requested_stop:
                    break
                wait_while_paused_blocking()
                if self._user_requested_stop:
                    break
                ui_index = (
                    path_indices[i - 1]
                    if path_indices is not None and i - 1 < len(path_indices)
                    else i - 1
                )
                script_path = resolve_runnable_script_path(script_path)
                name = script_display_name(script_path)
                try:
                    raw = load_runnable_script_text(script_path)
                except OSError as e:
                    results.append((name, "fail"))
                    self._mark_queue_result(ui_index, "fail")
                    self._set_queue_status(f"佇列執行 ({i}/{total})：{name} 無法讀取（{e}）")
                    continue
                steps = parse_executable_lines_from_text(raw)
                if not steps:
                    results.append((name, "skipped"))
                    self._mark_queue_result(ui_index, "skipped")
                    self._set_queue_status(f"佇列執行 ({i}/{total})：{name} 無可執行步驟，略過")
                    continue
                self._set_queue_status(f"佇列執行 ({i}/{total})：{name}")
                run_root_for_row: Path | None = None
                try:
                    rec = recording_run_dir(script_path)
                    folder_name = (
                        unique_named_run_folder(rec.name) if rec is not None else None
                    )
                    manager, paths_obj, run_id = prepare_run_session(
                        runs_root=runs_root,
                        task=steps[0],
                        runtime_mode=False,
                        selected_script_path=script_path,
                        script_steps=steps,
                        eye_monitor_indices=args.eye_monitor_indices,
                        clear_runs_root=False,
                        run_folder_name=folder_name,
                    )
                    run_root_for_row = paths_obj.root
                    self._active_run_root = paths_obj.root
                    if args.skip_verification:
                        manager.log_info(
                            f"Queue starting coordinator for {name} (skipping all verification)"
                        )
                    else:
                        manager.log_info(f"Queue starting coordinator for {name}")
                    notify_active_step(None)
                    self._sync_replay_steps_from_worker(raw, script_path)
                    run_coordinator_sync()
                    # Coordinator sets session_end_reason on the process-wide manager
                    # (get_run_state_manager), not the local prepare_run_session instance.
                    try:
                        end_reason = get_run_state_manager().session_end_reason
                    except RuntimeError:
                        end_reason = None
                    if end_reason is None and run_root_for_row is not None:
                        report_path = run_root_for_row / "report.json"
                        if report_path.is_file():
                            report = read_json(report_path, {})
                            if isinstance(report, dict):
                                raw_reason = report.get("session_end_reason")
                                end_reason = (
                                    raw_reason if isinstance(raw_reason, str) else None
                                )
                    manager.log_info(
                        f"Queue script stopped (session_end_reason={end_reason!r})."
                    )
                    status = self._queue_status_from_session_end_reason(end_reason)
                    results.append((name, status))
                    self._mark_queue_result(ui_index, status, run_root_for_row)
                    self._write_session_report_async(
                        run_root_for_row,
                        session_end_reason=end_reason or "completed",
                        refresh_queue=True,
                    )
                    if status == "fail":
                        self._set_queue_status(
                            f"佇列執行 ({i}/{total})：{name} 失敗（步驟未完成）"
                        )
                except asyncio.CancelledError:
                    results.append((name, "stopped"))
                    self._mark_queue_result(ui_index, "stopped", run_root_for_row)
                    if run_root_for_row is not None:
                        self._write_session_report_async(
                            run_root_for_row,
                            session_end_reason="user_stopped",
                            refresh_queue=True,
                        )
                    break
                except BaseException as e:  # noqa: BLE001 - continue queue on any script failure
                    results.append((name, "fail"))
                    self._mark_queue_result(ui_index, "fail", run_root_for_row)
                    if run_root_for_row is not None:
                        self._write_session_report_async(
                            run_root_for_row,
                            session_end_reason="error",
                            refresh_queue=True,
                        )
                    self._set_queue_status(f"佇列執行 ({i}/{total})：{name} 失敗（{e}）")
        finally:
            self._active_run_root = None
        self._queue_results = results
        ok = sum(1 for _, s in results if s == "ok")
        fail = sum(1 for _, s in results if s == "fail")
        skipped = sum(1 for _, s in results if s == "skipped")
        self._worker_outcome = ("ok", f"佇列完成：成功 {ok}、失敗 {fail}、略過 {skipped}。")

    def _worker_main(self, args: _WorkerArgs) -> None:
        if args.use_tool_cache:
            os.environ[USE_TOOL_CACHE_ENV] = "1"
        else:
            os.environ.pop(USE_TOOL_CACHE_ENV, None)
        if args.skip_verification:
            os.environ[SKIP_VERIFICATION_ENV] = "1"
        else:
            os.environ.pop(SKIP_VERIFICATION_ENV, None)
        try:
            if args.run_mode == "queue" or args.queue_paths is not None:
                self._run_queue_worker(args)
                return
            if args.run_mode == "smart":
                settings = load_settings()
                runs_root = Path(settings.runs_dir)
                goal = normalize_smart_goal(args.smart_goal)
                folder_name = args.run_folder_name or unique_run_folder_name("smart")
                manager, paths, run_id = prepare_run_session(
                    runs_root=runs_root,
                    task=goal.splitlines()[0][:80] if goal else "smart",
                    runtime_mode=False,
                    selected_script_path=args.script_disk_path,
                    script_steps=None,
                    eye_monitor_indices=args.eye_monitor_indices,
                    clear_runs_root=False,
                    run_folder_name=folder_name,
                    smart_mode=True,
                    smart_goal=goal,
                )
                self._active_run_root = paths.root
                manager.log_info("Master starting smart coordinator")
                run_coordinator_sync(smart_mode=True)
                self._worker_outcome = ("ok", f"智能模式執行 {run_id} 已完成。")
                manager.log_info("Master stopped.")
                return
            if args.run_mode == "runtime" or args.step_mode:
                reset_runtime_user_ended_at_prompt()
                settings = load_settings()
                runs_root = Path(settings.runs_dir)
                folder_name = args.run_folder_name or unique_run_folder_name("runtime_command")
                manager, paths, run_id = prepare_run_session(
                    runs_root=runs_root,
                    task="runtime_command",
                    runtime_mode=True,
                    selected_script_path=None,
                    script_steps=None,
                    eye_monitor_indices=args.eye_monitor_indices,
                    clear_runs_root=False,
                    run_folder_name=folder_name,
                )
                self._active_run_root = paths.root
                manager.log_info("Master starting coordinator module runtime")
                run_coordinator_sync()
                if consume_runtime_user_ended_at_prompt():
                    self._worker_outcome = ("ok_quiet", "")
                else:
                    self._worker_outcome = ("ok", f"執行 {run_id} 已完成。")
                manager.log_info("Master stopped.")
            else:
                script_path = args.script_disk_path
                raw = args.script_raw
                rec = recording_run_dir(script_path) if script_path is not None else None
                if rec is not None:
                    raw = collect_recording_script_text(rec)
                    script_path = rec
                steps = parse_executable_lines_from_text(raw)
                if rec is None:
                    if script_path is None:
                        fd, tmp = tempfile.mkstemp(suffix=".txt", prefix="qa_script_", text=True)
                        os.close(fd)
                        script_path = Path(tmp)
                        self._post_run_unlink = script_path
                    script_path.write_text(raw.rstrip() + "\n", encoding="utf-8")
                task = steps[0]
                settings = load_settings()
                runs_root = Path(settings.runs_dir)
                folder_name = (
                    unique_named_run_folder(rec.name) if rec is not None else None
                )
                manager, paths, run_id = prepare_run_session(
                    runs_root=runs_root,
                    task=task,
                    runtime_mode=False,
                    selected_script_path=script_path,
                    script_steps=steps,
                    eye_monitor_indices=args.eye_monitor_indices,
                    clear_runs_root=False,
                    run_folder_name=folder_name,
                )
                self._active_run_root = paths.root
                manager.log_info("Master starting coordinator module runtime")
                run_coordinator_sync()
                self._last_script_run_folder = run_id
                self._worker_outcome = ("ok", f"執行 {run_id} 已完成。")
                manager.log_info("Master stopped.")
        except asyncio.CancelledError:
            self._worker_outcome = ("ok_quiet", "")
        except BaseException as e:
            self._worker_outcome = ("err", str(e))
        finally:
            os.environ.pop(SKIP_VERIFICATION_ENV, None)

    def _poll_worker_finished(self) -> None:
        if self._worker_thread is None:
            return
        if self._worker_thread.is_alive():
            self.after(80, self._poll_worker_finished)
            return
        if self._bridge is not None:
            self._bridge.stop()
            self._bridge = None
        if self._post_run_unlink is not None:
            try:
                self._post_run_unlink.unlink(missing_ok=True)
            except OSError:
                pass
            self._post_run_unlink = None
        self._commit_pending_replay_delete(keep_in_session=True)
        user_stopped = self._user_requested_stop
        self._user_requested_stop = False
        kind, msg = self._worker_outcome
        script_finished = self._last_run_was_script_mode and kind == "ok"
        self._last_run_was_script_mode = False
        # Always close the overlay when the run ends (success, failure, or stop).
        self._release_replay_overlay()
        try:
            self.deiconify()
            self.lift()
        except Exception:
            pass
        reset_run_control()
        self._set_run_button_idle()
        self._set_hub_controls_idle()

        if self._queue_mode_active:
            self._queue_mode_active = False
            self._active_run_root = None
            results = self._queue_results
            ok = sum(1 for _, s in results if s == "ok")
            fail = sum(1 for _, s in results if s == "fail")
            skipped = sum(1 for _, s in results if s == "skipped")
            stopped = sum(1 for _, s in results if s == "stopped")
            failed_names = [n for n, s in results if s == "fail"]
            summary = f"佇列完成：成功 {ok}、失敗 {fail}、略過 {skipped}。"
            if stopped:
                summary = f"佇列已停止：成功 {ok}、失敗 {fail}、略過 {skipped}。"
            if failed_names:
                summary += "\n失敗檔案：\n" + "\n".join(f"• {n}" for n in failed_names)
            self._status.configure(
                text=f"佇列已停止（成功 {ok}／失敗 {fail}）。"
                if stopped
                else f"佇列完成（成功 {ok}／失敗 {fail}）。"
            )
            show_ctk_message(
                self,
                "佇列執行",
                summary,
                kind="warning" if (fail or stopped) else "info",
            )
            return

        self._refresh_runtime_script_text_from_cache()
        if kind == "err":
            self._status.configure(text=f"錯誤：{msg}")
        elif user_stopped:
            self._status.configure(text="執行已停止。")
        elif script_finished:
            pass
        elif kind == "ok_quiet" and msg.strip():
            self._status.configure(text=msg.strip())
        elif kind in ("ok", "ok_quiet"):
            self._status.configure(text="就緒")
        session_end_reason = self._resolve_session_end_reason(kind=kind, user_stopped=user_stopped)
        if user_stopped and kind != "err":
            self._maybe_write_session_report(
                script_finished=script_finished,
                user_continues_runtime=False,
                session_end_reason=session_end_reason,
            )
            return
        if kind == "err":
            show_ctk_message(self, "電腦使用代理", msg, kind="error")
            self._maybe_write_session_report(
                script_finished=script_finished,
                user_continues_runtime=False,
                session_end_reason=session_end_reason,
            )
            return
        if script_finished:
            if prompt_script_continue_or_end(self, msg):
                eye_indices = self._selected_monitor_indices()
                if not eye_indices:
                    show_ctk_message(
                        self,
                        "顯示器",
                        "請至少選擇一台要截取的顯示器。",
                        kind="warning",
                    )
                    self._status.configure(text=msg.strip() or "就緒")
                    return
                self._start_runtime_after_script(eye_indices)
            else:
                self._maybe_write_session_report(
                    script_finished=True,
                    user_continues_runtime=False,
                    session_end_reason=session_end_reason,
                )
                self._last_script_run_folder = None
                self._status.configure(text=msg.strip() or "就緒")
            return
        if kind == "ok":
            show_ctk_message(self, "電腦使用代理", msg, kind="info")
        self._maybe_write_session_report(
            script_finished=False,
            user_continues_runtime=False,
            session_end_reason=session_end_reason,
        )


def run_main_hub() -> None:
    app = MainHub()
    app.update_idletasks()
    dismiss_nuitka_onefile_splash()
    # Retry hide after the Tk loop is live — parent may recreate/repaint layered splash.
    app.after(200, dismiss_nuitka_onefile_splash)
    app.after(1000, dismiss_nuitka_onefile_splash)
    app.mainloop()


if __name__ == "__main__":
    run_main_hub()
