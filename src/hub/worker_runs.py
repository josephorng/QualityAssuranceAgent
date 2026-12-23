"""Start single/queue/smart runs, the worker thread, finish polling, and session reports."""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
from pathlib import Path

from main import prepare_run_session, run_coordinator_sync
from src.common.ctk_dialogs import (
    prompt_script_continue_or_end,
    show_ctk_message,
)
from src.common.io_utils import append_text, read_json
from src.common.run_control import (
    notify_active_step,
    request_step_jump,
    set_pause_at_step,
    set_pause_at_step_callback,
    set_step_progress_callback,
    set_step_targets_callback,
    set_step_vision_path_callback,
    reset_run_control,
    set_active_step_callback,
    set_script_steps_callback,
    set_step_status_callback,
    wait_while_paused_blocking,
)
from src.common.run_state import (
    get_run_state_manager,
    unique_named_run_folder,
    unique_run_folder_name,
)
from src.common.session_report import should_write_session_report, write_session_report
from src.common.runtime_command_dialog import (
    RuntimeCommandHubBridge,
    consume_runtime_user_ended_at_prompt,
    reset_runtime_user_ended_at_prompt,
)
from src.common.runtime_context import SKIP_VERIFICATION_ENV, USE_TOOL_CACHE_ENV
from src.common.script_helper import (
    collect_recording_script_text,
    is_recording_script_path,
    is_runnable_script_path,
    load_runnable_script_text,
    parse_executable_lines_from_text,
    recording_run_dir,
    resolve_runnable_script_path,
    script_display_name,
)
from src.common.smart_mode import normalize_smart_goal, resolve_hub_run_mode
from src.common.settings import (
    load_settings,
)
from src.hub.state import (
    _RUNTIME_COMMAND_TRANSCRIPT_NAME,
    _WorkerArgs,
)


class WorkerRunsMixin:
    """Start single/queue/smart runs, the worker thread, finish polling, and session reports."""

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
