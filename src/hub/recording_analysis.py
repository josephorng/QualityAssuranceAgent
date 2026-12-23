"""Recording analysis worker and result, queue append, and recording folder renames."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from main import analyze_screen_recording
from src.common.ctk_dialogs import (
    collect_recording_analysis_timing_rows,
    format_recording_analysis_done_message,
    prompt_append_recording_instructions,
    show_ctk_message,
)
from src.common.runs_report_server import (
    rename_recording_folder,
)
from src.common.script_helper import (
    format_script_lines_with_outcomes,
    is_recording_script_path,
    partition_recording_dirs,
    script_display_name,
)
from src.common.settings import (
    load_settings,
)
from src.hub.state import (
    _MODE_TAB_QUEUE,
    _recording_folder_rename_error_text,
    _resolved_path_key,
    _path_is_recording_folder,
)


class RecordingAnalysisMixin:
    """Recording analysis worker and result, queue append, and recording folder renames."""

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
                lambda e=exc: show_ctk_message(
                    self,
                    "錄製分析",
                    f"分析失敗：{e}",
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
