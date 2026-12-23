"""Report buttons, run-button states, analysis progress, and control enable/disable."""

from __future__ import annotations

import time
import webbrowser
from pathlib import Path

from src.common.ctk_dialogs import (
    show_ctk_message,
)
from src.common.session_html import write_runs_index_html
from src.common.runs_report_server import (
    ensure_runs_report_server,
)
from src.common.settings import (
    load_settings,
    reports_serve_root,
)


class StatusMixin:
    """Report buttons, run-button states, analysis progress, and control enable/disable."""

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
