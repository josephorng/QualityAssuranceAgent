"""Start/stop recording, recording overlays, and finalize."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from tkinter import filedialog

from src.common.ctk_dialogs import (
    show_ctk_message,
)
from src.common.io_utils import read_json
from src.common.settings import (
    ROOT_DIR,
    load_settings,
)
# Heavy recorder stack (uia_probe / mss / pynput / vision) is imported lazily in
# ``_ensure_recorder_imports`` so hub window + splash dismiss are not blocked by it.
if TYPE_CHECKING:
    from src.recorder.models import RecordedEvent
from src.hub.state import (
    _HUB_HIDE_SETTLE_SECONDS,
)
from src.hub import recorder_stack


class RecordingMixin:
    """Start/stop recording, recording overlays, and finalize."""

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
        hint = f" · {recorder_stack.RECORDING_HOTKEY_DISPLAY} 停止"
        if name:
            return f"{verb} ({count} 個事件){hint}… {name}"
        return f"{verb} ({count} 個事件){hint}…"

    def _show_recording_stop_overlay(self) -> None:
        self._destroy_recording_stop_overlay()
        self._recording_stop_overlay = recorder_stack.RecordingStopOverlay(
            self,
            on_stop=self._on_record_button,
        )
        self._show_recording_uia_status_overlay()

    def _show_recording_uia_status_overlay(self) -> None:
        """Show the settle-UIA LED + EFP strip (recording or mid-replay re-record)."""
        self._destroy_recording_uia_status_overlay()
        overlay = recorder_stack.RecordingUiaStatusOverlay(self)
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
                self.after(0, lambda e=exc: self._on_recording_finalize_failed(e))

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
