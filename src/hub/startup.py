"""Deferred startup, UI-state restore, recorder stack attach, probes."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any

from src.common.script_helper import (
    load_runnable_script_text,
    resolve_runnable_script_path,
)
from src.common.settings import (
    apply_startup_triton_probe,
    apply_startup_vllm_host_probe,
)
from src.hub.recorder_stack import (
    _ensure_recorder_imports,
)
from src.hub.state import (
    _MODE_TAB_SINGLE,
    _MODE_TAB_QUEUE,
    _MODE_TAB_SMART,
    _default_hub_ui_dict,
    _path_is_runnable_with_timeout,
)
from src.hub import recorder_stack


class StartupMixin:
    """Deferred startup, UI-state restore, recorder stack attach, probes."""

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
        session = recorder_stack.RecordingSession()
        hotkey = recorder_stack.RecordingHotkeyManager()
        step_rerecord = recorder_stack.StepRerecordSession()
        vision_prefetch = recorder_stack.VisionPrefetchWorker(max_workers=1)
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
