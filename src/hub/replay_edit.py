"""Re-record, delete, and edit steps during replay."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.common.ctk_dialogs import (
    confirm_ctk_message,
    show_ctk_message,
)
from src.common.io_utils import read_json
from src.common.run_control import (
    active_step_event_index,
    active_step_index,
    is_paused,
    peek_pending_step_jump,
    request_step_jump,
    step_is_busy,
)
from src.common.runs_report_server import (
    apply_recording_event_instruction,
    apply_recording_event_step_fail_policy,
    apply_recording_event_verify_conditions,
    delete_recording_event,
)
from src.common.script_helper import (
    collect_recording_instruction_event_indices,
)
# Heavy recorder stack (uia_probe / mss / pynput / vision) is imported lazily in
# ``_ensure_recorder_imports`` so hub window + splash dismiss are not blocked by it.
if TYPE_CHECKING:
    from src.recorder.rerecord_step import (
        RerecordMode,
    )
from src.hub import recorder_stack


class ReplayEditMixin:
    """Re-record, delete, and edit steps during replay."""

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
        if mode == "replace" and not recorder_stack.event_kind_is_rerecordable(kind):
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
        if isinstance(exc, recorder_stack.EmptyRerecordError):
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
