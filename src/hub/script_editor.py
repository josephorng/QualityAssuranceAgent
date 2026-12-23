"""Script editor: load/save, unsaved changes, runtime command cache, line numbers, undo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import customtkinter as ctk
from tkinter import filedialog
import tkinter as tk

from src.common.ctk_dialogs import (
    prompt_unsaved_script_changes,
    show_ctk_message,
)
from src.common.folder_dialogs import ask_directories
from src.common.io_utils import pop_last_nonempty_line
from src.common.run_control import (
    is_paused,
    pause_run,
    step_error,
)
from src.common.script_helper import (
    executable_source_line_numbers,
    is_recording_script_path,
    load_runnable_script_text,
    recording_run_dir,
    resolve_runnable_script_path,
    script_display_name,
)
from src.common.settings import (
    ROOT_DIR,
    load_settings,
)
from src.hub.state import (
    _RUNTIME_COMMAND_TRANSCRIPT_NAME,
    _RUNTIME_COMMAND_LABEL,
    _MODE_TAB_SINGLE,
    _resolved_path_key,
)


class ScriptEditorMixin:
    """Script editor: load/save, unsaved changes, runtime command cache, line numbers, undo."""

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
