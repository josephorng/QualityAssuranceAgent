"""Queue tab: list, select-all, add/move/duplicate/remove."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import customtkinter as ctk
from tkinter import filedialog

from src.common.ctk_dialogs import (
    show_ctk_message,
)
from src.common.script_helper import (
    is_recording_script_path,
    is_runnable_script_path,
    partition_recording_dirs,
    recording_run_dir,
    resolve_runnable_script_path,
    script_display_name,
)
from src.common.settings import (
    ROOT_DIR,
)


class QueuePanelMixin:
    """Queue tab: list, select-all, add/move/duplicate/remove."""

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
