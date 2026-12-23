"""Build the header, tabs, actions row, and status bar; settings and appearance."""

from __future__ import annotations

from typing import Any

import customtkinter as ctk

from src.common.agent_settings_dialog import clamp_script_font_size, open_agent_settings_dialog
from src.common.io_utils import write_json
from src.hub.state import (
    _HUB_UI_VERSION,
    _MODE_TAB_SINGLE,
    _MODE_TAB_QUEUE,
    _MODE_TAB_SMART,
    _hub_ui_state_path,
)


class LayoutMixin:
    """Build the header, tabs, actions row, and status bar; settings and appearance."""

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

    def _build_status(self) -> None:
        self._status = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=13))
        self._status.pack(side="bottom", anchor="w", padx=28, pady=(0, 16))
