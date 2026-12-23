"""Mode tabs and the smart-mode goal editor."""

from __future__ import annotations

from pathlib import Path

from tkinter import filedialog

from src.common.ctk_dialogs import (
    prompt_unsaved_script_changes,
)
from src.common.settings import (
    ROOT_DIR,
    load_settings,
)
from src.hub.state import (
    _SMART_GOAL_CACHE_NAME,
    _SMART_GOAL_CACHE_LABEL,
    _MODE_TAB_SINGLE,
    _MODE_TAB_QUEUE,
)


class SmartModeMixin:
    """Mode tabs and the smart-mode goal editor."""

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
