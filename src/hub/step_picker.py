"""Run-option checkboxes and the start-at-step picker."""

from __future__ import annotations

from typing import Any

import customtkinter as ctk

from src.common.ctk_dialogs import (
    show_ctk_message,
)
from src.common.script_helper import (
    executable_source_line_numbers,
    step_1based_from_source_line,
)
from src.hub.state import (
    _MODE_TAB_SINGLE,
    _MODE_TAB_SMART,
)


class StepPickerMixin:
    """Run-option checkboxes and the start-at-step picker."""

    def _on_skip_verification_changed(self) -> None:
        checkbox = getattr(self, "_skip_verification_checkbox", None)
        self._skip_verification = checkbox is not None and checkbox.get() == 1
        self._persist_hub_ui_state()

    def _skip_verification_enabled(self) -> bool:
        checkbox = getattr(self, "_skip_verification_checkbox", None)
        if checkbox is None:
            return bool(self._skip_verification)
        return checkbox.get() == 1

    def _set_run_option_checkboxes_state(self, state: str) -> None:
        for checkbox in (
            getattr(self, "_use_tool_cache_checkbox", None),
            getattr(self, "_skip_verification_checkbox", None),
        ):
            if checkbox is not None:
                checkbox.configure(state=state)
        self._set_step_picker_state(state)

    def _set_step_picker_state(self, state: str) -> None:
        for widget in (
            getattr(self, "_script_step_entry", None),
            getattr(self, "_step_minus_btn", None),
            getattr(self, "_step_plus_btn", None),
            getattr(self, "_run_and_pause_btn", None),
        ):
            if widget is not None:
                try:
                    widget.configure(state=state)
                except Exception:
                    pass

    def _on_use_tool_cache_changed(self) -> None:
        self._use_tool_cache = self._use_tool_cache_checkbox.get() == 1
        self._persist_hub_ui_state()

    def _sync_tool_cache_checkbox_for_mode(self) -> None:
        """Hide run options in 智能模式; cache replay and skip-verify are not used there."""
        options = getattr(self, "_run_options_row", None)
        if options is None:
            return
        try:
            selected = self._mode_tabs.get()
        except Exception:
            return
        if selected == _MODE_TAB_SMART:
            options.pack_forget()
            self._sync_step_run_controls_for_mode(selected)
            return
        btn_row = getattr(self, "_actions_btn_row", None)
        if btn_row is not None:
            options.pack(pady=(0, 10), before=btn_row)
        else:
            options.pack(pady=(0, 10))
        self._sync_step_run_controls_for_mode(selected)

    def _sync_step_run_controls_for_mode(self, selected: str | None = None) -> None:
        """Show step picker / pause-at button only in 單一腳本 mode."""
        if selected is None:
            try:
                selected = self._mode_tabs.get()
            except Exception:
                selected = _MODE_TAB_SINGLE
        show = selected == _MODE_TAB_SINGLE
        picker = getattr(self, "_step_picker_frame", None)
        pause_btn = getattr(self, "_run_and_pause_btn", None)
        if picker is not None:
            try:
                if show:
                    if not picker.winfo_ismapped():
                        picker.pack(side="left", padx=(16, 0))
                else:
                    picker.pack_forget()
            except Exception:
                pass
        if pause_btn is not None:
            try:
                if show:
                    pause_btn.grid(row=0, column=3, padx=(12, 0))
                else:
                    pause_btn.grid_remove()
            except Exception:
                pass

    def _nudge_script_step_entry(self, delta: int) -> None:
        entry = getattr(self, "_script_step_entry", None)
        if entry is None:
            return
        try:
            raw = entry.get().strip()
            value = int(raw) if raw else 1
        except ValueError:
            value = 1
        value = max(1, value + int(delta))
        self._set_script_step_entry_value(value)

    def _reset_script_step_entry(self) -> None:
        self._set_script_step_entry_value(1)

    def _set_script_step_entry_value(self, step_1based: int) -> None:
        """Write the step entry and highlight the matching script line."""
        entry = getattr(self, "_script_step_entry", None)
        if entry is None:
            return
        value = max(1, int(step_1based))
        try:
            was = str(entry.cget("state"))
        except Exception:
            was = "normal"
        try:
            if was == "disabled":
                entry.configure(state="normal")
            entry.delete(0, "end")
            entry.insert(0, str(value))
            if was == "disabled":
                entry.configure(state="disabled")
        except Exception:
            return
        self._highlight_script_step(value)

    def _sync_script_step_highlight_from_entry(self) -> None:
        """Keep the script highlight aligned when the step field is typed."""
        entry = getattr(self, "_script_step_entry", None)
        if entry is None:
            return
        try:
            raw = entry.get().strip()
            if not raw:
                return
            value = int(raw)
        except ValueError:
            return
        if value < 1:
            return
        self._highlight_script_step(value)

    def _ensure_script_step_select_tag(self) -> None:
        textbox = getattr(self, "_script_text", None)
        if textbox is None:
            return
        tb = textbox._textbox
        appearance = ctk.get_appearance_mode()
        background = "#3a4a5c" if appearance == "Dark" else "#dbeafe"
        try:
            tb.tag_configure("step_select", background=background)
            # Keep selection highlight under the caret/selection visuals.
            tb.tag_lower("step_select")
        except Exception:
            pass

    def _highlight_script_step(self, step_1based: int) -> None:
        textbox = getattr(self, "_script_text", None)
        if textbox is None:
            return
        self._ensure_script_step_select_tag()
        tb = textbox._textbox
        try:
            tb.tag_remove("step_select", "1.0", "end")
        except Exception:
            return
        try:
            raw = textbox.get("0.0", "end")
        except Exception:
            return
        numbers = executable_source_line_numbers(raw)
        if step_1based < 1 or step_1based > len(numbers):
            return
        line = numbers[step_1based - 1]
        try:
            tb.tag_add("step_select", f"{line}.0", f"{line}.0 lineend + 1 chars")
        except Exception:
            pass

    def _select_script_step_from_source_line(self, source_line: int) -> None:
        try:
            raw = self._script_text.get("0.0", "end")
        except Exception:
            return
        step = step_1based_from_source_line(
            source_line,
            executable_source_line_numbers(raw),
        )
        if step is None:
            return
        self._set_script_step_entry_value(step)

    def _on_script_text_click_select_step(self, event: Any) -> None:
        """Clicking a script line fills the 步驟 entry (works while read-only)."""
        try:
            index = self._script_text._textbox.index(f"@{event.x},{event.y}")
            source_line = int(str(index).split(".", 1)[0])
        except Exception:
            return
        self._select_script_step_from_source_line(source_line)

    def _on_script_gutter_click_select_step(self, event: Any) -> str:
        """Line-number gutter click selects the aligned script step."""
        try:
            # Same viewport y as the script text (scrolls stay locked together).
            index = self._script_text._textbox.index(f"@2,{event.y}")
            source_line = int(str(index).split(".", 1)[0])
        except Exception:
            return "break"
        self._select_script_step_from_source_line(source_line)
        return "break"

    def _parse_script_step_entry_1based(self, *, step_count: int) -> int | None:
        """Return a valid 1-based step number, or None after showing a warning."""
        entry = getattr(self, "_script_step_entry", None)
        raw = entry.get().strip() if entry is not None else "1"
        if not raw:
            raw = "1"
        try:
            value = int(raw)
        except ValueError:
            show_ctk_message(
                self,
                "執行",
                "步驟必須是正整數。",
                kind="warning",
            )
            return None
        if step_count <= 0:
            show_ctk_message(
                self,
                "執行",
                "目前沒有可執行的步驟。",
                kind="warning",
            )
            return None
        if value < 1 or value > step_count:
            show_ctk_message(
                self,
                "執行",
                f"步驟必須介於 1 到 {step_count}。",
                kind="warning",
            )
            return None
        return value

    def _tool_cache_enabled_for_run(self) -> bool:
        try:
            if self._mode_tabs.get() == _MODE_TAB_SMART:
                return False
        except Exception:
            pass
        return self._use_tool_cache_checkbox.get() == 1
