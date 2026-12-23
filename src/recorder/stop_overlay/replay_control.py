"""Edge-reveal replay control panel."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk
import tkinter as tk
import pyautogui

from src.recorder.stop_overlay._constants import (
    _STEP_ERROR_LIMIT,
    _ERROR_SHOW_MS,
)
from src.recorder.stop_overlay.geometry import (
    clip_step_snippet,
    replay_control_geometry,
    replay_control_slot_for_point,
    _fallback_monitor,
)
from src.recorder.stop_overlay.edge_reveal import (
    _EdgeRevealOverlay,
)


class ReplayControlOverlay(_EdgeRevealOverlay):
    """Pause, stop, and edit controls for a replay, revealed at the top screen edge."""

    def __init__(
        self,
        master: Any,
        *,
        on_pause: Callable[[], None],
        on_resume: Callable[[], None],
        on_stop: Callable[[], None],
        on_edit: Callable[[], None],
        on_previous: Callable[[], None],
        on_next: Callable[[], None],
        on_delete: Callable[[], None] | None = None,
        on_rerecord: Callable[[], None] | None = None,
        on_insert_rerecord: Callable[[], None] | None = None,
        on_cancel_rerecord: Callable[[], None] | None = None,
        on_finish_rerecord: Callable[[], None] | None = None,
        on_hold_pause: Callable[[], None] | None = None,
        on_save_edit: Callable[[str, list[str], bool, bool], bool] | None = None,
        on_open_report: Callable[[], None] | None = None,
        edit_enabled: bool = False,
    ) -> None:
        self._on_pause = on_pause
        self._on_resume = on_resume
        self._on_stop = on_stop
        self._on_edit = on_edit
        self._on_delete = on_delete
        self._on_rerecord = on_rerecord
        self._on_insert_rerecord = on_insert_rerecord
        self._on_cancel_rerecord = on_cancel_rerecord
        self._on_finish_rerecord = on_finish_rerecord
        self._on_previous = on_previous
        self._on_next = on_next
        self._on_hold_pause = on_hold_pause
        self._on_save_edit = on_save_edit
        self._on_open_report = on_open_report
        self._paused = False
        self._editing = False
        self._rerecording = False
        self._edit_enabled = edit_enabled
        self._shown_error = ""
        self._error_show_after_id: str | None = None
        self._countdown_active = False
        self._slot = "center"
        self._countdown_label: ctk.CTkLabel | None = None
        self._nav_index: int | None = None
        self._nav_total = 0
        self._step_label: ctk.CTkLabel | None = None
        self._error_label: ctk.CTkLabel | None = None
        self._nav_frame: ctk.CTkFrame | None = None
        self._pause_btn: ctk.CTkButton | None = None
        self._hold_pause_btn: ctk.CTkButton | None = None
        self._stop_btn: ctk.CTkButton | None = None
        self._edit_btn: ctk.CTkButton | None = None
        self._rerecord_btn: ctk.CTkButton | None = None
        self._insert_rerecord_btn: ctk.CTkButton | None = None
        self._cancel_rerecord_btn: ctk.CTkButton | None = None
        self._finish_rerecord_btn: ctk.CTkButton | None = None
        self._delete_btn: ctk.CTkButton | None = None
        self._prev_btn: ctk.CTkButton | None = None
        self._next_btn: ctk.CTkButton | None = None
        self._edit_frame: ctk.CTkFrame | None = None
        self._instruction_box: ctk.CTkTextbox | None = None
        self._checks_empty: ctk.CTkLabel | None = None
        self._checks_scroll: ctk.CTkScrollableFrame | None = None
        self._check_vars: list[tuple[tk.BooleanVar, str]] = []
        self._skip_on_fail_var: tk.BooleanVar | None = None
        self._continue_only_on_fail_var: tk.BooleanVar | None = None
        self._fail_policy_frame: ctk.CTkFrame | None = None
        self._edit_message: ctk.CTkLabel | None = None
        self._rerecord_status: ctk.CTkLabel | None = None
        super().__init__(master)

    def _min_size(self) -> tuple[int, int]:
        return (620, 196)

    def _build(self, master: Any) -> None:
        win = ctk.CTkToplevel(master)
        self._window = win
        win.title("執行中")
        win.resizable(False, False)
        win.attributes("-topmost", True)
        try:
            win.overrideredirect(True)
        except Exception:
            pass
        try:
            win.transient(master.winfo_toplevel())
        except Exception:
            pass

        frame = ctk.CTkFrame(win, corner_radius=10)
        frame.pack(fill="both", expand=True, padx=2, pady=2)

        ctk.CTkLabel(
            frame,
            text="執行中",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 2))
        self._step_label = ctk.CTkLabel(
            frame,
            text="尚未開始",
            font=ctk.CTkFont(size=11),
            text_color=("gray30", "gray65"),
            wraplength=292,
            justify="left",
            anchor="w",
        )
        self._step_label.pack(anchor="w", padx=14, pady=(0, 8), fill="x")
        self._error_label = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("#b91c1c", "#f87171"),
            wraplength=292,
            justify="left",
            anchor="w",
        )
        self._countdown_label = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=("#9a6700", "#d4a72c"),
            anchor="w",
        )

        nav = ctk.CTkFrame(frame, fg_color="transparent")
        self._nav_frame = nav
        nav.pack(padx=14, pady=(0, 8), fill="x")
        self._prev_btn = ctk.CTkButton(
            nav,
            text="上一步",
            width=100,
            height=32,
            command=self._handle_previous,
            state="disabled",
        )
        self._prev_btn.pack(side="left", padx=(0, 8))
        self._next_btn = ctk.CTkButton(
            nav,
            text="下一步",
            width=100,
            height=32,
            command=self._handle_next,
            state="disabled",
        )
        self._next_btn.pack(side="left")

        edit = ctk.CTkFrame(frame, fg_color="transparent")
        self._edit_frame = edit
        ctk.CTkLabel(edit, text="指令", anchor="w").pack(anchor="w")
        self._instruction_box = ctk.CTkTextbox(edit, width=312, height=52)
        self._instruction_box.pack(fill="x", pady=(0, 6))
        policy = ctk.CTkFrame(edit, fg_color="transparent")
        self._fail_policy_frame = policy
        policy.pack(anchor="w", fill="x", pady=(0, 6))
        ctk.CTkLabel(policy, text="步驟選項", anchor="w").pack(anchor="w")
        self._skip_on_fail_var = tk.BooleanVar(master=win, value=False)
        self._continue_only_on_fail_var = tk.BooleanVar(master=win, value=False)
        ctk.CTkCheckBox(
            policy,
            text="失敗可跳過",
            variable=self._skip_on_fail_var,
            command=self._on_skip_on_fail_toggled,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(2, 0))
        ctk.CTkCheckBox(
            policy,
            text="失敗才繼續",
            variable=self._continue_only_on_fail_var,
            command=self._on_continue_only_on_fail_toggled,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", pady=(2, 0))
        ctk.CTkLabel(edit, text="驗證檢查", anchor="w").pack(anchor="w")
        self._checks_empty = ctk.CTkLabel(
            edit,
            text="這個步驟沒有驗證檢查",
            font=ctk.CTkFont(size=11),
            text_color=("gray30", "gray65"),
            anchor="w",
        )
        self._edit_message = ctk.CTkLabel(
            edit,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("#b91c1c", "#f87171"),
            wraplength=292,
            justify="left",
            anchor="w",
        )
        self._edit_message.pack(anchor="w", fill="x", pady=(0, 6))
        edit_buttons = ctk.CTkFrame(edit, fg_color="transparent")
        edit_buttons.pack(anchor="w")
        ctk.CTkButton(
            edit_buttons,
            text="儲存",
            width=88,
            height=32,
            command=self._handle_save_edit,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            edit_buttons,
            text="取消",
            width=88,
            height=32,
            command=self._handle_cancel_edit,
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            edit_buttons,
            text="完整報告",
            width=100,
            height=32,
            command=self._handle_open_report,
        ).pack(side="left")

        buttons = ctk.CTkFrame(frame, fg_color="transparent")
        buttons.pack(padx=14, pady=(0, 14), fill="x")
        self._pause_btn = ctk.CTkButton(
            buttons,
            text="暫停",
            width=88,
            height=34,
            command=self._handle_pause,
        )
        self._pause_btn.pack(side="left", padx=(0, 8))
        self._hold_pause_btn = ctk.CTkButton(
            buttons,
            text="停止倒數",
            width=100,
            height=34,
            command=self._handle_hold_pause,
        )
        self._stop_btn = ctk.CTkButton(
            buttons,
            text="停止",
            width=88,
            height=34,
            fg_color=("#c0392b", "#a93226"),
            hover_color=("#a93226", "#922b21"),
            command=self._handle_stop,
        )
        self._stop_btn.pack(side="left", padx=(0, 8))
        self._edit_btn = ctk.CTkButton(
            buttons,
            text="編輯步驟",
            width=100,
            height=34,
            command=self._handle_edit,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._edit_btn.pack(side="left", padx=(0, 8))
        self._rerecord_btn = ctk.CTkButton(
            buttons,
            text="重新錄製",
            width=100,
            height=34,
            command=self._handle_rerecord,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._rerecord_btn.pack(side="left", padx=(0, 8))
        self._insert_rerecord_btn = ctk.CTkButton(
            buttons,
            text="插入錄製",
            width=100,
            height=34,
            command=self._handle_insert_rerecord,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._insert_rerecord_btn.pack(side="left", padx=(0, 8))
        self._finish_rerecord_btn = ctk.CTkButton(
            buttons,
            text="完成錄製",
            width=100,
            height=34,
            fg_color=("#1f6feb", "#1f6feb"),
            hover_color=("#1158c7", "#1158c7"),
            command=self._handle_finish_rerecord,
        )
        self._cancel_rerecord_btn = ctk.CTkButton(
            buttons,
            text="取消錄製",
            width=100,
            height=34,
            fg_color=("#6e7781", "#6e7781"),
            hover_color=("#57606a", "#57606a"),
            command=self._handle_cancel_rerecord,
        )
        self._delete_btn = ctk.CTkButton(
            buttons,
            text="刪除步驟",
            width=100,
            height=34,
            fg_color=("#7f1d1d", "#7f1d1d"),
            hover_color=("#991b1b", "#991b1b"),
            command=self._handle_delete,
            state="normal" if self._edit_enabled else "disabled",
        )
        self._delete_btn.pack(side="left")
        self._rerecord_status = ctk.CTkLabel(
            frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=("#0969da", "#58a6ff"),
            wraplength=292,
            justify="left",
            anchor="w",
        )

    def _reveal_near_cursor(self, x: int, y: int) -> None:
        win = self._window
        if win is None:
            return
        mon = self._monitor_for_point(x, y) or _fallback_monitor(win)
        self._place_on_monitor(mon, reveal=True)

    def _place_on_monitor(self, mon: dict[str, int], *, reveal: bool = False) -> None:
        win = self._window
        if win is None:
            return
        width, height, ox, oy = replay_control_geometry(
            mon, self._width, self._height, self._slot
        )
        try:
            win.geometry(f"{width}x{height}+{ox}+{oy}")
            if reveal or self._visible:
                win.attributes("-topmost", True)
            if reveal and not self._visible:
                win.deiconify()
                win.lift()
                self._visible = True
        except Exception:
            pass

    def avoid_pointer(self, x: int, y: int) -> None:
        """Keep the strip on the top edge and off the click point."""
        if self._destroyed:
            return
        win = self._window
        mon = self._monitor_for_point(int(x), int(y)) or _fallback_monitor(win)
        self._slot = replay_control_slot_for_point(
            mon, self._width, self._height, int(x), int(y)
        )
        if self._visible:
            self._place_on_monitor(mon, reveal=False)

    def _hide(self) -> None:
        was_visible = self._visible
        super()._hide()
        if was_visible and not self._visible:
            self._slot = "center"

    def set_paused(self, paused: bool) -> None:
        """Switch the pause button between 暫停 and 繼續."""
        self._paused = paused
        button = self._pause_btn
        if button is None or self._destroyed:
            return
        if paused:
            button.configure(text="繼續", command=self._handle_resume)
        else:
            button.configure(text="暫停", command=self._handle_pause)

    def set_countdown(self, seconds: int | None) -> None:
        """Show ``N 秒後繼續`` and keep the overlay up until the countdown ends."""
        label = self._countdown_label
        if label is None or self._destroyed:
            return
        if seconds is None or seconds <= 0:
            self._countdown_active = False
            try:
                label.pack_forget()
            except Exception:
                pass
            self._set_hold_pause_visible(False)
            self._measure_and_hide_if_hidden()
            if not self.is_editing():
                self._pinned = False
                self._hide_if_cursor_away()
            return
        self._cancel_error_show()
        self._countdown_active = True
        self._pinned = True
        label.configure(text=f"{int(seconds)} 秒後繼續")
        try:
            if not label.winfo_ismapped():
                pack_kwargs: dict[str, Any] = {
                    "anchor": "w",
                    "padx": 14,
                    "pady": (0, 8),
                    "fill": "x",
                }
                if self._nav_frame is not None:
                    pack_kwargs["before"] = self._nav_frame
                label.pack(**pack_kwargs)
        except Exception:
            pass
        self._measure_and_hide_if_hidden()
        self._set_hold_pause_visible(True)
        if not self._visible:
            self.reveal()

    def _set_hold_pause_visible(self, visible: bool) -> None:
        button = self._hold_pause_btn
        if button is None or self._destroyed:
            return
        try:
            if visible:
                if not button.winfo_ismapped():
                    pack_kwargs: dict[str, Any] = {"side": "left", "padx": (0, 8)}
                    if self._stop_btn is not None:
                        pack_kwargs["before"] = self._stop_btn
                    button.pack(**pack_kwargs)
            else:
                button.pack_forget()
        except Exception:
            pass

    def _hide_if_cursor_away(self) -> None:
        try:
            pos = pyautogui.position()
            x, y = int(pos.x), int(pos.y)
        except Exception:
            self._hide()
            return
        if self._cursor_at_top_edge(x, y) or self._cursor_over_overlay(x, y):
            return
        self._hide()

    def set_edit_enabled(self, enabled: bool) -> None:
        """Enable edit/delete/re-record only when the running script is a recording folder."""
        self._edit_enabled = enabled
        self._sync_action_buttons()

    def _sync_action_buttons(self) -> None:
        """Enable/disable edit, delete, and re-record from current mode flags."""
        if self._destroyed:
            return
        editing = self.is_editing()
        rerecording = self.is_rerecording()
        base = "normal" if self._edit_enabled else "disabled"
        for button in (
            self._edit_btn,
            self._delete_btn,
            self._rerecord_btn,
            self._insert_rerecord_btn,
        ):
            if button is None:
                continue
            if not self._edit_enabled or editing or rerecording:
                button.configure(state="disabled")
            else:
                button.configure(state=base)
        pause = self._pause_btn
        if pause is not None:
            try:
                pause.configure(state="disabled" if rerecording else "normal")
            except Exception:
                pass
        finish = self._finish_rerecord_btn
        cancel = self._cancel_rerecord_btn
        try:
            if rerecording:
                if finish is not None and not finish.winfo_ismapped():
                    pack_kwargs: dict[str, Any] = {"side": "left", "padx": (0, 8)}
                    if self._delete_btn is not None:
                        pack_kwargs["before"] = self._delete_btn
                    finish.pack(**pack_kwargs)
                if cancel is not None and not cancel.winfo_ismapped():
                    pack_kwargs = {"side": "left", "padx": (0, 8)}
                    if self._delete_btn is not None:
                        pack_kwargs["before"] = self._delete_btn
                    cancel.pack(**pack_kwargs)
            else:
                if finish is not None:
                    finish.pack_forget()
                if cancel is not None:
                    cancel.pack_forget()
        except Exception:
            pass

    def set_step(
        self,
        index: int | None,
        snippet: str,
        total: int = 0,
        error: str = "",
    ) -> None:
        """Show the selected step as ``步驟 N / total`` plus a short instruction."""
        label = self._step_label
        if label is None or self._destroyed:
            return
        self._nav_index = index
        self._nav_total = max(0, int(total))
        if index is None:
            text = f"尚未開始 / {self._nav_total}" if self._nav_total else "尚未開始"
        else:
            text = f"步驟 {index + 1}"
            if self._nav_total:
                text = f"{text} / {self._nav_total}"
            clipped = clip_step_snippet(snippet)
            if clipped:
                text = f"{text}：{clipped}"
        label.configure(text=text)
        self._apply_error(error)
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if self._pinned and not self._visible:
            self.reveal()

    def destroy(self) -> None:
        self._cancel_error_show()
        if self.is_rerecording():
            try:
                if self._on_cancel_rerecord is not None:
                    self._on_cancel_rerecord()
            except Exception:
                pass
            self._rerecording = False
        super().destroy()

    def _apply_error(self, text: str) -> None:
        """Show ``text`` under the step, and keep the overlay up for a few seconds."""
        label = self._error_label
        if label is None or self._destroyed:
            return
        cleaned = clip_step_snippet(text, limit=_STEP_ERROR_LIMIT)
        if not cleaned:
            if (
                not self._countdown_active
                and not self.is_editing()
                and not self.is_rerecording()
            ):
                self._pinned = False
            self._shown_error = ""
            self._cancel_error_show()
            self._cancel_hide()
            try:
                label.pack_forget()
            except Exception:
                pass
            return
        label.configure(text=cleaned)
        try:
            if not label.winfo_ismapped():
                pack_kwargs: dict[str, Any] = {
                    "anchor": "w",
                    "padx": 14,
                    "pady": (0, 8),
                    "fill": "x",
                }
                if self._nav_frame is not None:
                    pack_kwargs["before"] = self._nav_frame
                label.pack(**pack_kwargs)
        except Exception:
            pass
        if cleaned == self._shown_error:
            return
        self._shown_error = cleaned
        self._begin_error_show()

    def _begin_error_show(self) -> None:
        """Pin the overlay, then let the normal edge hide resume after three seconds."""
        self._cancel_error_show()
        self._pinned = True
        try:
            self._error_show_after_id = self._master.after(_ERROR_SHOW_MS, self._end_error_show)
        except Exception:
            self._error_show_after_id = None

    def _cancel_error_show(self) -> None:
        after_id = self._error_show_after_id
        self._error_show_after_id = None
        if after_id is None:
            return
        try:
            self._master.after_cancel(after_id)
        except Exception:
            pass

    def _end_error_show(self) -> None:
        self._error_show_after_id = None
        if (
            self._destroyed
            or self._countdown_active
            or self.is_editing()
            or self.is_rerecording()
        ):
            return
        self._pinned = False
        self._hide_if_cursor_away()

    def is_editing(self) -> bool:
        """True while the instruction and verification checks are open."""
        return bool(getattr(self, "_editing", False))

    def is_rerecording(self) -> bool:
        """True while waiting for the user to perform a replacement gesture."""
        return bool(getattr(self, "_rerecording", False))

    def begin_rerecord(
        self,
        message: str = "請執行正確動作，完成後按「完成錄製」（Esc 取消）",
    ) -> None:
        """Pin the overlay and wait for live gestures until 完成錄製."""
        if self._destroyed:
            return
        if self.is_editing():
            self.end_edit()
        self._rerecording = True
        self._pinned = True
        self._cancel_error_show()
        self.set_rerecord_message(message)
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._visible:
            self.reveal()

    def end_rerecord(self) -> None:
        """Leave re-record mode without changing the recording."""
        self._rerecording = False
        label = self._rerecord_status
        if label is not None:
            try:
                label.pack_forget()
                label.configure(text="")
            except Exception:
                pass
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._countdown_active and not self.is_editing():
            self._pinned = False
            self._hide_if_cursor_away()

    def set_rerecord_message(self, text: str) -> None:
        """Show status under the step while re-recording."""
        label = self._rerecord_status
        if label is None or self._destroyed:
            return
        cleaned = " ".join(str(text or "").split())
        try:
            label.configure(text=cleaned)
            if cleaned:
                if not label.winfo_ismapped():
                    pack_kwargs: dict[str, Any] = {
                        "anchor": "w",
                        "padx": 14,
                        "pady": (0, 8),
                        "fill": "x",
                    }
                    if self._nav_frame is not None:
                        pack_kwargs["before"] = self._nav_frame
                    label.pack(**pack_kwargs)
            else:
                label.pack_forget()
        except Exception:
            pass
        self._measure_and_hide_if_hidden()

    def begin_edit(
        self,
        instruction: str,
        checks: list[tuple[str, int | None, str, str, bool]],
        *,
        skip_on_fail: bool = False,
        continue_only_on_fail: bool = False,
    ) -> None:
        """Pin the overlay and show the instruction and verification checks."""
        if self._destroyed or self._edit_frame is None:
            return
        if self.is_rerecording():
            self.end_rerecord()
        self._editing = True
        self._pinned = True
        self._cancel_error_show()
        self._set_textbox(self._instruction_box, instruction)
        if continue_only_on_fail:
            skip_on_fail = False
        self._set_fail_policy_vars(
            skip_on_fail=bool(skip_on_fail),
            continue_only_on_fail=bool(continue_only_on_fail),
        )
        self._fill_verify_checks(checks)
        self.set_edit_message("")
        try:
            if not self._edit_frame.winfo_ismapped():
                pack_kwargs: dict[str, Any] = {"padx": 14, "pady": (0, 8), "fill": "x"}
                if self._nav_frame is not None:
                    pack_kwargs["before"] = self._nav_frame
                self._edit_frame.pack(**pack_kwargs)
        except Exception:
            pass
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._visible:
            self.reveal()
        win = self._window
        if win is not None:
            try:
                win.focus_force()
            except Exception:
                pass
        box = self._instruction_box
        if box is not None:
            try:
                box.focus_set()
            except Exception:
                pass

    def end_edit(self) -> None:
        """Close the editor. Unsaved text is dropped."""
        if not self.is_editing() and (
            self._edit_frame is None or not self._edit_frame.winfo_ismapped()
        ):
            self._editing = False
            return
        self._editing = False
        frame = self._edit_frame
        if frame is not None:
            try:
                frame.pack_forget()
            except Exception:
                pass
        self.set_edit_message("")
        self._sync_action_buttons()
        self._sync_nav_buttons()
        self._measure_and_hide_if_hidden()
        if not self._countdown_active and not self.is_rerecording():
            self._pinned = False
            self._hide_if_cursor_away()

    def set_edit_message(self, text: str) -> None:
        """Show a save error under the verification checks."""
        label = self._edit_message
        if label is None or self._destroyed:
            return
        try:
            label.configure(text=text)
        except Exception:
            pass

    def _set_textbox(self, box: ctk.CTkTextbox | None, text: str) -> None:
        if box is None:
            return
        try:
            box.delete("1.0", "end")
            if text:
                box.insert("1.0", text)
        except Exception:
            pass

    def _destroy_checks_scroll(self) -> None:
        """Drop the checklist scroll area, including CTkScrollableFrame's parent.

        ``CTkScrollableFrame.pack()`` packs ``_parent_frame``, and ``destroy()``
        only removes the inner frame, so a plain ``destroy()`` leaves an empty
        checklist shell behind. Re-opening edit then stacks another section.
        """
        old = self._checks_scroll
        self._checks_scroll = None
        if old is None:
            return
        parent = getattr(old, "_parent_frame", None)
        try:
            if parent is not None:
                parent.destroy()
            else:
                old.destroy()
        except Exception:
            try:
                old.destroy()
            except Exception:
                pass

    def _fill_verify_checks(
        self,
        checks: list[tuple[str, int | None, str, str, bool]],
    ) -> None:
        """Rebuild the checklist. Unchecked rows are skipped on replay."""
        self._destroy_checks_scroll()
        self._check_vars = []
        empty = self._checks_empty
        message = self._edit_message
        frame = self._edit_frame
        if frame is None:
            return
        if not checks:
            if empty is not None:
                try:
                    empty.configure(text="這個步驟沒有驗證檢查")
                    if not empty.winfo_ismapped():
                        pack_kwargs: dict[str, Any] = {
                            "anchor": "w",
                            "fill": "x",
                            "pady": (0, 6),
                        }
                        if message is not None:
                            pack_kwargs["before"] = message
                        empty.pack(**pack_kwargs)
                except Exception:
                    pass
            return
        if empty is not None:
            try:
                empty.pack_forget()
            except Exception:
                pass
        height = min(200, max(56, 48 * len(checks)))
        scroll = ctk.CTkScrollableFrame(
            frame,
            width=300,
            height=height,
            fg_color="transparent",
        )
        try:
            pack_kwargs = {"fill": "x", "pady": (0, 6)}
            if message is not None:
                pack_kwargs["before"] = message
            scroll.pack(**pack_kwargs)
        except Exception:
            return
        self._checks_scroll = scroll
        master = self._window
        for key, index, label, value, enabled in checks:
            selector = key if index is None else f"{key}:{index}"
            text = " ".join(f"{label}：{value}".split())
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", pady=1)
            var = tk.BooleanVar(master=master, value=bool(enabled))
            ctk.CTkCheckBox(row, text="", variable=var, width=24).pack(
                side="left", anchor="n", padx=(0, 4)
            )
            caption = ctk.CTkLabel(
                row,
                text=text,
                font=ctk.CTkFont(size=11),
                wraplength=250,
                justify="left",
                anchor="w",
            )
            caption.pack(side="left", fill="x", expand=True)

            def _toggle(_event: object, target: tk.BooleanVar = var) -> None:
                try:
                    target.set(not bool(target.get()))
                except Exception:
                    pass

            try:
                caption.bind("<Button-1>", _toggle)
            except Exception:
                pass
            self._check_vars.append((var, selector))

    def _set_fail_policy_vars(
        self,
        *,
        skip_on_fail: bool,
        continue_only_on_fail: bool,
    ) -> None:
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is None or cont_var is None:
            return
        try:
            skip_var.set(bool(skip_on_fail) and not continue_only_on_fail)
            cont_var.set(bool(continue_only_on_fail))
        except Exception:
            pass

    def _on_skip_on_fail_toggled(self) -> None:
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is None or cont_var is None:
            return
        try:
            if bool(skip_var.get()):
                cont_var.set(False)
        except Exception:
            pass

    def _on_continue_only_on_fail_toggled(self) -> None:
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is None or cont_var is None:
            return
        try:
            if bool(cont_var.get()):
                skip_var.set(False)
        except Exception:
            pass

    def _edit_values(self) -> tuple[str, list[str], bool, bool]:
        instruction = ""
        if self._instruction_box is not None:
            instruction = self._instruction_box.get("1.0", "end").strip()
        disabled: list[str] = []
        for var, selector in self._check_vars:
            try:
                checked = bool(var.get())
            except Exception:
                continue
            if not checked:
                disabled.append(selector)
        skip_on_fail = False
        continue_only_on_fail = False
        skip_var = self._skip_on_fail_var
        cont_var = self._continue_only_on_fail_var
        if skip_var is not None:
            try:
                skip_on_fail = bool(skip_var.get())
            except Exception:
                skip_on_fail = False
        if cont_var is not None:
            try:
                continue_only_on_fail = bool(cont_var.get())
            except Exception:
                continue_only_on_fail = False
        if continue_only_on_fail:
            skip_on_fail = False
        return instruction, disabled, skip_on_fail, continue_only_on_fail

    def _sync_nav_buttons(self) -> None:
        editing = self.is_editing() or self.is_rerecording()
        previous = self._prev_btn
        nxt = self._next_btn
        if previous is not None and not self._destroyed:
            can_go_back = (
                not editing and self._nav_index is not None and self._nav_index > 0
            )
            previous.configure(state="normal" if can_go_back else "disabled")
        if nxt is not None and not self._destroyed:
            can_go_forward = (
                not editing
                and self._nav_index is not None
                and self._nav_total > 0
                and self._nav_index < self._nav_total - 1
            )
            nxt.configure(state="normal" if can_go_forward else "disabled")

    def _measure_and_hide_if_hidden(self) -> None:
        """Grow to fit the step label without revealing a hidden overlay."""
        was_visible = self._visible
        win = self._window
        if win is None:
            return
        try:
            win.update_idletasks()
            min_width, min_height = self._min_size()
            self._width = max(int(win.winfo_reqwidth()), min_width)
            self._height = max(int(win.winfo_reqheight()), min_height)
            if was_visible:
                mon = (
                    self._monitor_for_point(
                        int(win.winfo_rootx()), int(win.winfo_rooty())
                    )
                    or _fallback_monitor(win)
                )
                self._place_on_monitor(mon, reveal=False)
        except Exception:
            pass

    def _handle_pause(self) -> None:
        try:
            self._on_pause()
        except Exception:
            pass

    def _handle_resume(self) -> None:
        try:
            self._on_resume()
        except Exception:
            pass

    def _handle_hold_pause(self) -> None:
        try:
            if self._on_hold_pause is not None:
                self._on_hold_pause()
        except Exception:
            pass

    def _handle_stop(self) -> None:
        try:
            self._on_stop()
        except Exception:
            pass

    def _handle_edit(self) -> None:
        if self.is_editing() or self.is_rerecording():
            return
        try:
            self._on_edit()
        except Exception:
            pass

    def _handle_rerecord(self) -> None:
        if self.is_editing() or self.is_rerecording():
            return
        try:
            if self._on_rerecord is not None:
                self._on_rerecord()
        except Exception:
            pass

    def _handle_insert_rerecord(self) -> None:
        if self.is_editing() or self.is_rerecording():
            return
        try:
            if self._on_insert_rerecord is not None:
                self._on_insert_rerecord()
        except Exception:
            pass

    def _handle_cancel_rerecord(self) -> None:
        if not self.is_rerecording():
            return
        try:
            if self._on_cancel_rerecord is not None:
                self._on_cancel_rerecord()
        except Exception:
            pass
        self.end_rerecord()

    def _handle_finish_rerecord(self) -> None:
        if not self.is_rerecording():
            return
        try:
            if self._on_finish_rerecord is not None:
                self._on_finish_rerecord()
        except Exception:
            pass

    def _handle_delete(self) -> None:
        if self.is_rerecording():
            return
        try:
            if self._on_delete is not None:
                self._on_delete()
        except Exception:
            pass

    def _handle_save_edit(self) -> None:
        instruction, disabled, skip_on_fail, continue_only_on_fail = self._edit_values()
        try:
            if self._on_save_edit is None:
                saved = True
            else:
                saved = bool(
                    self._on_save_edit(
                        instruction,
                        disabled,
                        skip_on_fail,
                        continue_only_on_fail,
                    )
                )
        except Exception:
            return
        if saved:
            self.end_edit()

    def _handle_cancel_edit(self) -> None:
        self.end_edit()

    def _handle_open_report(self) -> None:
        try:
            if self._on_open_report is not None:
                self._on_open_report()
        except Exception:
            pass

    def _handle_previous(self) -> None:
        if self.is_editing():
            return
        try:
            self._on_previous()
        except Exception:
            pass

    def _handle_next(self) -> None:
        if self.is_editing():
            return
        try:
            self._on_next()
        except Exception:
            pass
