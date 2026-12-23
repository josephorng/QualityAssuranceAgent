"""Edge-reveal stop button shown while recording."""

from __future__ import annotations

from typing import Any, Callable

import customtkinter as ctk

from src.recorder.hotkey import RECORDING_HOTKEY_DISPLAY
from src.recorder.stop_overlay.edge_reveal import (
    _EdgeRevealOverlay,
)


class RecordingStopOverlay(_EdgeRevealOverlay):
    """Topmost stop control that appears only when the mouse touches the top edge."""

    def __init__(
        self,
        master: Any,
        *,
        on_stop: Callable[[], None],
        hotkey_hint: str = RECORDING_HOTKEY_DISPLAY,
    ) -> None:
        self._on_stop = on_stop
        self._hotkey_hint = hotkey_hint
        super().__init__(master)

    def _build(self, master: Any) -> None:
        win = ctk.CTkToplevel(master)
        self._window = win
        win.title("錄製中")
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
            text="錄製中",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 2))
        ctk.CTkLabel(
            frame,
            text=f"按 {self._hotkey_hint} 也可停止",
            font=ctk.CTkFont(size=11),
            text_color=("gray30", "gray65"),
        ).pack(anchor="w", pady=(0, 10), padx=14)

        ctk.CTkButton(
            frame,
            text="停止錄製",
            width=160,
            height=34,
            fg_color=("#c0392b", "#a93226"),
            hover_color=("#a93226", "#922b21"),
            command=self._handle_stop,
        ).pack(padx=14, pady=(0, 14))

    def _handle_stop(self) -> None:
        try:
            self._on_stop()
        except Exception:
            pass
