"""Tooltips and box-edit helpers shared by the viewers."""

from __future__ import annotations

import tkinter as tk

from src.ocr_viewer.config import (
    MIN_BOX_SIZE,
)
from src.ocr_viewer.lines import (
    OcrLine,
)


def toggle_box_edit_mode(mode_var: tk.StringVar, status_var: tk.StringVar) -> None:
    mode_var.set("shrink" if mode_var.get() == "expand" else "expand")
    label = "Expand" if mode_var.get() == "expand" else "Shrink"
    status_var.set(f"Box edit mode: {label}")


class _WidgetTooltip:
    """Simple delayed hover tooltip for Tk / ttk widgets."""

    def __init__(self, widget: tk.Misc, text: str, *, delay_ms: int = 450) -> None:
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._tip: tk.Toplevel | None = None
        widget.bind("<Enter>", self._on_enter, add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<ButtonPress>", self._on_leave, add="+")

    def _on_enter(self, _event: object | None = None) -> None:
        self._cancel()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _on_leave(self, _event: object | None = None) -> None:
        self._cancel()
        self._hide()

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._tip is not None or not self.text:
            return
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        except tk.TclError:
            return
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{x}+{y}")
        try:
            tip.attributes("-topmost", True)
        except tk.TclError:
            pass
        label = tk.Label(
            tip,
            text=self.text,
            justify="left",
            background="#ffffe0",
            foreground="#222222",
            relief="solid",
            borderwidth=1,
            padx=6,
            pady=4,
            wraplength=280,
            font=("Segoe UI", 9),
        )
        label.pack()
        self._tip = tip

    def _hide(self) -> None:
        if self._tip is not None:
            try:
                self._tip.destroy()
            except tk.TclError:
                pass
            self._tip = None


def _attach_tooltip(widget: tk.Misc, text: str) -> _WidgetTooltip:
    return _WidgetTooltip(widget, text)


def _clamp_box(
    x: int, y: int, w: int, h: int, img_w: int, img_h: int, *, min_size: int = MIN_BOX_SIZE
) -> tuple[int, int, int, int]:
    x = max(0, min(x, max(0, img_w - 1)))
    y = max(0, min(y, max(0, img_h - 1)))
    w = max(min_size, min(w, img_w - x))
    h = max(min_size, min(h, img_h - y))
    return x, y, w, h


def _smallest_box_hit_index(lines: list[OcrLine], img_x: int, img_y: int) -> int | None:
    """Return the index of the smallest box containing ``(img_x, img_y)``."""
    best_idx: int | None = None
    best_area = 0
    for idx, line in enumerate(lines):
        x, y, w, h = line.box
        if x <= img_x <= x + w and y <= img_y <= y + h:
            area = w * h
            if best_idx is None or area < best_area:
                best_idx = idx
                best_area = area
    return best_idx


def _adjust_box_edge(
    box: tuple[int, int, int, int],
    direction: str,
    *,
    expand: bool,
    step: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """Move one edge of ``(x, y, w, h)`` outward (expand) or inward (shrink)."""
    x, y, w, h = box
    s = max(1, step)
    if expand:
        if direction == "up":
            y -= s
            h += s
        elif direction == "down":
            h += s
        elif direction == "left":
            x -= s
            w += s
        elif direction == "right":
            w += s
    else:
        if direction == "up":
            y += s
            h -= s
        elif direction == "down":
            h -= s
        elif direction == "left":
            x += s
            w -= s
        elif direction == "right":
            w -= s
    return _clamp_box(x, y, w, h, img_w, img_h)
