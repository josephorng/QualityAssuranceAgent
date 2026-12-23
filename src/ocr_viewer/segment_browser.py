"""Base class for the segmentation viewers."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog

from src.common.canvas_zoom import CanvasZoomMixin

from src.ocr_viewer.loading import (
    _discover_runs,
    _yolo_ocr_paired_images,
    _discover_folder_images,
)


class _SegmentBrowser(CanvasZoomMixin):
    """Folder and session browser shared by the segment viewers."""

    def _apply_zoom_factor(self, factor: float) -> None:
        self._view_zoom = max(self._MIN_ZOOM, min(self._MAX_ZOOM, self._view_zoom * factor))
        self._refresh_image()

    def _browse_folder(self) -> None:
        chosen = filedialog.askdirectory(
            initialdir=self.folder_var.get() or str(self.source_root)
        )
        if not chosen:
            return
        self.source_root = Path(chosen)
        self.folder_var.set(str(self.source_root))
        self._reload_folder_images()

    def _cancel_pending_detect(self) -> None:
        if self._detect_after_id is not None:
            try:
                self.root.after_cancel(self._detect_after_id)
            except tk.TclError:
                pass
            self._detect_after_id = None

    def _current_image_path(self) -> Path | None:
        idx = self._selected_image_index()
        if idx is None or idx >= len(self.image_paths):
            return None
        return self.image_paths[idx]

    def _on_reset_zoom_hotkey(self, _event: object | None = None) -> str:
        self._reset_zoom()
        return "break"

    def _on_rmb_press(self, event: tk.Event[tk.Canvas]) -> None:
        if self.current_image is None:
            self._rmb_last_x = None
            return
        self._rmb_last_x = int(event.x)

    def _on_session_select(self, _event: object | None = None) -> None:
        selected = self.session_list.curselection()
        if not selected:
            return
        session = self.session_dirs[selected[0]]
        self.image_paths = _yolo_ocr_paired_images(session)
        self.image_list.delete(0, tk.END)
        for img in self.image_paths:
            self.image_list.insert(tk.END, img.name)
        if self.image_paths:
            self.image_list.select_set(0)
            self._on_image_select()
        else:
            self._cancel_pending_detect()
            self.current_image = None
            self._clear_segment_state()
            self.canvas.delete("all")
            self.status_var.set(f"No images found for {session.name}")

    def _on_zoom_in_hotkey(self, _event: object | None = None) -> str:
        self._zoom_in()
        return "break"

    def _on_zoom_out_hotkey(self, _event: object | None = None) -> str:
        self._zoom_out()
        return "break"

    def _populate_session_list(self) -> None:
        self.session_dirs = _discover_runs(self.source_root)
        self.session_list.delete(0, tk.END)
        for session in self.session_dirs:
            self.session_list.insert(tk.END, session.name)
        if self.session_dirs:
            self.session_list.select_set(0)
            self._on_session_select()
        else:
            self.image_paths = []
            self.image_list.delete(0, tk.END)
            self.current_image = None
            self._clear_segment_state()
            self.canvas.delete("all")
            label = self._session_list_label.lower()
            self.status_var.set(f"No {label} found in {self.source_root}")

    def _reload_folder_images(self) -> None:
        self.image_paths = _discover_folder_images(self.source_root)
        self.image_list.delete(0, tk.END)
        for img in self.image_paths:
            self.image_list.insert(tk.END, img.name)
        if self.image_paths:
            self.image_list.select_set(0)
            self._on_image_select()
        else:
            self.current_image = None
            self._clear_segment_state()
            self.canvas.delete("all")
            self.status_var.set(f"No images in {self.source_root}")

    def _reset_zoom(self) -> None:
        self._view_zoom = 1.0
        self._refresh_image()

    def _selected_image_index(self) -> int | None:
        selected = self.image_list.curselection()
        if not selected:
            return None
        return selected[0]

    def activate_hotkeys(self) -> None:
        if self._hotkeys_active:
            return
        self.root.bind("<Control-plus>", self._on_zoom_in_hotkey)
        self.root.bind("<Control-equal>", self._on_zoom_in_hotkey)
        self.root.bind("<Control-minus>", self._on_zoom_out_hotkey)
        self.root.bind("<Control-0>", self._on_reset_zoom_hotkey)
        self._hotkeys_active = True

    def deactivate_hotkeys(self) -> None:
        if not self._hotkeys_active:
            return
        for key in ("<Control-plus>", "<Control-equal>", "<Control-minus>", "<Control-0>"):
            self.root.unbind(key)
        self._hotkeys_active = False

    def refresh_lists(self) -> None:
        """Re-scan sessions/folder and refresh listboxes, keeping selection when possible."""
        prev_image = self._current_image_path()
        prev_image_name = prev_image.name if prev_image is not None else None
        if self.mode == "folder":
            self.source_root = Path(self.folder_var.get() or self.source_root)
            self.image_paths = _discover_folder_images(self.source_root)
            self.image_list.delete(0, tk.END)
            for img in self.image_paths:
                self.image_list.insert(tk.END, img.name)
            if not self.image_paths:
                self.current_image = None
                self._clear_segment_state()
                self.canvas.delete("all")
                self.status_var.set(f"No images in {self.source_root}")
                return
            image_idx = 0
            if prev_image_name is not None:
                for idx, img in enumerate(self.image_paths):
                    if img.name == prev_image_name:
                        image_idx = idx
                        break
            self.image_list.select_clear(0, tk.END)
            self.image_list.select_set(image_idx)
            self.image_list.see(image_idx)
            self._on_image_select()
            return

        prev_session = None
        selected = self.session_list.curselection()
        if selected:
            prev_session = self.session_dirs[selected[0]].name
        self.session_dirs = _discover_runs(self.source_root)
        self.session_list.delete(0, tk.END)
        for session in self.session_dirs:
            self.session_list.insert(tk.END, session.name)
        if not self.session_dirs:
            self.image_paths = []
            self.image_list.delete(0, tk.END)
            self.current_image = None
            self._clear_segment_state()
            self.canvas.delete("all")
            label = self._session_list_label.lower()
            self.status_var.set(f"No {label} found in {self.source_root}")
            return

        session_idx = 0
        if prev_session is not None:
            for idx, session in enumerate(self.session_dirs):
                if session.name == prev_session:
                    session_idx = idx
                    break
        self.session_list.select_clear(0, tk.END)
        self.session_list.select_set(session_idx)
        self.session_list.see(session_idx)
        self._on_session_select()
        if prev_image_name is None:
            return
        for idx, img in enumerate(self.image_paths):
            if img.name == prev_image_name:
                self.image_list.select_clear(0, tk.END)
                self.image_list.select_set(idx)
                self.image_list.see(idx)
                self._on_image_select()
                break
