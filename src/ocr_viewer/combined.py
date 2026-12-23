"""Tabbed window combining the viewers, and ``run_app``."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any

from src.common.settings import (
    apply_vision_env_from_settings,
    resolve_recordings_dir,
    resolve_runs_dir,
)
from src.ocr_viewer.config import (
    DEFAULT_TEST_IMAGES_DIR,
)
from src.ocr_viewer.ocr_viewer_app import (
    OcrViewerApp,
)
from src.ocr_viewer.images_viewer import (
    TestImagesViewerApp,
)
from src.ocr_viewer.line_segments_viewer import (
    LineSegmentsViewerApp,
)
from src.ocr_viewer.color_segment_viewer import (
    ColorSegmentViewerApp,
)


def run_app(
    runs_root: Path | None = None,
    *,
    recordings_root: Path | None = None,
    images_dir: Path | None = None,
    initial_tab: str = "runs",
) -> None:
    # Same as main.py: use agent settings Triton host (not vision_backend local default).
    apply_vision_env_from_settings()
    root = tk.Tk()
    CombinedImageViewerApp(
        root,
        runs_root=runs_root,
        recordings_root=recordings_root,
        images_dir=images_dir,
        initial_tab=initial_tab,
    )
    root.mainloop()


class SourceTabShell:
    """Nested notebook: YOLO detection + Line segments + Color segments for one image source."""

    @staticmethod
    def _resolve_image_index(paths: list[Path], target: Path) -> int | None:
        try:
            target_resolved = target.resolve()
        except OSError:
            target_resolved = target
        for idx, path in enumerate(paths):
            try:
                if path.resolve() == target_resolved:
                    return idx
            except OSError:
                continue
        for idx, path in enumerate(paths):
            if path.name == target.name:
                return idx
        return None

    @classmethod
    def _sync_viewer_image_from_yolo(cls, yolo_viewer: Any, target_viewer: Any) -> None:
        """Keep line/color tabs on the same session + image as the YOLO tab."""
        if not hasattr(yolo_viewer, "_current_image_path"):
            return
        image_path = yolo_viewer._current_image_path()
        if image_path is None:
            return

        session_path: Path | None = None
        if hasattr(yolo_viewer, "_selected_run"):
            session_path = yolo_viewer._selected_run()

        if getattr(target_viewer, "mode", None) == "sessions":
            if session_path is None or not hasattr(target_viewer, "session_list"):
                return
            session_idx: int | None = None
            for idx, session in enumerate(target_viewer.session_dirs):
                try:
                    if session.resolve() == session_path.resolve():
                        session_idx = idx
                        break
                except OSError:
                    if session == session_path:
                        session_idx = idx
                        break
            if session_idx is None:
                return
            selected_session = target_viewer.session_list.curselection()
            if not selected_session or selected_session[0] != session_idx:
                target_viewer.session_list.select_clear(0, tk.END)
                target_viewer.session_list.select_set(session_idx)
                target_viewer._on_session_select()
            image_idx = cls._resolve_image_index(target_viewer.image_paths, image_path)
            if image_idx is None:
                return
            selected_image = target_viewer.image_list.curselection()
            if selected_image and selected_image[0] == image_idx:
                return
            target_viewer.image_list.select_clear(0, tk.END)
            target_viewer.image_list.select_set(image_idx)
            target_viewer.image_list.see(image_idx)
            target_viewer._on_image_select()
            return

        if not hasattr(target_viewer, "image_paths"):
            return
        image_idx = cls._resolve_image_index(target_viewer.image_paths, image_path)
        if image_idx is None:
            return
        selected_image = target_viewer.image_list.curselection()
        if selected_image and selected_image[0] == image_idx:
            return
        target_viewer.image_list.select_clear(0, tk.END)
        target_viewer.image_list.select_set(image_idx)
        target_viewer.image_list.see(image_idx)
        target_viewer._on_image_select()

    def __init__(
        self,
        parent: tk.Misc,
        *,
        make_yolo: Any,
        make_lines: Any,
        make_color: Any,
    ):
        self.parent = parent
        self._hotkeys_active = False

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        self.notebook = ttk.Notebook(parent)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        yolo_frame = ttk.Frame(self.notebook)
        lines_frame = ttk.Frame(self.notebook)
        color_frame = ttk.Frame(self.notebook)
        self.notebook.add(yolo_frame, text="YOLO detection")
        self.notebook.add(lines_frame, text="Line segments")
        self.notebook.add(color_frame, text="Color segments")

        self.yolo_viewer = make_yolo(yolo_frame)
        self.lines_viewer = make_lines(lines_frame)
        self.color_viewer = make_color(color_frame)
        self._viewers = (self.yolo_viewer, self.lines_viewer, self.color_viewer)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_subtab_changed)

    def refresh_lists(self) -> None:
        for viewer in self._viewers:
            viewer.refresh_lists()

    def activate_hotkeys(self) -> None:
        self._hotkeys_active = True
        self._on_subtab_changed()

    def deactivate_hotkeys(self) -> None:
        self._hotkeys_active = False
        for viewer in self._viewers:
            viewer.deactivate_hotkeys()

    def _on_subtab_changed(self, _event: object | None = None) -> None:
        if not self._hotkeys_active:
            for viewer in self._viewers:
                viewer.deactivate_hotkeys()
            return
        selected = self.notebook.index(self.notebook.select())
        for idx, viewer in enumerate(self._viewers):
            if idx == selected:
                if idx != 0:
                    self._sync_viewer_image_from_yolo(self.yolo_viewer, viewer)
                viewer.activate_hotkeys()
            else:
                viewer.deactivate_hotkeys()


class CombinedImageViewerApp:
    """Notebook shell: Run / Recordings / Test, each with YOLO + Line + Color segments."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        runs_root: Path | None = None,
        recordings_root: Path | None = None,
        images_dir: Path | None = None,
        initial_tab: str = "runs",
    ):
        self.root = root
        self.root.title("Image Viewer — YOLO & OCR")
        self.root.geometry("1280x840")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        shell = ttk.Frame(self.root)
        shell.grid(row=0, column=0, sticky="nsew")
        shell.columnconfigure(0, weight=1)
        shell.rowconfigure(0, weight=1)

        notebook = ttk.Notebook(shell)
        notebook.grid(row=0, column=0, sticky="nsew")
        self.notebook = notebook

        ttk.Button(shell, text="Refresh", command=self._refresh_lists).place(
            relx=1.0, x=-6, y=2, anchor="ne"
        )

        runs_tab = ttk.Frame(notebook)
        recordings_tab = ttk.Frame(notebook)
        test_tab = ttk.Frame(notebook)
        notebook.add(runs_tab, text="Run images")
        notebook.add(recordings_tab, text="Recordings")
        notebook.add(test_tab, text="Test images")

        runs_base = runs_root if runs_root is not None else resolve_runs_dir()
        recordings_base = (
            recordings_root if recordings_root is not None else resolve_recordings_dir()
        )
        test_base = images_dir if images_dir is not None else DEFAULT_TEST_IMAGES_DIR

        self.runs_shell = SourceTabShell(
            runs_tab,
            make_yolo=lambda frame: OcrViewerApp(
                frame,
                runs_base,
                manage_window=False,
                bind_global_hotkeys=False,
            ),
            make_lines=lambda frame: LineSegmentsViewerApp(
                frame,
                runs_base,
                mode="sessions",
                session_list_label="Runs",
                manage_window=False,
                bind_global_hotkeys=False,
            ),
            make_color=lambda frame: ColorSegmentViewerApp(
                frame,
                runs_base,
                mode="sessions",
                session_list_label="Runs",
                manage_window=False,
                bind_global_hotkeys=False,
            ),
        )
        self.recordings_shell = SourceTabShell(
            recordings_tab,
            make_yolo=lambda frame: OcrViewerApp(
                frame,
                recordings_base,
                manage_window=False,
                bind_global_hotkeys=False,
                session_list_label="Recordings",
            ),
            make_lines=lambda frame: LineSegmentsViewerApp(
                frame,
                recordings_base,
                mode="sessions",
                session_list_label="Recordings",
                manage_window=False,
                bind_global_hotkeys=False,
            ),
            make_color=lambda frame: ColorSegmentViewerApp(
                frame,
                recordings_base,
                mode="sessions",
                session_list_label="Recordings",
                manage_window=False,
                bind_global_hotkeys=False,
            ),
        )
        self.test_shell = SourceTabShell(
            test_tab,
            make_yolo=lambda frame: TestImagesViewerApp(
                frame,
                test_base,
                manage_window=False,
                bind_global_hotkeys=False,
            ),
            make_lines=lambda frame: LineSegmentsViewerApp(
                frame,
                test_base,
                mode="folder",
                manage_window=False,
                bind_global_hotkeys=False,
            ),
            make_color=lambda frame: ColorSegmentViewerApp(
                frame,
                test_base,
                mode="folder",
                manage_window=False,
                bind_global_hotkeys=False,
            ),
        )
        self._viewers = (self.runs_shell, self.recordings_shell, self.test_shell)
        self._tab_frames = {
            "runs": runs_tab,
            "recordings": recordings_tab,
            "test": test_tab,
        }
        notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        if initial_tab in self._tab_frames:
            notebook.select(self._tab_frames[initial_tab])
        self._on_tab_changed()

    def _refresh_lists(self) -> None:
        selected = self.notebook.index(self.notebook.select())
        self._viewers[selected].refresh_lists()

    def _on_tab_changed(self, _event: object | None = None) -> None:
        selected = self.notebook.index(self.notebook.select())
        for idx, viewer in enumerate(self._viewers):
            if idx == selected:
                viewer.activate_hotkeys()
            else:
                viewer.deactivate_hotkeys()
