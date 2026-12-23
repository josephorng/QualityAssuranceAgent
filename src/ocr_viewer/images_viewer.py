"""Viewer for the ``test_images`` folder."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from PIL import Image, ImageTk

from src.common.canvas_zoom import CanvasZoomMixin

from cua_mcp.color_spatial_segment import (
    ColorSegmentResult,
    region_id_for_box,
    _sidecar_json_path,
)
from cua_mcp.read_screen_text.get_coordinates import ocr_regions_from_image_path
from cua_mcp.vision_backend import triton_yolo_model_name
from cua_mcp.yolo_onnx import (
    DEFAULT_CONF_YOLOV26_END2END,
)
from src.ocr_viewer.config import (
    YOLO_TRITON_MODEL_UI,
    YOLO_TRITON_MODEL_UI_SMALL,
    _normalize_yolo_triton_model,
    _apply_yolo_triton_model,
    OCR_EXPORT_DEFAULT_DIR,
    OCR_EXPORT_ICONS_DIR,
    OCR_VALIDATE_DIR,
    UI_FONT_SIZE,
    OVERLAY_FONT_SIZE,
    BOX_EDIT_STEP,
    BOX_EDIT_STEP_SHIFT,
)
from src.ocr_viewer.lines import (
    OcrLine,
    _display_label_for_line,
    _agent_format_detection_rows,
    _dedupe_ocr_lines,
    _is_pua_icon_identity_text,
    _export_dest_for_text,
)
from src.ocr_viewer.spatial import (
    _format_color_region_row,
    _build_yolo_spatial_segment_state,
    _yolo_detection_list_rows,
)
from src.ocr_viewer.loading import (
    _parse_conf_0_to_1,
    load_ocr_lines,
    load_recorded_yolo_uia_lines,
    _discover_folder_images,
    _regions_to_ocr_lines,
    _save_test_image_ocr_json,
)
from src.ocr_viewer.drawing import (
    _pil_overlay_font,
    _configure_ui_fonts,
    _draw_color_segment_overlays,
    _draw_overlays,
)
from src.ocr_viewer.ui_helpers import (
    toggle_box_edit_mode,
    _smallest_box_hit_index,
    _adjust_box_edge,
)


class TestImagesViewerApp(CanvasZoomMixin):
    _MIN_ZOOM = 0.125
    _MAX_ZOOM = 32.0
    _ZOOM_STEP = 1.15
    _PAN_CLICK_THRESHOLD_SQ = 4 * 4
    _RMB_ZOOM_PER_PIXEL = 1.0012

    def __init__(
        self,
        parent: tk.Misc,
        images_dir: Path,
        *,
        manage_window: bool = True,
        bind_global_hotkeys: bool = True,
    ):
        self.parent = parent
        self.root = parent.winfo_toplevel()
        self.images_dir = images_dir
        self._manage_window = manage_window
        self._bind_global_hotkeys = bind_global_hotkeys
        self._hotkeys_active = False
        self.image_paths: list[Path] = _discover_folder_images(images_dir)
        self.current_display: ImageTk.PhotoImage | None = None
        self.current_image: Image.Image | None = None
        self.current_lines: list[OcrLine] = []
        self.selected_line_idx: int | None = None

        self.show_boxes = tk.BooleanVar(value=True)
        self.show_labels = tk.BooleanVar(value=True)
        self.show_color_regions = tk.BooleanVar(value=True)
        self.show_region_labels = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready")
        self.folder_var = tk.StringVar(value=str(images_dir))
        self.yolo_conf_var = tk.StringVar(value=f"{DEFAULT_CONF_YOLOV26_END2END:g}")
        self.yolo_model_var = tk.StringVar(
            value=_normalize_yolo_triton_model(triton_yolo_model_name())
        )
        self.box_edit_mode = tk.StringVar(value="expand")

        self._view_zoom = 1.0
        self._rmb_last_x: int | None = None
        self._render_scale = 1.0
        self._lmb_press_xy: tuple[int, int] | None = None
        self._lmb_panning = False

        self._ui_font = _configure_ui_fonts(self.root, UI_FONT_SIZE)
        self._overlay_font = _pil_overlay_font(OVERLAY_FONT_SIZE)
        self.segment_result: ColorSegmentResult | None = None
        self.selected_region_id: int | None = None
        self._spatial_rank_by_box: dict[tuple[int, int, int, int], int] = {}

        _apply_yolo_triton_model(self.yolo_model_var.get())
        self._build_ui()
        self._reload_image_list()
        if bind_global_hotkeys:
            self.activate_hotkeys()

    def _build_ui(self) -> None:
        if self._manage_window and isinstance(self.parent, tk.Tk):
            self.parent.title("Test Images — YOLO & OCR")
            self.parent.geometry("1280x840")
        self.parent.columnconfigure(1, weight=1)
        self.parent.rowconfigure(0, weight=1)

        left = ttk.Frame(self.parent, padding=8)
        left.grid(row=0, column=0, sticky="ns")
        left.columnconfigure(0, weight=1)
        left.columnconfigure(1, weight=1)

        ttk.Label(left, text="Folder").grid(row=0, column=0, sticky="w")
        ttk.Label(left, text="Images").grid(row=0, column=1, sticky="w", padx=(8, 0))
        left.rowconfigure(1, weight=1)
        folder_wrap = ttk.Frame(left)
        folder_wrap.grid(row=1, column=0, sticky="nsew")
        folder_wrap.columnconfigure(0, weight=1)
        ttk.Entry(folder_wrap, textvariable=self.folder_var).grid(row=0, column=0, sticky="ew")
        ttk.Button(folder_wrap, text="Browse…", command=self._browse_folder).grid(
            row=1, column=0, sticky="ew", pady=(4, 0)
        )

        image_wrap = ttk.Frame(left)
        image_wrap.grid(row=1, column=1, sticky="nsew", padx=(8, 0))
        image_wrap.columnconfigure(0, weight=1)
        image_wrap.rowconfigure(0, weight=1)
        self.image_list = tk.Listbox(
            image_wrap, exportselection=False, height=10, width=24, font=self._ui_font
        )
        self.image_list.grid(row=0, column=0, sticky="nsew")
        self.image_scroll = ttk.Scrollbar(image_wrap, orient="vertical", command=self.image_list.yview)
        self.image_scroll.grid(row=0, column=1, sticky="ns")
        self.image_list.configure(yscrollcommand=self.image_scroll.set)
        self.image_list.bind("<<ListboxSelect>>", self._on_image_select)

        ttk.Label(left, text="Color regions").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        region_wrap = ttk.Frame(left)
        region_wrap.grid(row=3, column=0, columnspan=2, sticky="ew")
        region_wrap.columnconfigure(0, weight=1)
        self.region_list = tk.Listbox(
            region_wrap, exportselection=False, height=5, width=40, font=self._ui_font
        )
        self.region_list.grid(row=0, column=0, sticky="ew")
        self.region_scroll = ttk.Scrollbar(
            region_wrap, orient="vertical", command=self.region_list.yview
        )
        self.region_scroll.grid(row=0, column=1, sticky="ns")
        self.region_list.configure(yscrollcommand=self.region_scroll.set)
        self.region_list.bind("<<ListboxSelect>>", self._on_region_select)

        ttk.Label(left, text="OCR / detection items (rank vs #1)").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        item_wrap = ttk.Frame(left)
        item_wrap.grid(row=5, column=0, columnspan=2, sticky="nsew")
        left.rowconfigure(5, weight=1)
        item_wrap.columnconfigure(0, weight=1)
        item_wrap.rowconfigure(0, weight=1)
        self.item_list = tk.Listbox(
            item_wrap, exportselection=False, height=10, width=40, font=self._ui_font
        )
        self.item_list.grid(row=0, column=0, sticky="nsew")
        self.item_scroll = ttk.Scrollbar(item_wrap, orient="vertical", command=self.item_list.yview)
        self.item_scroll.grid(row=0, column=1, sticky="ns")
        self.item_list.configure(yscrollcommand=self.item_scroll.set)
        self.item_list.bind("<<ListboxSelect>>", self._on_item_select)
        self.item_list.bind("<Double-Button-1>", self._on_item_double_click)
        self.item_list.bind("<Delete>", self._delete_selected_detection)

        controls = ttk.Frame(left)
        controls.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        for col in range(4):
            controls.columnconfigure(col, weight=1)
        ttk.Checkbutton(
            controls, text="Boxes", variable=self.show_boxes, command=self._refresh_image
        ).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(
            controls, text="Labels", variable=self.show_labels, command=self._refresh_image
        ).grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Color regions",
            variable=self.show_color_regions,
            command=self._refresh_image,
        ).grid(row=0, column=2, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Region labels",
            variable=self.show_region_labels,
            command=self._refresh_image,
        ).grid(row=0, column=3, sticky="w")
        ttk.Label(controls, text="Arrows").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="Expand",
            variable=self.box_edit_mode,
            value="expand",
        ).grid(row=1, column=1, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="Shrink",
            variable=self.box_edit_mode,
            value="shrink",
        ).grid(row=1, column=2, sticky="w", pady=(6, 0))
        ttk.Button(controls, text="Prev", command=self._prev_image).grid(
            row=2, column=0, sticky="ew", pady=(6, 0)
        )
        ttk.Button(controls, text="Next", command=self._next_image).grid(
            row=2, column=1, sticky="ew", pady=(6, 0)
        )
        ttk.Button(controls, text="Zoom +", command=self._zoom_in).grid(
            row=2, column=2, sticky="ew", pady=(6, 0)
        )
        ttk.Button(controls, text="Zoom -", command=self._zoom_out).grid(
            row=2, column=3, sticky="ew", pady=(6, 0)
        )
        ttk.Button(
            controls,
            text="YOLO text regions (select_text)",
            command=self._run_select_text_regions,
        ).grid(row=3, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Label(controls, text="YOLO model").grid(row=4, column=0, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="yolo_ui",
            variable=self.yolo_model_var,
            value=YOLO_TRITON_MODEL_UI,
            command=self._on_yolo_model_change,
        ).grid(row=4, column=1, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="yolo_ui_small",
            variable=self.yolo_model_var,
            value=YOLO_TRITON_MODEL_UI_SMALL,
            command=self._on_yolo_model_change,
        ).grid(row=4, column=2, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(controls, text="YOLO confidence").grid(row=5, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(controls, textvariable=self.yolo_conf_var, width=10).grid(
            row=5, column=1, columnspan=3, sticky="ew", padx=(4, 0), pady=(6, 0)
        )
        ttk.Button(controls, text="Delete selected", command=self._delete_selected_detection).grid(
            row=6, column=0, columnspan=2, sticky="ew", pady=(6, 0)
        )
        ttk.Button(controls, text="Reset Zoom", command=self._reset_zoom).grid(
            row=6, column=2, columnspan=2, sticky="ew", pady=(6, 0)
        )
        ttk.Button(
            controls,
            text="Show recorded candidates",
            command=self._show_recorded_yolo_uia_layers,
        ).grid(row=7, column=0, columnspan=4, sticky="ew", pady=(6, 0))

        canvas_wrap = ttk.Frame(self.parent, padding=8)
        canvas_wrap.grid(row=0, column=1, sticky="nsew")
        canvas_wrap.rowconfigure(0, weight=1)
        canvas_wrap.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(canvas_wrap, bg="#1e1e1e", highlightthickness=0)
        self.v_scroll = ttk.Scrollbar(canvas_wrap, orient="vertical", command=self.canvas.yview)
        self.h_scroll = ttk.Scrollbar(canvas_wrap, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=self.v_scroll.set, xscrollcommand=self.h_scroll.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.v_scroll.grid(row=0, column=1, sticky="ns")
        self.h_scroll.grid(row=1, column=0, sticky="ew")
        self.canvas.bind("<ButtonPress-3>", self._on_rmb_press)
        self.canvas.bind("<B3-Motion>", self._on_rmb_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_rmb_release)
        self.canvas.bind("<ButtonPress-1>", self._on_lmb_press)
        self.canvas.bind("<B1-Motion>", self._on_lmb_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_lmb_release)
        self.canvas.bind("<Double-Button-1>", self._on_canvas_double_click)
        self.canvas.bind("<ButtonPress-2>", self._on_mmb_press)
        self.canvas.bind("<B2-Motion>", self._on_mmb_drag)
        self.canvas.bind("<MouseWheel>", self._on_canvas_mousewheel)
        self.canvas.bind("<Delete>", self._delete_selected_detection)

        status = ttk.Label(self.parent, textvariable=self.status_var, anchor="w")
        status.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 8))

        for key in ("<Up>", "<Down>", "<Left>", "<Right>"):
            self.canvas.bind(key, self._on_arrow_key)
            self.item_list.bind(key, self._on_arrow_key)
            self.image_list.bind(key, self._on_arrow_key)
        self._bind_shift_box_edit_toggle(self.canvas, self.item_list, self.image_list)
        self.parent.bind("<Configure>", lambda _e: self._refresh_image())

    def activate_hotkeys(self) -> None:
        if self._hotkeys_active:
            return
        for key in ("<Up>", "<Down>", "<Left>", "<Right>"):
            self.root.bind(key, self._on_arrow_key)
        self._bind_shift_box_edit_toggle(self.root)
        self.root.bind("<Control-plus>", self._on_zoom_in_hotkey)
        self.root.bind("<Control-equal>", self._on_zoom_in_hotkey)
        self.root.bind("<Control-minus>", self._on_zoom_out_hotkey)
        self.root.bind("<Control-0>", self._on_reset_zoom_hotkey)
        self._hotkeys_active = True

    def deactivate_hotkeys(self) -> None:
        if not self._hotkeys_active:
            return
        for key in (
            "<Up>",
            "<Down>",
            "<Left>",
            "<Right>",
            "<KeyPress-Shift_L>",
            "<KeyPress-Shift_R>",
            "<Control-plus>",
            "<Control-equal>",
            "<Control-minus>",
            "<Control-0>",
        ):
            self.root.unbind(key)
        self._hotkeys_active = False

    def _browse_folder(self) -> None:
        chosen = filedialog.askdirectory(
            initialdir=str(self.images_dir),
            title="Select test images folder",
        )
        if not chosen:
            return
        self.images_dir = Path(chosen)
        self.folder_var.set(str(self.images_dir))
        self._reload_image_list()

    def _reload_image_list(self) -> None:
        self.image_paths = _discover_folder_images(self.images_dir)
        self.image_list.delete(0, tk.END)
        for img in self.image_paths:
            self.image_list.insert(tk.END, img.name)
        if self.image_paths:
            self.image_list.select_set(0)
            self._on_image_select()
        else:
            self.current_image = None
            self.current_lines = []
            self.item_list.delete(0, tk.END)
            self.region_list.delete(0, tk.END)
            self.canvas.delete("all")
            self.status_var.set(f"No images in {self.images_dir}")

    def refresh_lists(self) -> None:
        """Re-scan the folder and refresh the image listbox, keeping selection when possible."""
        prev_image = self._current_image_path()
        prev_image_name = prev_image.name if prev_image is not None else None
        self.images_dir = Path(self.folder_var.get() or self.images_dir)
        self.image_paths = _discover_folder_images(self.images_dir)
        self.image_list.delete(0, tk.END)
        for img in self.image_paths:
            self.image_list.insert(tk.END, img.name)
        if not self.image_paths:
            self.current_image = None
            self.current_lines = []
            self.item_list.delete(0, tk.END)
            self.region_list.delete(0, tk.END)
            self.canvas.delete("all")
            self.status_var.set(f"No images in {self.images_dir}")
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

    def _refresh_spatial_segmentation(self) -> None:
        state = _build_yolo_spatial_segment_state(self.current_image, self.current_lines)
        self.segment_result = state.result
        self._spatial_rank_by_box = dict(state.spatial_ranks)
        if self.selected_region_id is not None and self.segment_result is not None:
            region_ids = {region.region_id for region in self.segment_result.regions}
            if self.selected_region_id not in region_ids:
                self.selected_region_id = None
        self._populate_region_list()

    def _populate_region_list(self) -> None:
        self.region_list.delete(0, tk.END)
        if self.segment_result is None:
            return
        for region in self.segment_result.regions:
            self.region_list.insert(tk.END, _format_color_region_row(region))
        if self.selected_region_id is not None:
            for idx, region in enumerate(self.segment_result.regions):
                if region.region_id == self.selected_region_id:
                    self.region_list.select_set(idx)
                    self.region_list.see(idx)
                    break

    def _spatial_segment_status_suffix(self) -> str:
        if self.segment_result is None:
            return ""
        before = self.segment_result.regions_before_yolo_filter
        kept = len(self.segment_result.regions)
        return f" | color regions: {kept} kept ({before} before YOLO filter)"

    def _on_region_select(self, _event: object | None = None) -> None:
        selected = self.region_list.curselection()
        if not selected or self.segment_result is None:
            self.selected_region_id = None
            self._refresh_image()
            return
        idx = selected[0]
        if idx < 0 or idx >= len(self.segment_result.regions):
            self.selected_region_id = None
            self._refresh_image()
            return
        region = self.segment_result.regions[idx]
        self.selected_region_id = region.region_id
        self._refresh_image()
        x0, y0, x1, y1 = region.bbox
        r, g, b = region.mean_color
        self.status_var.set(
            f"Region #{region.region_id + 1}: ({x0},{y0})-({x1},{y1}), "
            f"area={region.area}px, rgb=({r},{g},{b})"
        )

    def _selected_image_index(self) -> int | None:
        selected = self.image_list.curselection()
        if not selected:
            return None
        return selected[0]

    def _current_image_path(self) -> Path | None:
        idx = self._selected_image_index()
        if idx is None or idx >= len(self.image_paths):
            return None
        return self.image_paths[idx]

    def _on_image_select(self, _event: object | None = None) -> None:
        image_path = self._current_image_path()
        if image_path is None:
            return
        self.current_image = Image.open(image_path).convert("RGB")
        self._view_zoom = 1.0
        json_path = image_path.with_suffix(".json")
        lines, status = load_ocr_lines(json_path)
        self.current_lines = _dedupe_ocr_lines(lines)
        self.selected_line_idx = None
        self.selected_region_id = None
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        self.status_var.set(f"{image_path.name} — {status}{self._spatial_segment_status_suffix()}")
        self._refresh_image()

    def _populate_item_list(self) -> None:
        self.item_list.delete(0, tk.END)
        for row in _yolo_detection_list_rows(
            self.current_lines,
            segment_result=self.segment_result,
            spatial_ranks=self._spatial_rank_by_box,
        ):
            self.item_list.insert(tk.END, row)

    def _on_item_select(self, _event: object | None = None) -> None:
        selected = self.item_list.curselection()
        if not selected:
            self.selected_line_idx = None
            self.selected_region_id = None
            self._refresh_image()
            return
        self.selected_line_idx = selected[0]
        if (
            self.selected_line_idx is not None
            and self.segment_result is not None
            and 0 <= self.selected_line_idx < len(self.current_lines)
        ):
            line = self.current_lines[self.selected_line_idx]
            self.selected_region_id = region_id_for_box(
                self.segment_result.label_map,
                tuple(int(v) for v in line.box),
            )
            if self.selected_region_id is not None:
                for idx, region in enumerate(self.segment_result.regions):
                    if region.region_id == self.selected_region_id:
                        self.region_list.select_clear(0, tk.END)
                        self.region_list.select_set(idx)
                        self.region_list.see(idx)
                        break
        else:
            self.selected_region_id = None
        self._refresh_image()

    def _delete_selected_detection(self, _event: object | None = None) -> str:
        idx = self.selected_line_idx
        if idx is None or idx < 0 or idx >= len(self.current_lines):
            self.status_var.set("Select a detection to delete")
            return "break"

        deleted = self.current_lines.pop(idx)
        self.selected_line_idx = None
        self.selected_region_id = None
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        if self.current_lines:
            next_idx = min(idx, len(self.current_lines) - 1)
            self.item_list.select_set(next_idx)
            self.item_list.see(next_idx)
            self.selected_line_idx = next_idx
        self._refresh_image()
        deleted_row = _agent_format_detection_rows([deleted])
        detail = deleted_row[0] if deleted_row else _display_label_for_line(deleted)
        self.status_var.set(f"Deleted detection: {detail}")
        return "break"

    def _on_item_double_click(self, _event: object | None = None) -> None:
        selected = self.item_list.curselection()
        if not selected:
            return
        idx = selected[0]
        if idx < 0 or idx >= len(self.current_lines):
            return
        self.selected_line_idx = idx
        self._refresh_image()
        self._open_item_edit_popup(idx)

    def _open_item_edit_popup(self, idx: int) -> None:
        line = self.current_lines[idx]
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Edit OCR Item #{idx + 1}")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.columnconfigure(1, weight=1)
        dialog_pad = 12

        ttk.Label(dialog, text="Corrected text").grid(
            row=0, column=0, sticky="w", padx=dialog_pad, pady=(dialog_pad, 8)
        )
        text_var = tk.StringVar(value=line.text)
        text_entry = ttk.Entry(dialog, textvariable=text_var, width=64)
        text_entry.grid(row=0, column=1, columnspan=2, sticky="ew", padx=dialog_pad, pady=(dialog_pad, 8))

        ttk.Label(dialog, text="Export folder").grid(
            row=1, column=0, sticky="w", padx=dialog_pad, pady=(0, 8)
        )
        dest_var = tk.StringVar(value=str(_export_dest_for_text(line.text)))
        dest_entry = ttk.Entry(dialog, textvariable=dest_var, width=64)
        dest_entry.grid(row=1, column=1, sticky="ew", padx=dialog_pad, pady=(0, 8))

        def _browse_folder() -> None:
            chosen = filedialog.askdirectory(initialdir=dest_var.get() or str(OCR_EXPORT_DEFAULT_DIR))
            if chosen:
                dest_var.set(chosen)

        ttk.Button(dialog, text="Browse...", command=_browse_folder).grid(
            row=1, column=2, sticky="ew", padx=(0, dialog_pad), pady=(0, 8)
        )

        button_bar = ttk.Frame(dialog)
        button_bar.grid(row=2, column=0, columnspan=3, sticky="ew", padx=dialog_pad, pady=(4, dialog_pad))
        button_bar.columnconfigure(0, weight=1)
        button_bar.columnconfigure(1, weight=1)
        button_bar.columnconfigure(2, weight=1)
        button_bar.columnconfigure(3, weight=1)

        def _save_text() -> None:
            new_text = text_var.get().strip()
            self.current_lines[idx] = OcrLine(box=line.box, text=new_text)
            self._populate_item_list()
            self.item_list.select_clear(0, tk.END)
            self.item_list.select_set(idx)
            self.item_list.see(idx)
            self.selected_line_idx = idx
            self._refresh_image()
            dest_var.set(str(_export_dest_for_text(new_text)))
            self.status_var.set(f"Updated OCR text for item #{idx + 1}")

        def _export_current() -> None:
            _save_text()
            corrected = text_var.get().strip()
            if _is_pua_icon_identity_text(corrected):
                dest_dir = OCR_EXPORT_ICONS_DIR
            else:
                dest_dir = Path(dest_var.get().strip())
            try:
                n = self._export_line_variants(idx, corrected, dest_dir)
            except Exception as exc:
                self.status_var.set(f"Export failed: {type(exc).__name__}: {exc}")
                return
            kind = "image + label" if n > 1 else "image"
            self.status_var.set(f"Exported {kind} for item #{idx + 1} → {dest_dir}")

        def _export_to_validate() -> None:
            _save_text()
            try:
                n = self._export_line_variants(idx, text_var.get().strip(), OCR_VALIDATE_DIR)
            except Exception as exc:
                self.status_var.set(f"Export to validate failed: {type(exc).__name__}: {exc}")
                return
            kind = "image + label" if n > 1 else "image"
            self.status_var.set(f"Exported {kind} to validate for item #{idx + 1}")

        ttk.Button(button_bar, text="Save Text", command=_save_text).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(button_bar, text="Export", command=_export_current).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(button_bar, text="Export Validate", command=_export_to_validate).grid(
            row=0, column=2, sticky="ew", padx=4
        )
        ttk.Button(button_bar, text="Close", command=dialog.destroy).grid(row=0, column=3, sticky="ew", padx=(4, 0))

        text_entry.focus_set()
        text_entry.selection_range(0, tk.END)
        dialog.bind("<Return>", lambda _event: _save_text())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())

    def _export_line_variants(self, idx: int, corrected_text: str, dest_dir: Path) -> int:
        if self.current_image is None:
            raise ValueError("no image loaded")
        if idx < 0 or idx >= len(self.current_lines):
            raise ValueError("invalid OCR item index")
        if not corrected_text:
            raise ValueError("corrected text is empty")
        dest_dir.mkdir(parents=True, exist_ok=True)
        src = self._current_image_path()
        base_name = src.stem if src is not None else "image"
        img_w, img_h = self.current_image.size
        x, y, w, h = self.current_lines[idx].box
        if w <= 0 or h <= 0:
            raise ValueError("invalid OCR item box dimensions")
        crop_l = max(0, x)
        crop_t = max(0, y)
        crop_r = min(img_w, x + w)
        crop_b = min(img_h, y + h)
        if crop_r <= crop_l or crop_b <= crop_t:
            raise ValueError("OCR box is outside image bounds")

        crop = self.current_image.crop((crop_l, crop_t, crop_r, crop_b))
        stem = f"{base_name}_item{idx + 1:03d}"
        out_img = dest_dir / f"{stem}.png"
        crop.save(out_img)
        if _is_pua_icon_identity_text(corrected_text):
            return 1
        out_txt = dest_dir / f"{stem}.txt"
        out_txt.write_text(corrected_text, encoding="utf-8")
        return 2

    def _set_lines(self, lines: list[OcrLine], status: str) -> None:
        self.current_lines = _dedupe_ocr_lines(lines)
        self.selected_line_idx = None
        self.selected_region_id = None
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        self._refresh_image()
        self.status_var.set(f"{status}{self._spatial_segment_status_suffix()}")

    def _on_yolo_model_change(self) -> None:
        model_name = _apply_yolo_triton_model(self.yolo_model_var.get())
        self.status_var.set(
            f"YOLO model: {model_name} — re-run YOLO text regions to apply"
        )

    def _show_recorded_yolo_uia_layers(self) -> None:
        src = self._current_image_path()
        if src is None or not src.is_file():
            self.status_var.set("No image selected for recorded candidates")
            return
        json_path = _sidecar_json_path(src, None)
        lines, status = load_recorded_yolo_uia_lines(json_path)
        if not lines:
            self.status_var.set(status)
            return
        self.show_boxes.set(True)
        self._set_lines(lines, status)

    def _run_select_text_regions(self) -> None:
        src = self._current_image_path()
        if src is None or not src.is_file():
            self.status_var.set("No image selected")
            return
        conf, err = _parse_conf_0_to_1(self.yolo_conf_var.get())
        if conf is None:
            self.status_var.set(f"Invalid confidence: {err}")
            return
        model_name = _apply_yolo_triton_model(self.yolo_model_var.get())
        self.status_var.set(
            f"Running YOLO text regions (select_text, {model_name}, conf={conf:g})…"
        )
        self.root.update_idletasks()
        t0 = time.perf_counter()
        try:
            regions = ocr_regions_from_image_path(str(src), yolo_conf_threshold=conf)
        except Exception as exc:
            self.status_var.set(f"YOLO text regions failed: {type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lines = _regions_to_ocr_lines(regions)
        try:
            out_path = _save_test_image_ocr_json(
                src,
                lines,
                yolo_elapsed_ms=elapsed_ms,
                ocr_elapsed_ms=None,
                source="select_text_regions",
            )
            save_note = f", saved {out_path.name}"
        except Exception as exc:
            save_note = f", save failed: {exc}"
        self._set_lines(
            lines,
            f"YOLO text regions [{model_name}]: {len(lines)} regions "
            f"in {elapsed_ms:.0f} ms{save_note}",
        )

    def _refresh_image(self) -> None:
        if self.current_image is None:
            return
        base_image = self.current_image
        if self.show_color_regions.get() and self.segment_result is not None:
            base_image = _draw_color_segment_overlays(
                self.current_image,
                self.segment_result,
                show_quantized=False,
                show_boxes=True,
                show_labels=self.show_region_labels.get(),
                selected_region_id=self.selected_region_id,
            )
        rendered = _draw_overlays(
            base_image,
            self.current_lines,
            show_boxes=self.show_boxes.get(),
            show_labels=self.show_labels.get(),
            selected_idx=self.selected_line_idx,
            overlay_font=self._overlay_font,
        )
        canvas_w = max(100, self.canvas.winfo_width())
        canvas_h = max(100, self.canvas.winfo_height())
        img_w, img_h = rendered.size
        fit = min(canvas_w / img_w, canvas_h / img_h, 1.0)
        scale = max(1e-6, fit * self._view_zoom)
        self._render_scale = scale
        new_size = (max(1, int(img_w * scale)), max(1, int(img_h * scale)))
        if new_size != (img_w, img_h):
            rendered = rendered.resize(new_size, Image.Resampling.LANCZOS)
        self.current_display = ImageTk.PhotoImage(rendered)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.current_display, anchor="nw")
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _prev_image(self) -> None:
        idx = self._selected_image_index()
        if idx is None:
            return
        nxt = max(0, idx - 1)
        self.image_list.select_clear(0, tk.END)
        self.image_list.select_set(nxt)
        self.image_list.see(nxt)
        self._on_image_select()

    def _next_image(self) -> None:
        idx = self._selected_image_index()
        if idx is None:
            return
        nxt = min(len(self.image_paths) - 1, idx + 1)
        self.image_list.select_clear(0, tk.END)
        self.image_list.select_set(nxt)
        self.image_list.see(nxt)
        self._on_image_select()

    def _arrow_direction(self, keysym: str) -> str | None:
        return {"Up": "up", "Down": "down", "Left": "left", "Right": "right"}.get(keysym)

    def _bind_shift_box_edit_toggle(self, *widgets: tk.Misc) -> None:
        for widget in widgets:
            for key in ("<KeyPress-Shift_L>", "<KeyPress-Shift_R>"):
                widget.bind(key, self._on_shift_toggle_box_mode)

    def _on_shift_toggle_box_mode(self, _event: tk.Event) -> str:
        toggle_box_edit_mode(self.box_edit_mode, self.status_var)
        return "break"

    def _adjust_selected_box(self, direction: str, *, step: int) -> bool:
        idx = self.selected_line_idx
        if idx is None or self.current_image is None or idx < 0 or idx >= len(self.current_lines):
            return False
        img_w, img_h = self.current_image.size
        line = self.current_lines[idx]
        expand = self.box_edit_mode.get() == "expand"
        new_box = _adjust_box_edge(
            line.box,
            direction,
            expand=expand,
            step=step,
            img_w=img_w,
            img_h=img_h,
        )
        if new_box == line.box:
            return False
        self.current_lines[idx] = OcrLine(box=new_box, text=line.text)
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        self._refresh_image()
        mode = "Expand" if expand else "Shrink"
        x, y, w, h = new_box
        self.status_var.set(f"{mode} box #{idx + 1}: ({x},{y}) {w}×{h}")
        return True

    def _on_arrow_key(self, event: tk.Event) -> str | None:
        direction = self._arrow_direction(event.keysym)
        if direction is None:
            return None
        if self.selected_line_idx is not None:
            step = BOX_EDIT_STEP_SHIFT if (event.state & 0x0001) else BOX_EDIT_STEP
            if self._adjust_selected_box(direction, step=step):
                return "break"
            return "break"
        if event.keysym == "Left":
            self._prev_image()
            return "break"
        if event.keysym == "Right":
            self._next_image()
            return "break"
        return None

    def _on_lmb_release(self, event: tk.Event[tk.Canvas]) -> None:
        if self._lmb_press_xy is None:
            return
        try:
            if not self._lmb_panning:
                self._select_ocr_at_canvas_event(event)
        finally:
            self._lmb_press_xy = None
            self._lmb_panning = False

    def _ocr_hit_index_at_canvas(self, event: tk.Event[tk.Canvas]) -> int | None:
        if self.current_image is None or not self.current_lines:
            return None
        canvas_x = self.canvas.canvasx(int(event.x))
        canvas_y = self.canvas.canvasy(int(event.y))
        img_x = int(canvas_x / max(self._render_scale, 1e-6))
        img_y = int(canvas_y / max(self._render_scale, 1e-6))
        return _smallest_box_hit_index(self.current_lines, img_x, img_y)

    def _on_canvas_double_click(self, event: tk.Event[tk.Canvas]) -> None:
        idx = self._ocr_hit_index_at_canvas(event)
        if idx is None:
            return
        self.selected_line_idx = idx
        self.item_list.select_clear(0, tk.END)
        self.item_list.select_set(idx)
        self.item_list.see(idx)
        self._refresh_image()
        self._open_item_edit_popup(idx)

    def _select_ocr_at_canvas_event(self, event: tk.Event[tk.Canvas]) -> None:
        selected_idx = self._ocr_hit_index_at_canvas(event)
        self.item_list.select_clear(0, tk.END)
        if selected_idx is None:
            self.selected_line_idx = None
            self._refresh_image()
            return
        self.canvas.focus_set()
        self.selected_line_idx = selected_idx
        self.item_list.select_set(selected_idx)
        self.item_list.see(selected_idx)
        self._refresh_image()
