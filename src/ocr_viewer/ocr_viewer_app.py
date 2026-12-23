"""Runs/recordings OCR and YOLO viewer."""

from __future__ import annotations

import shutil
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
from cua_mcp.input_box_rectangles import (
    detect_horizontal_rectangles,
)
from cua_mcp.vision_backend import triton_yolo_model_name
from cua_mcp.yolo_onnx import (
    DEFAULT_CONF_YOLOV26_END2END,
)
from src.ocr_viewer.config import (
    YOLO_TRITON_MODEL_UI,
    YOLO_TRITON_MODEL_UI_SMALL,
    _normalize_yolo_triton_model,
    _apply_yolo_triton_model,
    YOLO_UNDONE_IMAGES,
    OCR_EXPORT_DEFAULT_DIR,
    OCR_EXPORT_ICONS_DIR,
    UI_EXPORT_DEFAULT_DIR,
    OCR_VALIDATE_DIR,
    BOX_EDIT_STEP,
    BOX_EDIT_STEP_SHIFT,
)
from src.ocr_viewer.lines import (
    OcrLine,
    _is_ui_object_line,
    _display_label_for_line,
    _agent_format_detection_rows,
    _split_debug_original_lines,
    _dedupe_ocr_lines,
    _is_pua_icon_identity_text,
    _export_dest_for_icon_identity,
    _undo_export_files,
    _yolo_class_key,
)
from src.ocr_viewer.spatial import (
    _format_color_region_row,
    _build_yolo_spatial_segment_state,
    _yolo_detection_list_rows,
)
from src.ocr_viewer.loading import (
    _parse_conf_0_to_1,
    load_recorded_yolo_uia_lines,
    YoloLinesCache,
    resolve_image_lines,
    _discover_runs,
    _yolo_ocr_paired_images,
)
from src.ocr_viewer.drawing import (
    _draw_color_segment_overlays,
    _draw_overlays,
)
from src.ocr_viewer.params import (
    _load_line_segment_params,
)
from src.ocr_viewer.ui_helpers import (
    toggle_box_edit_mode,
    _smallest_box_hit_index,
    _adjust_box_edge,
)


class OcrViewerApp(CanvasZoomMixin):
    _MIN_ZOOM = 0.125
    _MAX_ZOOM = 32.0
    _ZOOM_STEP = 1.15
    _PAN_CLICK_THRESHOLD_SQ = 4 * 4  # pixels²; drag beyond this pans instead of selecting
    # Right-drag: each horizontal pixel nudges zoom by this power (right = in, left = out).
    _RMB_ZOOM_PER_PIXEL = 1.0012

    def __init__(
        self,
        parent: tk.Misc,
        runs_root: Path,
        *,
        manage_window: bool = True,
        bind_global_hotkeys: bool = True,
        session_list_label: str = "Runs",
    ):
        self.parent = parent
        self.root = parent.winfo_toplevel()
        self.runs_root = runs_root
        self._session_list_label = session_list_label
        self._manage_window = manage_window
        self._bind_global_hotkeys = bind_global_hotkeys
        self._hotkeys_active = False
        self.run_dirs = _discover_runs(runs_root)
        self.current_run_images: list[Path] = []
        self.current_display: ImageTk.PhotoImage | None = None
        self.current_image: Image.Image | None = None
        self.current_lines: list[OcrLine] = []
        self.selected_line_idx: int | None = None

        self.show_boxes = tk.BooleanVar(value=True)
        self.show_original_scrollbar = tk.BooleanVar(value=False)
        self.show_original_input = tk.BooleanVar(value=False)
        self.show_rectangles = tk.BooleanVar(value=False)
        self.show_color_regions = tk.BooleanVar(value=True)
        self.show_region_labels = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Ready")
        _dcf = DEFAULT_CONF_YOLOV26_END2END
        self.yolo_conf_var = tk.StringVar(value=f"{_dcf:g}")
        self.yolo_model_var = tk.StringVar(
            value=_normalize_yolo_triton_model(triton_yolo_model_name())
        )
        self.box_edit_mode = tk.StringVar(value="expand")

        self._view_zoom = 1.0
        self._rmb_last_x: int | None = None
        self._render_scale = 1.0
        self._lmb_press_xy: tuple[int, int] | None = None
        self._lmb_panning = False
        self._yolo_lines_cache: YoloLinesCache = {}
        self._original_scrollbar_lines: list[OcrLine] = []
        self._original_input_lines: list[OcrLine] = []
        self.input_box_rectangles: list[tuple[int, int, int, int]] = []
        self.segment_result: ColorSegmentResult | None = None
        self.selected_region_id: int | None = None
        self._spatial_rank_by_box: dict[tuple[int, int, int, int], int] = {}

        _apply_yolo_triton_model(self.yolo_model_var.get())
        self._build_ui()
        self._populate_runs()
        if bind_global_hotkeys:
            self.activate_hotkeys()

    def _set_current_lines(self, lines: list[OcrLine]) -> None:
        deduped = _dedupe_ocr_lines(lines)
        self.current_lines, self._original_scrollbar_lines, self._original_input_lines = (
            _split_debug_original_lines(deduped)
        )

    def _all_display_lines(self) -> list[OcrLine]:
        lines = list(self.current_lines)
        if self.show_original_scrollbar.get() and self._original_scrollbar_lines:
            lines.extend(self._original_scrollbar_lines)
        if self.show_original_input.get() and self._original_input_lines:
            lines.extend(self._original_input_lines)
        return lines

    def _on_toggle_debug_originals(self) -> None:
        display_len = len(self._all_display_lines())
        if self.selected_line_idx is not None and self.selected_line_idx >= display_len:
            self.selected_line_idx = None
            self.item_list.select_clear(0, tk.END)
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        if self.selected_line_idx is not None:
            self.item_list.select_set(self.selected_line_idx)
            self.item_list.see(self.selected_line_idx)
        self._refresh_image()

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

    def _horizontal_scrollbar_boxes_from_lines(self) -> list[tuple[int, int, int, int]]:
        from cua_mcp.scrollbar_arrows import scrollbar_orientation

        boxes: list[tuple[int, int, int, int]] = []
        for line in self.current_lines:
            if _yolo_class_key(line) != "scrollbar":
                continue
            if scrollbar_orientation(line.box) != "horizontal":
                continue
            boxes.append(line.box)
        return boxes

    def _detect_input_box_rectangles(self) -> None:
        self.input_box_rectangles = []
        if self.current_image is None:
            return
        try:
            result = detect_horizontal_rectangles(
                self.current_image,
                _load_line_segment_params(),
                horizontal_scrollbar_boxes=self._horizontal_scrollbar_boxes_from_lines(),
            )
            self.input_box_rectangles = result.rectangles
        except Exception:
            self.input_box_rectangles = []

    def _input_box_rectangle_overlay(self) -> list[tuple[int, int, int, int]] | None:
        if not self.show_rectangles.get() or not self.input_box_rectangles:
            return None
        return self.input_box_rectangles

    def _line_at_display_index(self, idx: int) -> OcrLine | None:
        lines = self._all_display_lines()
        if idx < 0 or idx >= len(lines):
            return None
        return lines[idx]

    def _is_ocr_line_index(self, idx: int) -> bool:
        return 0 <= idx < len(self.current_lines)

    def _build_ui(self) -> None:
        if self._manage_window and isinstance(self.parent, tk.Tk):
            self.parent.title("OCR Overlay Viewer")
            self.parent.geometry("1280x840")
        self.parent.columnconfigure(1, weight=1)
        self.parent.rowconfigure(0, weight=1)

        left = ttk.Frame(self.parent, padding=8)
        left.grid(row=0, column=0, sticky="ns")
        left.columnconfigure(0, weight=1)
        left.columnconfigure(1, weight=1)

        ttk.Label(left, text=self._session_list_label).grid(row=0, column=0, sticky="w")
        ttk.Label(left, text="YOLO Images").grid(row=0, column=1, sticky="w", padx=(8, 0))
        left.rowconfigure(1, weight=1)
        run_wrap = ttk.Frame(left)
        run_wrap.grid(row=1, column=0, sticky="nsew")
        run_wrap.columnconfigure(0, weight=1)
        run_wrap.rowconfigure(0, weight=1)
        self.run_list = tk.Listbox(run_wrap, exportselection=False, height=10, width=24)
        self.run_list.grid(row=0, column=0, sticky="nsew")
        self.run_scroll = ttk.Scrollbar(run_wrap, orient="vertical", command=self.run_list.yview)
        self.run_scroll.grid(row=0, column=1, sticky="ns")
        self.run_list.configure(yscrollcommand=self.run_scroll.set)
        self.run_list.bind("<<ListboxSelect>>", self._on_run_select)

        image_wrap = ttk.Frame(left)
        image_wrap.grid(row=1, column=1, sticky="nsew", padx=(8, 0))
        image_wrap.columnconfigure(0, weight=1)
        image_wrap.rowconfigure(0, weight=1)
        self.image_list = tk.Listbox(image_wrap, exportselection=False, height=10, width=24)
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
        self.region_list = tk.Listbox(region_wrap, exportselection=False, height=5, width=72)
        self.region_list.grid(row=0, column=0, sticky="ew")
        self.region_scroll = ttk.Scrollbar(
            region_wrap, orient="vertical", command=self.region_list.yview
        )
        self.region_scroll.grid(row=0, column=1, sticky="ns")
        self.region_list.configure(yscrollcommand=self.region_scroll.set)
        self.region_list.bind("<<ListboxSelect>>", self._on_region_select)

        ttk.Label(left, text="YOLO Detections (rank vs #1)").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        item_wrap = ttk.Frame(left)
        item_wrap.grid(row=5, column=0, columnspan=2, sticky="nsew")
        left.rowconfigure(5, weight=1)
        item_wrap.columnconfigure(0, weight=1)
        item_wrap.rowconfigure(0, weight=1)
        self.item_list = tk.Listbox(item_wrap, exportselection=False, height=10, width=72)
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
        ttk.Checkbutton(controls, text="Boxes", variable=self.show_boxes, command=self._refresh_image).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Color regions",
            variable=self.show_color_regions,
            command=self._refresh_image,
        ).grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Region labels",
            variable=self.show_region_labels,
            command=self._refresh_image,
        ).grid(row=0, column=2, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Original scrollbar",
            variable=self.show_original_scrollbar,
            command=self._on_toggle_debug_originals,
        ).grid(row=0, column=3, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Rectangles",
            variable=self.show_rectangles,
            command=self._refresh_image,
        ).grid(row=1, column=0, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Original input",
            variable=self.show_original_input,
            command=self._on_toggle_debug_originals,
        ).grid(row=1, column=1, sticky="w")
        ttk.Label(controls, text="Arrows").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="Expand",
            variable=self.box_edit_mode,
            value="expand",
        ).grid(row=2, column=1, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="Shrink",
            variable=self.box_edit_mode,
            value="shrink",
        ).grid(row=2, column=2, sticky="w", pady=(6, 0))
        ttk.Button(controls, text="Prev", command=self._prev_image).grid(row=3, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(controls, text="Next", command=self._next_image).grid(row=3, column=1, sticky="ew", pady=(6, 0))
        ttk.Button(controls, text="Zoom +", command=self._zoom_in).grid(row=3, column=2, sticky="ew", pady=(6, 0))
        ttk.Button(controls, text="Zoom -", command=self._zoom_out).grid(row=3, column=3, sticky="ew", pady=(6, 0))
        ttk.Button(controls, text="Reload YOLO detections", command=self._run_select_text_current_image).grid(
            row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0)
        )
        ttk.Button(controls, text="Copy to undone/images", command=self._copy_current_image_to_undone).grid(
            row=4, column=2, columnspan=2, sticky="ew", pady=(6, 0)
        )
        ttk.Button(
            controls,
            text="Copy all run images to undone/images",
            command=self._copy_all_run_images_to_undone,
        ).grid(row=5, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Label(controls, text="YOLO model").grid(row=6, column=0, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="yolo_ui",
            variable=self.yolo_model_var,
            value=YOLO_TRITON_MODEL_UI,
            command=self._on_yolo_model_change,
        ).grid(row=6, column=1, sticky="w", pady=(6, 0))
        ttk.Radiobutton(
            controls,
            text="yolo_ui_small",
            variable=self.yolo_model_var,
            value=YOLO_TRITON_MODEL_UI_SMALL,
            command=self._on_yolo_model_change,
        ).grid(row=6, column=2, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(controls, text="YOLO confidence").grid(row=7, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(controls, textvariable=self.yolo_conf_var, width=10).grid(
            row=7, column=1, columnspan=3, sticky="ew", padx=(4, 0), pady=(6, 0)
        )
        ttk.Button(controls, text="Delete selected", command=self._delete_selected_detection).grid(
            row=8, column=0, columnspan=2, sticky="ew", pady=(6, 0)
        )
        ttk.Button(controls, text="Reset Zoom", command=self._reset_zoom).grid(
            row=8, column=2, columnspan=2, sticky="ew", pady=(6, 0)
        )
        ttk.Button(
            controls,
            text="Show recorded candidates",
            command=self._show_recorded_yolo_uia_layers,
        ).grid(row=9, column=0, columnspan=4, sticky="ew", pady=(6, 0))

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
            self.run_list.bind(key, self._on_arrow_key)
        self._bind_shift_box_edit_toggle(self.canvas, self.item_list, self.image_list, self.run_list)
        self.parent.bind("<Configure>", lambda _event: self._refresh_image())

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

    def _populate_runs(self) -> None:
        self.run_list.delete(0, tk.END)
        for run in self.run_dirs:
            self.run_list.insert(tk.END, run.name)
        if self.run_dirs:
            self.run_list.select_set(0)
            self._on_run_select()
        else:
            label = self._session_list_label.lower()
            self.status_var.set(f"No {label} found at {self.runs_root}")

    def refresh_lists(self) -> None:
        """Re-scan runs root and refresh run + image listboxes, keeping selection when possible."""
        prev_run = self._selected_run()
        prev_run_name = prev_run.name if prev_run is not None else None
        prev_image = self._current_image_path()
        prev_image_name = prev_image.name if prev_image is not None else None

        self.run_dirs = _discover_runs(self.runs_root)
        self.run_list.delete(0, tk.END)
        for run in self.run_dirs:
            self.run_list.insert(tk.END, run.name)
        if not self.run_dirs:
            self.current_run_images = []
            self.image_list.delete(0, tk.END)
            self.current_image = None
            self._set_current_lines([])
            self.segment_result = None
            self.selected_region_id = None
            self._spatial_rank_by_box = {}
            self.item_list.delete(0, tk.END)
            self.region_list.delete(0, tk.END)
            self.canvas.delete("all")
            label = self._session_list_label.lower()
            self.status_var.set(f"No {label} found at {self.runs_root}")
            return

        run_idx = 0
        if prev_run_name is not None:
            for idx, run in enumerate(self.run_dirs):
                if run.name == prev_run_name:
                    run_idx = idx
                    break
        self.run_list.select_clear(0, tk.END)
        self.run_list.select_set(run_idx)
        self.run_list.see(run_idx)
        self._on_run_select()

        if prev_image_name is None:
            return
        for idx, img in enumerate(self.current_run_images):
            if img.name == prev_image_name:
                self._select_image_index(idx)
                self._on_image_select()
                break

    def _selected_run(self) -> Path | None:
        selected = self.run_list.curselection()
        if not selected:
            return None
        return self.run_dirs[selected[0]]

    def _on_run_select(self, _event: object | None = None) -> None:
        run = self._selected_run()
        self.current_run_images = _yolo_ocr_paired_images(run) if run is not None else []
        self.selected_line_idx = None
        self._yolo_lines_cache.clear()
        self.image_list.delete(0, tk.END)
        for img in self.current_run_images:
            self.image_list.insert(tk.END, img.name)
        if self.current_run_images:
            self._select_image_index(0)
        else:
            self.current_image = None
            self._set_current_lines([])
            self.segment_result = None
            self.selected_region_id = None
            self._spatial_rank_by_box = {}
            self.item_list.delete(0, tk.END)
            self.region_list.delete(0, tk.END)
            self.canvas.delete("all")
            self.status_var.set(
                f"No images found for {run.name if run else '-'}"
            )

    def _selected_image_index(self) -> int | None:
        selected = self.image_list.curselection()
        if not selected:
            return None
        return selected[0]

    def _current_image_path(self) -> Path | None:
        idx = self._selected_image_index()
        if idx is None or idx >= len(self.current_run_images):
            return None
        return self.current_run_images[idx]

    def _select_image_index(self, idx: int) -> None:
        self.image_list.select_clear(0, tk.END)
        self.image_list.select_set(idx)
        self.image_list.see(idx)

    def _on_image_select(self, _event: object | None = None) -> None:
        image_path = self._current_image_path()
        run = self._selected_run()
        if image_path is None or run is None:
            return
        self.current_image = Image.open(image_path).convert("RGB")
        self._view_zoom = 1.0
        conf, err = _parse_conf_0_to_1(self.yolo_conf_var.get())
        if conf is None:
            self._set_current_lines([])
            status = f"Invalid confidence: {err}"
        else:
            lines, status = resolve_image_lines(
                image_path,
                yolo_conf_threshold=conf,
                allow_yolo=False,
                yolo_cache=self._yolo_lines_cache,
                run_dir=run,
                yolo_model=self.yolo_model_var.get(),
            )
            self._set_current_lines(lines)
        self.selected_line_idx = None
        self.selected_region_id = None
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        self._detect_input_box_rectangles()
        self.status_var.set(f"{image_path.name} - {status}{self._spatial_segment_status_suffix()}")
        self._refresh_image()

    def _on_rmb_press(self, event: tk.Event[tk.Canvas]) -> None:
        if self.current_image is None:
            self._rmb_last_x = None
            return
        self._rmb_last_x = int(event.x)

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
        lines = self._all_display_lines()
        if self.current_image is None or not lines:
            return None
        canvas_x = self.canvas.canvasx(int(event.x))
        canvas_y = self.canvas.canvasy(int(event.y))
        img_x = int(canvas_x / max(self._render_scale, 1e-6))
        img_y = int(canvas_y / max(self._render_scale, 1e-6))
        return _smallest_box_hit_index(lines, img_x, img_y)

    def _on_canvas_double_click(self, event: tk.Event[tk.Canvas]) -> None:
        idx = self._ocr_hit_index_at_canvas(event)
        if idx is None:
            return
        self.selected_line_idx = idx
        self.item_list.select_clear(0, tk.END)
        self.item_list.select_set(idx)
        self.item_list.see(idx)
        self._refresh_image()
        if self._is_ocr_line_index(idx):
            self._open_item_edit_popup(idx)
            return
        line = self._line_at_display_index(idx)
        if line is not None and _is_ui_object_line(line):
            self._open_ui_object_export_popup(idx)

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
        if idx is None or self.current_image is None or not self._is_ocr_line_index(idx):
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
        self.current_lines[idx] = OcrLine(
            box=new_box,
            text=line.text,
            line_type=line.line_type,
            class_name=line.class_name,
            class_id=line.class_id,
            chinese_ids=line.chinese_ids,
        )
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

    def _populate_item_list(self) -> None:
        self.item_list.delete(0, tk.END)
        for row in _yolo_detection_list_rows(
            self._all_display_lines(),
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
        line = self._line_at_display_index(self.selected_line_idx)
        if line is not None and self.segment_result is not None:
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
        display_lines = self._all_display_lines()
        if idx is None or idx < 0 or idx >= len(display_lines):
            self.status_var.set("Select a detection to delete")
            return "break"

        if idx < len(self.current_lines):
            deleted = self.current_lines.pop(idx)
        elif self.show_original_scrollbar.get() and idx < len(self.current_lines) + len(
            self._original_scrollbar_lines
        ):
            deleted = self._original_scrollbar_lines.pop(idx - len(self.current_lines))
        else:
            scrollbar_count = (
                len(self._original_scrollbar_lines) if self.show_original_scrollbar.get() else 0
            )
            deleted = self._original_input_lines.pop(
                idx - len(self.current_lines) - scrollbar_count
            )

        self.selected_line_idx = None
        self.selected_region_id = None
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        remaining = self._all_display_lines()
        if remaining:
            next_idx = min(idx, len(remaining) - 1)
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
        if self._line_at_display_index(idx) is None:
            return
        self.selected_line_idx = idx
        self._refresh_image()
        line = self._line_at_display_index(idx)
        if line is not None and _is_ui_object_line(line):
            self._open_ui_object_export_popup(idx)
        elif self._is_ocr_line_index(idx):
            self._open_item_edit_popup(idx)

    def _open_item_edit_popup(self, display_idx: int) -> None:
        if not self._is_ocr_line_index(display_idx):
            return
        line = self.current_lines[display_idx]
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Edit OCR Item #{display_idx + 1}")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.columnconfigure(1, weight=1)

        ttk.Label(dialog, text="Corrected text").grid(row=0, column=0, sticky="w", padx=10, pady=(10, 6))
        text_var = tk.StringVar(value=line.text)
        text_entry = ttk.Entry(dialog, textvariable=text_var, width=72)
        text_entry.grid(row=0, column=1, columnspan=2, sticky="ew", padx=10, pady=(10, 6))

        is_icon = _is_pua_icon_identity_text(line.text)
        icon_var = tk.BooleanVar(value=is_icon)

        def _on_icon_toggle() -> None:
            dest_var.set(str(_export_dest_for_icon_identity(icon_var.get())))

        ttk.Checkbutton(
            dialog,
            text="Icon identity (not text)",
            variable=icon_var,
            command=_on_icon_toggle,
        ).grid(row=1, column=0, columnspan=3, sticky="w", padx=10, pady=(0, 6))

        ttk.Label(dialog, text="Export folder").grid(row=2, column=0, sticky="w", padx=10, pady=(0, 6))
        dest_var = tk.StringVar(value=str(_export_dest_for_icon_identity(is_icon)))
        dest_entry = ttk.Entry(dialog, textvariable=dest_var, width=72)
        dest_entry.grid(row=2, column=1, sticky="ew", padx=10, pady=(0, 6))

        def _browse_folder() -> None:
            chosen = filedialog.askdirectory(initialdir=dest_var.get() or str(OCR_EXPORT_DEFAULT_DIR))
            if chosen:
                dest_var.set(chosen)

        ttk.Button(dialog, text="Browse...", command=_browse_folder).grid(
            row=2, column=2, sticky="ew", padx=(0, 10), pady=(0, 6)
        )

        button_bar = ttk.Frame(dialog)
        button_bar.grid(row=3, column=0, columnspan=3, sticky="ew", padx=10, pady=(2, 10))
        button_bar.columnconfigure(0, weight=1)
        button_bar.columnconfigure(1, weight=1)
        button_bar.columnconfigure(2, weight=1)
        button_bar.columnconfigure(3, weight=1)
        button_bar.columnconfigure(4, weight=1)

        last_export_paths: list[Path] = []

        def _after_export(paths: list[Path], status: str) -> None:
            nonlocal last_export_paths
            last_export_paths = list(paths)
            undo_btn.config(state="normal")
            self.status_var.set(status)

        def _undo_last_export() -> None:
            nonlocal last_export_paths
            if not last_export_paths:
                return
            try:
                n = _undo_export_files(last_export_paths)
            except Exception as exc:
                self.status_var.set(f"Undo export failed: {type(exc).__name__}: {exc}")
                return
            last_export_paths = []
            undo_btn.config(state="disabled")
            self.status_var.set(f"Undid export ({n} file(s) removed) for item #{display_idx + 1}")

        def _save_text() -> None:
            new_text = text_var.get().strip()
            self.current_lines[display_idx] = OcrLine(
                box=line.box,
                text=new_text,
                line_type=line.line_type,
                class_name=line.class_name,
                class_id=line.class_id,
                chinese_ids=line.chinese_ids,
            )
            self._populate_item_list()
            self.item_list.select_clear(0, tk.END)
            self.item_list.select_set(display_idx)
            self.item_list.see(display_idx)
            self.selected_line_idx = display_idx
            self._refresh_image()
            self.status_var.set(f"Updated OCR text for item #{display_idx + 1}")

        def _export_current() -> None:
            _save_text()
            corrected = text_var.get().strip()
            export_as_icon = icon_var.get()
            dest_dir = (
                OCR_EXPORT_ICONS_DIR if export_as_icon else Path(dest_var.get().strip())
            )
            try:
                paths = self._export_display_item(
                    display_idx,
                    dest_dir,
                    label_text=corrected,
                    export_as_icon=export_as_icon,
                )
            except Exception as exc:
                self.status_var.set(f"Export failed: {type(exc).__name__}: {exc}")
                return
            kind = "image + label" if len(paths) > 1 else "image"
            _after_export(paths, f"Exported {kind} for item #{display_idx + 1} → {dest_dir}")

        def _export_to_validate() -> None:
            _save_text()
            try:
                paths = self._export_display_item(
                    display_idx,
                    OCR_VALIDATE_DIR,
                    label_text=text_var.get().strip(),
                    export_as_icon=icon_var.get(),
                )
            except Exception as exc:
                self.status_var.set(f"Export to validate failed: {type(exc).__name__}: {exc}")
                return
            kind = "image + label" if len(paths) > 1 else "image"
            _after_export(paths, f"Exported {kind} to validate for item #{display_idx + 1}")

        ttk.Button(button_bar, text="Save Text", command=_save_text).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(button_bar, text="Export", command=_export_current).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(button_bar, text="Export Validate", command=_export_to_validate).grid(
            row=0, column=2, sticky="ew", padx=4
        )
        undo_btn = ttk.Button(button_bar, text="Undo Export", command=_undo_last_export, state="disabled")
        undo_btn.grid(row=0, column=3, sticky="ew", padx=4)
        ttk.Button(button_bar, text="Close", command=dialog.destroy).grid(row=0, column=4, sticky="ew", padx=(4, 0))

        text_entry.focus_set()
        text_entry.selection_range(0, tk.END)
        dialog.bind("<Return>", lambda _event: _save_text())
        dialog.bind("<Escape>", lambda _event: dialog.destroy())

    def _open_ui_object_export_popup(self, display_idx: int) -> None:
        line = self._line_at_display_index(display_idx)
        if line is None or not _is_ui_object_line(line):
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Export UI Object #{display_idx + 1}")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.columnconfigure(1, weight=1)

        ttk.Label(dialog, text="Object").grid(row=0, column=0, sticky="w", padx=10, pady=(10, 6))
        ttk.Label(dialog, text=_display_label_for_line(line), wraplength=520).grid(
            row=0, column=1, columnspan=2, sticky="w", padx=10, pady=(10, 6)
        )

        ttk.Label(dialog, text="Export folder").grid(row=1, column=0, sticky="w", padx=10, pady=(0, 6))
        dest_var = tk.StringVar(value=str(UI_EXPORT_DEFAULT_DIR))
        dest_entry = ttk.Entry(dialog, textvariable=dest_var, width=72)
        dest_entry.grid(row=1, column=1, sticky="ew", padx=10, pady=(0, 6))

        def _browse_folder() -> None:
            chosen = filedialog.askdirectory(initialdir=dest_var.get() or str(UI_EXPORT_DEFAULT_DIR))
            if chosen:
                dest_var.set(chosen)

        ttk.Button(dialog, text="Browse...", command=_browse_folder).grid(
            row=1, column=2, sticky="ew", padx=(0, 10), pady=(0, 6)
        )

        button_bar = ttk.Frame(dialog)
        button_bar.grid(row=2, column=0, columnspan=3, sticky="ew", padx=10, pady=(2, 10))
        button_bar.columnconfigure(0, weight=1)
        button_bar.columnconfigure(1, weight=1)
        button_bar.columnconfigure(2, weight=1)

        last_export_paths: list[Path] = []

        def _after_export(paths: list[Path], status: str) -> None:
            nonlocal last_export_paths
            last_export_paths = list(paths)
            undo_btn.config(state="normal")
            self.status_var.set(status)

        def _undo_last_export() -> None:
            nonlocal last_export_paths
            if not last_export_paths:
                return
            try:
                n = _undo_export_files(last_export_paths)
            except Exception as exc:
                self.status_var.set(f"Undo export failed: {type(exc).__name__}: {exc}")
                return
            last_export_paths = []
            undo_btn.config(state="disabled")
            self.status_var.set(f"Undid export ({n} file(s) removed) for UI object #{display_idx + 1}")

        def _export_current() -> None:
            try:
                dest_dir = Path(dest_var.get().strip())
                paths = self._export_display_item(display_idx, dest_dir, label_text=None)
            except Exception as exc:
                self.status_var.set(f"Export failed: {type(exc).__name__}: {exc}")
                return
            _after_export(
                paths,
                f"Exported image (no label) for UI object #{display_idx + 1} → {dest_dir}",
            )

        ttk.Button(button_bar, text="Export", command=_export_current).grid(row=0, column=0, sticky="ew", padx=4)
        undo_btn = ttk.Button(button_bar, text="Undo Export", command=_undo_last_export, state="disabled")
        undo_btn.grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(button_bar, text="Close", command=dialog.destroy).grid(row=0, column=2, sticky="ew", padx=4)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())

    def _export_display_item(
        self,
        display_idx: int,
        dest_dir: Path,
        *,
        label_text: str | None,
        export_as_icon: bool = False,
    ) -> list[Path]:
        """Export one item crop. UI objects and icon identity write ``.png`` only; text OCR lines also write ``.txt``."""
        if self.current_image is None:
            raise ValueError("no image loaded")
        line = self._line_at_display_index(display_idx)
        if line is None:
            raise ValueError("invalid item index")
        write_txt = not _is_ui_object_line(line) and not export_as_icon
        if write_txt and not (label_text or "").strip():
            raise ValueError("corrected text is empty")
        dest_dir.mkdir(parents=True, exist_ok=True)
        src = self._current_image_path()
        base_name = src.stem if src is not None else "image"
        img_w, img_h = self.current_image.size
        x, y, w, h = line.box
        if w <= 0 or h <= 0:
            raise ValueError("invalid item box dimensions")
        crop_l = max(0, x)
        crop_t = max(0, y)
        crop_r = min(img_w, x + w)
        crop_b = min(img_h, y + h)
        if crop_r <= crop_l or crop_b <= crop_t:
            raise ValueError("box is outside image bounds")

        crop = self.current_image.crop((crop_l, crop_t, crop_r, crop_b))
        kind = "obj" if _is_ui_object_line(line) else "ocr"
        stem = f"{base_name}_{kind}_item{display_idx + 1:03d}"
        out_img = dest_dir / f"{stem}.png"
        crop.save(out_img)
        written = [out_img]
        if not write_txt:
            return written
        out_txt = dest_dir / f"{stem}.txt"
        out_txt.write_text(label_text or "", encoding="utf-8")
        written.append(out_txt)
        return written

    def _export_line_variants(
        self,
        display_idx: int,
        corrected_text: str,
        dest_dir: Path,
        *,
        export_as_icon: bool | None = None,
    ) -> list[Path]:
        """Backward-compatible wrapper for OCR export callers."""
        if export_as_icon is None:
            export_as_icon = _is_pua_icon_identity_text(corrected_text)
        return self._export_display_item(
            display_idx,
            dest_dir,
            label_text=corrected_text,
            export_as_icon=export_as_icon,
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
            self._all_display_lines(),
            show_boxes=self.show_boxes.get(),
            show_labels=False,
            selected_idx=self.selected_line_idx,
            rectangle_boxes=self._input_box_rectangle_overlay(),
            rectangle_box_color="blue",
        )

        canvas_w = max(100, self.canvas.winfo_width())
        canvas_h = max(100, self.canvas.winfo_height())
        img_w, img_h = rendered.size
        fit = min(canvas_w / img_w, canvas_h / img_h)
        fit = min(1.0, fit)
        scale = max(1e-6, fit * self._view_zoom)
        self._render_scale = scale
        new_size = (max(1, int(img_w * scale)), max(1, int(img_h * scale)))
        if new_size != (img_w, img_h):
            rendered = rendered.resize(new_size, Image.Resampling.LANCZOS)

        self.current_display = ImageTk.PhotoImage(rendered)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.current_display, anchor="nw")
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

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

    def _prev_image(self) -> None:
        idx = self._selected_image_index()
        if idx is None:
            return
        self._select_image_index(max(0, idx - 1))

    def _next_image(self) -> None:
        idx = self._selected_image_index()
        if idx is None:
            return
        self._select_image_index(min(len(self.current_run_images) - 1, idx + 1))

    def _on_yolo_model_change(self) -> None:
        model_name = _apply_yolo_triton_model(self.yolo_model_var.get())
        self.status_var.set(
            f"YOLO model: {model_name} — click Reload YOLO detections to re-run"
        )

    def _run_select_text_current_image(self) -> None:
        src = self._current_image_path()
        if src is None or not src.is_file():
            self.status_var.set("No image selected for YOLO detections")
            return
        conf, err = _parse_conf_0_to_1(self.yolo_conf_var.get())
        if conf is None:
            self.status_var.set(f"Invalid confidence: {err}")
            return
        model_name = _apply_yolo_triton_model(self.yolo_model_var.get())
        self.status_var.set(
            f"Running YOLO detections ({model_name}, conf={conf:g})..."
        )
        self.root.update_idletasks()
        t0 = time.perf_counter()
        try:
            lines, status = resolve_image_lines(
                src,
                yolo_conf_threshold=conf,
                allow_yolo=True,
                yolo_cache=self._yolo_lines_cache,
                force_yolo=True,
                run_dir=self._selected_run(),
                yolo_model=model_name,
            )
        except Exception as exc:
            self.status_var.set(f"YOLO detections failed: {type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._set_current_lines(lines)
        self.selected_line_idx = None
        self.selected_region_id = None
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        self._detect_input_box_rectangles()
        self._refresh_image()
        self.status_var.set(
            f"{status} in {elapsed_ms:.0f} ms{self._spatial_segment_status_suffix()}"
        )

    def _show_recorded_yolo_uia_layers(self) -> None:
        """Draw final accepted vision candidates from the run/recording sidecar."""
        src = self._current_image_path()
        if src is None or not src.is_file():
            self.status_var.set("No image selected for recorded candidates")
            return
        json_path = _sidecar_json_path(src, self._selected_run())
        lines, status = load_recorded_yolo_uia_lines(json_path)
        if not lines:
            self.status_var.set(status)
            return
        self._set_current_lines(lines)
        self.selected_line_idx = None
        self.selected_region_id = None
        self.show_boxes.set(True)
        self._refresh_spatial_segmentation()
        self._populate_item_list()
        self._detect_input_box_rectangles()
        self._refresh_image()
        self.status_var.set(f"{status}{self._spatial_segment_status_suffix()}")

    def _copy_current_image_to_undone(self) -> None:
        src = self._current_image_path()
        if src is None or not src.is_file():
            self.status_var.set("No image selected to copy")
            return
        dest_dir = YOLO_UNDONE_IMAGES
        run = self._selected_run()
        folder_name = run.name if run is not None else src.parent.name
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"cua_{folder_name}_{src.name}"
            shutil.copy2(src, dest)
            self.status_var.set(f"Copied to {dest}")
        except OSError as exc:
            self.status_var.set(f"Copy failed: {exc}")

    def _copy_all_run_images_to_undone(self) -> None:
        run = self._selected_run()
        if run is None:
            self.status_var.set("No run selected")
            return
        images = [p for p in self.current_run_images if p.is_file()]
        if not images:
            self.status_var.set("No images in run to copy")
            return
        dest_dir = YOLO_UNDONE_IMAGES
        folder_name = run.name
        copied = 0
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src in images:
                dest = dest_dir / f"cua_{folder_name}_{src.name}"
                shutil.copy2(src, dest)
                copied += 1
            self.status_var.set(f"Copied {copied} images to {dest_dir}")
        except OSError as exc:
            self.status_var.set(f"Copied {copied}/{len(images)} then failed: {exc}")
