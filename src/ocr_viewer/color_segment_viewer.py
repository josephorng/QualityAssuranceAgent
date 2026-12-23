"""Color-region segmentation viewer."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk

from cua_mcp.color_spatial_segment import (
    ColorSegmentParams,
    ColorSegmentResult,
    load_color_segment_params,
    prepare_segmentation_image,
    save_color_segment_params,
    segment_image_by_color,
)
from src.ocr_viewer.config import (
    UI_FONT_SIZE,
)
from src.ocr_viewer.loading import (
    _discover_runs,
)
from src.ocr_viewer.drawing import (
    _configure_ui_fonts,
    _draw_color_segment_overlays,
)
from src.ocr_viewer.params import (
    _COLOR_PARAM_SLIDERS,
    _COLOR_PARAM_TOOLTIPS,
)
from src.ocr_viewer.ui_helpers import (
    _attach_tooltip,
)
from src.ocr_viewer.segment_browser import (
    _SegmentBrowser,
)


class ColorSegmentViewerApp(_SegmentBrowser):
    """Browse images and segment them into large color-based regions."""

    _MIN_ZOOM = 0.125
    _MAX_ZOOM = 32.0
    _ZOOM_STEP = 1.15
    _PAN_CLICK_THRESHOLD_SQ = 4 * 4
    _RMB_ZOOM_PER_PIXEL = 1.0012
    _PARAM_DETECT_DEBOUNCE_MS = 2000

    def __init__(
        self,
        parent: tk.Misc,
        source_root: Path,
        *,
        mode: str = "folder",
        session_list_label: str = "Runs",
        manage_window: bool = True,
        bind_global_hotkeys: bool = True,
    ):
        if mode not in ("folder", "sessions"):
            raise ValueError(f"Unsupported ColorSegmentViewerApp mode: {mode!r}")
        self.parent = parent
        self.root = parent.winfo_toplevel()
        self.source_root = source_root
        self.mode = mode
        self._session_list_label = session_list_label
        self._manage_window = manage_window
        self._bind_global_hotkeys = bind_global_hotkeys
        self._hotkeys_active = False
        self.session_dirs: list[Path] = (
            _discover_runs(source_root) if mode == "sessions" else []
        )
        self.image_paths: list[Path] = []
        self.current_display: ImageTk.PhotoImage | None = None
        self.current_image: Image.Image | None = None
        self.segment_result: ColorSegmentResult | None = None
        self.selected_region_id: int | None = None
        self.show_quantized = tk.BooleanVar(value=True)
        self.show_masked_input = tk.BooleanVar(value=False)
        self.show_boxes = tk.BooleanVar(value=True)
        self.show_labels = tk.BooleanVar(value=True)
        self.mask_text_icons = tk.BooleanVar(value=True)
        self.require_yolo_objects = tk.BooleanVar(value=True)
        self.merge_superpixels = tk.BooleanVar(value=True)
        self.merge_similar = tk.BooleanVar(value=False)
        self.split_large_regions = tk.BooleanVar(value=True)

        self.status_var = tk.StringVar(value="Ready")
        self.folder_var = tk.StringVar(value=str(source_root))
        self.param_vars: dict[str, tk.DoubleVar] = {}
        self.param_value_vars: dict[str, tk.StringVar] = {}
        self._param_decimals: dict[str, int] = {}
        self._suppress_param_events = True
        self._detect_after_id: str | None = None
        self._mask_preview: Image.Image | None = None
        self._mask_preview_boxes: list[tuple[int, int, int, int]] = []
        saved = load_color_segment_params()
        self.mask_text_icons.set(saved.mask_text_icons)
        self.require_yolo_objects.set(saved.require_yolo_objects)
        self.merge_superpixels.set(saved.merge_superpixels)
        self.merge_similar.set(saved.merge_similar)
        self.split_large_regions.set(saved.split_large_regions)
        saved_values = {
            "num_colors": float(saved.num_colors),
            "min_area_frac": float(saved.min_area_frac * 100.0),
            "blur_ksize": float(saved.blur_ksize),
            "edge_canny_low": float(saved.edge_canny_low),
            "edge_canny_high": float(saved.edge_canny_high),
            "edge_dilate": float(saved.edge_dilate),
            "slic_compactness": float(saved.slic_compactness),
            "split_max_area_frac": float(saved.split_max_area_frac * 100.0),
            "merge_color_dist": float(saved.merge_color_dist),
        }
        for key, _label, _lo, _hi, default, decimals, _step in _COLOR_PARAM_SLIDERS:
            self.param_vars[key] = tk.DoubleVar(value=saved_values.get(key, float(default)))
            self.param_value_vars[key] = tk.StringVar()
            self._param_decimals[key] = decimals
            self._update_param_value_label(key)

        self._view_zoom = 1.0
        self._rmb_last_x: int | None = None
        self._render_scale = 1.0
        self._lmb_press_xy: tuple[int, int] | None = None
        self._lmb_panning = False

        self._ui_font = _configure_ui_fonts(self.root, UI_FONT_SIZE)
        self._build_ui()
        self._suppress_param_events = False
        if self.mode == "folder":
            self._reload_folder_images()
        else:
            self._populate_session_list()
        if bind_global_hotkeys:
            self.activate_hotkeys()

    def _build_ui(self) -> None:
        if self._manage_window and isinstance(self.parent, tk.Tk):
            self.parent.title("Color Segments")
            self.parent.geometry("1280x840")
        self.parent.columnconfigure(1, weight=1)
        self.parent.rowconfigure(0, weight=1)

        left = ttk.Frame(self.parent, padding=8)
        left.grid(row=0, column=0, sticky="ns")
        left.columnconfigure(0, weight=1)
        left.columnconfigure(1, weight=1)

        row = 0
        if self.mode == "folder":
            ttk.Label(left, text="Folder").grid(row=row, column=0, sticky="w")
            ttk.Label(left, text="Images").grid(row=row, column=1, sticky="w", padx=(8, 0))
            row += 1
            left.rowconfigure(row, weight=1)
            folder_wrap = ttk.Frame(left)
            folder_wrap.grid(row=row, column=0, sticky="nsew")
            folder_wrap.columnconfigure(0, weight=1)
            ttk.Entry(folder_wrap, textvariable=self.folder_var).grid(row=0, column=0, sticky="ew")
            ttk.Button(folder_wrap, text="Browse…", command=self._browse_folder).grid(
                row=1, column=0, sticky="ew", pady=(4, 0)
            )
            image_wrap = ttk.Frame(left)
            image_wrap.grid(row=row, column=1, sticky="nsew", padx=(8, 0))
            image_wrap.columnconfigure(0, weight=1)
            image_wrap.rowconfigure(0, weight=1)
            self.image_list = tk.Listbox(
                image_wrap, exportselection=False, height=10, width=24, font=self._ui_font
            )
            self.image_list.grid(row=0, column=0, sticky="nsew")
            self.image_scroll = ttk.Scrollbar(
                image_wrap, orient="vertical", command=self.image_list.yview
            )
            self.image_scroll.grid(row=0, column=1, sticky="ns")
            self.image_list.configure(yscrollcommand=self.image_scroll.set)
            self.image_list.bind("<<ListboxSelect>>", self._on_image_select)
            row += 1
        else:
            ttk.Label(left, text=self._session_list_label).grid(row=row, column=0, sticky="w")
            ttk.Label(left, text="Images").grid(row=row, column=1, sticky="w", padx=(8, 0))
            row += 1
            left.rowconfigure(row, weight=1)
            session_wrap = ttk.Frame(left)
            session_wrap.grid(row=row, column=0, sticky="nsew")
            session_wrap.columnconfigure(0, weight=1)
            session_wrap.rowconfigure(0, weight=1)
            self.session_list = tk.Listbox(
                session_wrap, exportselection=False, height=10, width=24, font=self._ui_font
            )
            self.session_list.grid(row=0, column=0, sticky="nsew")
            self.session_scroll = ttk.Scrollbar(
                session_wrap, orient="vertical", command=self.session_list.yview
            )
            self.session_scroll.grid(row=0, column=1, sticky="ns")
            self.session_list.configure(yscrollcommand=self.session_scroll.set)
            self.session_list.bind("<<ListboxSelect>>", self._on_session_select)
            image_wrap = ttk.Frame(left)
            image_wrap.grid(row=row, column=1, sticky="nsew", padx=(8, 0))
            image_wrap.columnconfigure(0, weight=1)
            image_wrap.rowconfigure(0, weight=1)
            self.image_list = tk.Listbox(
                image_wrap, exportselection=False, height=10, width=24, font=self._ui_font
            )
            self.image_list.grid(row=0, column=0, sticky="nsew")
            self.image_scroll = ttk.Scrollbar(
                image_wrap, orient="vertical", command=self.image_list.yview
            )
            self.image_scroll.grid(row=0, column=1, sticky="ns")
            self.image_list.configure(yscrollcommand=self.image_scroll.set)
            self.image_list.bind("<<ListboxSelect>>", self._on_image_select)
            row += 1

        params = ttk.LabelFrame(left, text="Color segment parameters", padding=6)
        params.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        params.columnconfigure(1, weight=1)
        self._param_steps: dict[str, float] = {}
        self._param_bounds: dict[str, tuple[float, float]] = {}
        for prow, (key, label, lo, hi, _default, _decimals, step) in enumerate(
            _COLOR_PARAM_SLIDERS
        ):
            self._param_steps[key] = float(step)
            self._param_bounds[key] = (float(lo), float(hi))
            name = ttk.Label(params, text=label)
            name.grid(row=prow, column=0, sticky="w", pady=1)
            scale = ttk.Scale(
                params,
                from_=lo,
                to=hi,
                orient="horizontal",
                variable=self.param_vars[key],
                command=lambda _v, k=key: self._on_param_scale(k),
            )
            scale.grid(row=prow, column=1, sticky="ew", padx=(6, 2), pady=1)
            dec_btn = ttk.Button(
                params,
                text="◀",
                width=2,
                command=lambda k=key: self._nudge_param(k, -1),
            )
            dec_btn.grid(row=prow, column=2, sticky="e", padx=(2, 0), pady=1)
            value_label = ttk.Label(params, textvariable=self.param_value_vars[key], width=5)
            value_label.grid(row=prow, column=3, sticky="e", pady=1)
            inc_btn = ttk.Button(
                params,
                text="▶",
                width=2,
                command=lambda k=key: self._nudge_param(k, 1),
            )
            inc_btn.grid(row=prow, column=4, sticky="e", padx=(0, 0), pady=1)
            tip = _COLOR_PARAM_TOOLTIPS.get(key, "")
            if tip:
                _attach_tooltip(name, tip)
                _attach_tooltip(scale, tip)
                _attach_tooltip(value_label, tip)
                _attach_tooltip(dec_btn, tip)
                _attach_tooltip(inc_btn, tip)
        row += 1

        controls = ttk.Frame(left)
        controls.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        for col in range(2):
            controls.columnconfigure(col, weight=1)
        ttk.Checkbutton(
            controls,
            text="Quantized colors",
            variable=self.show_quantized,
            command=self._refresh_image,
        ).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Masked input",
            variable=self.show_masked_input,
            command=self._on_masked_input_toggled,
        ).grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Region boxes",
            variable=self.show_boxes,
            command=self._refresh_image,
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Region labels",
            variable=self.show_labels,
            command=self._refresh_image,
        ).grid(row=1, column=1, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Mask text/icons/inputs/scrollbars",
            variable=self.mask_text_icons,
            command=self._on_segment_option_changed,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Require text/icon in region",
            variable=self.require_yolo_objects,
            command=self._on_segment_option_changed,
        ).grid(row=3, column=0, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Merge superpixels",
            variable=self.merge_superpixels,
            command=self._on_segment_option_changed,
        ).grid(row=3, column=1, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Split large regions",
            variable=self.split_large_regions,
            command=self._on_segment_option_changed,
        ).grid(row=4, column=1, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Merge similar",
            variable=self.merge_similar,
            command=self._on_segment_option_changed,
        ).grid(row=4, column=0, sticky="w", pady=(4, 0))
        ttk.Button(controls, text="Segment", command=self._segment_now).grid(
            row=5, column=0, sticky="ew", pady=(6, 0), padx=(0, 3)
        )
        ttk.Button(controls, text="Clear overlay", command=self._clear_segmentation).grid(
            row=5, column=1, sticky="ew", pady=(6, 0), padx=(3, 0)
        )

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
        self.canvas.bind("<ButtonPress-2>", self._on_mmb_press)
        self.canvas.bind("<B2-Motion>", self._on_mmb_drag)
        self.canvas.bind("<MouseWheel>", self._on_canvas_mousewheel)

        status = ttk.Label(self.parent, textvariable=self.status_var, anchor="w")
        status.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8, pady=(0, 8))
        self.parent.bind("<Configure>", lambda _e: self._refresh_image())

    def _selected_run(self) -> Path | None:
        if self.mode != "sessions":
            return None
        selected = self.session_list.curselection()
        if not selected:
            return None
        return self.session_dirs[selected[0]]

    def _on_image_select(self, _event: object | None = None) -> None:
        image_path = self._current_image_path()
        if image_path is None:
            return
        self._cancel_pending_detect()
        self.current_image = Image.open(image_path).convert("RGB")
        self._clear_segment_state()
        self._view_zoom = 1.0
        self.status_var.set(image_path.name)
        self._refresh_image()
        self._schedule_detect()

    def _on_segment_option_changed(self) -> None:
        if self._suppress_param_events:
            return
        self._invalidate_mask_preview()
        self._schedule_detect()

    def _invalidate_mask_preview(self) -> None:
        self._mask_preview = None
        self._mask_preview_boxes = []

    def _on_masked_input_toggled(self) -> None:
        self._invalidate_mask_preview()
        self._refresh_image()

    def _get_mask_preview(
        self,
    ) -> tuple[Image.Image | None, list[tuple[int, int, int, int]]]:
        if self.current_image is None:
            return None, []
        rgb = np.asarray(self.current_image.convert("RGB"))
        params = self._read_params()
        image_path = self._current_image_path()
        run_dir = self._selected_run()
        try:
            _work, _masked_count, _mask_boxes, _text_icon_boxes, masked_before_blur, _ = (
                prepare_segmentation_image(
                    rgb,
                    params,
                    image_path=image_path,
                    run_dir=run_dir,
                )
            )
        except Exception:
            return self.current_image.copy(), []
        return (
            Image.fromarray(masked_before_blur.astype(np.uint8), mode="RGB"),
            list(_mask_boxes),
        )

    def _update_param_value_label(self, key: str) -> None:
        value = float(self.param_vars[key].get())
        if key in ("blur_ksize",):
            snapped = int(round(value))
            if key == "blur_ksize" and snapped % 2 == 0:
                snapped = max(1, snapped - 1)
            self.param_value_vars[key].set(str(snapped))
            return
        decimals = self._param_decimals[key]
        if decimals <= 0:
            self.param_value_vars[key].set(str(int(round(value))))
        else:
            self.param_value_vars[key].set(f"{value:.{decimals}f}")

    def _on_param_scale(self, key: str) -> None:
        if key in ("blur_ksize",):
            snapped = int(round(float(self.param_vars[key].get())))
            if key == "blur_ksize" and snapped % 2 == 0:
                snapped = max(1, snapped - 1)
            current = float(self.param_vars[key].get())
            if abs(current - snapped) > 1e-6:
                was_suppressed = self._suppress_param_events
                self._suppress_param_events = True
                try:
                    self.param_vars[key].set(float(snapped))
                finally:
                    self._suppress_param_events = was_suppressed
        self._update_param_value_label(key)
        if self._suppress_param_events:
            return
        self._invalidate_mask_preview()
        self._schedule_detect()

    def _nudge_param(self, key: str, direction: int) -> None:
        lo, hi = self._param_bounds[key]
        step = self._param_steps[key]
        current = float(self.param_vars[key].get())
        if key == "blur_ksize":
            current = int(round(current))
            if current % 2 == 0:
                current = max(1, current - 1)
        decimals = self._param_decimals[key]
        nxt = current + (step * direction)
        nxt = max(lo, min(hi, nxt))
        if decimals <= 0:
            nxt = float(int(round(nxt)))
        else:
            nxt = round(nxt, decimals)
        if key == "blur_ksize":
            snapped = int(round(nxt))
            if snapped % 2 == 0:
                snapped = max(1, snapped + (1 if direction > 0 else -1))
            nxt = float(max(int(lo), min(int(hi), snapped)))
            if int(nxt) % 2 == 0:
                nxt = float(max(1, int(nxt) - 1))
        if abs(nxt - current) < 1e-9:
            return
        self.param_vars[key].set(nxt)
        self._update_param_value_label(key)
        if not self._suppress_param_events:
            self._schedule_detect()

    def _schedule_detect(self) -> None:
        self._cancel_pending_detect()
        try:
            save_color_segment_params(self._read_params())
        except OSError:
            pass
        self.status_var.set("Parameters changed — segmenting in 2s...")
        self._detect_after_id = self.root.after(
            self._PARAM_DETECT_DEBOUNCE_MS, self._debounced_segment
        )

    def _debounced_segment(self) -> None:
        self._detect_after_id = None
        self._run_segmentation()

    def _segment_now(self) -> None:
        self._cancel_pending_detect()
        self._run_segmentation()

    def _read_params(self) -> ColorSegmentParams:
        blur = int(round(float(self.param_vars["blur_ksize"].get())))
        if blur % 2 == 0:
            blur = max(1, blur - 1)
        return ColorSegmentParams(
            num_colors=max(0, int(round(float(self.param_vars["num_colors"].get())))),
            slic_compactness=float(self.param_vars["slic_compactness"].get()),
            min_area_frac=max(
                0.0001, float(self.param_vars["min_area_frac"].get()) / 100.0
            ),
            blur_ksize=blur,
            mask_text_icons=bool(self.mask_text_icons.get()),
            require_yolo_objects=bool(self.require_yolo_objects.get()),
            merge_superpixels=bool(self.merge_superpixels.get()),
            merge_similar=bool(self.merge_similar.get()),
            merge_color_dist=float(self.param_vars["merge_color_dist"].get()),
            split_large_regions=bool(self.split_large_regions.get()),
            split_max_area_frac=max(
                0.01, float(self.param_vars["split_max_area_frac"].get()) / 100.0
            ),
            edge_canny_low=int(round(float(self.param_vars["edge_canny_low"].get()))),
            edge_canny_high=int(round(float(self.param_vars["edge_canny_high"].get()))),
            edge_dilate=max(0, int(round(float(self.param_vars["edge_dilate"].get())))),
        )

    def _clear_segment_state(self) -> None:
        self.segment_result = None
        self.selected_region_id = None
        self._invalidate_mask_preview()

    def _clear_segmentation(self) -> None:
        self._cancel_pending_detect()
        self._clear_segment_state()
        self._refresh_image()
        self.status_var.set("Cleared color segment overlay")

    def _run_segmentation(self) -> None:
        params = self._read_params()
        try:
            save_color_segment_params(params)
        except OSError:
            pass
        if self.current_image is None:
            self.status_var.set("No image selected for color segmentation")
            return
        self.status_var.set("Segmenting by color...")
        self.root.update_idletasks()
        t0 = time.perf_counter()
        try:
            self.segment_result = segment_image_by_color(
                self.current_image,
                params,
                image_path=self._current_image_path(),
                run_dir=self._selected_run(),
            )
            self.selected_region_id = None
            self._invalidate_mask_preview()
        except Exception as exc:
            self.status_var.set(f"Color segmentation failed: {type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        region_count = len(self.segment_result.regions)
        masked = self.segment_result.masked_box_count
        self._refresh_image()
        mask_note = ""
        if params.mask_text_icons:
            if masked > 0:
                mask_note = f", masked {masked} UI detail box(es)"
            else:
                mask_note = ", masked 0 UI detail boxes (no YOLO detections found)"
        yolo_filter_note = ""
        if params.require_yolo_objects:
            before = self.segment_result.regions_before_yolo_filter
            removed = max(0, before - region_count)
            if removed > 0:
                yolo_filter_note = f", {removed} region(s) without text/icon removed"
        self.status_var.set(
            f"Found {region_count} color region(s) "
            f"({params.num_colors} segments){mask_note}{yolo_filter_note} "
            f"in {elapsed_ms:.0f} ms"
        )

    def _refresh_image(self) -> None:
        if self.current_image is None:
            return
        show_masked = bool(self.show_masked_input.get())
        masked_override: Image.Image | None = None
        mask_boxes_override: list[tuple[int, int, int, int]] | None = None
        if show_masked:
            masked_override, mask_boxes_override = self._get_mask_preview()
        rendered = _draw_color_segment_overlays(
            self.current_image,
            self.segment_result,
            show_quantized=self.show_quantized.get(),
            show_masked_input=show_masked,
            show_boxes=self.show_boxes.get(),
            show_labels=self.show_labels.get(),
            selected_region_id=self.selected_region_id,
            masked_input_override=masked_override,
            mask_boxes_override=mask_boxes_override,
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

    def _on_lmb_release(self, event: tk.Event[tk.Canvas]) -> None:
        if self._lmb_press_xy is None:
            return
        try:
            if not self._lmb_panning:
                self._select_region_at_canvas_event(event)
        finally:
            self._lmb_press_xy = None
            self._lmb_panning = False

    def _region_hit_at_canvas(self, event: tk.Event[tk.Canvas]) -> int | None:
        if self.current_image is None or self.segment_result is None:
            return None
        if not self.show_boxes.get():
            return None
        canvas_x = self.canvas.canvasx(int(event.x))
        canvas_y = self.canvas.canvasy(int(event.y))
        img_x = int(canvas_x / max(self._render_scale, 1e-6))
        img_y = int(canvas_y / max(self._render_scale, 1e-6))
        best_id: int | None = None
        best_area: float | None = None
        for region in self.segment_result.regions:
            x0, y0, x1, y1 = region.bbox
            if x0 <= img_x <= x1 and y0 <= img_y <= y1:
                area = float(region.area)
                if best_area is None or area < best_area:
                    best_area = area
                    best_id = region.region_id
        return best_id

    def _select_region_at_canvas_event(self, event: tk.Event[tk.Canvas]) -> None:
        selected_id = self._region_hit_at_canvas(event)
        self.selected_region_id = selected_id
        self._refresh_image()
        if selected_id is None or self.segment_result is None:
            return
        region = next(
            (item for item in self.segment_result.regions if item.region_id == selected_id),
            None,
        )
        if region is None:
            return
        x0, y0, x1, y1 = region.bbox
        r, g, b = region.mean_color
        self.status_var.set(
            f"Region #{selected_id + 1}: ({x0},{y0})-({x1},{y1}), "
            f"area={region.area}px, rgb=({r},{g},{b})"
        )
        self.canvas.focus_set()
