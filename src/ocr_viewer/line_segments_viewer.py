"""Horizontal line/input-box segmentation viewer."""

from __future__ import annotations

import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from PIL import Image, ImageTk

from cua_mcp.input_box_rectangles import (
    LineSegmentParams,
    detect_horizontal_rectangles,
)
from src.ocr_viewer.config import (
    UI_FONT_SIZE,
)
from src.ocr_viewer.loading import (
    _discover_runs,
)
from src.ocr_viewer.drawing import (
    _configure_ui_fonts,
    _draw_overlays,
)
from src.ocr_viewer.params import (
    _LINE_PARAM_SLIDERS,
    _LINE_PARAM_TOOLTIPS,
    _load_line_segment_params,
    _save_line_segment_params,
)
from src.ocr_viewer.ui_helpers import (
    _attach_tooltip,
)
from src.ocr_viewer.segment_browser import (
    _SegmentBrowser,
)


class LineSegmentsViewerApp(_SegmentBrowser):
    """Browse images and tune Canny / Hough line-segment detection.

    ``mode="folder"`` browses a flat image directory (Test images).
    ``mode="sessions"`` browses run/recording session folders like the YOLO tab.
    """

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
            raise ValueError(f"Unsupported LineSegmentsViewerApp mode: {mode!r}")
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
        self.raw_line_segments: list[tuple[int, int, int, int]] = []
        self.merged_line_segments: list[tuple[int, int, int, int]] = []
        self.candidate_line_segments: list[tuple[int, int, int, int]] = []
        self.vertical_line_segments: list[tuple[int, int, int, int]] = []
        self.rectangle_boxes: list[tuple[int, int, int, int]] = []
        self.selected_rectangle_idx: int | None = None
        self.show_raw_lines = tk.BooleanVar(value=False)
        self.show_merged_lines = tk.BooleanVar(value=False)
        self.show_candidate_lines = tk.BooleanVar(value=False)
        self.show_vertical_lines = tk.BooleanVar(value=False)
        self.show_rectangles = tk.BooleanVar(value=True)

        self.status_var = tk.StringVar(value="Ready")
        self.folder_var = tk.StringVar(value=str(source_root))
        self.param_vars: dict[str, tk.DoubleVar] = {}
        self.param_value_vars: dict[str, tk.StringVar] = {}
        self._param_decimals: dict[str, int] = {}
        self._suppress_param_events = True
        self._detect_after_id: str | None = None
        saved = _load_line_segment_params()
        saved_values = {
            "blur_ksize": float(saved.blur_ksize),
            "canny_low": float(saved.canny_low),
            "canny_high": float(saved.canny_high),
            "rho": float(saved.rho),
            "theta_deg": float(saved.theta_deg),
            "threshold": float(saved.threshold),
            "min_line_length": float(saved.min_line_length),
            "max_line_gap": float(saved.max_line_gap),
            "min_width_over_height": float(saved.min_width_over_height),
            "min_overlap_frac": float(saved.min_overlap_frac),
            "min_height": float(saved.min_height),
            "vertical_merge_gap": float(saved.vertical_merge_gap),
        }
        for key, _label, _lo, _hi, default, decimals, _step in _LINE_PARAM_SLIDERS:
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
            self.parent.title("Line Segments")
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

        params = ttk.LabelFrame(left, text="Line segment parameters", padding=6)
        params.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        params.columnconfigure(1, weight=1)
        self._param_steps: dict[str, float] = {}
        self._param_bounds: dict[str, tuple[float, float]] = {}
        for prow, (key, label, lo, hi, _default, _decimals, step) in enumerate(
            _LINE_PARAM_SLIDERS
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
            tip = _LINE_PARAM_TOOLTIPS.get(key, "")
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
            text="Raw lines",
            variable=self.show_raw_lines,
            command=self._refresh_image,
        ).grid(row=0, column=0, sticky="w")
        ttk.Checkbutton(
            controls,
            text="Merged",
            variable=self.show_merged_lines,
            command=self._refresh_image,
        ).grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(
            controls,
            text="H-pair candidates",
            variable=self.show_candidate_lines,
            command=self._refresh_image,
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Vertical lines",
            variable=self.show_vertical_lines,
            command=self._refresh_image,
        ).grid(row=1, column=1, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            controls,
            text="Rectangles",
            variable=self.show_rectangles,
            command=self._refresh_image,
        ).grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Button(controls, text="Detect", command=self._detect_line_segments_now).grid(
            row=3, column=0, sticky="ew", pady=(6, 0), padx=(0, 3)
        )
        ttk.Button(controls, text="Clear overlay", command=self._clear_line_segments).grid(
            row=3, column=1, sticky="ew", pady=(6, 0), padx=(3, 0)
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

    def _update_param_value_label(self, key: str) -> None:
        value = float(self.param_vars[key].get())
        if key == "blur_ksize":
            snapped = int(round(value))
            if snapped % 2 == 0:
                snapped = max(1, snapped - 1)
            self.param_value_vars[key].set(str(snapped))
            return
        decimals = self._param_decimals[key]
        if decimals <= 0:
            self.param_value_vars[key].set(str(int(round(value))))
        else:
            self.param_value_vars[key].set(f"{value:.{decimals}f}")

    def _on_param_scale(self, key: str) -> None:
        if key == "blur_ksize":
            snapped = int(round(float(self.param_vars[key].get())))
            if snapped % 2 == 0:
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
        self._schedule_detect()

    def _nudge_param(self, key: str, direction: int) -> None:
        """Increment or decrement ``key`` by one configured unit."""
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
            _save_line_segment_params(self._read_params())
        except OSError:
            pass
        self.status_var.set("Parameters changed — detecting in 2s...")
        self._detect_after_id = self.root.after(
            self._PARAM_DETECT_DEBOUNCE_MS, self._debounced_detect
        )

    def _debounced_detect(self) -> None:
        self._detect_after_id = None
        self._detect_line_segments()

    def _detect_line_segments_now(self) -> None:
        self._cancel_pending_detect()
        self._detect_line_segments()

    def _read_params(self) -> LineSegmentParams:
        blur = int(round(float(self.param_vars["blur_ksize"].get())))
        if blur % 2 == 0:
            blur = max(1, blur - 1)
        return LineSegmentParams(
            blur_ksize=blur,
            canny_low=int(round(float(self.param_vars["canny_low"].get()))),
            canny_high=int(round(float(self.param_vars["canny_high"].get()))),
            rho=float(self.param_vars["rho"].get()),
            theta_deg=float(self.param_vars["theta_deg"].get()),
            threshold=int(round(float(self.param_vars["threshold"].get()))),
            min_line_length=int(round(float(self.param_vars["min_line_length"].get()))),
            max_line_gap=int(round(float(self.param_vars["max_line_gap"].get()))),
            min_width_over_height=float(self.param_vars["min_width_over_height"].get()),
            min_overlap_frac=float(self.param_vars["min_overlap_frac"].get()),
            min_height=float(self.param_vars["min_height"].get()),
            vertical_merge_gap=float(self.param_vars["vertical_merge_gap"].get()),
        )

    def _clear_segment_state(self) -> None:
        self.raw_line_segments = []
        self.merged_line_segments = []
        self.candidate_line_segments = []
        self.vertical_line_segments = []
        self.rectangle_boxes = []
        self.selected_rectangle_idx = None

    def _clear_line_segments(self) -> None:
        self._cancel_pending_detect()
        self._clear_segment_state()
        self._refresh_image()
        self.status_var.set("Cleared line segment overlay")

    def _detect_line_segments(self) -> None:
        params = self._read_params()
        try:
            _save_line_segment_params(params)
        except OSError:
            pass
        if self.current_image is None:
            self.status_var.set("No image selected for line segment detection")
            return
        self.status_var.set("Detecting line segments...")
        self.root.update_idletasks()
        t0 = time.perf_counter()
        try:
            result = detect_horizontal_rectangles(self.current_image, params)
            self.raw_line_segments = result.raw_segments
            self.merged_line_segments = result.merged_segments
            self.candidate_line_segments = result.candidate_segments
            self.vertical_line_segments = result.vertical_merged_segments
            self.rectangle_boxes = result.rectangles
            self.selected_rectangle_idx = None
        except Exception as exc:
            self.status_var.set(f"Line segment detection failed: {type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._refresh_image()
        self.status_var.set(
            f"Found {len(self.raw_line_segments)} raw, "
            f"{len(self.merged_line_segments)} merged, "
            f"{len(self.vertical_line_segments)} vertical, "
            f"{len(self.candidate_line_segments)} candidate, "
            f"{len(self.rectangle_boxes)} rectangle(s) "
            f"in {elapsed_ms:.0f} ms"
        )

    def _refresh_image(self) -> None:
        if self.current_image is None:
            return
        rendered = _draw_overlays(
            self.current_image,
            [],
            show_boxes=False,
            show_labels=False,
            line_segments=self.raw_line_segments if self.show_raw_lines.get() else None,
            line_segment_color="lime",
            merged_segments=(
                self.merged_line_segments if self.show_merged_lines.get() else None
            ),
            merged_segment_color="orange",
            candidate_segments=(
                self.candidate_line_segments if self.show_candidate_lines.get() else None
            ),
            candidate_segment_color="magenta",
            vertical_segments=(
                self.vertical_line_segments if self.show_vertical_lines.get() else None
            ),
            vertical_segment_color="cyan",
            rectangle_boxes=(
                self.rectangle_boxes if self.show_rectangles.get() else None
            ),
            rectangle_box_color="blue",
            selected_rectangle_idx=self.selected_rectangle_idx,
            selected_rectangle_color="red",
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

    def _on_lmb_release(self, event: tk.Event[tk.Canvas]) -> None:
        if self._lmb_press_xy is None:
            return
        try:
            if not self._lmb_panning:
                self._select_rectangle_at_canvas_event(event)
        finally:
            self._lmb_press_xy = None
            self._lmb_panning = False

    def _rectangle_hit_index_at_canvas(self, event: tk.Event[tk.Canvas]) -> int | None:
        if self.current_image is None or not self.rectangle_boxes:
            return None
        if not self.show_rectangles.get():
            return None
        canvas_x = self.canvas.canvasx(int(event.x))
        canvas_y = self.canvas.canvasy(int(event.y))
        img_x = int(canvas_x / max(self._render_scale, 1e-6))
        img_y = int(canvas_y / max(self._render_scale, 1e-6))
        best_idx: int | None = None
        best_area: float | None = None
        for idx, (x0, y0, x1, y1) in enumerate(self.rectangle_boxes):
            if x0 <= img_x <= x1 and y0 <= img_y <= y1:
                area = float(max(1, x1 - x0) * max(1, y1 - y0))
                if best_area is None or area < best_area:
                    best_area = area
                    best_idx = idx
        return best_idx

    def _select_rectangle_at_canvas_event(self, event: tk.Event[tk.Canvas]) -> None:
        selected_idx = self._rectangle_hit_index_at_canvas(event)
        self.selected_rectangle_idx = selected_idx
        self._refresh_image()
        if selected_idx is None:
            return
        x0, y0, x1, y1 = self.rectangle_boxes[selected_idx]
        self.status_var.set(
            f"Selected rectangle {selected_idx + 1}/{len(self.rectangle_boxes)} "
            f"({x0},{y0})-({x1},{y1})"
        )
        self.canvas.focus_set()
