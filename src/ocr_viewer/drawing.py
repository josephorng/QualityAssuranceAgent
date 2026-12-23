"""Canvas overlay drawing: class colors, fonts, OCR boxes, color regions."""

from __future__ import annotations

import os
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import ttk
from PIL import Image, ImageDraw, ImageFont

from cua_mcp.color_spatial_segment import (
    ColorSegmentResult,
)
from src.ocr_viewer.lines import (
    OcrLine,
    _is_ui_object_line,
    _display_label_for_line,
    _is_icon_ocr_line,
    _UIA_DEBUG_CLASS_NAMES,
    _yolo_class_key,
)


# Border outline by YOLO / picker class (selection stays red).
_CLASS_OUTLINE_COLORS: dict[str, str] = {
    "text": "lime",
    "element": "dodgerblue",
    "input": "orange",
    "input_original": "gold",
    "scrollbar": "mediumpurple",
    "scrollbar_original": "violet",
    "unknown": "gray",
    # Live UIA debug overlays (drawn on top of YOLO).
    "uia_text": "deeppink",
    "uia_input": "magenta",
    "uia_scrollbar": "orchid",
}


def _box_outline_for_line(line: OcrLine, *, is_selected: bool) -> str:
    if is_selected:
        return "red"
    class_key = _yolo_class_key(line)
    if class_key in _CLASS_OUTLINE_COLORS:
        return _CLASS_OUTLINE_COLORS[class_key]
    if _is_icon_ocr_line(line):
        return "cyan"
    if _is_ui_object_line(line):
        return "orange"
    return "lime"


def _pil_overlay_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("segoeui.ttf", "arial.ttf", "Arial.ttf"):
        path = win_fonts / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _configure_ui_fonts(root: tk.Misc, size: int) -> tkfont.Font:
    ui_font = tkfont.Font(root=root, family="Segoe UI", size=size)
    root.option_add("*Font", ui_font)
    style = ttk.Style(root)
    for widget in ("TLabel", "TButton", "TCheckbutton", "TEntry", "TFrame", "TRadiobutton"):
        style.configure(widget, font=ui_font)
    return ui_font


_REGION_OUTLINE_COLORS: tuple[str, ...] = (
    "lime",
    "orange",
    "cyan",
    "magenta",
    "yellow",
    "deepskyblue",
    "violet",
    "springgreen",
    "coral",
    "gold",
)


def _draw_color_segment_overlays(
    image: Image.Image,
    result: ColorSegmentResult | None,
    *,
    show_quantized: bool,
    show_masked_input: bool = False,
    show_boxes: bool,
    show_labels: bool,
    selected_region_id: int | None = None,
    masked_input_override: Image.Image | None = None,
    mask_boxes_override: list[tuple[int, int, int, int]] | None = None,
) -> Image.Image:
    if result is None and not show_masked_input:
        return image.copy()
    if show_masked_input:
        prepared = masked_input_override
        if prepared is None and result is not None:
            prepared = result.prepared
        if prepared is not None:
            out = prepared.copy()
        else:
            out = image.copy()
        mask_boxes = mask_boxes_override
        if mask_boxes is None and result is not None:
            mask_boxes = result.mask_boxes
        if mask_boxes:
            draw = ImageDraw.Draw(out)
            for x, y, bw, bh in mask_boxes:
                draw.rectangle(
                    [(x, y), (x + bw, y + bh)],
                    outline="red",
                    width=2,
                )
        if not show_boxes and not show_labels:
            return out
        if result is None:
            return out
        draw = ImageDraw.Draw(out)
        for region in result.regions:
            x0, y0, x1, y1 = region.bbox
            is_sel = selected_region_id == region.region_id
            color = (
                "lime"
                if is_sel
                else _REGION_OUTLINE_COLORS[
                    region.region_id % len(_REGION_OUTLINE_COLORS)
                ]
            )
            if show_boxes:
                draw.rectangle(
                    [(x0, y0), (x1, y1)], outline=color, width=4 if is_sel else 2
                )
            if show_labels:
                label = f"#{region.region_id + 1}"
                draw.text((x0 + 2, y0 + 2), label, fill=color)
        return out
    if result is None:
        return image.copy()
    out = result.quantized.copy() if show_quantized else image.copy()
    if not show_boxes and not show_labels:
        return out
    draw = ImageDraw.Draw(out)
    for region in result.regions:
        x0, y0, x1, y1 = region.bbox
        is_sel = selected_region_id == region.region_id
        color = (
            "red"
            if is_sel
            else _REGION_OUTLINE_COLORS[region.region_id % len(_REGION_OUTLINE_COLORS)]
        )
        if show_boxes:
            draw.rectangle([(x0, y0), (x1, y1)], outline=color, width=4 if is_sel else 2)
        if show_labels:
            label = f"#{region.region_id + 1}"
            draw.text((x0 + 2, y0 + 2), label, fill=color)
    return out


def _draw_overlays(
    image: Image.Image,
    lines: list[OcrLine],
    show_boxes: bool,
    show_labels: bool,
    selected_idx: int | None = None,
    overlay_font: ImageFont.ImageFont | ImageFont.FreeTypeFont | None = None,
    line_segments: list[tuple[int, int, int, int]] | None = None,
    line_segment_color: str = "lime",
    merged_segments: list[tuple[int, int, int, int]] | None = None,
    merged_segment_color: str = "orange",
    candidate_segments: list[tuple[int, int, int, int]] | None = None,
    candidate_segment_color: str = "magenta",
    vertical_segments: list[tuple[int, int, int, int]] | None = None,
    vertical_segment_color: str = "cyan",
    rectangle_boxes: list[tuple[int, int, int, int]] | None = None,
    rectangle_box_color: str = "blue",
    selected_rectangle_idx: int | None = None,
    selected_rectangle_color: str = "red",
) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    font = overlay_font if overlay_font is not None else ImageFont.load_default()
    for idx, line in enumerate(lines):
        x, y, w, h = line.box
        x2, y2 = x + w, y + h
        is_selected = selected_idx is not None and idx == selected_idx
        class_key = _yolo_class_key(line)
        draw_box = show_boxes or class_key in (
            "scrollbar_original",
            "input_original",
            *_UIA_DEBUG_CLASS_NAMES,
        )
        if draw_box:
            outline = _box_outline_for_line(line, is_selected=is_selected)
            width = 2 if is_selected or _is_ui_object_line(line) else 1
            draw.rectangle([(x, y), (x2, y2)], outline=outline, width=width)
        if show_labels:
            text = _display_label_for_line(line)
            if not text or text == "<empty>":
                continue
            text_bbox = draw.textbbox((x, y), text, font=font)
            tx1, ty1, tx2, ty2 = text_bbox
            pad = 3 if overlay_font is not None else 2
            draw.rectangle([(tx1 - pad, ty1 - pad), (tx2 + pad, ty2 + pad)], fill="black")
            if is_selected:
                text_color = "red"
            else:
                class_key = _yolo_class_key(line)
                if class_key in _CLASS_OUTLINE_COLORS:
                    text_color = _CLASS_OUTLINE_COLORS[class_key]
                elif _is_icon_ocr_line(line):
                    text_color = "cyan"
                elif _is_ui_object_line(line):
                    text_color = "orange"
                else:
                    text_color = "yellow"
            draw.text((x, y), text, font=font, fill=text_color)

    def _draw_segs(
        segs: list[tuple[int, int, int, int]] | None, color: str, width: int = 2
    ) -> None:
        if not segs:
            return
        for x1, y1, x2, y2 in segs:
            draw.line([(x1, y1), (x2, y2)], fill=color, width=width)

    _draw_segs(line_segments, line_segment_color)
    _draw_segs(merged_segments, merged_segment_color)
    _draw_segs(candidate_segments, candidate_segment_color)
    _draw_segs(vertical_segments, vertical_segment_color)
    if rectangle_boxes:
        for idx, (x0, y0, x1, y1) in enumerate(rectangle_boxes):
            is_sel = selected_rectangle_idx is not None and idx == selected_rectangle_idx
            color = selected_rectangle_color if is_sel else rectangle_box_color
            width = 4 if is_sel else 3
            draw.rectangle([(x0, y0), (x1, y1)], outline=color, width=width)
    return out
