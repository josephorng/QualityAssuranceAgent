"""Tk viewers for OCR/YOLO detections on runs, recordings, and test images."""

from __future__ import annotations

from src.ocr_viewer.combined import run_app
from src.ocr_viewer.config import (
    DEFAULT_TEST_IMAGES_DIR,
    OCR_EXPORT_DEFAULT_DIR,
    OCR_EXPORT_ICONS_DIR,
    YOLO_TRITON_MODEL_UI,
    YOLO_TRITON_MODEL_UI_SMALL,
    YOLO_UNDONE_IMAGES,
)
from src.ocr_viewer.lines import OcrLine, _unknown_icon_label
from src.ocr_viewer.loading import (
    _discover_run_images,
    load_ocr_lines,
    load_recorded_yolo_uia_lines,
    load_yolo_lines,
    resolve_image_lines,
)
from src.ocr_viewer.ui_helpers import _smallest_box_hit_index

__all__ = [
    "DEFAULT_TEST_IMAGES_DIR",
    "_discover_run_images",
    "load_ocr_lines",
    "load_recorded_yolo_uia_lines",
    "load_yolo_lines",
    "OCR_EXPORT_DEFAULT_DIR",
    "OCR_EXPORT_ICONS_DIR",
    "OcrLine",
    "resolve_image_lines",
    "run_app",
    "_smallest_box_hit_index",
    "_unknown_icon_label",
    "YOLO_TRITON_MODEL_UI",
    "YOLO_TRITON_MODEL_UI_SMALL",
    "YOLO_UNDONE_IMAGES",
]
