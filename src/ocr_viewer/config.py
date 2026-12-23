"""Triton YOLO model choice, export folders, font sizes, box-edit steps."""

from __future__ import annotations

import os
from pathlib import Path

from src.common.settings import (
    ROOT_DIR,
)


YOLO_TRITON_MODEL_UI = "yolo_ui"
YOLO_TRITON_MODEL_UI_SMALL = "yolo_ui_small"
YOLO_TRITON_MODELS = (YOLO_TRITON_MODEL_UI, YOLO_TRITON_MODEL_UI_SMALL)


def _normalize_yolo_triton_model(model_name: str | None) -> str:
    name = (model_name or "").strip() or YOLO_TRITON_MODEL_UI
    if name not in YOLO_TRITON_MODELS:
        return YOLO_TRITON_MODEL_UI
    return name


def _apply_yolo_triton_model(model_name: str | None) -> str:
    """Select Triton YOLO model for subsequent ``infer_yolo`` calls."""
    name = _normalize_yolo_triton_model(model_name)
    os.environ["TRITON_YOLO_MODEL"] = name
    return name


YOLO_UNDONE_IMAGES = Path(
    r"C:\Users\Joseph Hung\Documents\Repos\Git\YOLO\real_screenshot\undone\images"
)
OCR_EXPORT_DEFAULT_DIR = Path(
    r"C:\Users\Joseph Hung\Documents\Repos\Git\OCR\data\train\cua_data"
)
OCR_EXPORT_ICONS_DIR = Path(
    r"C:\Users\Joseph Hung\Documents\Repos\Git\OCR\data\train\elements"
)
UI_EXPORT_DEFAULT_DIR = Path(
    r"C:\Users\Joseph Hung\Documents\Repos\Git\OCR\data\train\elements"
)
OCR_VALIDATE_DIR = Path(
    r"C:\Users\Joseph Hung\Documents\Repos\Git\OCR\data\validate\cua_data"
)
DEFAULT_TEST_IMAGES_DIR = ROOT_DIR / "test_images"
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}

# Tk widgets and canvas overlay labels for the test-images tab (default Tk ~9pt on Windows).
UI_FONT_SIZE = 12
OVERLAY_FONT_SIZE = 15

BOX_EDIT_STEP = 1
BOX_EDIT_STEP_SHIFT = 8
MIN_BOX_SIZE = 2
