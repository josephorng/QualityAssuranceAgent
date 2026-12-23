"""Tk viewers for OCR/YOLO detections on runs, recordings, and test images."""

from __future__ import annotations

from src.ocr_viewer.color_segment_viewer import ColorSegmentViewerApp
from src.ocr_viewer.combined import (
    CombinedImageViewerApp,
    run_app,
    SourceTabShell,
)
from src.ocr_viewer.config import (
    _apply_yolo_triton_model,
    BOX_EDIT_STEP,
    BOX_EDIT_STEP_SHIFT,
    DEFAULT_TEST_IMAGES_DIR,
    MIN_BOX_SIZE,
    _normalize_yolo_triton_model,
    OCR_EXPORT_DEFAULT_DIR,
    OCR_EXPORT_ICONS_DIR,
    OCR_VALIDATE_DIR,
    OVERLAY_FONT_SIZE,
    UI_EXPORT_DEFAULT_DIR,
    UI_FONT_SIZE,
    YOLO_TRITON_MODEL_UI,
    YOLO_TRITON_MODEL_UI_SMALL,
    YOLO_TRITON_MODELS,
    YOLO_UNDONE_IMAGES,
)
from src.ocr_viewer.drawing import _configure_ui_fonts
from src.ocr_viewer.images_viewer import TestImagesViewerApp
from src.ocr_viewer.line_segments_viewer import LineSegmentsViewerApp
from src.ocr_viewer.lines import (
    _display_label_for_line,
    _icon_labels_for_text,
    _is_pua_icon_identity_text,
    OcrLine,
    _undo_export_files,
    _unknown_icon_label,
)
from src.ocr_viewer.loading import (
    copy_image_and_ocr_json_to_dir,
    _discover_folder_images,
    _discover_run_images,
    _discover_runs,
    load_ocr_lines,
    load_recorded_yolo_uia_lines,
    load_yolo_lines,
    _parse_conf_0_to_1,
    resolve_image_lines,
    YoloLinesCache,
)
from src.ocr_viewer.ocr_viewer_app import OcrViewerApp
from src.ocr_viewer.spatial import YoloSpatialSegmentState
from src.ocr_viewer.ui_helpers import (
    _smallest_box_hit_index,
    toggle_box_edit_mode,
)

__all__ = [
    "_apply_yolo_triton_model",
    "BOX_EDIT_STEP",
    "BOX_EDIT_STEP_SHIFT",
    "ColorSegmentViewerApp",
    "CombinedImageViewerApp",
    "_configure_ui_fonts",
    "copy_image_and_ocr_json_to_dir",
    "DEFAULT_TEST_IMAGES_DIR",
    "_discover_folder_images",
    "_discover_run_images",
    "_discover_runs",
    "_display_label_for_line",
    "_icon_labels_for_text",
    "_is_pua_icon_identity_text",
    "LineSegmentsViewerApp",
    "load_ocr_lines",
    "load_recorded_yolo_uia_lines",
    "load_yolo_lines",
    "MIN_BOX_SIZE",
    "_normalize_yolo_triton_model",
    "OCR_EXPORT_DEFAULT_DIR",
    "OCR_EXPORT_ICONS_DIR",
    "OCR_VALIDATE_DIR",
    "OcrLine",
    "OcrViewerApp",
    "OVERLAY_FONT_SIZE",
    "_parse_conf_0_to_1",
    "resolve_image_lines",
    "run_app",
    "_smallest_box_hit_index",
    "SourceTabShell",
    "TestImagesViewerApp",
    "toggle_box_edit_mode",
    "UI_EXPORT_DEFAULT_DIR",
    "UI_FONT_SIZE",
    "_undo_export_files",
    "_unknown_icon_label",
    "YOLO_TRITON_MODEL_UI",
    "YOLO_TRITON_MODEL_UI_SMALL",
    "YOLO_TRITON_MODELS",
    "YOLO_UNDONE_IMAGES",
    "YoloLinesCache",
    "YoloSpatialSegmentState",
]
