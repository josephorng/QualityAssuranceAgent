from __future__ import annotations

import cv2
import numpy as np
import pytest

from cua_mcp.read_screen_text import ocr_image
from cua_mcp.read_screen_text.ocr_image import (
    _get_ocr_predictor,
    _ocr_crop_predicted_texts,
    _ocr_crops_batched,
    _prepare_crop_line_image,
)


def _make_text_crop(width: int, *, value: int = 180) -> np.ndarray:
    crop = np.full((24, width, 3), value, dtype=np.uint8)
    cv2.putText(
        crop,
        "A",
        (2, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return crop


def test_prepare_crop_line_image_invalid() -> None:
    assert _prepare_crop_line_image(np.zeros((0, 10, 3), dtype=np.uint8), 32) is None
    assert _prepare_crop_line_image(np.zeros((1, 10, 3), dtype=np.uint8), 32) is None
    assert _prepare_crop_line_image(np.zeros((10, 1, 3), dtype=np.uint8), 32) is None


def test_ocr_crops_batched_padding() -> None:
    predictor = _get_ocr_predictor(quiet=True)
    crops = [_make_text_crop(width) for width in (10, 50, 100)]

    serial_preds = [_ocr_crop_predicted_texts(crop, predictor, 32) for crop in crops]
    batch_preds = _ocr_crops_batched(crops, predictor, 32, batch_size=64)

    assert batch_preds == serial_preds


def test_ocr_mode_for_yolo_class() -> None:
    from cua_mcp.read_screen_text.ocr_image import ocr_mode_for_yolo_class
    from cua_mcp.yolo_onnx import YOLO_CLASS_ELEMENT, YOLO_CLASS_TEXT

    assert ocr_mode_for_yolo_class(YOLO_CLASS_TEXT) == "text"
    assert ocr_mode_for_yolo_class(YOLO_CLASS_ELEMENT) == "icon"


def test_default_batch_size_constant() -> None:
    assert ocr_image._DEFAULT_CRNN_BATCH_SIZE == 64


def test_default_max_width_ratio_constant() -> None:
    assert ocr_image.DEFAULT_OCR_BATCH_MAX_WIDTH_RATIO == 3.0


def test_partition_width_sorted_batches_splits_on_ratio() -> None:
    from cua_mcp.read_screen_text.ocr_image import _partition_width_sorted_batches

    # Widths already sorted: 10,12 stay together under 1.5; 15 reaches 1.5x of 10.
    items = [("a", 10), ("b", 12), ("c", 15), ("d", 16)]
    chunks = _partition_width_sorted_batches(
        items,
        width_of=lambda item: item[1],
        batch_size=64,
        max_width_ratio=1.5,
    )
    assert [[w for _, w in chunk] for chunk in chunks] == [[10, 12], [15, 16]]


def test_partition_width_sorted_batches_respects_batch_size() -> None:
    from cua_mcp.read_screen_text.ocr_image import _partition_width_sorted_batches

    items = list(range(5))  # equal widths via width_of=1
    chunks = _partition_width_sorted_batches(
        items,
        width_of=lambda _item: 8,
        batch_size=2,
        max_width_ratio=1.5,
    )
    assert chunks == [[0, 1], [2, 3], [4]]


def test_ocr_crops_batched_width_bucketing_limits_pad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp.read_screen_text.ocr_image import _ocr_crops_batched_detailed

    captured_widths: list[int] = []

    class _FakePredictor:
        def predict_images(self, batch, widths=None, mode="text"):
            captured_widths.append(int(batch.shape[2]))
            n = batch.shape[0]
            return [""] * n, [[] for _ in range(n)]

    # Same height so resized width tracks source width; 10 vs 100 exceeds 1.5x.
    crops = [
        np.full((16, 10, 3), 128, dtype=np.uint8),
        np.full((16, 12, 3), 128, dtype=np.uint8),
        np.full((16, 100, 3), 128, dtype=np.uint8),
    ]
    _ocr_crops_batched_detailed(
        crops,
        _FakePredictor(),
        32,
        batch_size=64,
        max_width_ratio=1.5,
    )
    assert len(captured_widths) == 2
    assert captured_widths[0] < captured_widths[1]
    # First chunk must not pad out to the wide crop's resized width.
    wide = _prepare_crop_line_image(crops[2], 32)
    assert wide is not None
    assert captured_widths[0] < wide.shape[1]
