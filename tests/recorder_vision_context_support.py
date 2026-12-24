"""Shared helpers and fixtures for the recorder_vision_context tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cua_mcp.select_mouse_target import _detection_from_bbox
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_TEXT,
)


def _split_color_segment_result():
    from PIL import Image

    from cua_mcp.color_spatial_segment import ColorRegion, ColorSegmentResult

    label_map = np.zeros((100, 200), dtype=np.int32)
    label_map[:, :100] = 0
    label_map[:, 100:] = 1
    regions = [
        ColorRegion(region_id=0, bbox=(0, 0, 99, 99), mean_color=(40, 80, 120), area=10000),
        ColorRegion(region_id=1, bbox=(100, 0, 199, 99), mean_color=(40, 80, 120), area=10000),
    ]
    return ColorSegmentResult(
        regions=regions,
        quantized=Image.new("RGB", (200, 100)),
        label_map=label_map,
    )


def _parallel_safe_drag_fakes(start_detections, end_detections):
    """Distinguish start vs end frames without depending on call order (parallel drag)."""
    start_img = np.zeros((100, 100, 3), dtype=np.uint8)
    end_img = np.full((100, 100, 3), 1, dtype=np.uint8)

    def fake_imread(path):
        name = Path(path).name.lower()
        return end_img if "end" in name else start_img

    def fake_build(bgr, **_kwargs):
        return end_detections if int(bgr[0, 0, 0]) == 1 else start_detections

    return fake_imread, fake_build


def _parent_chain(*boxes: tuple[str, str, list[int] | None]) -> list[dict]:
    chain: list[dict] = []
    for control_type, name, bbox in boxes:
        node: dict = {"control_type": control_type, "name": name}
        if bbox is not None:
            node["bbox"] = bbox
        chain.append(node)
    return chain


def _uia_landmark_texts(count: int) -> list:
    """Usable UIA text boxes that do not cover ``(100, 100)``."""
    return [
        _detection_from_bbox(
            (10, 10 + i * 18, 40, 14),
            YOLO_CLASS_TEXT,
            text=f"附近{i:02d}",
            source="uia",
        )
        for i in range(count)
    ]
