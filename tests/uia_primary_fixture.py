"""event_002-shaped candidates: EFP textbox with a nested OCR radio icon.

Shared by the UIA-primary tests. The click lands on the OCR icon
``空心圓圈、單選鈕`` inside the injected EFP Input ``帳號|Textbox|txt_ID``.
"""

from __future__ import annotations

import copy
from typing import Any

CLICK_XY = (960, 409)
EFP_NAME = "帳號|Textbox|txt_ID"
ICON_LABEL = "空心圓圈、單選鈕"


def _cand(
    bbox: list[int],
    class_name: str,
    *,
    text: str | None = None,
    icons: list[dict[str, Any]] | None = None,
    source: str = "ocr",
) -> dict[str, Any]:
    x, y, w, h = bbox
    return {
        "bbox": bbox,
        "center": [x + w // 2, y + h // 2],
        "class_name": class_name,
        "text": text,
        "icons": icons,
        "source": source,
        "spatial_region_rank": 0,
    }


def icon_candidate() -> dict[str, Any]:
    return _cand(
        [949, 398, 22, 22],
        "element",
        text="",
        icons=[{"chinese_id": ICON_LABEL}],
        source="ocr",
    )


def efp_input_candidate() -> dict[str, Any]:
    return _cand([903, 400, 150, 13], "input", text=EFP_NAME, source="uia_efp")


def yolo_input_candidate() -> dict[str, Any]:
    return _cand([897, 394, 159, 26], "input", source="yolo")


def _peers() -> list[dict[str, Any]]:
    return [
        _cand([895, 432, 164, 23], "input", source="yolo"),
        _cand([994, 477, 26, 13], "text", text="取消"),
        _cand(
            [1063, 439, 15, 11],
            "element",
            text="",
            icons=[{"chinese_id": "顯示"}],
        ),
        _cand([914, 477, 25, 12], "text", text="確定"),
        _cand([833, 361, 50, 14], "text", text="登入系統"),
        _cand([840, 398, 25, 13], "text", text="帳號"),
        _cand([840, 435, 25, 13], "text", text="密碼"),
    ]


def yolo_ocr_candidates() -> list[dict[str, Any]]:
    """Pure YOLO/OCR candidates (no injected EFP peer), as the twin sees them."""
    return copy.deepcopy([icon_candidate(), yolo_input_candidate(), *_peers()])


def uia_candidates() -> list[dict[str, Any]]:
    """UIA-path candidates: EFP peer injected ahead of the YOLO/OCR detections."""
    return copy.deepcopy(
        [efp_input_candidate(), icon_candidate(), yolo_input_candidate(), *_peers()]
    )


def uia_vision(*, with_twin: bool = True) -> dict[str, Any]:
    vision: dict[str, Any] = {
        "used_vision": True,
        "vision_path": "uia",
        "local_cursor": CLICK_XY,
        # Deliberately unordered: icon first, as raw ranking may produce.
        "candidates": copy.deepcopy(
            [icon_candidate(), efp_input_candidate(), yolo_input_candidate(), *_peers()]
        ),
    }
    if with_twin:
        vision["yolo_ocr_fallback_vision"] = {
            "used_vision": True,
            "vision_path": "yolo_ocr",
            "local_cursor": CLICK_XY,
            "candidates": yolo_ocr_candidates(),
        }
    return vision
