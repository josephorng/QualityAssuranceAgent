"""Shared helpers and fixtures for the select_mouse_target tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
)
from cua_mcp.select_ui_element import (
    UiDetection,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global


def _pattern_bgr(height: int, width: int) -> "np.ndarray":
    import numpy as np

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(width, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.arange(height, dtype=np.uint8)[:, None]
    return image


def _install_cached_detect_fakes(
    monkeypatch: pytest.MonkeyPatch,
    frames: list["np.ndarray"],
    ocr_calls: list[list[tuple[int, int, int, int]]],
    labels: dict[str, str],
) -> None:
    import numpy as np

    pending = list(frames)

    def fake_yolo(*_args, **_kwargs):
        xyxy = pending.pop(0)
        scores = np.ones((len(xyxy),), dtype=np.float32)
        class_ids = np.full((len(xyxy),), YOLO_CLASS_TEXT, dtype=np.int32)
        return xyxy, scores, class_ids

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        copied = [tuple(int(v) for v in box) for box in boxes]
        ocr_calls.append(copied)
        return [[labels["text"]] for _ in copied]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        fake_yolo,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )


def _patch_detect_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "fit_scrollbar_bboxes_to_arrow_controls",
        "create_scrollbars_from_arrow_pairs",
        "drop_scrollbars_without_arrow_ends",
        "merge_overlapping_scrollbars",
        "relabel_caption_button_detections",
    ):
        monkeypatch.setattr(
            f"cua_mcp.select_mouse_target.{name}",
            lambda cands, **_k: cands,
        )


def _scrollbar_track_probe(name: str):
    """Point probe shaped like ``_scrollbar_identity_probe`` (ScrollBar track hit)."""

    def _probe(x: int, y: int):
        return ("", (2270, 737, 26, 764), "scrollbar", name, "")

    return _probe


def _asset_grid_checkbox_anchors() -> list[UiDetection]:
    """資產設備 grid checkboxes from 7_7.log: select-all header, then five row boxes."""
    return [
        _detection_from_bbox(
            bbox, YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "方框、矩形框線"}]
        )
        for bbox in (
            (264, 94, 14, 15),  # select-all header, center (271,101)
            (268, 114, 16, 15),  # test1 row, center (276,121)
            (269, 139, 14, 14),
            (269, 160, 14, 15),
            (269, 184, 14, 14),
            (269, 207, 14, 14),
        )
    ]


def _nine_nearby_hints() -> list[str]:
    return [
        "在「財產編號」文字的右邊",
        "在「192.168.11.101」文字的上面",
        "在「Lannie」文字的下面",
        "在「機殼序號」文字的右上方",
        "在「取消」文字的左下方",
        "在「保管人」文字的右下方",
        "在「放置地點」文字的右上方",
        "在「尺寸」文字的右下方",
        "在「備註」文字的下面",
    ]


def _install_find_mouse_point_fakes(
    monkeypatch: pytest.MonkeyPatch,
    detections: list[UiDetection],
    *,
    pick,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    def fake_parse(instruction: str):
        return ("「網格檢視」圖示", 0, 0, [], None, 0, None)

    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(monkeypatch, smt, "selected_eye_monitor_indices", lambda: [1])
    patch_package_global(monkeypatch, smt, "active_monitor_offset", lambda *_a, **_k: (0, 0))
    patch_package_global(
        monkeypatch,
        smt,
        "grab_monitor_bgr",
        lambda *_a, **_k: (1, np.zeros((500, 500, 3), dtype=np.uint8)),
    )
    patch_package_global(monkeypatch, smt, "imwrite_bgr", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_collect_monitor_detections", lambda *_a, **_k: detections)
    monkeypatch.setattr(
        "cua_mcp.gemma_roi_refine.pick_candidate_with_gemma",
        pick,
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )


def _grid_icon_scene(*, second_icon: bool) -> list[UiDetection]:
    target = _detection_from_bbox(
        (200, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    detections = [target]
    if second_icon:
        detections.append(
            _detection_from_bbox(
                (230, 96, 16, 16),
                YOLO_CLASS_ELEMENT,
                icons=[{"chinese_id": "側邊欄"}],
            )
        )
    detections.extend(
        [
            _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot"),
            _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天"),
        ]
    )
    return detections


_GRID_NEARBY = [
    "在「Copilot」文字的右邊",
    "在「新聊天」文字的右上方",
]


def _tied_icon_scene() -> list[UiDetection]:
    """Two icons at the same distance from both landmarks."""
    return [
        _detection_from_bbox(
            (200, 80, 16, 16),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": "垂直更多"}],
        ),
        _detection_from_bbox(
            (200, 180, 16, 16),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": "側邊欄"}],
        ),
        _detection_from_bbox((20, 70, 40, 160), YOLO_CLASS_TEXT, text="Copilot"),
        _detection_from_bbox((800, 70, 40, 160), YOLO_CLASS_TEXT, text="視窗"),
    ]


_TIED_NEARBY = [
    "在「Copilot」文字的右邊",
    "在「視窗」文字的左邊",
]


def _ui_change_fingerprint(value: int = 0):
    import numpy as np

    from cua_mcp.select_mouse_target import _UiChangeFingerprint

    return _UiChangeFingerprint(
        monitor_index=1,
        bgr=np.full((40, 40, 3), int(value), dtype=np.uint8),
        roi_xywh=None,
        source="full_monitor",
    )


def _geometry_landmark_scene(*, include_target: bool) -> list[UiDetection]:
    """Landmarks at (10,10)/(110,10)/(10,110); optional input near (60,60)."""
    dets = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="eee"),
        _detection_from_bbox((100, 0, 20, 20), YOLO_CLASS_TEXT, text="晴時多雲"),
        _detection_from_bbox((0, 100, 20, 20), YOLO_CLASS_TEXT, text="Ln1"),
    ]
    if include_target:
        dets.insert(
            0,
            _detection_from_bbox((50, 50, 20, 20), YOLO_CLASS_INPUT, text=""),
        )
    return dets


def _recorded_input_geometry() -> dict:
    from src.recorder.landmark_geometry import build_landmark_geometry
    from src.common.nearby_side import NearbyHint, Side

    vision = {
        "used_vision": True,
        "local_cursor": [60, 60],
        "candidates": [
            {
                "bbox": [50, 50, 20, 20],
                "class_name": "input",
                "text": "",
                "icons": [],
            },
            {
                "bbox": [0, 0, 20, 20],
                "class_name": "text",
                "text": "eee",
                "icons": [],
            },
            {
                "bbox": [100, 0, 20, 20],
                "class_name": "text",
                "text": "晴時多雲",
                "icons": [],
            },
            {
                "bbox": [0, 100, 20, 20],
                "class_name": "text",
                "text": "Ln1",
                "icons": [],
            },
        ],
    }
    geom = build_landmark_geometry(
        vision,
        [
            NearbyHint("「eee」文字", Side.LEFT),
            NearbyHint("「晴時多雲」文字", Side.RIGHT),
            NearbyHint("「Ln1」文字", Side.BELOW),
        ],
        target_label="輸入欄",
    )
    assert geom is not None
    return geom


_GEOMETRY_NEARBY = [
    "在「eee」文字的左邊",
    "在「晴時多雲」文字的右邊",
    "在「Ln1」文字的上面",
]


def _recorded_linux_text_geometry() -> dict:
    """Constellation for tree label near (60,60) with the same landmark layout."""
    from src.recorder.landmark_geometry import build_landmark_geometry
    from src.common.nearby_side import NearbyHint, Side

    vision = {
        "used_vision": True,
        "local_cursor": [60, 60],
        "candidates": [
            {
                "bbox": [45, 54, 30, 12],
                "class_name": "text",
                "text": "Linux",
                "icons": [],
            },
            {
                "bbox": [0, 0, 20, 20],
                "class_name": "text",
                "text": "eee",
                "icons": [],
            },
            {
                "bbox": [100, 0, 20, 20],
                "class_name": "text",
                "text": "晴時多雲",
                "icons": [],
            },
            {
                "bbox": [0, 100, 20, 20],
                "class_name": "text",
                "text": "Ln1",
                "icons": [],
            },
        ],
    }
    geom = build_landmark_geometry(
        vision,
        [
            NearbyHint("「eee」文字", Side.LEFT),
            NearbyHint("「晴時多雲」文字", Side.RIGHT),
            NearbyHint("「Ln1」文字", Side.BELOW),
        ],
        target_label="「Linux」文字",
    )
    assert geom is not None
    return geom


def _recorded_offset_geometry() -> dict:
    """Constellation for empty-space click near (60,60) with 「字型」 as a landmark."""
    from src.recorder.landmark_geometry import build_landmark_geometry
    from src.common.nearby_side import NearbyHint, Side

    vision = {
        "used_vision": True,
        "local_cursor": [60, 60],
        "candidates": [
            {
                "bbox": [40, 40, 20, 20],
                "class_name": "text",
                "text": "字型",
                "icons": [],
            },
            {
                "bbox": [0, 0, 20, 20],
                "class_name": "text",
                "text": "eee",
                "icons": [],
            },
            {
                "bbox": [100, 0, 20, 20],
                "class_name": "text",
                "text": "晴時多雲",
                "icons": [],
            },
            {
                "bbox": [0, 100, 20, 20],
                "class_name": "text",
                "text": "Ln1",
                "icons": [],
            },
        ],
    }
    geom = build_landmark_geometry(
        vision,
        [
            NearbyHint("「字型」文字", None),
            NearbyHint("「eee」文字", Side.LEFT),
            NearbyHint("「晴時多雲」文字", Side.RIGHT),
            NearbyHint("「Ln1」文字", Side.BELOW),
        ],
        target_label="「字型」文字右方12個像素、下方49個像素的位置",
    )
    assert geom is not None
    return geom


def _quiet_run_manager() -> object:
    return type(
        "M",
        (),
        {
            "require_paths": staticmethod(
                lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
            ),
            "log_info": staticmethod(lambda *_a, **_k: None),
        },
    )()


def _ocr_pending_for_boxes(
    boxes: list[tuple[tuple[int, int, int, int], int]],
    *,
    coord_offset: tuple[int, int] = (0, 0),
):
    """Minimal deferred OCR pending for UIA+fallback skip-OCR tests."""
    import numpy as np

    from cua_mcp.select_mouse_target import _MouseOcrPending

    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    ocr_boxes = [bbox for bbox, _cls in boxes]
    ocr_class_id_list = [cls for _bbox, cls in boxes]
    return _MouseOcrPending(
        bgr=frame,
        ocr_boxes=ocr_boxes,
        ocr_class_id_list=ocr_class_id_list,
        partial_candidates=[],
        used_uia_scrollbar=False,
        coord_offset=coord_offset,
        ocr_cache_key=1,
        ocr_wanted=frozenset(ocr_class_id_list),
        yolo_s=0.05,
        line_s=0.0,
        uia_input_s=0.0,
        uia_scrollbar_s=0.0,
        uia_text_s=0.0,
        vision_started=0.0,
        uia_text_orphans=0,
        uia_text_ocr_skipped=0,
        ocr_roi=None,
        ocr_roi_pad=0,
        refine_with_uia=False,
        yolo_box_count=len(boxes),
        input_box_count=0,
        debug_layers={},
    )


_FAR_LANDMARK_TWIN = (
    "（YOLO+OCR）將滑鼠移到「LINE」文字右方317個像素的位置，並點擊滑鼠一下。"
)


async def _find_point_with_hub_twin(
    monkeypatch: pytest.MonkeyPatch,
    fallback,
    *,
    hub_bbox: tuple[int, int, int, int],
    boxes: list[tuple[tuple[int, int, int, int], int]],
    deferred_result: list | None = None,
):
    """Run ``find_mouse_point`` on a UIA hub with in-hub YOLO boxes.

    Returns ``(found, finish_calls, deferred_calls)``. ``finish_calls`` counts
    subtarget YOLO passes; ``deferred_calls`` counts OCR finishes.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import bind_yolo_ocr_fallbacks

    uia_row = _detection_from_bbox(
        hub_bbox, YOLO_CLASS_TEXT, text="Launch 檔案總管", source="uia"
    )
    finish_calls: list[str] = []
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append("finish")
        pending = _ocr_pending_for_boxes(boxes)
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(pendings, *, timing_base, vision_path=None):
        deferred_calls.append("finish_deferred")
        timing = dict(timing_base)
        if vision_path is not None:
            timing["vision_path"] = vision_path
        return list(deferred_result or []), timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [uia_row]
    )
    patch_package_global(
        monkeypatch,
        smt, "_try_uia_first_unique_select", lambda *_a, **_k: (uia_row, "hit")
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「Launch 檔案總管」超連結",
            click_window={
                "hwnd": 5,
                "title": "搜尋",
                "process_name": "SearchHost.exe",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="Launch 檔案總管",
            control_type="hyperlink",
        )
    return found, finish_calls, deferred_calls, uia_row
