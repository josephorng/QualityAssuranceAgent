"""select_mouse_target tests: EFP soft misses, YOLO/OCR fallbacks, and detection merging."""

from __future__ import annotations


import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global
from select_mouse_target_support import (
    _ocr_pending_for_boxes,
    _quiet_run_manager,
    _ui_change_fingerprint,
)


@pytest.mark.asyncio
async def test_uia_efp_soft_miss_empty_pool_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """uia_efp hub + poisoned CoreInput EFP + empty in-hub YOLO → keep hub."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_leaf = _detection_from_bbox(
        (100, 100, 200, 40),
        YOLO_CLASS_TEXT,
        text="控制台 系統 12 天前",
        source="uia",
    )
    finish_calls: list[int] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append(1)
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
            "_ocr_pending": [],
            "debug_layers": {},
        }
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_leaf],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_leaf, "landmark_efp_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「控制台」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「控制台 系統 12 天前」按鈕",
            click_window={
                "hwnd": 5,
                "title": "搜尋",
                "process_name": "SearchHost.exe",
                "rect": [0, 0, 600, 400],
            },
            vision_mode="uia",
            anchor_text="控制台 系統 12 天前",
            control_type="button",
            hub_source="uia_efp",
            recorded_efp_name="CoreInput",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (uia_leaf.cx, uia_leaf.cy)
    assert found[2]["selection_method"] == "landmark_efp_hit"
    # Initial deferred YOLO + EMPTY_IN_HUB_YOLO_MAX_EXTRA recaptures.
    assert len(finish_calls) == 1 + smt.EMPTY_IN_HUB_YOLO_MAX_EXTRA


@pytest.mark.asyncio
async def test_landmark_efp_hit_soft_miss_empty_pool_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """landmark_efp_hit + empty YOLO twin soft-miss must keep UIA without crash."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_hub = _detection_from_bbox(
        (2885, 649, 72, 22),
        YOLO_CLASS_TEXT,
        text="N16",
        source="uia",
    )
    finish_calls: list[int] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append(1)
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
            "_ocr_pending": [],
            "debug_layers": {},
        }
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_hub, "landmark_efp_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「16」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「N16」資料項目",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="N16",
            control_type="data_item",
            hub_source="uia_efp",
            recorded_efp_name="N16",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (uia_hub.cx, uia_hub.cy)
    assert found[2]["selection_method"] == "landmark_efp_hit"
    assert len(finish_calls) == 1 + smt.EMPTY_IN_HUB_YOLO_MAX_EXTRA


@pytest.mark.asyncio
async def test_empty_in_hub_yolo_retry_then_unique_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First in-hub pool empty; retry paints a unique twin text → subtarget hit."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_leaf = _detection_from_bbox(
        (100, 100, 200, 40),
        YOLO_CLASS_TEXT,
        text="控制台 系統 12 天前",
        source="uia",
    )
    twin_box = (110, 108, 40, 16)
    finish_n = {"n": 0}

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_n["n"] += 1
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        if finish_n["n"] == 1:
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
                "_ocr_pending": [],
                "debug_layers": {},
            }
            return [1], ["shot.png"], [(1, frame)], [], timing
        pending = _ocr_pending_for_boxes([(twin_box, YOLO_CLASS_TEXT)])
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
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_leaf],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_leaf, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("unique in-hub text must skip OCR")
        ),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「控制台」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「控制台 系統 12 天前」按鈕",
            click_window={
                "hwnd": 5,
                "title": "搜尋",
                "process_name": "SearchHost.exe",
                "rect": [0, 0, 600, 400],
            },
            vision_mode="uia",
            anchor_text="控制台 系統 12 天前",
            control_type="button",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (130, 116)  # center of twin_box
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert finish_n["n"] == 2  # empty first, then retry paints boxes


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_unique_element_skips_ocr_despite_text_nearby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nearby …文字 inflates OCR plan to both classes; one in-box 圖示 still skips OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes([((14, 14, 12, 12), YOLO_CLASS_ELEMENT)])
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
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique in-box 圖示 must skip OCR despite text nearby")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_row],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_row, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「資料夾」圖示，並點擊滑鼠一下。",
        nearby_objects=("「龜速的網域」文字",),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「龜速的網域|1」文字",
            click_window={
                "hwnd": 5,
                "title": "資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="龜速的網域|1",
            control_type="text",
        )
    assert found is not None
    assert found[0:2] == (20, 20)  # center of (14,14,12,12)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_unique_text_skips_ocr_despite_icon_nearby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nearby …圖示 inflates OCR plan to both classes; one in-box 文字 still skips OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_btn = _detection_from_bbox(
        (10, 10, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    text_box = (40, 14, 28, 13)
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        # Sibling icon inside the same UIA button must not force OCR.
        pending = _ocr_pending_for_boxes(
            [
                (text_box, YOLO_CLASS_TEXT),
                ((14, 14, 12, 12), YOLO_CLASS_ELEMENT),
            ]
        )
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
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique in-box 文字 must skip OCR despite icon nearby")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_btn],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_btn, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「取消」文字，並點擊滑鼠一下。",
        nearby_objects=("在「翻譯」圖示的左邊", "在「實心正方形」圖示的右邊"),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「取消」按鈕",
            click_window={
                "hwnd": 5,
                "title": "編輯電腦資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="取消",
            control_type="button",
        )
    assert found is not None
    assert found[0:2] == (54, 20)  # center of (40,14,28,13)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_multiple_texts_finishes_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two in-box text boxes → finish OCR to match 「取消」文字."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_btn = _detection_from_bbox(
        (10, 10, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    cancel_text = _detection_from_bbox(
        (40, 14, 28, 13), YOLO_CLASS_TEXT, text="取消", source="yolo"
    )
    other_text = _detection_from_bbox(
        (80, 14, 28, 13), YOLO_CLASS_TEXT, text="確定", source="yolo"
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes(
            [
                ((40, 14, 28, 13), YOLO_CLASS_TEXT),
                ((80, 14, 28, 13), YOLO_CLASS_TEXT),
            ]
        )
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
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(pendings, *, timing_base, vision_path=None):
        deferred_calls.append("finish_deferred")
        timing = dict(timing_base)
        timing["ocr_s"] = 0.02
        if vision_path is not None:
            timing["vision_path"] = vision_path
        return [cancel_text, other_text], timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_btn],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_btn, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「取消」文字，並點擊滑鼠一下。",
        nearby_objects=("在「翻譯」圖示的左邊",),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「取消」按鈕",
            click_window={
                "hwnd": 5,
                "title": "編輯電腦資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="取消",
            control_type="button",
        )
    assert found is not None
    assert found[0:2] == (cancel_text.cx, cancel_text.cy)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == ["finish_deferred"]


def test_pending_yolo_boxes_inside_uia_applies_offset() -> None:
    from cua_mcp.select_mouse_target import _pending_yolo_boxes_inside_uia

    uia = _detection_from_bbox(
        (100, 50, 80, 30), YOLO_CLASS_TEXT, text="row", source="uia"
    )
    # Image-local (10,10); with offset (100,50) → screen (110,60) inside UIA.
    pending = _ocr_pending_for_boxes(
        [((10, 10, 12, 12), YOLO_CLASS_ELEMENT)],
        coord_offset=(100, 50),
    )
    matched = _pending_yolo_boxes_inside_uia(uia, [pending], YOLO_CLASS_ELEMENT)
    assert len(matched) == 1
    assert matched[0].bbox == (110, 60, 12, 12)


def test_pending_yolo_detections_hydrates_unlabeled_geometry() -> None:
    """Deferred ocr_boxes become unlabeled YOLO dets; OCR is not finished."""
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_ELEMENT,
        YOLO_CLASS_TEXT,
        _pending_yolo_detections,
    )

    pending = _ocr_pending_for_boxes(
        [
            ((10, 10, 20, 12), YOLO_CLASS_TEXT),
            ((40, 50, 14, 14), YOLO_CLASS_ELEMENT),
            ((1, 1, 8, 8), YOLO_CLASS_INPUT),  # filtered out
        ],
        coord_offset=(100, 200),
    )
    dets = _pending_yolo_detections(
        [pending],
        class_ids=frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}),
    )
    assert len(dets) == 2
    assert dets[0].bbox == (110, 210, 20, 12)
    assert dets[0].source == "yolo"
    assert dets[0].text in (None, "")
    assert dets[0].class_id == YOLO_CLASS_TEXT
    assert dets[1].bbox == (140, 250, 14, 14)
    assert dets[1].class_id == YOLO_CLASS_ELEMENT
    # Pending left unfinished for soft-miss / subtarget OCR.
    assert len(pending.ocr_boxes) == 3


def test_constellation_yolo_dets_from_deferred_timing_near_synth() -> None:
    """Input-only yolo_raw timing still yields TEXT geometry from _ocr_pending."""
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_TEXT,
        _constellation_yolo_dets_from_deferred_timing,
        _findall_pool_near_synth,
    )

    # Image-local near synth (75,277) after offset (0,0).
    pending = _ocr_pending_for_boxes(
        [((65, 270, 20, 14), YOLO_CLASS_TEXT)],
        coord_offset=(0, 0),
    )
    timing = {
        "yolo_s": 0.5,
        # Returned finish candidates would be inputs only under defer_ocr.
        "_ocr_pending": [pending],
        "ocr_pending": [pending],
    }
    yolo_dets = _constellation_yolo_dets_from_deferred_timing(timing)
    assert len(yolo_dets) == 1
    assert yolo_dets[0].source == "yolo"
    assert yolo_dets[0].cx == 75
    assert yolo_dets[0].cy == 277

    toolbar = _detection_from_bbox(
        (206, 84, 40, 40), YOLO_CLASS_TEXT, text="貼上", source="uia"
    )
    pool = _findall_pool_near_synth(
        [toolbar, *yolo_dets],
        synth=(75, 277),
        k=20,
    )
    assert pool
    assert pool[0] is yolo_dets[0]
    assert pending.ocr_boxes  # OCR not finished


def test_uia_yolo_subtarget_preferred_class_from_hub_wrapper() -> None:
    from cua_mcp.select_mouse_target import _uia_yolo_subtarget_preferred_class

    assert _uia_yolo_subtarget_preferred_class("「取消」文字") == YOLO_CLASS_TEXT
    assert _uia_yolo_subtarget_preferred_class("「展開節點」圖示") == YOLO_CLASS_ELEMENT
    assert _uia_yolo_subtarget_preferred_class("輸入欄") is None


def test_unique_yolo_box_inside_uia_falls_back_to_debug_layers() -> None:
    """When deferred pending is empty, unique text still comes from debug_layers."""
    from cua_mcp.select_mouse_target import _unique_yolo_box_inside_uia

    uia = _detection_from_bbox(
        (1672, 174, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    vision_timing = {
        "debug_layers": {
            "yolo": [
                {"bbox": [1699, 179, 26, 14], "class_name": "text"},
                {"bbox": [1674, 177, 21, 21], "class_name": "element"},
            ]
        }
    }
    unique = _unique_yolo_box_inside_uia(uia, [], vision_timing, YOLO_CLASS_TEXT)
    assert unique is not None
    assert unique.bbox == (1699, 179, 26, 14)
    assert (unique.cx, unique.cy) == (1712, 186)


@pytest.mark.asyncio
async def test_uia_yolo_subtarget_unique_text_from_debug_layers_without_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel-button case: pending lost, but one debug-layer text still skips OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_btn = _detection_from_bbox(
        (1672, 174, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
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
            "uia_first_pending": True,
            # Intentionally no _ocr_pending — matches the live miss path.
            "debug_layers": {
                "yolo": [
                    {"bbox": [1699, 179, 26, 14], "class_name": "text"},
                    {"bbox": [1674, 177, 21, 21], "class_name": "element"},
                ]
            },
        }
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique debug-layer text must skip OCR")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_btn],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_btn, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「取消」文字，並點擊滑鼠一下。",
        nearby_objects=("在「翻譯」圖示的左邊",),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「取消」按鈕",
            click_window={
                "hwnd": 5,
                "title": "編輯電腦資產",
                "process_name": "app.exe",
                "rect": [92, 67, 1734, 746],
            },
            vision_mode="uia",
            anchor_text="取消",
            control_type="button",
        )
    assert found is not None
    assert found[0:2] == (1712, 186)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_without_fallback_still_skips_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure UIA hit with no yolo_ocr_fallback must not finish YOLO."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    uia_row = _detection_from_bbox(
        (20, 20, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    finish_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append("finish")
        raise AssertionError("UIA hit without fallback must skip YOLO")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_row],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_row, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    found = await smt.find_mouse_point(
        "（UIA）將滑鼠移到「記事本」文字",
        click_window={
            "hwnd": 5,
            "title": "記事本",
            "process_name": "notepad.exe",
            "rect": [0, 0, 200, 200],
        },
        vision_mode="uia",
        anchor_text="記事本",
        control_type="text",
    )
    assert found is not None
    assert found[0:2] == (uia_row.cx, uia_row.cy)
    assert found[2]["selection_method"] == "uia_first_unique"
    assert finish_calls == []


@pytest.mark.asyncio
async def test_uia_empty_constellation_desktop_uses_ocr_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty UIA + constellation must not raise click_window miss before YOLO."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    ocr = _detection_from_bbox(
        (80, 80, 40, 20), YOLO_CLASS_TEXT, text="WinMaster7 Console", source="ocr"
    )
    snapshots: list[int] = []
    finish_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_uia(_captured, _window):
        snapshots.append(1)
        return []

    def fake_finish(*_a, **_k):
        finish_calls.append("yolo")
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((200, 200, 3), dtype=np.uint8))],
            [ocr],
            {
                "capture_s": 0.01,
                "yolo_s": 0.1,
                "line_s": 0.0,
                "uia_input_s": 0.0,
                "uia_scrollbar_s": 0.0,
                "uia_text_s": 0.0,
                "ocr_s": 0.2,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.31,
            },
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_uia_only_detections_for_click_window", fake_uia)
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "landmark_efp_miss"),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: {"status": "skipped_desktop", "hwnd": 1},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )

    landmark_geometry = {
        "version": 1,
        "scale": 100.0,
        "landmarks": [{"label": "AnyDesk", "side": "right", "xy": [10.0, 10.0]}],
        "landmark_to_landmark": [],
        "landmark_to_target": [{"from": "AnyDesk", "dx": 0.5, "dy": 0.0}],
        "target_label": "WinMaster7 Console",
    }
    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）「WinMaster7 Console」文字",
        landmark_geometry=landmark_geometry,
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）「WinMaster7 Console」清單項目",
            click_window={
                "hwnd": 1,
                "title": "Program Manager",
                "process_name": "explorer.exe",
                "class_name": "Progman",
                "rect": [0, 0, 1918, 920],
            },
            vision_mode="uia",
            anchor_text="WinMaster7 Console",
            control_type="list_item",
            landmark_geometry=landmark_geometry,
            recorded_efp_name="WinMaster7 Console",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    # Phase 4: no budgeted FindAll snapshot for uia_efp identity.
    assert snapshots == []
    assert "yolo" in finish_calls
    assert found is not None
    assert found[2]["target_text"] == "WinMaster7 Console"
    assert found[2]["timing"]["vision_path"] == "yolo_ocr"


@pytest.mark.asyncio
async def test_uia_empty_non_desktop_missing_window_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from cua_mcp.select_mouse_target import CLICK_WINDOW_MISS_MESSAGE

    def fake_grab(*_a, **_k):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        raise ValueError(CLICK_WINDOW_MISS_MESSAGE)

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [])
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: {"status": "skipped_no_match"},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )

    with pytest.raises(ValueError, match="Recorded click_window is not on screen"):
        await smt.find_mouse_point(
            "（UIA）「文件」文字",
            click_window={
                "hwnd": 7,
                "title": "Missing App",
                "process_name": "app.exe",
                "class_name": "Chrome_WidgetWin_1",
                "rect": [0, 0, 800, 600],
            },
            vision_mode="uia",
            anchor_text="文件",
            control_type="text",
            landmark_geometry={
                "version": 1,
                "scale": 10.0,
                "landmarks": [],
                "landmark_to_landmark": [],
                "landmark_to_target": [],
            },
            recorded_efp_name="文件",
            recorded_efp_value="",
        )


@pytest.mark.asyncio
async def test_uia_empty_without_ocr_fallback_falls_through_to_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    ocr = _detection_from_bbox(
        (40, 40, 30, 16), YOLO_CLASS_TEXT, text="Chrome", source="ocr"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((100, 100, 3), dtype=np.uint8))],
            [ocr],
            {
                "capture_s": 0.01,
                "yolo_s": 0.1,
                "line_s": 0.0,
                "uia_input_s": 0.0,
                "uia_scrollbar_s": 0.0,
                "uia_text_s": 0.0,
                "ocr_s": 0.2,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.31,
            },
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [])
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: {"status": "already_on_screen", "hwnd": 5},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 100, 100),
    )

    found = await smt.find_mouse_point(
        "（UIA）「Chrome」清單項目",
        click_window={
            "hwnd": 5,
            "title": "Program Manager",
            "process_name": "explorer.exe",
            "class_name": "Progman",
            "rect": [0, 0, 100, 100],
        },
        vision_mode="uia",
        anchor_text="Chrome|1",
        control_type="list_item",
    )
    assert found is not None
    assert found[2]["target_text"] == "Chrome"
    assert found[2]["timing"]["vision_path"] == "yolo_ocr"


@pytest.mark.asyncio
async def test_ui_change_retry_preserves_ocr_fallback_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
        _yolo_ocr_fallback_slots,
    )

    seen: list[object] = []
    calls = {"attempt": 0}
    fb1 = YoloOcrMoveFallback(instruction="（YOLO+OCR）「一」文字")
    fb2 = YoloOcrMoveFallback(instruction="（YOLO+OCR）「二」文字")

    async def fake_attempt(*_a, **kwargs):
        calls["attempt"] += 1
        seen.append(kwargs.get("ocr_fallback"))
        if calls["attempt"] == 1:
            return None, _ui_change_fingerprint(0)
        return (11, 22, {"timing": {"select_phase": "select"}}), None

    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)
    patch_package_global(
        monkeypatch,
        smt,
        "_fresh_fingerprint_for_compare",
        lambda _cw: _ui_change_fingerprint(255),
    )
    patch_package_global(monkeypatch, smt, "_ui_change_mad", lambda _a, _b: 0.2)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )

    with bind_yolo_ocr_fallbacks([fb1, fb2]):
        found = await smt.find_mouse_point("將滑鼠移到「目標」文字")
        remaining = _yolo_ocr_fallback_slots.get()

    assert found is not None
    assert calls["attempt"] == 2
    assert seen == [fb1, fb1]
    assert remaining == [fb2]


@pytest.mark.asyncio
async def test_uia_hub_offset_onto_nested_icon_clicks_icon_center_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EFP textbox hub + offset that lands on the twin's nested icon.

    Recording names the UIA textbox with ``左方18個像素`` (click point on the
    nested OCR icon) while the YOLO twin names the icon. Replay must click the
    icon center, not icon center plus the hub-relative offset a second time.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    efp_name = "帳號|Textbox|txt_ID"
    hub = _detection_from_bbox(
        (903, 400, 150, 13),
        YOLO_CLASS_INPUT,
        text=efp_name,
        source="uia",
    )
    icon = _detection_from_bbox(
        (949, 398, 22, 22),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "空心圓圈、單選鈕"}],
        source="ocr",
    )
    assert (hub.cx - 18, hub.cy) == (960, 406)

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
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
            "_ocr_pending": [],
            "debug_layers": {"yolo": []},
        }
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [hub]
    )
    patch_package_global(
        monkeypatch,
        smt, "_try_uia_first_unique_select", lambda *_a, **_k: (hub, "hit")
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt, "_yolo_boxes_inside_uia_for_classes", lambda *_a, **_k: [icon]
    )
    # Live EFP at the icon center reports the textbox (it sits under the icon).
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda *_a, **_k: (efp_name, "", (903, 400, 150, 13)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空心圓圈、單選鈕」圖示（在輸入欄的裡面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「帳號|Textbox|txt_ID」文字所在的輸入欄"
            "左方18個像素的位置，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "登入系統",
                "process_name": "WM7Ldr.exe",
                "rect": [827, 359, 264, 153],
            },
            vision_mode="uia",
            anchor_text=efp_name,
            control_type="input",
            recorded_efp_name=efp_name,
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (icon.cx, icon.cy)


def test_offset_synth_lands_on_glyph_only_for_element_boxes() -> None:
    from cua_mcp import select_mouse_target as smt

    icon = _detection_from_bbox((949, 398, 22, 22), YOLO_CLASS_ELEMENT, source="ocr")
    text = _detection_from_bbox((949, 398, 22, 22), YOLO_CLASS_TEXT, source="ocr")
    assert smt._offset_synth_lands_on_glyph(icon, (960, 406))
    assert not smt._offset_synth_lands_on_glyph(icon, (940, 406))
    assert not smt._offset_synth_lands_on_glyph(icon, (971, 406))
    assert not smt._offset_synth_lands_on_glyph(text, (960, 406))
    assert not smt._offset_synth_lands_on_glyph(None, (960, 406))


@pytest.mark.asyncio
async def test_yolo_fallthrough_parents_miss_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR unique pick with matching Name/Value but wrong parents → no click."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    ocr = _detection_from_bbox(
        (970, 207, 118, 10),
        YOLO_CLASS_TEXT,
        text="LANNIE-W7X86\\Lannie",
        source="ocr",
    )
    recorded_parents = [
        {"control_type": "tree_item", "name": "Level2 row 17"},
        {"automation_id": "grid_Info"},
    ]

    def fake_finish(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.02,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.08,
        }
        frame = np.zeros((880, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [ocr], timing

    patch_package_global(
        monkeypatch,
        smt,
        "_grab_selected_monitors",
        lambda *_a, **_k: (
            [1],
            ["shot.png"],
            [(1, np.zeros((880, 1918, 3), dtype=np.uint8))],
            0.01,
        ),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "efp_path_miss"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    # Soft Name/Value so select_unique runs; parents still veto at final gate.
    patch_package_global(monkeypatch, smt, "_efp_gate_required_for_hub", lambda **_k: False)
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y, **_k: (
            "Value",
            "LANNIE-W7X86\\Lannie",
            (970, 207, 118, 10),
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: False,
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        smt,
        "similarity_match_required",
        lambda: True,
    )

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「LANNIE-W7X86\\Lannie」文字，並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「Value|LANNIE-W7X86\\Lannie」資料項目，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "神網7",
                "process_name": "WM7Ldr.exe",
                "rect": [-8, -8, 1934, 888],
            },
            vision_mode="uia",
            anchor_text="Value|LANNIE-W7X86\\Lannie",
            control_type="data_item",
            hub_source="uia_efp",
            recorded_efp_name="Value",
            recorded_efp_value="LANNIE-W7X86\\Lannie",
            recorded_efp_parents=recorded_parents,
        )
    assert found is None


@pytest.mark.asyncio
async def test_yolo_fallthrough_parents_agree_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR unique pick with matching Name/Value + parents → click."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    ocr = _detection_from_bbox(
        (580, 580, 118, 10),
        YOLO_CLASS_TEXT,
        text="LANNIE-W7X86\\Lannie",
        source="ocr",
    )
    recorded_parents = [
        {"control_type": "tree_item", "name": "Level2 row 17"},
    ]

    def fake_finish(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.02,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.08,
        }
        frame = np.zeros((880, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [ocr], timing

    patch_package_global(
        monkeypatch,
        smt,
        "_grab_selected_monitors",
        lambda *_a, **_k: (
            [1],
            ["shot.png"],
            [(1, np.zeros((880, 1918, 3), dtype=np.uint8))],
            0.01,
        ),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "efp_path_miss"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    patch_package_global(monkeypatch, smt, "_efp_gate_required_for_hub", lambda **_k: False)
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y, **_k: (
            "Value",
            "LANNIE-W7X86\\Lannie",
            tuple(ocr.bbox),
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: True,
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(monkeypatch, smt, "similarity_match_required", lambda: True)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「LANNIE-W7X86\\Lannie」文字，並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「Value|LANNIE-W7X86\\Lannie」資料項目，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "神網7",
                "process_name": "WM7Ldr.exe",
                "rect": [-8, -8, 1934, 888],
            },
            vision_mode="uia",
            anchor_text="Value|LANNIE-W7X86\\Lannie",
            control_type="data_item",
            hub_source="uia_efp",
            recorded_efp_name="Value",
            recorded_efp_value="LANNIE-W7X86\\Lannie",
            recorded_efp_parents=recorded_parents,
        )
    assert found is not None
    assert found[0:2] == (ocr.cx, ocr.cy)


def test_efp_identity_and_parents_agree_at_helpers() -> None:
    from cua_mcp import select_mouse_target as smt

    assert smt._recorded_efp_sidecar_present("Value", "x", None) is True
    assert smt._recorded_efp_sidecar_present(
        "", "", [{"control_type": "tree_item", "name": "Level2 row 17"}]
    ) is True
    assert smt._recorded_efp_sidecar_present("", "", None) is False
    assert smt._recorded_efp_sidecar_present("", "", []) is False

    assert (
        smt._efp_identity_and_parents_agree_at(
            1,
            2,
            recorded_efp_name=None,
            recorded_efp_value=None,
            recorded_efp_parents=None,
            require_name_value=True,
        )
        is True
    )


def test_efp_name_value_matches_accepts_url_value_with_new_session_params() -> None:
    """Constellation verify must not reject a hyperlink whose href only changed session tokens."""
    from cua_mcp.select_mouse_target import _efp_name_value_matches

    recorded = (
        "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&sxsrf=OLD:1"
        "&ei=OLD&start=90&ved=OLD"
    )
    live = (
        "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&sxsrf=NEW:2"
        "&ei=NEW&start=90&ved=NEW"
    )
    assert _efp_name_value_matches("第 10 頁", live, "第 10 頁", recorded) is True
    # Same name, different results page → still rejected.
    wrong_page = live.replace("start=90", "start=70")
    assert _efp_name_value_matches("第 10 頁", wrong_page, "第 10 頁", recorded) is False
    # Non-URL Value keeps strict equality.
    assert _efp_name_value_matches("Cell", "Red-Hat11", "Cell", "Red-Hat10") is False


def test_detect_mouse_targets_keeps_side_by_side_overlapping_elements_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Side-by-side icons overlapping by 1–2px stay separate instead of union-merging before OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    # Checkbox (15x15 at x=10..25) and adjacent folder (20x20 at x=23..43) overlap by 2px.
    xyxy = np.array(
        [
            [10, 20, 25, 35],
            [23, 18, 43, 38],
        ],
        dtype=np.int32,
    )
    scores = np.array([0.9, 0.9], dtype=np.float32)
    cls_ids = np.array([YOLO_CLASS_ELEMENT, YOLO_CLASS_ELEMENT], dtype=np.int64)

    seen_ocr_boxes: list[tuple[int, int, int, int]] = []

    def fake_recognize(_bgr, boxes, _modes, **_kwargs):
        seen_ocr_boxes.extend(boxes)
        return ["" for _ in boxes], 0, len(boxes)

    patch_package_global(monkeypatch, smt, "run_yolo_onnx_end2end", lambda *_a, **_k: (xyxy, scores, cls_ids))
    patch_package_global(monkeypatch, smt, "_recognize_ocr_boxes", fake_recognize)
    patch_package_global(monkeypatch, smt, "_retry_empty_unknown_icon_ocr", lambda *_a, **_k: 0)

    smt._detect_mouse_targets_from_bgr(bgr, refine_with_uia=False)

    assert set(seen_ocr_boxes) == {(10, 20, 15, 15), (23, 18, 20, 20)}
    assert len(seen_ocr_boxes) == 2
