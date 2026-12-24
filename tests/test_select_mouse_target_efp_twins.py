"""select_mouse_target tests: UIA hits with EFP checks, in-hub twins, and offsets."""

from __future__ import annotations


import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global
from select_mouse_target_support import (
    _FAR_LANDMARK_TWIN,
    _find_point_with_hub_twin,
    _ocr_pending_for_boxes,
    _quiet_run_manager,
)


@pytest.mark.asyncio
async def test_uia_hit_empty_efp_relative_offset_skips_yolo_subtarget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty recorded EFP + offset click commits hub+(dx,dy); no subtarget YOLO."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_quote = _detection_from_bbox(
        (940, 248, 133, 68),
        YOLO_CLASS_TEXT,
        text="引文",
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "empty-EFP relative-offset must not enter uia_yolo_subtarget YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_quote],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_quote, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「剪貼簿」文字左方10個像素、下方80個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「引文」清單項目左方931個像素的位置，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "文件1 - Word",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="引文",
            control_type="list_item",
            recorded_efp_name="",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (uia_quote.cx - 931, uia_quote.cy)
    assert found[2]["selection_method"] in ("hit", "uia_first_unique")
    assert found[2]["relative_offset"] == {"dx": -931, "dy": 0}


@pytest.mark.asyncio
async def test_uia_hit_offset_efp_synth_when_in_hub_pool_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-empty EFP + offset: empty in-hub YOLO pool still commits offset synth."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_quote = _detection_from_bbox(
        (940, 248, 133, 68),
        YOLO_CLASS_TEXT,
        text="引文",
        source="uia",
    )
    synth_x = int(uia_quote.cx) - 931
    synth_y = int(uia_quote.cy)

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        # Deferred OCR pending with no in-hub boxes → empty EFP pool.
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

    def fake_probe(x: int, y: int, *, point_probe_fn=None):
        del point_probe_fn
        if int(x) == synth_x and int(y) == synth_y:
            return "文件1", ""
        return "", ""

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_quote],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_quote, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_probe_efp_name_value_at", fake_probe)
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, (synth_x, synth_y), "synth_hit"),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「剪貼簿」文字左方10個像素、下方80個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「引文」清單項目左方931個像素的位置，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "文件1 - Word",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="引文",
            control_type="list_item",
            recorded_efp_name="文件1",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (synth_x, synth_y)
    assert found[2]["selection_method"] == "uia_yolo_subtarget_efp_synth"
    # Must not fall through to OCR twin 「剪貼簿」.
    assert "剪貼簿" not in str(found[2].get("anchor_instruction") or "")


@pytest.mark.asyncio
async def test_landmark_efp_synth_hit_commits_not_ocr_scrollbar_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excel DataItem: EFP-verified constellation synth must not adopt OCR twin.

    UIA-first returns ``landmark_efp_synth_hit`` (no FindAll leaf). The recorded
    YOLO twin is a grid scrollbar percent click — adopting it would miss the cell.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    synth_x, synth_y = 285, 356
    synth_det = smt._synth_detection_at_point((synth_x, synth_y), text="D2")
    uia_scrollbar = _detection_from_bbox(
        (19, 300, 1654, 672),
        YOLO_CLASS_SCROLLBAR,
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "EFP synth hit must not enter uia_yolo_subtarget / OCR twin YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_scrollbar],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (synth_det, "landmark_efp_synth_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到滾動條的24%處（在「A1」文字的下面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「D2」資料項目（在滾動條的裡面），並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="D2",
            control_type="data_item",
            recorded_efp_name="D2",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (synth_x, synth_y)
    assert found[2]["selection_method"] == "landmark_efp_synth_hit"
    # Kept UIA cell instruction; did not rewrite to YOLO scrollbar twin.
    assert "YOLO" not in str(found[2].get("anchor_instruction") or "")
    assert "24%" not in str(found[2].get("anchor_instruction") or "")
    assert found[2].get("track_percent") is None
    assert found[2].get("class_name") != "scrollbar"


@pytest.mark.asyncio
async def test_landmark_efp_neighbor_hit_commits_not_ocr_scrollbar_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excel DataItem neighbor EFP hit must not adopt OCR scrollbar twin."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hit_x, hit_y = 500, 340
    neighbor_det = smt._synth_detection_at_point((hit_x, hit_y), text="K10")
    uia_scrollbar = _detection_from_bbox(
        (19, 300, 1654, 672),
        YOLO_CLASS_SCROLLBAR,
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "EFP neighbor hit must not enter uia_yolo_subtarget / OCR twin YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_scrollbar],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (neighbor_det, "landmark_efp_neighbor_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到滾動條的42%處（在「A1」文字的下面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「K10」資料項目（在滾動條的裡面），並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="K10",
            control_type="data_item",
            recorded_efp_name="K10",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (hit_x, hit_y)
    assert found[2]["selection_method"] == "landmark_efp_neighbor_hit"
    assert "YOLO" not in str(found[2].get("anchor_instruction") or "")
    assert "42%" not in str(found[2].get("anchor_instruction") or "")
    assert found[2].get("track_percent") is None
    assert found[2].get("class_name") != "scrollbar"


@pytest.mark.asyncio
async def test_uia_data_item_name_hit_commits_not_ocr_scrollbar_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excel DataItem Name FindFirst hit must not adopt OCR scrollbar twin."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hit_x, hit_y = 2936, 641
    name_det = smt._detection_from_bbox(
        (2900, 630, 72, 22),
        YOLO_CLASS_TEXT,
        text="N15",
        source="uia",
        uia_control_type="data_item",
    )
    uia_scrollbar = _detection_from_bbox(
        (19, 300, 1654, 672),
        YOLO_CLASS_SCROLLBAR,
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "DataItem Name hit must not enter uia_yolo_subtarget / OCR twin YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_scrollbar],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (name_det, "uia_data_item_name_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到滾動條的42%處（在「A1」文字的下面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「N15」資料項目（在滾動條的裡面），並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="N15",
            control_type="data_item",
            recorded_efp_name="N15",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (hit_x, hit_y)
    assert found[2]["selection_method"] == "uia_data_item_name_hit"
    assert "YOLO" not in str(found[2].get("anchor_instruction") or "")
    assert "42%" not in str(found[2].get("anchor_instruction") or "")
    assert found[2].get("track_percent") is None
    assert found[2].get("class_name") != "scrollbar"


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_unique_element_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One in-box element under …圖示 → click it without finishing OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    element_box = (14, 14, 12, 12)
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes([(element_box, YOLO_CLASS_ELEMENT)])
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
        raise AssertionError("unique in-box element must skip OCR")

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
async def test_uia_hit_with_fallback_unique_text_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One in-box text under …文字 → click it without finishing OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    text_box = (40, 14, 50, 14)
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes([(text_box, YOLO_CLASS_TEXT)])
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
        raise AssertionError("unique in-box text must skip OCR")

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
        instruction="（YOLO+OCR）將滑鼠移到「龜速的網域」文字，並點擊滑鼠一下。",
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
    assert found[0:2] == (65, 21)  # center of (40,14,50,14)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_ambiguous_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two in-box elements → finish OCR; two matches → keep UIA center."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    icon_a = _detection_from_bbox(
        (14, 14, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    icon_b = _detection_from_bbox(
        (90, 14, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes(
            [
                ((14, 14, 12, 12), YOLO_CLASS_ELEMENT),
                ((90, 14, 12, 12), YOLO_CLASS_ELEMENT),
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
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(pendings, *, timing_base, vision_path=None):
        deferred_calls.append("finish_deferred")
        timing = dict(timing_base)
        timing["ocr_s"] = 0.02
        if vision_path is not None:
            timing["vision_path"] = vision_path
        return [icon_a, icon_b], timing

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
        instruction="（YOLO+OCR）將滑鼠移到「展開節點」圖示，並點擊滑鼠一下。",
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
    assert found[0:2] == (uia_row.cx, uia_row.cy)
    assert found[2]["selection_method"] == "uia_first_unique"
    assert deferred_calls == ["finish_deferred"]


def test_twin_anchor_fits_hub_geometry() -> None:
    from cua_mcp.select_mouse_target import _twin_anchor_fits_hub

    hub = (816, 559, 114, 111)
    assert not _twin_anchor_fits_hub(317, 0, hub)
    assert _twin_anchor_fits_hub(20, 0, hub)
    # Boundary is hub size plus the 12px gate pad.
    assert _twin_anchor_fits_hub(114 + 12, 0, hub)
    assert not _twin_anchor_fits_hub(114 + 13, 0, hub)
    assert _twin_anchor_fits_hub(0, -(111 + 12), hub)
    assert not _twin_anchor_fits_hub(0, 111 + 13, hub)
    # Unknown / degenerate hubs never reject.
    assert _twin_anchor_fits_hub(317, 0, None)
    assert _twin_anchor_fits_hub(317, 0, (0, 0, 0, 0))


def test_contain_twin_point_in_hub_edge_and_center() -> None:
    from cua_mcp.select_mouse_target import _contain_twin_point_in_hub

    hub = (816, 559, 114, 111)
    # Far offset is not a near miss: use the hub centre, never an edge pixel.
    assert _contain_twin_point_in_hub(1191, 629, hub) == (873, 614, "center")
    # Small overshoot clamps to the last hub pixel, not the neighbour's.
    assert _contain_twin_point_in_hub(935, 629, hub) == (929, 629, "edge")
    assert _contain_twin_point_in_hub(810, 560, hub) == (816, 560, "edge")


def test_select_in_hub_twin_variants() -> None:
    from cua_mcp.select_mouse_target import _select_in_hub_twin
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    far = YoloOcrMoveFallback(instruction=_FAR_LANDMARK_TWIN)
    near = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「資料夾」圖示，並點擊滑鼠一下。"
    )

    # Legacy recording: far anchor rejected, in-hub anchor kept.
    assert _select_in_hub_twin(far, hub)[0] is None
    assert _select_in_hub_twin(near, hub)[0] is near
    # Recording with an in_hub_twin uses only that twin.
    with_in_hub = YoloOcrMoveFallback(
        instruction=_FAR_LANDMARK_TWIN, in_hub=near, in_hub_checked=True
    )
    assert _select_in_hub_twin(with_in_hub, hub)[0] is near
    # Recording made with in-hub twins but none usable: skip the twin.
    checked_only = YoloOcrMoveFallback(
        instruction=near.instruction, in_hub_checked=True
    )
    twin, reason = _select_in_hub_twin(checked_only, hub)
    assert twin is None and "no in-hub twin" in reason
    assert _select_in_hub_twin(None, hub)[0] is None


@pytest.mark.asyncio
async def test_far_landmark_twin_does_not_misclick_tile_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """「LINE」+317px twin on a 114x111 tile must click inside the tile."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    label_box = (845, 621, 58, 16)  # the tile's own label, sole text box
    found, finish_calls, deferred_calls, uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(instruction=_FAR_LANDMARK_TWIN),
        hub_bbox=hub,
        boxes=[(label_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    x, y = found[0], found[1]
    assert (x, y) == (uia_row.cx, uia_row.cy)
    assert hub[0] <= x < hub[0] + hub[2]
    assert hub[1] <= y < hub[1] + hub[3]
    assert finish_calls == []
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_in_hub_twin_overrides_far_whole_screen_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded in_hub_twin is used even when the whole-screen twin is far."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    label_box = (845, 621, 58, 16)
    in_hub = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「檔案總管」文字，並點擊滑鼠一下。"
    )
    found, finish_calls, deferred_calls, _uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction=_FAR_LANDMARK_TWIN, in_hub=in_hub, in_hub_checked=True
        ),
        hub_bbox=hub,
        boxes=[(label_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert found[0:2] == (874, 629)  # centre of the sole in-hub text box
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert finish_calls == ["finish"]
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_checked_recording_without_in_hub_twin_keeps_uia_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No usable in-hub anchor was recorded: keep the UIA hit, skip the twin."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    found, finish_calls, deferred_calls, uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction="（YOLO+OCR）將滑鼠移到「檔案總管」文字，並點擊滑鼠一下。",
            in_hub_checked=True,
        ),
        hub_bbox=hub,
        boxes=[((845, 621, 58, 16), YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert found[0:2] == (uia_row.cx, uia_row.cy)
    assert finish_calls == []
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_unique_box_in_hub_offset_still_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A twin offset that stays in the hub keeps the unique-box OCR skip."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (10, 10, 120, 28)
    text_box = (14, 14, 40, 14)  # centre (34, 21); +30px stays inside the hub
    found, finish_calls, deferred_calls, _uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction=(
                "（YOLO+OCR）將滑鼠移到「龜速」文字右方30個像素的位置，並點擊滑鼠一下。"
            )
        ),
        hub_bbox=hub,
        boxes=[(text_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert found[0:2] == (64, 21)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert finish_calls == ["finish"]
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_unique_box_offset_leaving_hub_runs_ocr_instead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offset fits the hub size but the box position pushes it out: run OCR."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (10, 10, 120, 28)
    text_box = (100, 14, 50, 14)  # centre (125, 21); +100px leaves the hub
    found, finish_calls, deferred_calls, _uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction=(
                "（YOLO+OCR）將滑鼠移到「龜速」文字右方100個像素的位置，並點擊滑鼠一下。"
            )
        ),
        hub_bbox=hub,
        boxes=[(text_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert finish_calls == ["finish"]
    assert deferred_calls == ["finish_deferred"]
    assert hub[0] <= found[0] < hub[0] + hub[2]
    assert hub[1] <= found[1] < hub[1] + hub[3]


@pytest.mark.asyncio
async def test_uia_efp_hit_coreinput_soft_miss_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified uia_efp hub + CoreInput EFP soft-miss must keep hub center."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_leaf = _detection_from_bbox(
        (697, 114, 788, 56),
        YOLO_CLASS_TEXT,
        text="控制台 系統 12 天前",
        source="uia",
    )
    # Two TEXT boxes → unique-box impossible; OCR labels miss twin.
    text_a = (760, 127, 42, 14)
    text_b = (760, 146, 25, 12)
    pane_fallback = _detection_from_bbox(
        (675, 49, 832, 810),
        YOLO_CLASS_TEXT,
        text="CoreInput",
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        pending = _ocr_pending_for_boxes(
            [(text_a, YOLO_CLASS_TEXT), (text_b, YOLO_CLASS_TEXT)]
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
            "debug_layers": {
                "yolo": [
                    {"bbox": list(text_a), "class_name": "text"},
                    {"bbox": list(text_b), "class_name": "text"},
                ]
            },
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_verify(pool, *, synth, geom_det, recorded_name, recorded_value, **_k):
        # Return a det whose center will be snapped via leaf probe to pane.
        return pane_fallback, (pane_fallback.cx, pane_fallback.cy), "hit"

    def fake_probe(x: int, y: int):
        return ("CoreInput", "", (675, 49, 832, 810))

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
        lambda *_a, **_k: (uia_leaf, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base, **_k: (
            [
                _detection_from_bbox(
                    text_a, YOLO_CLASS_TEXT, text="系統", source="ocr"
                ),
                _detection_from_bbox(
                    text_b, YOLO_CLASS_TEXT, text="天前", source="ocr"
                ),
            ],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(monkeypatch, smt, "_verify_geometry_candidates_with_efp", fake_verify)
    patch_package_global(monkeypatch, smt, "_probe_efp_leaf_at", fake_probe)
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: True,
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
                "rect": [662, 36, 858, 884],
            },
            vision_mode="uia",
            anchor_text="控制台 系統 12 天前",
            control_type="button",
            hub_source="uia_efp",
            recorded_efp_name="CoreInput",
            recorded_efp_value="",
        )
    assert found is not None
    # Must keep efp_path hub center — not CoreInput pane [1091, 454].
    assert found[0:2] == (uia_leaf.cx, uia_leaf.cy)
    assert found[2]["selection_method"] == "efp_path_hit"
    assert found[1] != 454


@pytest.mark.asyncio
async def test_efp_path_hit_unique_twin_applies_twin_relative_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """event_002 shape: list_item hub + unique text twin + 右方79個像素."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    # Hub list item; twin text centered 40px left of hub center so +79 stays inside.
    hub = _detection_from_bbox(
        (2050, 171, 225, 179),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    twin_bbox = (2160, 240, 40, 20)  # center (2180, 250); hub center (2162, 260)
    twin = _detection_from_bbox(
        twin_bbox, YOLO_CLASS_TEXT, text="空自活頁簿", source="ocr"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 3840, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        pending = _ocr_pending_for_boxes([(twin_bbox, YOLO_CLASS_TEXT)])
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
            "debug_layers": {
                "yolo": [{"bbox": list(twin_bbox), "class_name": "text"}]
            },
        }
        frame = np.zeros((1080, 3840, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (hub, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base: ([twin], {**timing_base, "ocr_s": 0.02}),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda pool, *, synth, geom_det, recorded_name, recorded_value, **_k: (
            (pool[0], (pool[0].cx, pool[0].cy), "hit") if pool else (None, None, "miss")
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方79個像素的位置，"
            "並點擊滑鼠一下。"
        ),
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 3840, 1080],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    gx, gy, meta = found
    assert meta["selection_method"] in (
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
    )
    assert meta["image_center"] == {"x": twin.cx, "y": twin.cy}
    assert meta["relative_offset"] == {"dx": 79, "dy": 0}
    assert (gx, gy) == (twin.cx + 79, twin.cy)
    assert smt._leaf_bbox_contains_point(hub.bbox, gx, gy)


@pytest.mark.asyncio
async def test_efp_path_hit_twin_offset_clamped_into_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Twin offset that slightly overshoots the hub is clamped to the last hub pixel."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub = _detection_from_bbox(
        (100, 100, 100, 100),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    twin_bbox = (120, 140, 20, 20)  # center (130, 150)
    twin = _detection_from_bbox(
        twin_bbox, YOLO_CLASS_TEXT, text="空自活頁簿", source="ocr"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        pending = _ocr_pending_for_boxes([(twin_bbox, YOLO_CLASS_TEXT)])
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
            "debug_layers": {
                "yolo": [{"bbox": list(twin_bbox), "class_name": "text"}]
            },
        }
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (hub, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base, vision_path=None: (
            [twin],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda pool, *, synth, geom_det, recorded_name, recorded_value, **_k: (
            (pool[0], (pool[0].cx, pool[0].cy), "hit") if pool else (None, None, "miss")
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方80個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    gx, gy, meta = found
    assert meta["selection_method"] in (
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
    )
    assert smt._leaf_bbox_contains_point(hub.bbox, gx, gy)
    # Twin x 130 + 80 = 210 overshoots by 11px: clamped to the last hub pixel
    # (x + w - 1 = 199), not the neighbouring element's first pixel.
    assert gx == 199
    assert gy == twin.cy


@pytest.mark.asyncio
async def test_efp_path_hit_no_unique_twin_clears_twin_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous in-hub texts + twin fallback offset → hub center, not hub+79."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub = _detection_from_bbox(
        (100, 100, 200, 80),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    text_a = (110, 110, 40, 20)
    text_b = (160, 110, 40, 20)

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        pending = _ocr_pending_for_boxes(
            [(text_a, YOLO_CLASS_TEXT), (text_b, YOLO_CLASS_TEXT)]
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
            "debug_layers": {
                "yolo": [
                    {"bbox": list(text_a), "class_name": "text"},
                    {"bbox": list(text_b), "class_name": "text"},
                ]
            },
        }
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (hub, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base: (
            [
                _detection_from_bbox(
                    text_a, YOLO_CLASS_TEXT, text="系統", source="ocr"
                ),
                _detection_from_bbox(
                    text_b, YOLO_CLASS_TEXT, text="天前", source="ocr"
                ),
            ],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方79個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (hub.cx, hub.cy)
    assert found[2]["selection_method"] == "efp_path_hit"
    assert found[2]["relative_offset"] == {"dx": 0, "dy": 0}


@pytest.mark.asyncio
async def test_anchor_efp_pick_unique_twin_applies_twin_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """anchor_efp_pick hub + unique in-hub twin → twin center + twin offset."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub = _detection_from_bbox(
        (100, 100, 200, 100),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    twin = _detection_from_bbox(
        (140, 130, 40, 20),
        YOLO_CLASS_TEXT,
        text="空自活頁簿",
        source="ocr",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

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
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [hub, twin], timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "miss"),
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
        lambda pool, *, synth, geom_det, recorded_name, recorded_value, **_k: (
            hub,
            (hub.cx, hub.cy),
            "hit",
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y, **_k: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: True,
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方20個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    gx, gy, meta = found
    assert meta["selection_method"] in (
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
    )
    assert meta["image_center"] == {"x": twin.cx, "y": twin.cy}
    assert meta["relative_offset"] == {"dx": 20, "dy": 0}
    assert (gx, gy) == (twin.cx + 20, twin.cy)
    assert smt._leaf_bbox_contains_point(hub.bbox, gx, gy)
