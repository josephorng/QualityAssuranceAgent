"""select_mouse_target tests: nearby prefilters, collecting detections, and resolving mouse points."""

from __future__ import annotations

from pathlib import Path

import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
    _prefilter_anchors_by_nearby,
)
from cua_mcp.select_ui_element import (
    _format_ui_candidates_relational,
)
from cua_mcp.yolo_onnx import (
    PICKER_CLASS_UNKNOWN,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global
from select_mouse_target_support import (
    _GRID_NEARBY,
    _grid_icon_scene,
    _install_find_mouse_point_fakes,
    _nine_nearby_hints,
)


def test_prefilter_anchors_by_nearby_relaxes_side_when_none_match() -> None:
    from src.common.nearby_side import NearbyHint, Side

    anchor = _detection_from_bbox((120, 40, 20, 20), YOLO_CLASS_ELEMENT, text="框")
    landmark = _detection_from_bbox((90, 40, 20, 20), YOLO_CLASS_TEXT, text="標籤")
    # Required LEFT but geometry is RIGHT → relax to label-only.
    kept = _prefilter_anchors_by_nearby(
        [anchor],
        [landmark],
        [NearbyHint(label="「標籤」文字", side=Side.LEFT)],
    )
    assert kept == [anchor]


def test_nearby_landmark_coverage_counts_distinct_hints() -> None:
    from cua_mcp.select_mouse_target import _nearby_landmark_coverage

    hints = _nine_nearby_hints()
    stray = [_detection_from_bbox((96, 493, 8, 13), YOLO_CLASS_TEXT, text="財產編號")]
    covered, total = _nearby_landmark_coverage(stray, hints)
    assert (covered, total) == (1, 9)

    three = [
        _detection_from_bbox((10, 10, 20, 12), YOLO_CLASS_TEXT, text="財產編號"),
        _detection_from_bbox((10, 40, 20, 12), YOLO_CLASS_TEXT, text="Lannie"),
        _detection_from_bbox((10, 70, 20, 12), YOLO_CLASS_TEXT, text="取消"),
    ]
    covered, total = _nearby_landmark_coverage(three, hints)
    assert (covered, total) == (3, 9)

    two_hints = ["在「財產編號」文字的右邊", "在「尺寸」文字的下面"]
    covered, total = _nearby_landmark_coverage(stray, two_hints)
    assert (covered, total) == (1, 2)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_continues_with_partial_nearby_landmarks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse nearby coverage must not block replay when the anchor is unique."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「財產編號」文字", 0, 0, [], None, 0, None)

    detections = [
        _detection_from_bbox((40, 40, 40, 14), YOLO_CLASS_TEXT, text="財產編號"),
        _detection_from_bbox((96, 493, 8, 13), YOLO_CLASS_TEXT, text="僅一附近"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「財產編號」文字",
            nearby_objects=_nine_nearby_hints(),
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_continues_with_three_landmarks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「財產編號」文字", 0, 0, [], None, 0, None)

    detections = [
        _detection_from_bbox((40, 40, 40, 14), YOLO_CLASS_TEXT, text="財產編號"),
        _detection_from_bbox((10, 80, 30, 12), YOLO_CLASS_TEXT, text="Lannie"),
        _detection_from_bbox((10, 110, 20, 12), YOLO_CLASS_TEXT, text="取消"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「財產編號」文字",
            nearby_objects=_nine_nearby_hints(),
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_continues_with_unmatched_short_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmatched nearby hints no longer fail replay by themselves."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「文件」文字", 0, 0, [], None, 0, None)

    detections = [
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「文件」文字",
            nearby_objects=["圖片文字", "目未知"],
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_without_nearby_hints_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「文件」文字", 0, 0, [], None, 0, None)

    target = _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件")
    _install_find_mouse_point_fakes(monkeypatch, [target], pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point("「文件」文字")
    assert found is not None
    assert (found[0], found[1]) == (target.cx, target.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_live_move_ignores_landmark_minimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("single text match should not call the picker")

    def fake_parse(instruction: str):
        return ("「文件」文字", 0, 0, [], None, 0, None)

    target = _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件")
    stray = _detection_from_bbox((10, 10, 20, 12), YOLO_CLASS_TEXT, text="圖片")
    _install_find_mouse_point_fakes(monkeypatch, [target, stray], pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(monkeypatch, smt, "_select_center_with_llm", fake_pick)

    found = await smt.find_mouse_point(
        "「文件」文字",
        nearby_objects=["圖片文字", "目未知", "關閉文字"],
    )
    assert found is not None
    assert (found[0], found[1]) == (target.cx, target.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_unique_landmark_fixture_still_picks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass fallback must not run during replay")

    detections = _grid_icon_scene(second_icon=False)
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「網格檢視」圖示",
            nearby_objects=_GRID_NEARBY,
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_resolve_mouse_point_nearby_prefilter_skips_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When nearby uniquely identifies one anchor, skip the picker LLM."""
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    correct = _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件")
    wrong = _detection_from_bbox((1057, 182, 31, 15), YOLO_CLASS_TEXT, text="文件")
    landmark_mu = _detection_from_bbox(
        (20, 300, 16, 16), PICKER_CLASS_UNKNOWN, text="目"
    )
    landmark_img = _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片")

    def fake_parse(instruction: str):
        return "文件", 0, 0, [], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [wrong, correct], [landmark_mu, landmark_img]

    async def fail_ollama(*_args, **_kwargs):
        raise AssertionError("picker LLM should be skipped after nearby prefilter")

    async def fail_describe(*_args, **_kwargs):
        raise AssertionError("similar_function_describe should not run on move_mouse")

    async def fail_repick(*_args, **_kwargs):
        raise AssertionError("similar_function_describe should not run on move_mouse")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((10, 10, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [wrong, correct, landmark_mu, landmark_img],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_llm",
        fail_ollama,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._describe_ui_candidate_functions",
        fail_describe,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_functions",
        fail_repick,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point(
        "文件文字",
        nearby_objects=["目未知", "圖片文字"],
    )
    assert (gx, gy) == (correct.cx, correct.cy)
    assert meta["selected_index"] == 0
    assert meta["target_text"] == "文件"
    assert "disambiguation" not in meta


@pytest.mark.asyncio
async def test_resolve_mouse_point_does_not_run_function_describe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """similar_function_describe belongs on move_mouse_visual, not move_mouse."""
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    outlook = _detection_from_bbox((2240, 20, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    taskbar = _detection_from_bbox((2550, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    other = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="關閉")

    def fake_parse(instruction: str):
        return "搜尋欄位", 0, 0, [], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [outlook, taskbar], []

    async def fake_ollama(anchor, candidates, image_paths, **_kwargs):
        assert candidates == [outlook, taskbar]
        return 1, "picked-taskbar"

    async def fail_describe(*_args, **_kwargs):
        raise AssertionError("describe should not run on move_mouse")

    async def fail_repick(*_args, **_kwargs):
        raise AssertionError("re-pick should not run on move_mouse")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((10, 10, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [outlook, taskbar, other],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_llm",
        fake_ollama,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._describe_ui_candidate_functions",
        fail_describe,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_functions",
        fail_repick,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type(
                        "P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")}
                    )()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point("搜尋欄位")
    assert (gx, gy) == (taskbar.cx, taskbar.cy)
    assert meta["selected_index"] == 1
    assert meta["selected_text"] == "picked-taskbar"
    assert "disambiguation" not in meta


@pytest.mark.asyncio
async def test_resolve_mouse_point_skips_describe_when_unique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unique label → no describe/re-pick LLM calls."""
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    only = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="唯一按鈕")
    other = _detection_from_bbox((200, 200, 30, 16), YOLO_CLASS_TEXT, text="關閉")

    def fake_parse(instruction: str):
        return "唯一按鈕", 0, 0, [], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [only], []

    async def fail_describe(*_args, **_kwargs):
        raise AssertionError("describe should not run for unique labels")

    async def fail_repick(*_args, **_kwargs):
        raise AssertionError("re-pick should not run for unique labels")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((10, 10, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [only, other],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._describe_ui_candidate_functions",
        fail_describe,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_functions",
        fail_repick,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point("唯一按鈕")
    assert (gx, gy) == (only.cx, only.cy)
    assert "disambiguation" not in meta


def test_format_ui_candidates_relational_uses_neighbor_phrases() -> None:
    detections = [
        _detection_from_bbox((56, 280, 28, 14), YOLO_CLASS_TEXT, text="下載"),
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片"),
    ]
    text = _format_ui_candidates_relational(detections)
    lines = text.split("\n")
    assert lines[1].startswith("[index 1] 「文件」文字 center=(69,309)（")
    assert "上方" in lines[1] and "「下載」文字" in lines[1]
    assert "下方" in lines[1] and "「圖片」文字" in lines[1]
    assert " w=" not in text
    assert " h=" not in text


def test_format_ui_candidates_relational_neighbor_context_not_selectable() -> None:
    """Pick rows are anchors only; nearby landmarks appear only in neighbor clauses."""
    anchors = [
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="自訂Office 範本"),
        _detection_from_bbox((200, 400, 30, 14), YOLO_CLASS_TEXT, text="自訂Office 範本"),
    ]
    nearby = [
        _detection_from_bbox((56, 280, 28, 14), YOLO_CLASS_TEXT, text="WindowsPowerShell"),
        _detection_from_bbox(
            (20, 300, 16, 16), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "資料夾"}]
        ),
    ]
    text = _format_ui_candidates_relational(anchors, neighbors=nearby)
    lines = text.split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("[index 0] 「自訂Office 範本」文字 center=(69,309)（")
    assert "WindowsPowerShell" in lines[0]
    assert "資料夾" in lines[0]
    assert "WindowsPowerShell" not in lines[0].split("（")[0]
    assert "WindowsPowerShell" not in lines[1]
    assert "資料夾" not in lines[1]
    assert "[index 2]" not in text


def test_format_ui_candidates_relational_neighbor_exclusive_to_closest_anchor() -> None:
    """Each landmark neighbor is cited only by the closest matching anchor."""
    anchors = [
        # Far 「文字文件」 (type column for another file)
        _detection_from_bbox((1000, 160, 60, 20), YOLO_CLASS_TEXT, text="文字文件"),
        # Near 「文字文件」 next to WinRAR / Excel
        _detection_from_bbox((100, 200, 60, 20), YOLO_CLASS_TEXT, text="文字文件"),
    ]
    nearby = [
        _detection_from_bbox((80, 160, 80, 20), YOLO_CLASS_TEXT, text="WinRAR麼縮檔"),
        _detection_from_bbox((150, 240, 100, 20), YOLO_CLASS_TEXT, text="Microsoft Excel工作表"),
    ]
    text = _format_ui_candidates_relational(anchors, neighbors=nearby)
    lines = text.split("\n")
    assert len(lines) == 2
    assert "WinRAR麼縮檔" not in lines[0]
    assert "Microsoft Excel工作表" not in lines[0]
    assert "WinRAR麼縮檔" in lines[1]
    assert "Microsoft Excel工作表" in lines[1]


def test_format_ui_candidates_relational_single_candidate() -> None:
    detections = [_detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="文件")]
    text = _format_ui_candidates_relational(detections)
    assert text == "[index 0] 「文件」文字 center=(10,10)"


def test_format_ui_candidates_relational_icon_label() -> None:
    detections = [
        _detection_from_bbox((0, 0, 16, 16), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "下載"}]),
        _detection_from_bbox((40, 0, 30, 14), YOLO_CLASS_TEXT, text="文件"),
    ]
    text = _format_ui_candidates_relational(detections)
    assert "「下載」圖示 center=(8,8)" in text
    assert "「文件」文字 center=(55,7)" in text
    assert "右方" in text
    assert "左方" in text


def test_collect_monitor_detections_preserves_order_and_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    calls: list[int] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, **_kwargs):
        monitor_tag = int(bgr[0, 0, 0])
        calls.append(monitor_tag)
        return [
            UiDetection(
                bbox=(1, 2, 3, 4),
                cx=2,
                cy=4,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text=f"m{monitor_tag}",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (100 * idx, 10 * idx),
    )

    img1 = np.full((4, 4, 3), 1, dtype=np.uint8)
    img2 = np.full((4, 4, 3), 2, dtype=np.uint8)
    detections = _collect_monitor_detections(
        [(1, img1), (2, img2)],
        yolo_conf_threshold=0.05,
    )

    assert [d.text for d in detections] == ["m1", "m2"]
    assert detections[0].bbox == (101, 12, 3, 4)
    assert detections[1].bbox == (201, 22, 3, 4)
    assert set(calls) == {1, 2}


def test_collect_skips_monitors_without_roi_when_another_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[int, tuple[int, int, int, int] | None]] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, ocr_roi=None, **_kwargs):
        monitor_tag = int(bgr[0, 0, 0])
        seen.append((monitor_tag, ocr_roi))
        return [
            UiDetection(
                bbox=(1, 2, 3, 4),
                cx=2,
                cy=4,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text=f"m{monitor_tag}",
                icons=None,
            )
        ]

    def fake_roi(_click_window, *, image_w, image_h, monitor_offset=(0, 0), **_kwargs):
        left, _top = monitor_offset
        if left == 0:
            return (0, 1000, image_w, 40)
        return None

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0) if idx == 1 else (1920, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        fake_roi,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        fake_roi,
    )

    img1 = np.full((4, 4, 3), 1, dtype=np.uint8)
    img2 = np.full((4, 4, 3), 2, dtype=np.uint8)
    detections = _collect_monitor_detections(
        [(1, img1), (2, img2)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 1, "rect": [0, 1000, 1920, 40], "is_maximized": False},
    )

    assert seen == [(1, (0, 1000, 4, 40))]
    assert [d.text for d in detections] == ["m1"]


def test_collect_uses_caption_button_cell_and_skips_other_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[int, tuple[int, int, int, int] | None]] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, ocr_roi=None, **_kwargs):
        seen.append((int(bgr[0, 0, 0]), ocr_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_ELEMENT,
                class_name="element",
                text=None,
                icons=[{"chinese_id": "關閉視窗"}],
            )
        ]

    def fail_window_roi(*_args, **_kwargs):
        raise AssertionError("caption cell roi should replace the window roi")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0) if idx == 1 else (1920, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        fail_window_roi,
    )

    img1 = np.full((40, 200, 3), 1, dtype=np.uint8)
    img2 = np.full((40, 200, 3), 2, dtype=np.uint8)
    # Close cell on monitor 2: local x=150..190, y=0..30.
    detections = _collect_monitor_detections(
        [(1, img1), (2, img2)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [-8, -8, 1936, 1048], "is_maximized": True},
        caption_roi_screen=(1920 + 150, 0, 1920 + 190, 30),
    )

    assert seen == [(2, (150, 0, 40, 30))]
    assert len(detections) == 1


def test_collect_falls_back_to_window_roi_when_caption_cell_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[int, int, int, int] | None] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, ocr_roi=None, **_kwargs):
        seen.append(ocr_roi)
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 80, 40),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 80, 40),
    )

    img = np.full((40, 80, 3), 1, dtype=np.uint8)
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [0, 0, 80, 40]},
        caption_roi_screen=(5000, 0, 5100, 30),
    )
    assert seen == [(0, 0, 80, 40)]


def test_collect_fails_when_no_live_click_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import (
        CLICK_WINDOW_MISS_MESSAGE,
        RECORDED_ANCHOR_MISS_MESSAGE,
        _collect_monitor_detections,
    )
    from src.recorder.window_snapshot import ClickWindowInfo

    def fake_build(*_args, **_kwargs):
        raise AssertionError("missing live click_window must not search other windows")

    logs: list[str] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0) if idx == 1 else (1920, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 1920, 1080),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.sample_foreground_click_window",
        lambda: ClickWindowInfo(
            hwnd=99,
            title="Live App",
            process_name="live.exe",
            left=0,
            top=0,
            width=100,
            height=100,
            is_maximized=False,
        ),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._log_info",
        logs.append,
    )

    img1 = np.full((4, 4, 3), 1, dtype=np.uint8)
    img2 = np.full((4, 4, 3), 2, dtype=np.uint8)
    assert RECORDED_ANCHOR_MISS_MESSAGE in CLICK_WINDOW_MISS_MESSAGE
    with pytest.raises(ValueError, match="Recorded click_window is not on screen"):
        _collect_monitor_detections(
            [(1, img1), (2, img2)],
            yolo_conf_threshold=0.05,
            click_window={
                "hwnd": 1,
                "title": "Recorded App",
                "process_name": "recorded.exe",
                "is_maximized": True,
                "rect": [0, 0, 1920, 1080],
            },
        )
    miss_logs = [line for line in logs if "fail: no live click_window match" in line]
    assert miss_logs, logs
    assert "recorded title='Recorded App' process='recorded.exe' hwnd=1" in miss_logs[0]
    assert "live_match title=None process=None hwnd=None" in miss_logs[0]
    assert "foreground title='Live App' process='live.exe' hwnd=99" in miss_logs[0]


def test_click_window_identity_log_formats_dict_and_object() -> None:
    from cua_mcp.select_mouse_target import _click_window_identity_log
    from src.recorder.window_snapshot import ClickWindowInfo

    assert (
        _click_window_identity_log("recorded", None)
        == "recorded title=None process=None hwnd=None"
    )
    assert (
        _click_window_identity_log(
            "recorded",
            {"title": "A", "process_name": "a.exe", "hwnd": 7},
        )
        == "recorded title='A' process='a.exe' hwnd=7"
    )
    assert (
        _click_window_identity_log(
            "foreground",
            ClickWindowInfo(
                hwnd=8,
                title="B",
                process_name="b.exe",
                left=0,
                top=0,
                width=1,
                height=1,
                is_maximized=False,
            ),
        )
        == "foreground title='B' process='b.exe' hwnd=8"
    )


def test_collect_desktop_live_miss_scans_full_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="WinMaster7 Console",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )

    img = np.full((40, 80, 3), 1, dtype=np.uint8)
    dets = _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={
            "hwnd": 1,
            "title": "Program Manager",
            "process_name": "explorer.exe",
            "class_name": "Progman",
            "rect": [0, 0, 1918, 920],
        },
    )
    assert len(dets) == 1
    assert seen == [(None, None)]


def test_collect_crops_yolo_only_with_live_roi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_recorded_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )

    img = np.full((200, 200, 3), 1, dtype=np.uint8)
    with pytest.raises(ValueError, match="Recorded click_window is not on screen"):
        _collect_monitor_detections(
            [(1, img)],
            yolo_conf_threshold=0.05,
            click_window={"hwnd": 7, "rect": [10, 20, 100, 80]},
        )
    assert seen == []

    seen.clear()
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (12, 24, 90, 70),
    )
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [10, 20, 100, 80]},
    )
    assert seen == [((10, 20, 100, 80), (12, 24, 90, 70))]


def test_collect_subtarget_hub_gates_ocr_but_yolo_uses_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hub yolo_roi_screen must not tight-crop Stage-1 YOLO."""
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 120, 90),
    )

    img = np.full((200, 200, 3), 1, dtype=np.uint8)
    # Hub screen xyxy → image-local OCR gate (50,40)-(90,70) => xywh (50,40,40,30).
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [10, 20, 130, 110]},
        yolo_roi_screen=(50, 40, 90, 70),
    )
    assert len(seen) == 1
    ocr_roi, yolo_crop_roi = seen[0]
    assert ocr_roi == (50, 40, 40, 30)
    # Window live crop — not the tight hub rect.
    assert yolo_crop_roi == (10, 20, 120, 90)
    assert yolo_crop_roi != ocr_roi


def test_collect_full_frame_when_landmarks_outside_recorded_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_recorded_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )

    img = np.full((200, 200, 3), 1, dtype=np.uint8)
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [10, 20, 100, 80]},
        # Center (150, 150) is outside recorded window.
        landmark_centers_image=[(150.0, 150.0)],
    )
    assert seen == [(None, None)]


def test_detect_yolo_crop_roi_runs_on_crop_and_offsets_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    yolo_shapes: list[tuple[int, ...]] = []

    def fake_yolo(img, **_kwargs):
        yolo_shapes.append(img.shape)
        # Box local to the crop.
        xyxy = np.asarray([[5, 5, 15, 15]], dtype=np.float32)
        scores = np.asarray([0.9], dtype=np.float32)
        class_ids = np.asarray([YOLO_CLASS_TEXT], dtype=np.int32)
        return xyxy, scores, class_ids

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        fake_yolo,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        lambda _bgr, boxes, **_k: [["x"] for _ in boxes],
    )
    for name in (
        "merge_yolo_inputs_with_line_rectangles",
        "_retry_empty_unknown_icon_ocr",
        "fit_scrollbar_bboxes_to_arrow_controls",
        "create_scrollbars_from_arrow_pairs",
        "drop_scrollbars_without_arrow_ends",
        "merge_overlapping_scrollbars",
        "relabel_caption_button_detections",
    ):
        if name == "merge_yolo_inputs_with_line_rectangles":
            monkeypatch.setattr(
                f"cua_mcp.select_mouse_target.{name}",
                lambda *a, **k: a[1] if len(a) > 1 else [],
            )
        elif name == "_retry_empty_unknown_icon_ocr":
            monkeypatch.setattr(
                f"cua_mcp.select_mouse_target.{name}",
                lambda _b, cands: cands,
            )
        else:
            monkeypatch.setattr(
                f"cua_mcp.select_mouse_target.{name}",
                lambda cands, **_k: cands,
            )

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=False,
        ocr_roi=(50, 10, 40, 30),
        ocr_roi_pad=0,
        yolo_crop_roi=(50, 10, 40, 30),
    )
    assert yolo_shapes == [(30, 40, 3)]
    assert len(dets) == 1
    assert dets[0].bbox[0] >= 50
    assert dets[0].bbox[1] >= 10


@pytest.mark.asyncio
async def test_resolve_mouse_point_char_target_uses_span_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.read_screen_text.constrained_decode import CharSpan
    from cua_mcp.select_mouse_target import resolve_mouse_point

    det = _detection_from_bbox((10, 20, 40, 10), YOLO_CLASS_TEXT, text="搜尋")

    def fake_parse(instruction: str):
        assert "搜" in instruction
        return "「搜尋」文字", 0, 0, [], "搜", 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [detections[0]], []

    def fake_ocr_with_spans(_bgr, _bbox, **_kwargs):
        return "搜尋", [
            CharSpan(char="搜", t_start=0, t_end=0, x_start=0.0, x_end=20.0),
            CharSpan(char="尋", t_start=1, t_end=1, x_start=20.0, x_end=40.0),
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((100, 100, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [det],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.ocr_box_with_spans",
        fake_ocr_with_spans,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point("將滑鼠移到「搜尋」的「搜」字上")

    assert meta["char_target"] == "搜"
    assert meta["resolved_char_center"] == {"x": gx, "y": gy}
    assert (gx, gy) != (det.cx, det.cy)


@pytest.mark.asyncio
async def test_resolve_mouse_point_scrollbar_track_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.scrollbar_arrows import point_from_scrollbar_percent
    from cua_mcp.select_mouse_target import resolve_mouse_point

    det = _detection_from_bbox((100, 0, 20, 100), YOLO_CLASS_SCROLLBAR)

    def fake_parse(instruction: str):
        assert "60%" in instruction
        return "滾動條", 0, 0, [], None, 0, 60

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [detections[0]], []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((200, 200, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [det],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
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

    gx, gy, meta = await resolve_mouse_point("將滑鼠移到滾動條的60%處")
    expected = point_from_scrollbar_percent(det.bbox, 60)
    assert (gx, gy) == expected
    assert meta["track_percent"] == 60
    assert meta["relative_offset"] == {"dx": 0, "dy": 0}
