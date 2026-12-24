"""select_mouse_target tests: UIA-first unique selection."""

from __future__ import annotations

from pathlib import Path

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
    _patch_detect_passthrough,
    _quiet_run_manager,
)


def test_try_uia_first_unique_select_hit_and_miss() -> None:
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    hints = normalize_nearby_hints([])
    leaf = ((10, 10, 40, 20), "記事本", "", "text")

    def efp_path(name, value, type_id, parents):
        assert name == "記事本"
        return leaf

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="「記事本」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="記事本",
        recorded_efp_value="",
        hub_source="uia_efp",
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.text == "記事本"

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="「記事本」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="記事本",
        recorded_efp_value="",
        hub_source="uia_efp",
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert chosen is None
    assert reason == "efp_path_miss"


def test_try_uia_first_efp_path_recovers_unique_miss() -> None:
    """Constellation/snapshot miss + ancestor-scoped path → efp_path_hit."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    leaf_bbox = (228, 108, 125, 24)
    parents = [{"control_type": "tree", "name": "導覽"}]
    calls: list[tuple] = []

    def efp_path(name, value, type_id, parents_arg):
        calls.append((name, value, type_id, parents_arg))
        assert name == "龜速的網域 (3)"
        assert value == "1"
        assert parents_arg == parents
        return (leaf_bbox, "龜速的網域 (3)", "1", "tree_item")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="龜速的網域 (3)|1",
        nearby_hints=normalize_nearby_hints([]),
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="text",
        recorded_anchor=True,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        recorded_efp_parents=parents,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.bbox == leaf_bbox
    assert "龜速的網域 (3)" in str(chosen.text or "")
    assert len(calls) == 1


def test_try_uia_first_efp_path_parents_chain_gate() -> None:
    """Constellation hit rejected when live parents disagree; efp_path may still hit."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    parents = [{"control_type": "tree", "name": "導覽"}]
    leaf = ((64, 290, 34, 32), "文件 (已釘選)", "文件 (已釘選)", "tree_item")

    def efp_path(name, value, type_id, parents_arg):
        return leaf

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="文件",
        nearby_hints=normalize_nearby_hints([]),
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="文件 (已釘選)",
        recorded_efp_value="文件 (已釘選)",
        hub_source="uia_efp",
        recorded_efp_parents=parents,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.cx == 64 + 34 // 2


def test_try_uia_first_unique_select_requires_exact_text() -> None:
    """Without efp_path / EFP identity, UIA-first does not Name-shortlist."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    dets = [
        _detection_from_bbox(
            (10, 10, 80, 20), YOLO_CLASS_TEXT, text="更多活頁簿", source="uia"
        ),
    ]
    hints = normalize_nearby_hints([])
    chosen, reason = _try_uia_first_unique_select(
        dets,
        anchor="「空白活頁簿」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
    )
    assert chosen is None
    assert reason == "no_efp_identity"

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="「空白活頁簿」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="空白活頁簿",
        hub_source="uia_efp",
        efp_path_lookup_fn=lambda *_a, **_k: (
            (10, 10, 80, 20),
            "空白活頁簿",
            "",
            "text",
        ),
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.text == "空白活頁簿"


def test_try_uia_first_unique_select_name_then_value_tree_and_table() -> None:
    """efp_path carries Name/Value identity (tree transient Value; table Value)."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    hints = normalize_nearby_hints([])

    def tree_path(name, value, type_id, parents):
        assert name == "龜速的網域 (3)"
        assert value == "1"
        return ((10, 10, 80, 20), "龜速的網域 (3)", "", "text")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="龜速的網域 (3)|1",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_anchor=True,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        efp_path_lookup_fn=tree_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "龜速的網域 (3)" in str(chosen.text or "")

    def table_path(name, value, type_id, parents):
        assert name == "電腦名稱"
        assert value == "lannie-Ubuntu26"
        return ((10, 10, 120, 20), "電腦名稱", "lannie-Ubuntu26", "text")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="電腦名稱|lannie-Ubuntu26",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_anchor=True,
        recorded_efp_name="電腦名稱",
        recorded_efp_value="lannie-Ubuntu26",
        hub_source="uia_efp",
        efp_path_lookup_fn=table_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "lannie-Ubuntu26" in str(chosen.text or "")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="電腦名稱|CellValue",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_anchor=True,
        recorded_efp_name="電腦名稱",
        recorded_efp_value="CellValue",
        hub_source="uia_efp",
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert chosen is None
    assert reason == "efp_path_miss"


def test_try_uia_first_unique_select_name_then_value_with_control_type() -> None:
    """efp_path uses control_type_id from the structured control token."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    hints = normalize_nearby_hints([])
    seen: list[int | None] = []

    def efp_path(name, value, type_id, parents):
        seen.append(type_id)
        return ((10, 10, 80, 20), "龜速的網域 (3)", "1", "text")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="龜速的網域 (3)|1",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="text",
        recorded_anchor=True,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "龜速的網域 (3)" in str(chosen.text or "")
    assert seen  # control_type_id_from_token("text") may be None


def test_pick_captured_monitor_for_window_prefers_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Maximized secondary window whose left overlaps primary uses secondary."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    primary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    secondary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    captured = [(1, primary), (2, secondary)]

    def _offset(monitor_index: int | None = None) -> tuple[int, int]:
        return {1: (0, 0), 2: (1920, 0)}.get(int(monitor_index or 1), (0, 0))

    patch_package_global(monkeypatch, smt, "active_monitor_offset", _offset)

    live = type(
        "Live",
        (),
        {"left": 1912, "top": -9, "width": 1936, "height": 1048},
    )()
    monitor_index, bgr, offset = smt._pick_captured_monitor_for_window(captured, live)
    assert monitor_index == 2
    assert offset == (1920, 0)
    assert bgr is secondary

    # Center on primary → primary.
    live_primary = type(
        "Live",
        (),
        {"left": 100, "top": 100, "width": 800, "height": 600},
    )()
    monitor_index, bgr, offset = smt._pick_captured_monitor_for_window(
        captured, live_primary
    )
    assert monitor_index == 1
    assert offset == (0, 0)
    assert bgr is primary


def test_pick_captured_monitor_for_window_returns_none_when_off_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    primary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    captured = [(1, primary)]

    def _offset(monitor_index: int | None = None) -> tuple[int, int]:
        return {1: (1920, -1)}.get(int(monitor_index or 1), (1920, -1))

    patch_package_global(monkeypatch, smt, "active_monitor_offset", _offset)

    live = type(
        "Live",
        (),
        {"left": 0, "top": 1032, "width": 1920, "height": 48},
    )()
    assert smt._pick_captured_monitor_for_window(captured, live) is None

    minimized = type(
        "Live",
        (),
        {"left": -32000, "top": -32000, "width": 1920, "height": 1080},
    )()
    assert smt._pick_captured_monitor_for_window(captured, minimized) is None


def test_detections_from_live_uia_snapshot_empty_when_window_misses_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    primary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    captured = [(1, primary)]
    live = type(
        "Live",
        (),
        {"left": 0, "top": 1032, "width": 1920, "height": 48},
    )()

    patch_package_global(monkeypatch, smt, "_pick_captured_monitor_for_window", lambda *_a, **_k: None)
    assert smt._detections_from_live_uia_snapshot(captured, live, {"texts": []}) == []


def test_extra_monitor_index_for_click_window_home_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt
    from src.recorder.window_snapshot import ClickWindowInfo

    # Monitor 1 = primary at (0,0); monitor 2 = secondary at (1920,0).
    details = [
        {"index": 0, "left": 0, "top": 0, "width": 3840, "height": 1080, "name": "all_screens"},
        {"index": 1, "left": 0, "top": 0, "width": 1920, "height": 1080},
        {"index": 2, "left": 1920, "top": 0, "width": 1920, "height": 1080},
    ]
    patch_package_global(monkeypatch, smt, "monitor_details", lambda: details)

    assert smt._extra_monitor_index_for_click_window(None, [1]) is None
    assert smt._extra_monitor_index_for_click_window({"hwnd": 1}, [0]) is None

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: None,
    )
    assert smt._extra_monitor_index_for_click_window({"hwnd": 1}, [1]) is None

    live = ClickWindowInfo(
        hwnd=10,
        title="",
        process_name="explorer.exe",
        left=1920,
        top=1032,
        width=1920,
        height=48,
        is_maximized=False,
        is_taskbar=True,
        class_name="Shell_TrayWnd",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: live,
    )
    assert smt._extra_monitor_index_for_click_window({"hwnd": 10}, [1]) == 2
    assert smt._extra_monitor_index_for_click_window({"hwnd": 10}, [2]) is None
    assert smt._extra_monitor_index_for_click_window({"hwnd": 10}, [1, 2]) is None

    # Maximized on secondary with ~8px overhang onto primary → still home=2.
    overhang = ClickWindowInfo(
        hwnd=11,
        title="App",
        process_name="app.exe",
        left=1912,
        top=-9,
        width=1936,
        height=1048,
        is_maximized=True,
        class_name="AppWindow",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: overhang,
    )
    assert smt._extra_monitor_index_for_click_window({"hwnd": 11}, [1]) == 2


def test_grab_selected_monitors_appends_home_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.window_snapshot import ClickWindowInfo

    grabbed: list[int] = []

    def fake_grab(monitor_index: int, *, include_cursor: bool = False):
        del include_cursor
        grabbed.append(int(monitor_index))
        return int(monitor_index), np.zeros((10, 10, 3), dtype=np.uint8)

    patch_package_global(monkeypatch, smt, "selected_eye_monitor_indices", lambda: [1])
    patch_package_global(monkeypatch, smt, "grab_monitor_bgr", fake_grab)
    patch_package_global(monkeypatch, smt, "imwrite_bgr", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        smt,
        "monitor_details",
        lambda: [
            {"index": 0, "left": 0, "top": 0, "width": 3840, "height": 1080},
            {"index": 1, "left": 1920, "top": -1, "width": 1920, "height": 1080},
            {"index": 2, "left": 0, "top": 0, "width": 1920, "height": 1080},
        ],
    )
    live = ClickWindowInfo(
        hwnd=10,
        title="",
        process_name="explorer.exe",
        left=0,
        top=1032,
        width=1920,
        height=48,
        is_maximized=False,
        is_taskbar=True,
        class_name="Shell_TrayWnd",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: live,
    )

    indices, paths, captured, _s = smt._grab_selected_monitors(
        {"hwnd": 10, "class_name": "Shell_TrayWnd"}
    )
    assert indices == [1, 2]
    assert grabbed == [1, 2]
    assert len(paths) == 2
    assert [idx for idx, _bgr in captured] == [1, 2]


@pytest.mark.asyncio
async def test_find_mouse_point_uia_first_hit_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unique UIA partial → select_unique without finishing deferred OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    uia_det = _detection_from_bbox(
        (20, 20, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    pending = smt._MouseOcrPending(
        bgr=np.zeros((80, 80, 3), dtype=np.uint8),
        ocr_boxes=[(50, 50, 20, 10)],
        ocr_class_id_list=[YOLO_CLASS_TEXT],
        partial_candidates=[uia_det],
        used_uia_scrollbar=False,
        coord_offset=(0, 0),
        ocr_cache_key=1,
        ocr_wanted=frozenset({YOLO_CLASS_TEXT}),
        yolo_s=0.1,
        line_s=0.0,
        uia_input_s=0.05,
        uia_scrollbar_s=0.05,
        uia_text_s=0.05,
        vision_started=0.0,
        uia_text_orphans=0,
        uia_text_ocr_skipped=1,
        ocr_roi=None,
        ocr_roi_pad=0,
        refine_with_uia=True,
        yolo_box_count=2,
        input_box_count=0,
        debug_layers={"yolo": [], "uia": []},
    )

    finish_calls: list[object] = []

    def fake_capture(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.1,
            "line_s": 0.0,
            "uia_input_s": 0.05,
            "uia_scrollbar_s": 0.05,
            "uia_text_s": 0.05,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.16,
            "uia_first_pending": True,
            "_ocr_pending": [pending],
        }
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((80, 80, 3), dtype=np.uint8))],
            [uia_det],
            timing,
        )

    def fake_finish(*_a, **_k):
        finish_calls.append("finish")
        raise AssertionError("soft UIA hit must not finish leftover OCR")

    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_capture)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_det, "efp_path_hit"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "parse_mouse_target_instruction",
        lambda _i: ("「記事本」文字", 0, 0, [], None, 0, None),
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

    found = await smt.find_mouse_point(
        "將滑鼠移到「記事本」文字",
        recorded_efp_name="記事本",
        hub_source="uia_efp",
    )
    assert found is not None
    gx, gy, meta = found
    assert (gx, gy) == (uia_det.cx, uia_det.cy)
    assert meta["selection_method"] == "efp_path_hit"
    assert meta["timing"]["ocr_s"] == 0.0
    assert meta["timing"].get("uia_first_hit") is True
    assert finish_calls == []


@pytest.mark.asyncio
async def test_find_mouse_point_uia_first_miss_runs_ocr_then_select(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous UIA partial → finish OCR, then full select (no Gemma skip)."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    uia_a = _detection_from_bbox(
        (10, 10, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    uia_b = _detection_from_bbox(
        (10, 60, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    ocr_det = _detection_from_bbox(
        (100, 10, 40, 20), YOLO_CLASS_TEXT, text="Docker", source="ocr"
    )
    pending = smt._MouseOcrPending(
        bgr=np.zeros((100, 160, 3), dtype=np.uint8),
        ocr_boxes=[(100, 10, 40, 20)],
        ocr_class_id_list=[YOLO_CLASS_TEXT],
        partial_candidates=[uia_a, uia_b],
        used_uia_scrollbar=False,
        coord_offset=(0, 0),
        ocr_cache_key=1,
        ocr_wanted=frozenset({YOLO_CLASS_TEXT}),
        yolo_s=0.1,
        line_s=0.0,
        uia_input_s=0.05,
        uia_scrollbar_s=0.05,
        uia_text_s=0.05,
        vision_started=0.0,
        uia_text_orphans=0,
        uia_text_ocr_skipped=0,
        ocr_roi=None,
        ocr_roi_pad=0,
        refine_with_uia=True,
        yolo_box_count=3,
        input_box_count=0,
        debug_layers={"yolo": [], "uia": []},
    )

    def fake_capture(*_a, **_k):
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((100, 160, 3), dtype=np.uint8))],
            [uia_a, uia_b],
            {
                "capture_s": 0.01,
                "yolo_s": 0.1,
                "line_s": 0.0,
                "uia_input_s": 0.05,
                "uia_scrollbar_s": 0.05,
                "uia_text_s": 0.05,
                "ocr_s": 0.0,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.16,
                "uia_first_pending": True,
                "_ocr_pending": [pending],
            },
        )

    def fake_finish(pendings, *, timing_base, vision_path=None):
        assert pendings == [pending]
        timing = dict(timing_base)
        timing["ocr_s"] = 0.5
        timing["ocr_fresh"] = 1
        timing["uia_first_hit"] = False
        if vision_path is not None:
            timing["vision_path"] = vision_path
        timing.pop("_ocr_pending", None)
        timing.pop("uia_first_pending", None)
        return [uia_a, uia_b, ocr_det], timing

    gemma_calls: list[str] = []

    async def fake_gemma(*_a, **_k):
        gemma_calls.append("gemma")
        raise AssertionError("must not jump to Gemma before OCR fallthrough select")

    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_capture)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish)
    monkeypatch.setattr(
        "cua_mcp.gemma_roi_refine.pick_candidate_with_gemma",
        fake_gemma,
    )
    patch_package_global(
        monkeypatch,
        smt,
        "parse_mouse_target_instruction",
        lambda _i: (
            "「記事本」文字",
            0,
            0,
            ["在「Docker」文字的下面"],
            None,
            0,
            None,
        ),
    )

    async def fake_llm(*_a, **_k):
        return 0, "記事本"

    patch_package_global(monkeypatch, smt, "_select_center_with_llm", fake_llm)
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
    patch_package_global(monkeypatch, smt, "_write_yolo_ocr_sidecars", lambda *_a, **_k: None)

    found = await smt.find_mouse_point(
        "將滑鼠移到「記事本」文字（在「Docker」文字的下面）",
        nearby_objects=["在「Docker」文字的下面"],
    )
    assert found is not None
    assert gemma_calls == []
    assert found[2]["timing"]["ocr_s"] == 0.5
    assert found[2]["timing"].get("uia_first_hit") is False


def test_detect_defer_ocr_icon_retry_only_on_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Icon OCR retry runs on finish, not during deferred UIA-first partial."""
    import numpy as np

    from cua_mcp.select_mouse_target import (
        _detect_mouse_targets_from_bgr,
        _finish_mouse_ocr_pending,
    )

    bgr = np.zeros((80, 80, 3), dtype=np.uint8)
    xyxy = np.asarray([[10, 10, 30, 30]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_ELEMENT], dtype=np.int32)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.list_uia_input_and_scrollbar_boxes_image_local",
        lambda *_a, **_k: ([], [], []),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._recognize_ocr_boxes",
        lambda _b, boxes, modes, **_k: ([""] * len(boxes), 0, len(boxes)),
    )
    retry_calls: list[str] = []

    def fake_retry(_bgr, cands):
        retry_calls.append("retry")
        return cands

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._retry_empty_unknown_icon_ocr",
        fake_retry,
    )
    _patch_detect_passthrough(monkeypatch)

    pending: list = []
    _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        live_input_hwnd=42,
        live_input_monitor_offset=(0, 0),
        live_input_window_screen_xywh=(0, 0, 80, 80),
        defer_ocr=True,
        pending_out=pending,
        ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
    )
    assert retry_calls == []
    assert len(pending) == 1
    _finish_mouse_ocr_pending(pending[0])
    assert retry_calls == ["retry"]


@pytest.mark.asyncio
async def test_yolo_ocr_replay_uses_efp_repair_without_findall_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """（YOLO+OCR）arms EFP repair and never starts a budgeted FindAll walk."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        UiaReplayRepairRequest,
        bind_uia_replay_repairs,
    )

    ocr = _detection_from_bbox(
        (10, 20, 30, 14), YOLO_CLASS_TEXT, text="文件", source="ocr"
    )
    repair_calls: list[str] = []
    snapshot_calls: list[str] = []

    def fake_snapshot(_click_window):
        snapshot_calls.append("walk")
        return None

    def fake_capture(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.1,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.2,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.31,
        }
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [ocr], timing

    def fake_attempt(*_a, **_k):
        repair_calls.append("repair")
        return 11, 22, {
            "target_text": "文件",
            "selection_method": "uia_replay_repair",
        }

    patch_package_global(monkeypatch, smt, "_live_uia_snapshot_for_click_window", fake_snapshot)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_capture)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    monkeypatch.setattr(
        "src.recorder.uia_replay_repair.attempt_uia_replay_repair",
        fake_attempt,
    )
    request = UiaReplayRepairRequest(
        recording_dir=Path("."),
        event_index=2,
        side="click",
        recorded_bbox=(10, 20, 30, 14),
        recorded_text="文件",
        recorded_window_xywh=(0, 0, 200, 200),
    )
    with bind_uia_replay_repairs([request]):
        with smt.require_similarity_match():
            found = await smt.find_mouse_point(
                "（YOLO+OCR）將滑鼠移到「文件」文字",
                click_window={
                    "hwnd": 5,
                    "title": "常用 - 檔案總管",
                    "process_name": "explorer.exe",
                    "rect": [0, 0, 200, 200],
                },
            )
    assert found is not None
    assert found[0:2] == (11, 22)
    assert repair_calls == ["repair"]
    assert snapshot_calls == []
    phases = found[2]["timing"]["phases"]
    assert any(phase.get("name") == "uia_replay_repair" for phase in phases)


@pytest.mark.asyncio
async def test_uia_instruction_does_not_replay_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A （UIA）replay keeps UIA select and does not rewrite the step."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        UiaReplayRepairRequest,
        bind_uia_replay_repairs,
    )

    target = _detection_from_bbox(
        (20, 20, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    extras = [
        _detection_from_bbox(
            (20, 40 + index * 12, 40, 10),
            YOLO_CLASS_TEXT,
            text=f"其他{index}",
            source="uia",
        )
        for index in range(7)
    ]
    repair_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_attempt(*_a, **_k):
        repair_calls.append("repair")
        return 1, 2, {"selection_method": "uia_replay_repair"}

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [target, *extras],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (target, None),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    monkeypatch.setattr(
        "src.recorder.uia_replay_repair.attempt_uia_replay_repair",
        fake_attempt,
    )
    request = UiaReplayRepairRequest(
        recording_dir=Path("."),
        event_index=1,
        side="click",
        recorded_bbox=(20, 20, 40, 20),
        recorded_text="記事本",
        recorded_window_xywh=(0, 0, 200, 200),
    )
    with bind_uia_replay_repairs([request]):
        with smt.require_similarity_match():
            found = await smt.find_mouse_point(
                "（UIA）將滑鼠移到「記事本」文字",
                click_window={
                    "hwnd": 5,
                    "title": "記事本",
                    "process_name": "notepad.exe",
                    "rect": [0, 0, 200, 200],
                },
            )
    assert repair_calls == []
    assert found is not None
    assert found[0:2] == (target.cx, target.cy)
    assert found[2]["selection_method"] == "uia_first_unique"

def test_yolo_subtargets_inside_uia_filters_and_matches() -> None:
    from cua_mcp.select_mouse_target import _yolo_subtargets_inside_uia

    uia = _detection_from_bbox(
        (10, 10, 100, 30), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    icon_in = _detection_from_bbox(
        (15, 15, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    icon_out = _detection_from_bbox(
        (200, 15, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    text_in = _detection_from_bbox(
        (40, 15, 50, 14), YOLO_CLASS_TEXT, text="龜速的網域", source="ocr"
    )
    uia_child = _detection_from_bbox(
        (20, 12, 20, 14), YOLO_CLASS_TEXT, text="展開節點", source="uia"
    )
    matched = _yolo_subtargets_inside_uia(
        uia,
        [icon_in, icon_out, text_in, uia_child],
        "展開節點",
        ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
    )
    assert matched == [icon_in]


def test_soft_efp_miss_for_painted_icon_scrolling_region(monkeypatch) -> None:
    """Unique checkbox under empty live EFP + Scrolling Region soft-continues."""
    from cua_mcp import select_mouse_target as smt

    icon = _detection_from_bbox(
        (1080, 419, 25, 26),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "已勾選方框"}],
        source="ocr",
    )

    def _empty_probe(x: int, y: int):
        return ("", (x, y, 1, 1), "group", "", "")

    monkey_probe = _empty_probe
    original = smt._probe_efp_leaf_at

    def _patched(x, y, *, point_probe_fn=None):
        return original(x, y, point_probe_fn=monkey_probe)

    patch_package_global(monkeypatch, smt, "_probe_efp_leaf_at", _patched)
    assert smt._soft_efp_miss_for_painted_icon(
        instruction="（YOLO+OCR）「已勾選方框」圖示",
        anchor="「已勾選方框」圖示",
        control_type_token="icon",
        recorded_efp_name="Scrolling Region",
        anchor_matches=[icon],
    )
    assert not smt._soft_efp_miss_for_painted_icon(
        instruction="（YOLO+OCR）「已勾選方框」圖示",
        anchor="「已勾選方框」圖示",
        control_type_token="icon",
        recorded_efp_name="確定",
        anchor_matches=[icon],
    )


def test_yolo_subtargets_inside_uia_prefers_exact_hhmm_lookalikes() -> None:
    """Dense HH:MM rows inside a Data Area hub must collapse to exact twin.

    Regression for uia_replay_repair keeping the list center when fuzzy
    similarity (≥0.5) matched every time row for anchor 「18:00」.
    """
    from cua_mcp.select_mouse_target import _yolo_subtargets_inside_uia

    hub = _detection_from_bbox(
        (967, 446, 109, 137),
        YOLO_CLASS_TEXT,
        text="Data Area",
        source="uia",
    )
    times = [
        ("15:30", 985, 452),
        ("16:00", 985, 469),
        ("16:30", 985, 486),
        ("17:00", 985, 503),
        ("17:30", 985, 520),
        ("18:00", 985, 537),
        ("18:30", 985, 554),
        ("19:00", 985, 571),
    ]
    detections = [
        _detection_from_bbox(
            (cx - 12, cy - 4, 25, 9),
            YOLO_CLASS_TEXT,
            text=text,
            source="ocr",
        )
        for text, cx, cy in times
    ]
    matched = _yolo_subtargets_inside_uia(
        hub,
        detections,
        "18:00",
        ocr_class_ids=frozenset({YOLO_CLASS_TEXT}),
    )
    assert len(matched) == 1
    assert matched[0].text == "18:00"
    assert (matched[0].cx, matched[0].cy) == (985, 537)


def test_clamp_point_into_bbox_xywh_stays_on_hub_pixels() -> None:
    from cua_mcp.select_mouse_target import _clamp_point_into_bbox_xywh

    assert _clamp_point_into_bbox_xywh(50, 50, (100, 100, 50, 50)) == (100, 100)
    # Far edge x + w belongs to the neighbour; clamp to x + w - 1.
    assert _clamp_point_into_bbox_xywh(200, 200, (100, 100, 50, 50)) == (149, 149)
    assert _clamp_point_into_bbox_xywh(120, 130, (100, 100, 50, 50)) == (120, 130)


def test_hub_is_input_or_scrollbar_named_input_and_scrollbar() -> None:
    from cua_mcp.select_mouse_target import _hub_is_input_or_scrollbar

    assert _hub_is_input_or_scrollbar(
        instruction="（UIA）「文件1」文字所在的輸入欄",
        anchor="「文件1」文字所在的輸入欄",
        control_type_token="input",
    )
    assert _hub_is_input_or_scrollbar(
        instruction="將滑鼠移到輸入欄",
        anchor="輸入欄",
        control_type_token=None,
    )
    assert _hub_is_input_or_scrollbar(
        instruction="將滑鼠移到滾動條",
        anchor="滾動條",
        control_type_token="scrollbar",
    )
    assert _hub_is_input_or_scrollbar(control_type_token="combo_box")
    assert not _hub_is_input_or_scrollbar(
        instruction="（UIA）「文件1」文字",
        anchor="「文件1」文字",
        control_type_token="text",
    )


@pytest.mark.asyncio
async def test_uia_hit_input_hub_no_unique_twin_keeps_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-offset EFP input click commits the hub and skips the OCR twin."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_input = _detection_from_bbox(
        (100, 200, 400, 300),
        YOLO_CLASS_INPUT,
        text="文件1",
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        # Empty in-hub YOLO pool → no unique twin.
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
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
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_input],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_input, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「Intel」文字，並點擊滑鼠一下。",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「文件1」文字所在的輸入欄",
            click_window={
                "hwnd": 5,
                "title": "文件1 - Word",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 800, 600],
            },
            vision_mode="uia",
            anchor_text="文件1",
            control_type="input",
            recorded_efp_name="文件1",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (uia_input.cx, uia_input.cy)
    assert found[2]["selection_method"] == "efp_path_hit"
    assert found[2]["relative_offset"] == {"dx": 0, "dy": 0}


@pytest.mark.asyncio
async def test_uia_efp_named_input_lone_glyph_keeps_hub_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lone unmatched glyph inside an EFP input never replaces the hub center.

    Neither the unique-box shortcut nor the EFP ocr_miss fallback may commit the
    right-edge glyph of a wide field (formula bar); only an OCR twin match may.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub_bbox = (220, 214, 1700, 84)
    uia_input = _detection_from_bbox(
        hub_bbox,
        YOLO_CLASS_INPUT,
        text="資料編輯列",
        source="uia_efp",
    )
    glyph = (1890, 246, 18, 18)
    glyph_det = _detection_from_bbox(glyph, YOLO_CLASS_TEXT, text="", source="yolo")
    ocr_calls: list[int] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pending = _ocr_pending_for_boxes([(glyph, YOLO_CLASS_TEXT)])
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
            "debug_layers": {"yolo": [{"bbox": list(glyph), "class_name": "text"}]},
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_ocr(pendings, *, timing_base, **_k):
        ocr_calls.append(len(pendings))
        return (
            [_detection_from_bbox(glyph, YOLO_CLASS_TEXT, text="▾", source="ocr")],
            {**timing_base, "ocr_s": 0.02},
        )

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_input],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_input, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_ocr)
    # Every glyph inside the field probes back to the same Edit leaf.
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (glyph_det, (glyph_det.cx, glyph_det.cy), "hit"),
    )
    patch_package_global(
        monkeypatch,
        smt, "_probe_efp_leaf_at", lambda x, y: ("資料編輯列", "", hub_bbox)
    )
    patch_package_global(monkeypatch, smt, "_parents_agree_at_point", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「=SUM(A1:A3)」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「資料編輯列」輸入欄，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [-8, -8, 1936, 1048],
            },
            vision_mode="uia",
            anchor_text="資料編輯列",
            control_type="input",
            recorded_efp_name="資料編輯列",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert ocr_calls, "input hub subtarget must OCR the lone box"
    assert found[0:2] == (uia_input.cx, uia_input.cy)
    assert found[2]["selection_method"] == "efp_path_hit"


@pytest.mark.asyncio
async def test_uia_efp_input_explorer_name_cell_clicks_ocr_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explorer Name cell: the wide input hub refines onto the OCR'd filename."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub_bbox = (375, 981, 462, 21)
    uia_input = _detection_from_bbox(
        hub_bbox,
        YOLO_CLASS_INPUT,
        text="名稱|活頁簿1.xlsx",
        source="uia_efp",
    )
    filename = (378, 984, 76, 15)
    filename_det = _detection_from_bbox(
        filename, YOLO_CLASS_TEXT, text="", source="yolo"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pending = _ocr_pending_for_boxes([(filename, YOLO_CLASS_TEXT)])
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
                "yolo": [{"bbox": list(filename), "class_name": "text"}]
            },
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_input],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_input, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base, **_k: (
            [
                _detection_from_bbox(
                    filename, YOLO_CLASS_TEXT, text="活頁簿1.xlsx", source="ocr"
                )
            ],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (filename_det, (filename_det.cx, filename_det.cy), "hit"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("名稱", "活頁簿1.xlsx", hub_bbox),
    )
    patch_package_global(monkeypatch, smt, "_parents_agree_at_point", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「活頁簿1.xix」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「名稱|活頁簿1.xlsx」輸入欄，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "文件 - 檔案總管",
                "process_name": "explorer.exe",
                "rect": [-8, -8, 1936, 1048],
            },
            vision_mode="uia",
            anchor_text="名稱|活頁簿1.xlsx",
            control_type="input",
            recorded_efp_name="名稱",
            recorded_efp_value="活頁簿1.xlsx",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (filename_det.cx, filename_det.cy)
    assert found[0:2] != (uia_input.cx, uia_input.cy)
