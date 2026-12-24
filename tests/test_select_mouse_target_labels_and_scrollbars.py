"""select_mouse_target tests: nearby labels, LLM reply parsing, unknown icons, and scrollbar boxes."""

from __future__ import annotations

from pathlib import Path

import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
    _detections_similar_to,
    _local_bbox_on_monitor,
    _merge_nearby_labels,
    _monitor_index_from_image_path,
    _normalize_nearby_labels,
    _write_indexed_bbox_overlay_images,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _format_ui_candidates_text,
    _format_ui_candidates_with_functions,
    _parse_anchor_nearby_indices_from_llm,
    _parse_function_descriptions_from_llm,
    _parse_index_from_llm,
    _parse_keep_indices_from_llm,
)
from cua_mcp.yolo_onnx import (
    PICKER_CLASS_UNKNOWN,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global


def test_normalize_nearby_labels_strips_and_dedupes() -> None:
    assert _normalize_nearby_labels(None) == []
    assert _normalize_nearby_labels([]) == []
    assert _normalize_nearby_labels(
        [" 「Edge」圖示 ", "", "「Copilot」圖示", "「Edge」圖示", 12]  # type: ignore[list-item]
    ) == ["「Edge」圖示", "「Copilot」圖示"]


def test_merge_nearby_labels_prefers_earlier_sources() -> None:
    assert _merge_nearby_labels(
        ["「Edge」圖示", "「Copilot」圖示"],
        ["「Copilot」圖示", "「Chrome」圖示"],
        None,
    ) == ["「Edge」圖示", "「Copilot」圖示", "「Chrome」圖示"]


@pytest.mark.asyncio
async def test_resolve_mouse_point_merges_nearby_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    captured_nearby: dict[str, list[str]] = {}

    def fake_parse(instruction: str):
        assert "資料夾" in instruction
        return "「資料夾」圖示", 0, 0, ["「Chrome」圖示"], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        captured_nearby["labels"] = list(nearby)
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
        lambda *_args, **_kwargs: [
            _detection_from_bbox(
                (0, 0, 20, 20),
                YOLO_CLASS_ELEMENT,
                icons=[{"chinese_id": "資料夾"}],
            )
        ],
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
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point(
        "「資料夾」圖示",
        nearby_objects=["「Edge」圖示", "「Copilot」圖示"],
    )

    assert captured_nearby["labels"] == [
        "「Edge」圖示",
        "「Copilot」圖示",
        "「Chrome」圖示",
    ]
    assert meta["nearby_objects"] == captured_nearby["labels"]
    assert (gx, gy) == (10, 10)


@pytest.mark.asyncio
async def test_find_mouse_point_parses_sync_before_vision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regex parse runs sync before vision; timing still records parse_instruction."""
    import numpy as np

    from cua_mcp.select_mouse_target import find_mouse_point

    order: list[str] = []

    def fake_parse(instruction: str):
        order.append("parse")
        return "目標", 0, 0, [], None, 0, None

    def fake_capture_detect(yolo_conf_threshold: float = 0.25, **_kwargs):
        order.append("vision")
        det = _detection_from_bbox(
            (0, 0, 20, 20),
            YOLO_CLASS_TEXT,
            text="目標",
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.02,
            "line_s": 0.0,
            "ocr_s": 0.03,
            "total_s": 0.06,
        }
        return [1], ["shot.png"], [(1, np.zeros((10, 10, 3), dtype=np.uint8))], [det], timing

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        assert anchor == "目標"
        assert detections and detections[0].text == "目標"
        return [detections[0]], []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._capture_and_detect_mouse_candidates",
        fake_capture_detect,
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

    found = await find_mouse_point("移到目標")

    assert found is not None
    assert found[0:2] == (10, 10)
    assert order == ["parse", "vision"]
    timing = found[2].get("timing")
    assert isinstance(timing, dict)
    assert timing["yolo_s"] == 0.02
    assert timing["ocr_s"] == 0.03
    assert timing["capture_s"] == 0.01
    assert isinstance(timing.get("phases"), list)
    parse_phase = next(p for p in timing["phases"] if p.get("name") == "parse_instruction")
    assert parse_phase.get("overlapped") is False
    assert any(p.get("name") == "yolo" for p in timing["phases"])


@pytest.mark.asyncio
async def test_find_mouse_point_skips_vision_for_caption_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp.select_mouse_target import find_mouse_point

    def fail_vision(*_args, **_kwargs):
        raise AssertionError("caption button click should skip vision")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._capture_and_detect_mouse_candidates",
        fail_vision,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.resolve_caption_button_mouse_point",
        lambda _instruction, _click_window: (
            3815,
            13,
            {
                "selection_method": "caption_button",
                "class_name": "element",
                "target_kind": "element",
                "target_text": "",
                "target_icons": [{"chinese_id": "關閉視窗"}],
                "target_bbox": {"x": 3796, "y": 0, "w": 44, "h": 32},
                "caption_role": "關閉視窗",
            },
        ),
    )

    found = await find_mouse_point(
        "「關閉視窗」圖示",
        nearby_objects=["在「詳細資料」文字的上面"],
        click_window={"hwnd": 7, "rect": [-8, -8, 1920, 1080], "is_maximized": True},
    )
    assert found is not None
    assert found[0:2] == (3815, 13)
    timing = found[2]["timing"]
    assert timing["yolo_s"] == 0.0
    assert timing["ocr_s"] == 0.0
    assert timing["capture_s"] == 0.0
    assert timing["phases"][-1]["name"] == "caption_button"
    assert found[2]["nearby_objects"] == ["在「詳細資料」文字的上面"]


@pytest.mark.asyncio
async def test_find_mouse_point_ensures_recorded_maximized_before_locate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    order: list[str] = []
    click_window = {
        "hwnd": 7,
        "rect": [-8, -8, 1920, 1080],
        "is_maximized": True,
    }

    def fake_on_screen(cw):
        order.append("on_screen")
        assert cw is click_window
        return {"status": "already_on_screen", "hwnd": 42}

    def fake_ensure(cw):
        order.append("ensure")
        assert cw is click_window
        return {"status": "maximized", "hwnd": 42}

    async def fake_attempt(*_args, **_kwargs):
        order.append("attempt")
        return (
            10,
            20,
            {"selection_method": "test", "target_kind": "text", "target_text": "x"},
        ), None

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        fake_on_screen,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        fake_ensure,
    )
    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)

    found = await smt.find_mouse_point("移到目標", click_window=click_window)
    assert found is not None
    assert found[0:2] == (10, 20)
    assert order == ["on_screen", "ensure", "attempt"]
    assert found[2]["click_window_on_screen"] == {
        "status": "already_on_screen",
        "hwnd": 42,
    }
    assert found[2]["click_window_maximize"] == {
        "status": "maximized",
        "hwnd": 42,
    }


@pytest.mark.asyncio
async def test_find_mouse_point_uses_vision_when_caption_hit_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import find_mouse_point

    called = {"vision": 0}

    def fake_parse(_instruction: str):
        return "「關閉視窗」圖示", 0, 0, [], None, 0, None

    def fake_capture_detect(*_args, **_kwargs):
        called["vision"] += 1
        det = _detection_from_bbox(
            (0, 0, 20, 20),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": "關閉視窗"}],
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.02,
            "line_s": 0.0,
            "ocr_s": 0.03,
            "total_s": 0.06,
        }
        return [1], ["shot.png"], [(1, np.zeros((10, 10, 3), dtype=np.uint8))], [det], timing

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._capture_and_detect_mouse_candidates",
        fake_capture_detect,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._grab_selected_monitors",
        lambda *_a, **_k: (
            [1],
            ["shot.png"],
            [(1, np.zeros((10, 10, 3), dtype=np.uint8))],
            0.01,
        ),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._uia_only_detections_for_click_window",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._finish_captured_mouse_candidates",
        fake_capture_detect,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.resolve_caption_button_mouse_point",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        lambda detections, _anchor, _nearby, recorded_anchor=False, **_k: (
            [detections[0]],
            [],
        ),
    )

    found = await find_mouse_point(
        "「關閉視窗」圖示",
        click_window={"hwnd": 7, "rect": [0, 0, 100, 40]},
    )
    assert found is not None
    assert called["vision"] == 1
    assert found[2]["timing"]["yolo_s"] == 0.02


def test_detection_from_bbox_text() -> None:
    det = _detection_from_bbox((10, 20, 100, 30), YOLO_CLASS_TEXT, text="Submit")
    assert det.class_name == "text"
    assert det.text == "Submit"
    assert det.cx == 60
    assert det.cy == 35


def test_detection_from_bbox_input() -> None:
    det = _detection_from_bbox((0, 0, 50, 20), YOLO_CLASS_INPUT)
    assert det.class_name == "input"
    assert det.text is None
    assert det.cx == 25
    assert det.cy == 10


def test_format_mouse_candidates_includes_class_and_text() -> None:
    detections = [
        _detection_from_bbox((0, 0, 80, 20), YOLO_CLASS_TEXT, text="OK"),
        _detection_from_bbox((100, 0, 12, 200), YOLO_CLASS_SCROLLBAR),
        _detection_from_bbox((200, 0, 50, 20), YOLO_CLASS_INPUT),
    ]
    text = _format_ui_candidates_text(detections)
    assert "[index 0] class=文字(Text)" in text
    assert "text='OK'" in text
    assert "[index 1] class=滾動條(Scrollbar)" in text
    assert "[index 2] class=輸入欄(Input)" in text
    assert "center=[106,100]" in text
    assert "w=12" in text
    assert "h=200" in text


def test_format_mouse_candidates_omits_geometry() -> None:
    detections = [
        _detection_from_bbox((0, 0, 80, 20), YOLO_CLASS_TEXT, text="OK"),
        _detection_from_bbox((100, 0, 12, 200), YOLO_CLASS_SCROLLBAR),
    ]
    text = _format_ui_candidates_text(detections, include_geometry=False)
    assert "[index 0] class=文字(Text) text='OK'" in text
    assert "[index 1] class=滾動條(Scrollbar)" in text
    assert "center=" not in text
    assert " w=" not in text
    assert " h=" not in text


def test_format_mouse_candidates_omits_pua_only_text() -> None:
    pua = "\ue002"
    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT, text=pua),
        _detection_from_bbox((30, 0, 80, 20), YOLO_CLASS_TEXT, text=f"OK{pua}"),
    ]
    text = _format_ui_candidates_text(detections)
    assert "text=" not in text.split("\n")[0]
    assert "icons=" in text.split("\n")[0]
    assert "text='OK" in text.split("\n")[1]


def test_format_mouse_candidates_omits_all_text_for_elements() -> None:
    """Element rows never expose OCR text, including mixed PUA+noise."""
    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT, text="\ue014)"),
        _detection_from_bbox((30, 0, 20, 20), YOLO_CLASS_ELEMENT, text="\ue012e"),
        _detection_from_bbox((60, 0, 80, 20), YOLO_CLASS_TEXT, text="OK"),
    ]
    text = _format_ui_candidates_text(detections, include_geometry=False)
    lines = text.split("\n")
    assert lines[0].startswith("[index 0] class=元素(Element)")
    assert "text=" not in lines[0]
    assert lines[1].startswith("[index 1] class=元素(Element)")
    assert "text=" not in lines[1]
    assert "text='OK'" in lines[2]


def test_parse_keep_indices_from_llm() -> None:
    raw = '{"keep_indices": [0, 2, 2, 99]}'
    keep = _parse_keep_indices_from_llm(raw, max_len=3)
    assert keep == [0, 2]


def test_parse_index_from_llm_returns_index_and_text() -> None:
    raw = (
        '{"index": 1, "text": "「文件」文字 center=(100,200)'
        '（左方27個像素有「目」未知、下方32個像素有「圖片」文字）"}'
    )
    idx, text = _parse_index_from_llm(raw, num_candidates=4)
    assert idx == 1
    assert text.startswith("「文件」文字 center=(100,200)")


def test_parse_index_from_llm_requires_text() -> None:
    with pytest.raises(ValueError, match="index.*text"):
        _parse_index_from_llm('{"index": 0}', num_candidates=2)


def test_parse_index_from_llm_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        _parse_index_from_llm('{"index": 0, "text": "  "}', num_candidates=2)


def test_parse_function_descriptions_from_llm() -> None:
    raw = (
        '{"items": ['
        '{"index": 1, "function": "工作列搜尋"}, '
        '{"index": 0, "function": "Outlook 郵件搜尋"}'
        "]}"
    )
    funcs = _parse_function_descriptions_from_llm(raw, num_candidates=2)
    assert funcs == ["Outlook 郵件搜尋", "工作列搜尋"]


def test_parse_function_descriptions_requires_all_indices() -> None:
    with pytest.raises(ValueError, match="missing function"):
        _parse_function_descriptions_from_llm(
            '{"items": [{"index": 0, "function": "only one"}]}',
            num_candidates=2,
        )


def test_parse_function_descriptions_rejects_duplicate_index() -> None:
    with pytest.raises(ValueError, match="duplicate index"):
        _parse_function_descriptions_from_llm(
            '{"items": ['
            '{"index": 0, "function": "a"}, '
            '{"index": 0, "function": "b"}'
            "]}",
            num_candidates=2,
        )


def test_detections_similar_to_groups_same_label() -> None:
    outlook = _detection_from_bbox((2240, 20, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    taskbar = _detection_from_bbox((2550, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    left_bar = _detection_from_bbox((630, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    other = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="關閉")
    detections = [outlook, taskbar, left_bar, other]

    peers = _detections_similar_to(taskbar, detections)
    assert len(peers) == 3
    # Reading order: top row first, then left-to-right on the bottom row.
    assert peers == [outlook, left_bar, taskbar]
    assert other not in peers


def test_detections_similar_to_reading_order_not_chosen_first() -> None:
    """Similar peers are indexed in reading order even when chosen is lower on screen."""
    first = _detection_from_bbox((100, 100, 80, 16), YOLO_CLASS_TEXT, text="104企業大師")
    second = _detection_from_bbox((100, 160, 80, 16), YOLO_CLASS_TEXT, text="104企業大師")
    third = _detection_from_bbox((100, 220, 80, 16), YOLO_CLASS_TEXT, text="104企業大師")
    detections = [first, second, third]

    peers = _detections_similar_to(third, detections)
    assert peers == [first, second, third]
    assert peers.index(third) == 2


def test_detections_similar_to_unique_label_is_singleton() -> None:
    only = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="唯一")
    other = _detection_from_bbox((200, 200, 30, 16), YOLO_CLASS_TEXT, text="關閉")
    peers = _detections_similar_to(only, [only, other])
    assert peers == [only]


def test_monitor_index_from_image_path() -> None:
    assert _monitor_index_from_image_path(r"C:\tmp\stamp_mon2.png") == 2
    assert _monitor_index_from_image_path("runs/yolo_ocr/2026_mon1.png") == 1
    assert _monitor_index_from_image_path("shot.png") is None


def test_local_bbox_on_monitor_clips_and_rejects_offscreen() -> None:
    assert _local_bbox_on_monitor(
        (100, 50, 40, 20),
        left=100,
        top=50,
        img_w=200,
        img_h=100,
    ) == (0, 0, 40, 20)
    assert (
        _local_bbox_on_monitor(
            (0, 0, 10, 10),
            left=100,
            top=50,
            img_w=200,
            img_h=100,
        )
        is None
    )


def test_write_indexed_bbox_overlay_images(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from src.common.io_utils import imread_bgr, imwrite_bgr

    src = tmp_path / "cap_mon2.png"
    blank = np.zeros((120, 200, 3), dtype=np.uint8)
    assert imwrite_bgr(src, blank)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._monitor_geometry",
        lambda _idx: (1000, 0, 200, 120),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._log_info",
        lambda *_a, **_k: None,
    )

    # Virtual-desktop bbox on monitor 2 (left=1000): local (20,30)
    det = _detection_from_bbox((1020, 30, 40, 20), YOLO_CLASS_TEXT, text="搜尋")
    out_paths = _write_indexed_bbox_overlay_images(
        [det],
        [str(src)],
        [2],
        tmp_path,
        stamp="t1",
    )
    assert len(out_paths) == 1
    annotated = Path(out_paths[0])
    assert annotated.name == "t1_indexed_mon2.png"
    assert annotated.is_file()
    img = imread_bgr(annotated)
    assert img is not None
    # Yellow pixel should appear near the labeled box region.
    assert img[30:50, 20:60].max() > 0


def test_format_ui_candidates_with_functions_appends_role() -> None:
    detections = [
        _detection_from_bbox((2240, 20, 30, 16), YOLO_CLASS_TEXT, text="搜尋"),
        _detection_from_bbox((2550, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋"),
    ]
    text = _format_ui_candidates_with_functions(
        detections,
        ["Outlook 郵件搜尋", "Windows 工作列搜尋"],
    )
    lines = text.split("\n")
    assert lines[0].endswith("功能：Outlook 郵件搜尋")
    assert lines[1].endswith("功能：Windows 工作列搜尋")


def test_parse_anchor_nearby_indices_from_llm() -> None:
    raw = '{"anchor_indices": [1, 1, 99], "nearby_indices": [0, 2, 1]}'
    anchor, nearby = _parse_anchor_nearby_indices_from_llm(raw, max_len=3)
    assert anchor == [1]
    # 1 is also in nearby_raw but must be dropped because it is an anchor match.
    assert nearby == [0, 2]


def test_parse_anchor_nearby_indices_requires_both_keys() -> None:
    try:
        _parse_anchor_nearby_indices_from_llm(
            '{"keep_indices": [0]}', max_len=3
        )
    except ValueError as exc:
        assert "anchor_indices" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_offset_detection_preserves_class() -> None:
    from cua_mcp.select_mouse_target import _offset_detection

    det = _detection_from_bbox((5, 5, 10, 10), YOLO_CLASS_ELEMENT, text="icon")
    shifted = _offset_detection(det, 100, 200)
    assert shifted.bbox == (105, 205, 10, 10)
    assert shifted.cx == 110
    assert shifted.cy == 210
    assert shifted.class_name == "element"
    assert shifted.text == "icon"


def test_resolve_ocr_class_id_element_plain_text_becomes_unknown() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "搜") == PICKER_CLASS_UNKNOWN
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "g") == PICKER_CLASS_UNKNOWN


def test_resolve_ocr_class_id_empty_element_becomes_unknown() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "") == PICKER_CLASS_UNKNOWN


def test_resolve_ocr_class_id_keeps_element_for_known_pua() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id

    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "\ue002") == YOLO_CLASS_ELEMENT
    assert _resolve_ocr_class_id(YOLO_CLASS_TEXT, "OK") == YOLO_CLASS_TEXT


def test_resolve_ocr_class_id_unknown_pua_only_becomes_unknown() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    # Unmapped PUA, or the mapped ``unknown_icon`` entry (U+E01A).
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "\uf000") == PICKER_CLASS_UNKNOWN
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "\ue01a") == PICKER_CLASS_UNKNOWN
    assert _resolve_ocr_class_id(YOLO_CLASS_TEXT, "\ue01a") == PICKER_CLASS_UNKNOWN


def test_expand_bbox_avoiding_text_clamps_side_near_text() -> None:
    from cua_mcp.geometry import boxes_overlap
    from cua_mcp.select_mouse_target import _expand_bbox_avoiding_text

    # Icon left of text with a 1px gap; +2 expand would overlap without clamp.
    icon = (100, 100, 10, 10)  # 100..110
    text = (111, 100, 40, 10)  # 111..151
    out = _expand_bbox_avoiding_text(icon, [text], img_w=200, img_h=200, extra_margin=2)
    assert out == (98, 98, 13, 14)
    assert not boxes_overlap(out, text)


def test_expand_bbox_side_margins_left_right() -> None:
    from cua_mcp.select_mouse_target import _expand_bbox_avoiding_text

    icon = (100, 100, 10, 10)
    out = _expand_bbox_avoiding_text(
        icon, [], img_w=200, img_h=200, side_margins=(4, 0, 4, 0)
    )
    assert out == (96, 100, 18, 10)


def test_expand_bbox_avoiding_text_keeps_original_when_text_already_overlaps() -> None:
    from cua_mcp.select_mouse_target import _expand_bbox_avoiding_text

    icon = (100, 100, 13, 12)  # 100..113
    text = (110, 100, 50, 12)  # overlaps original
    out = _expand_bbox_avoiding_text(icon, [text], img_w=200, img_h=200, extra_margin=2)
    x, y, w, h = out
    assert x == 98
    assert y == 98
    assert x + w >= 113  # never shrinks below original right edge
    assert h >= 12


def test_is_empty_unknown_detection_requires_blank_ocr() -> None:
    from cua_mcp.select_mouse_target import _is_empty_unknown_detection

    blank = _detection_from_bbox((0, 0, 10, 10), PICKER_CLASS_UNKNOWN)
    with_text = _detection_from_bbox((0, 0, 10, 10), PICKER_CLASS_UNKNOWN, text="搜")
    with_icons = _detection_from_bbox(
        (0, 0, 10, 10),
        PICKER_CLASS_UNKNOWN,
        icons=[{"chinese_id": "星號、我的最愛"}],
    )
    element = _detection_from_bbox((0, 0, 10, 10), YOLO_CLASS_ELEMENT)

    assert _is_empty_unknown_detection(blank) is True
    assert _is_empty_unknown_detection(with_text) is False
    assert _is_empty_unknown_detection(with_icons) is False
    assert _is_empty_unknown_detection(element) is False


def test_single_known_icon_pua_rejects_multi_and_unknown() -> None:
    from cua_mcp.select_mouse_target import _single_known_icon_pua

    assert _single_known_icon_pua("\ue002") == "\ue002"
    assert _single_known_icon_pua("") is None
    assert _single_known_icon_pua("搜") is None
    assert _single_known_icon_pua("\ue01a") is None  # unknown_icon
    assert _single_known_icon_pua("\ue002\ue075") is None


def test_retry_empty_unknown_icon_ocr_upgrades_known_pua(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import (
        _UNKNOWN_ICON_RETRY_SIDE_MARGINS,
        _retry_empty_unknown_icon_ocr,
    )

    unknown = _detection_from_bbox((100, 100, 12, 12), PICKER_CLASS_UNKNOWN)
    # Close enough that +2 right expand would overlap without clamp.
    text = _detection_from_bbox(
        (113, 100, 40, 12), YOLO_CLASS_TEXT, text="類別名稱"
    )
    captured: dict[str, object] = {}

    def fake_ocr(bgr, boxes, *, mode="text", margin=2, **_kwargs):
        captured["boxes"] = list(boxes)
        captured["mode"] = mode
        captured["margin"] = margin
        return [["\ue002"] for _ in boxes]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )

    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown, text])

    assert captured["mode"] == "icon"
    assert captured["margin"] == 0
    assert len(captured["boxes"]) == len(_UNKNOWN_ICON_RETRY_SIDE_MARGINS)
    # First variant: +2 all; right side clamped before text at x=113.
    assert captured["boxes"][0] == (98, 98, 15, 16)
    assert len(out) == 2
    assert out[0].class_id == YOLO_CLASS_ELEMENT
    assert out[0].text == "\ue002"
    assert out[0].bbox == (100, 100, 12, 12)  # stored bbox unchanged
    assert out[0].icons
    assert out[1].class_id == YOLO_CLASS_TEXT


def test_retry_empty_unknown_uses_later_variant_when_first_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import (
        _UNKNOWN_ICON_RETRY_SIDE_MARGINS,
        _retry_empty_unknown_icon_ocr,
    )

    unknown = _detection_from_bbox((100, 100, 12, 12), PICKER_CLASS_UNKNOWN)
    # Variant 0 (+2 all) empty; variant 1 (+4 L+R) yields known PUA.
    responses = [[], ["\ue075"], [], [], []]

    def fake_ocr(_bgr, boxes, *, mode="text", margin=2, **_kwargs):
        assert len(boxes) == len(_UNKNOWN_ICON_RETRY_SIDE_MARGINS)
        return responses

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )

    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown])

    assert len(out) == 1
    assert out[0].class_id == YOLO_CLASS_ELEMENT
    assert out[0].text == "\ue075"
    assert out[0].bbox == (100, 100, 12, 12)


def test_retry_empty_unknown_rejects_multi_pua_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import _retry_empty_unknown_icon_ocr

    unknown = _detection_from_bbox((10, 10, 12, 12), PICKER_CLASS_UNKNOWN)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        lambda *_a, **_k: [["\ue002\ue075"] for _ in range(5)],
    )

    bgr = np.zeros((80, 80, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown])

    assert len(out) == 1
    assert out[0].class_id == PICKER_CLASS_UNKNOWN
    assert out[0].text is None


def test_retry_empty_unknown_skips_unknown_with_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import _retry_empty_unknown_icon_ocr

    called = {"n": 0}

    def fake_ocr(*_args, **_kwargs):
        called["n"] += 1
        return []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )

    unknown_with_text = _detection_from_bbox(
        (0, 0, 10, 10), PICKER_CLASS_UNKNOWN, text="搜"
    )
    bgr = np.zeros((50, 50, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown_with_text])

    assert called["n"] == 0
    assert out[0].text == "搜"
    assert out[0].class_id == PICKER_CLASS_UNKNOWN


def test_retry_empty_unknown_leaves_plain_text_as_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import _retry_empty_unknown_icon_ocr

    unknown = _detection_from_bbox((10, 10, 12, 12), PICKER_CLASS_UNKNOWN)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        lambda *_a, **_k: [["搜"] for _ in range(5)],
    )

    bgr = np.zeros((80, 80, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown])

    assert len(out) == 1
    assert out[0].class_id == PICKER_CLASS_UNKNOWN
    assert out[0].text is None


def test_ocr_boxes_on_bgr_respects_custom_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from cua_mcp.read_screen_text.ocr_image import _ocr_boxes_on_bgr

    bgr = np.zeros((40, 40, 3), dtype=np.uint8)
    captured: dict[str, object] = {}

    class _FakePredictor:
        def predict_images(self, *_args, **_kwargs):
            return []

    def fake_batched(crops, *_args, **_kwargs):
        captured["crop_shapes"] = [c.shape[:2] for c in crops]
        return [[] for _ in crops]

    monkeypatch.setattr(
        "cua_mcp.read_screen_text.ocr_image._get_ocr_predictor",
        lambda *_a, **_k: _FakePredictor(),
    )
    monkeypatch.setattr(
        "cua_mcp.read_screen_text.ocr_image._ocr_crops_batched",
        fake_batched,
    )

    _ocr_boxes_on_bgr(bgr, [(10, 10, 8, 8)], margin=0)
    assert captured["crop_shapes"] == [(8, 8)]

    _ocr_boxes_on_bgr(bgr, [(10, 10, 8, 8)], margin=2)
    assert captured["crop_shapes"] == [(12, 12)]


def test_split_multi_icon_element_two_pua_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from cua_mcp.read_screen_text.constrained_decode import CharSpan
    from cua_mcp.select_mouse_target import _split_multi_icon_element_detection

    pua_a, pua_b = "\ue000", "\ue001"
    text = pua_a + pua_b
    bbox = (100, 50, 60, 20)
    spans = [
        CharSpan(char=pua_a, t_start=0, t_end=0, x_start=0.0, x_end=48.0),
        CharSpan(char=pua_b, t_start=1, t_end=1, x_start=48.0, x_end=96.0),
    ]
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.ocr_box_with_spans",
        lambda *_args, **_kwargs: (text, spans),
    )
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    split = _split_multi_icon_element_detection(bgr, bbox, text)
    assert split is not None
    assert len(split) == 2
    assert split[0].text == pua_a
    assert split[1].text == pua_b
    assert split[0].icons and len(split[0].icons) == 1
    assert split[1].icons and len(split[1].icons) == 1
    assert split[0].icons[0]["chinese_id"] == "資料夾"
    assert split[1].icons[0]["chinese_id"] == "檔案"
    assert split[0].bbox[0] < split[1].bbox[0]


def test_split_multi_icon_element_span_ocr_failure_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _split_multi_icon_element_detection

    text = "\ue000\ue001"
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.ocr_box_with_spans",
        lambda *_args, **_kwargs: ("", []),
    )
    bgr = np.zeros((40, 80, 3), dtype=np.uint8)
    assert _split_multi_icon_element_detection(bgr, (0, 0, 40, 20), text) is None


def test_split_multi_icon_element_single_icon_and_non_pua_skip() -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _split_multi_icon_element_detection

    bgr = np.zeros((40, 80, 3), dtype=np.uint8)
    assert _split_multi_icon_element_detection(bgr, (0, 0, 20, 20), "\ue000") is None
    assert _split_multi_icon_element_detection(bgr, (0, 0, 40, 20), "OK\ue000") is None
    assert _split_multi_icon_element_detection(bgr, (0, 0, 40, 20), "搜尋") is None


def test_detection_from_bbox_unknown() -> None:
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    det = _detection_from_bbox((0, 0, 20, 20), PICKER_CLASS_UNKNOWN, text="搜")
    assert det.class_name == "unknown"
    assert det.text == "搜"


def test_format_mouse_candidates_includes_unknown() -> None:
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    detections = [
        _detection_from_bbox((0, 0, 20, 20), PICKER_CLASS_UNKNOWN, text="搜"),
    ]
    text = _format_ui_candidates_text(detections)
    assert "class=未知(Unknown)" in text
    assert "text='搜'" in text


def test_should_keep_known_pua() -> None:
    from cua_mcp.select_mouse_target import _known_icons_for_text, _resolve_ocr_class_id

    pua = "\ue002"
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, pua) == YOLO_CLASS_ELEMENT
    icons = _known_icons_for_text(pua)
    assert icons
    assert not any("未知" in str(ii.get("chinese_id", "")) for ii in icons)


def test_should_keep_text_with_unmapped_pua_when_label_present() -> None:
    from cua_mcp.select_mouse_target import _known_icons_for_text, _resolve_ocr_class_id

    text = f"OK\uf000"
    assert _resolve_ocr_class_id(YOLO_CLASS_TEXT, text) == YOLO_CLASS_TEXT
    assert _known_icons_for_text(text) is None


def test_dedupe_overlapping_same_icon_keeps_one() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    star = [{"chinese_id": "星號、我的最愛"}]
    # Near-identical boxes like the log (center=[539,528], w=16, h=16 vs h=15).
    a = UiDetection(
        bbox=(531, 520, 16, 16),
        cx=539,
        cy=528,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=star,
    )
    b = UiDetection(
        bbox=(531, 521, 16, 15),
        cx=539,
        cy=528,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=star,
    )
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 1
    assert kept[0].bbox == (531, 520, 16, 16)


def test_dedupe_overlapping_same_text_keeps_one() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    a = _detection_from_bbox((489, 245, 29, 15), YOLO_CLASS_TEXT, text="圖片")
    b = _detection_from_bbox((490, 245, 29, 15), YOLO_CLASS_TEXT, text="圖片")
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 1
    assert kept[0].text == "圖片"


def test_dedupe_keeps_distinct_labels_even_if_overlapping() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    a = _detection_from_bbox((100, 100, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "星號、我的最愛"}])
    b = _detection_from_bbox((101, 100, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "時鐘、鬧鐘"}])
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 2


def test_dedupe_keeps_non_overlapping_same_label() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    pin = [{"chinese_id": "圖釘"}]
    a = _detection_from_bbox((100, 100, 12, 12), YOLO_CLASS_ELEMENT, icons=pin)
    b = _detection_from_bbox((300, 100, 12, 12), YOLO_CLASS_ELEMENT, icons=pin)
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 2


def test_dedupe_keeps_text_over_overlapping_unknown() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    text = _detection_from_bbox((100, 100, 40, 16), YOLO_CLASS_TEXT, text="儲存")
    unknown = _detection_from_bbox((101, 100, 40, 16), PICKER_CLASS_UNKNOWN)
    kept = _dedupe_overlapping_detections([unknown, text])
    assert len(kept) == 1
    assert kept[0].class_id == YOLO_CLASS_TEXT
    assert kept[0].text == "儲存"


def test_dedupe_keeps_icons_over_overlapping_unknown() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    element = _detection_from_bbox(
        (100, 100, 20, 20),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "下載"}],
    )
    unknown = _detection_from_bbox((100, 100, 18, 18), PICKER_CLASS_UNKNOWN)
    kept = _dedupe_overlapping_detections([unknown, element])
    assert len(kept) == 1
    assert kept[0].class_id == YOLO_CLASS_ELEMENT
    assert kept[0].icons == [{"chinese_id": "下載"}]


def test_dedupe_keeps_overlapping_element_icon_and_text_box() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    element = _detection_from_bbox(
        (100, 100, 24, 24),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "下載"}],
    )
    text = _detection_from_bbox((101, 102, 40, 16), YOLO_CLASS_TEXT, text="下載")
    kept = _dedupe_overlapping_detections([element, text])
    assert len(kept) == 2
    classes = {d.class_id for d in kept}
    assert classes == {YOLO_CLASS_ELEMENT, YOLO_CLASS_TEXT}

def test_fit_vertical_scrollbar_extends_to_up_down_v_arrows() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Track-only YOLO box; arrow buttons sit just outside the ends.
    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 555, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # Combo-box chevrons in the same column must not win.
    combo = _detection_from_bbox(
        (1679, 396, 16, 15),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down, combo])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[0] == 1680
    assert fitted.bbox[2] == 20
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    assert fitted.cy == 418 + (565 - 418) // 2


def test_fit_vertical_scrollbar_shrinks_to_triangle_ends() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((100, 50, 16, 400), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (102, 100, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (102, 300, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (100, 96, 16, 220)


def test_fit_horizontal_scrollbar_extends_to_left_right_arrows() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((220, 500, 100, 16), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (200, 502, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左V箭頭"}],
    )
    right = _detection_from_bbox(
        (330, 502, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, left, right])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 500
    assert fitted.bbox[3] == 16
    assert fitted.bbox[0] == 196
    assert fitted.bbox[0] + fitted.bbox[2] == 346
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"


def test_project_point_onto_scrollbar_snaps_cross_axis_only() -> None:
    from cua_mcp.scrollbar_arrows import project_point_onto_scrollbar

    vertical = (100, 100, 20, 200)
    assert project_point_onto_scrollbar(90, 180, vertical) == (100, 180)
    assert project_point_onto_scrollbar(140, 180, vertical) == (119, 180)
    assert project_point_onto_scrollbar(110, 180, vertical) == (110, 180)
    # Along-axis past the track stays past the track.
    assert project_point_onto_scrollbar(0, 40, vertical) == (100, 40)

    horizontal = (10, 100, 200, 16)
    assert project_point_onto_scrollbar(50, 40, horizontal) == (50, 100)
    assert project_point_onto_scrollbar(50, 130, horizontal) == (50, 115)
    assert project_point_onto_scrollbar(50, 108, horizontal) == (50, 108)


def test_fit_scrollbar_skips_when_end_arrows_missing() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up])
    assert out[0].bbox == scrollbar.bbox


def test_fit_scrollbar_skips_when_fitted_bbox_overlaps_text() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Short YOLO track; far arrows would stretch through a mid-track label.
    scrollbar = _detection_from_bbox((177, 400, 29, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (181, 46, 21, 23),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (185, 864, 14, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    text = _detection_from_bbox(
        (158, 420, 71, 11),
        YOLO_CLASS_TEXT,
        text="取消自動校時",
    )
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, down, text],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上V箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下V箭頭"
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_scrollbar_skips_when_fitted_bbox_overlaps_input() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((177, 400, 29, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (181, 46, 21, 23),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (185, 864, 14, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    field = _detection_from_bbox((160, 500, 80, 24), YOLO_CLASS_INPUT)
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, down, field],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_scrollbar_allows_input_overlap_on_end_arrow() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # event_005-style: input clips only the down-triangle band, not the open track.
    scrollbar = _detection_from_bbox((183, 45, 20, 473), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (186, 50, 12, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (186, 862, 13, 11),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    field = _detection_from_bbox((71, 871, 263, 43), YOLO_CLASS_INPUT)
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down, field])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (183, 46, 20, 831)
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_scrollbar_skips_when_input_straddles_arrow_and_interior() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((183, 400, 20, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (186, 50, 12, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (186, 862, 13, 11),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    # Overlaps down arrow and extends into the open track above it.
    field = _detection_from_bbox((160, 850, 80, 30), YOLO_CLASS_INPUT)
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, down, field],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_horizontal_scrollbar_allows_parallel_text_graze() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # event_001-style: footer text sits just above the bar; 1px vertical graze.
    scrollbar = _detection_from_bbox((410, 398, 669, 24), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (409, 406, 11, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (1724, 408, 7, 9),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    text = _detection_from_bbox(
        (520, 385, 285, 14),
        YOLO_CLASS_TEXT,
        text="離線14 通訊異常 0未驗證1_未知0 Lite 7",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, left, right, text]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (405, 398, 1330, 24)
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"


def test_fit_horizontal_scrollbar_skips_when_text_cuts_into_track() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((410, 398, 669, 24), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (409, 406, 11, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (1724, 408, 7, 9),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    # Deep vertical penetration into the open track (not a 1px graze).
    text = _detection_from_bbox(
        (520, 390, 200, 20),
        YOLO_CLASS_TEXT,
        text="status through track",
    )
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, left, right, text],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_horizontal_scrollbar_allows_tiny_text_on_track() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import DEFAULT_SMALL_TEXT_AS_ELEMENT_MAX_SIDE

    # event_001 + yolo_ui_small: tiny YOLO text on the thumb/track (e.g. "mr").
    scrollbar = _detection_from_bbox((400, 403, 677, 20), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (412, 409, 6, 8),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (1724, 408, 7, 9),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    tiny = _detection_from_bbox(
        (617, 408, 12, 8),
        YOLO_CLASS_TEXT,
        text="mr",
    )
    assert (
        tiny.bbox[2] < DEFAULT_SMALL_TEXT_AS_ELEMENT_MAX_SIDE
        and tiny.bbox[3] < DEFAULT_SMALL_TEXT_AS_ELEMENT_MAX_SIDE
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, left, right, tiny]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (408, 403, 1327, 20)
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"


def test_fit_scrollbar_allows_overlap_with_other_scrollbar() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # event_003-style: vertical fit clips a horizontal bar at the corner.
    vertical = _detection_from_bbox((181, 132, 26, 738), YOLO_CLASS_SCROLLBAR)
    horizontal = _detection_from_bbox((205, 853, 1527, 22), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (185, 49, 15, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (185, 863, 14, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [vertical, horizontal, up, down]
    )
    fitted = next(d for d in out if d.bbox[0] == 181)
    assert fitted.bbox == (181, 45, 26, 835)
    assert next(d for d in out if d.bbox == horizontal.bbox).bbox == horizontal.bbox
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_scrollbar_still_extends_when_text_does_not_overlap() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 555, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # Label sits clear of the track column.
    text = _detection_from_bbox(
        (1500, 480, 80, 14),
        YOLO_CLASS_TEXT,
        text="側邊文字",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down, text])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_vertical_scrollbar_accepts_unknown_icon_as_end() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    # Bottom end is an unrecognized icon (common when icon_map misses a glyph).
    unknown_down = _detection_from_bbox(
        (1684, 555, 11, 10),
        PICKER_CLASS_UNKNOWN,
        text="\uf000",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, unknown_down])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    relabeled = next(
        d
        for d in out
        if d.bbox == unknown_down.bbox
    )
    assert relabeled.class_name == "element"
    assert relabeled.class_id == YOLO_CLASS_ELEMENT
    assert (relabeled.icons or [])[0]["chinese_id"] == "向下滾動箭頭"
    assert (relabeled.icons or [])[0]["pua"] == "\uf000"
    up_out = next(d for d in out if d.bbox == up.bbox)
    assert (up_out.icons or [])[0]["chinese_id"] == "向上滾動箭頭"


def test_fit_vertical_scrollbar_reclassifies_unknown_top_and_bottom() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    unknown_up = _detection_from_bbox(
        (1683, 418, 12, 13),
        PICKER_CLASS_UNKNOWN,
        text="\uf001",
    )
    unknown_down = _detection_from_bbox(
        (1684, 555, 11, 10),
        PICKER_CLASS_UNKNOWN,
        text="\uf002",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, unknown_up, unknown_down]
    )
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[unknown_up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[unknown_down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"
    assert by_bbox[unknown_up.bbox].class_name == "element"
    assert by_bbox[unknown_down.bbox].class_name == "element"


def test_fit_vertical_scrollbar_extends_far_without_gap_limit() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Arrows sit well beyond the old 48px gap; still extend to them.
    scrollbar = _detection_from_bbox((1680, 500, 20, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 300, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 700, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 296
    assert fitted.bbox[1] + fitted.bbox[3] == 714


def test_fit_vertical_scrollbar_prefers_unknown_over_wrong_direction() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    # Closer to the bottom end than the unknown, but wrong direction for top
    # priority: bottom should pick unknown before this down-arrow-as-fallback.
    wrong_near_bottom = _detection_from_bbox(
        (1684, 530, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    unknown_down = _detection_from_bbox(
        (1684, 555, 11, 10),
        PICKER_CLASS_UNKNOWN,
        text="\uf000",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, wrong_near_bottom, unknown_down]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    relabeled = next(d for d in out if d.bbox == unknown_down.bbox)
    assert (relabeled.icons or [])[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_vertical_scrollbar_picks_closest_to_center_on_each_side() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Center at y=540. Farther preferred arrows should lose to nearer ones
    # on the same side of the center.
    scrollbar = _detection_from_bbox((1680, 500, 20, 80), YOLO_CLASS_SCROLLBAR)
    near_up = _detection_from_bbox(
        (1683, 480, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    far_up = _detection_from_bbox(
        (1683, 300, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    near_down = _detection_from_bbox(
        (1684, 600, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    far_down = _detection_from_bbox(
        (1684, 800, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # Below-center up-arrow must not be used for the top end.
    up_on_bottom_side = _detection_from_bbox(
        (1683, 560, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, far_up, near_up, near_down, far_down, up_on_bottom_side]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 476
    assert fitted.bbox[1] + fitted.bbox[3] == 616


def test_create_vertical_scrollbar_from_v_arrow_pair() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (1683, 100, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 400, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = create_scrollbars_from_arrow_pairs([up, down])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (1681, 96, 17, 320)
    by_bbox = {d.bbox: d for d in out if d.class_name != "scrollbar"}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_create_horizontal_scrollbar_from_triangle_pair() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    left = _detection_from_bbox(
        (200, 502, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (500, 504, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    out = create_scrollbars_from_arrow_pairs([left, right])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (196, 500, 320, 18)
    by_bbox = {d.bbox: d for d in out if d.class_name != "scrollbar"}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"
