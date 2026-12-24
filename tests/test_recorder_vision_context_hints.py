"""Vision context tests: field hints, instruction text, drag destinations, and scrollbar tracks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cua_mcp.select_mouse_target import _detection_from_bbox
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from src.recorder.models import RecordedEvent
from src.recorder.vision_context import (
    _BBOX_HIT_TOLERANCE_PX,
    _align_drag_scrollbar_tracks_with_press,
    _drop_point_inside_candidate,
    _force_drag_onto_press_scrollbar,
    _yolo_ocr_fallback_vision_from_detections,
    annotate_scrollbar_track,
    build_vision_context,
    build_vision_context_at_point,
    candidate_offset_for_instruction,
    ensure_click_primary_candidate,
    format_drag_candidate_anchor,
    format_drag_destination_offset_hints,
    format_drag_relative_offset_phrase,
    format_field_context_hint,
    format_input_context_hint,
    format_scrollbar_context_hint,
    primary_candidate_offset,
    promote_click_primary_candidates,
    scrollbar_track_percent_phrase,
    select_click_primary_candidate,
)
from package_patch import patch_package
from recorder_vision_context_support import (
    _parallel_safe_drag_fakes,
)


@pytest.mark.asyncio
async def test_build_vision_context_skips_vision_for_key_events(tmp_path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="key_press",
        key="enter",
        screenshot_path="",
    )
    vision = await build_vision_context(event, run_dir=tmp_path, persist_debug=False)
    assert vision["used_vision"] is False
    assert vision["candidate_text"] == ""


def test_build_vision_context_at_point_uses_explicit_coords(tmp_path) -> None:
    shot = tmp_path / "event.jpeg"
    shot.write_bytes(b"not-a-real-jpeg")
    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="text_input",
        text="nihao",
        screenshot_path=str(shot),
    )
    fake_detections = [
        _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="你好"),
    ]

    with patch_package("src.recorder.vision_context.imread_bgr", return_value=np.zeros((100, 100, 3), dtype=np.uint8)), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=fake_detections,
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=10,
            local_y=10,
            run_dir=tmp_path,
            reference_xy=(110, 210),
        )

    assert vision["used_vision"] is True
    assert vision["local_cursor"] == (10, 10)
    assert "text='你好'" in vision["candidate_text"]
    assert "bgr" in vision
    assert "all_detections" in vision


def test_format_field_context_hint_combines_input_and_inner_text() -> None:
    vision = {
        "local_cursor": (888, 921),
        "candidates": [
            {
                "bbox": [714, 874, 652, 96],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [788, 912, 119, 19],
                "class_name": "text",
                "text": "間間Gemini",
            },
        ],
    }
    hint = format_field_context_hint(vision)
    assert hint == "輸入欄內可見文字: 「間間Gemini」"


def test_format_field_context_hint_prefers_typed_text_for_text_input() -> None:
    vision = {
        "local_cursor": (10, 10),
        "candidates": [
            {"bbox": [0, 0, 100, 30], "class_name": "input", "text": None},
            {"bbox": [5, 5, 40, 20], "class_name": "text", "text": "間間Gemini"},
        ],
    }
    hint = format_field_context_hint(vision, typed_text="hello")
    assert hint == "輸入欄內可見文字: 「hello」"


def test_format_scrollbar_context_hint_with_adjacent_text() -> None:
    vision = {
        "local_cursor": (3611, 358),
        "candidates": [
            {
                "bbox": [3600, 272, 21, 172],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [3500, 320, 60, 14],
                "class_name": "text",
                "text": "資產總覽",
            },
        ],
    }
    hint = format_scrollbar_context_hint(vision)
    assert hint == "滾動條旁可見內容: 「資產總覽」"
    assert format_field_context_hint(vision) == hint


def test_format_scrollbar_context_hint_without_adjacent_text() -> None:
    vision = {
        "local_cursor": (2115, 577),
        "candidates": [
            {
                "bbox": [2104, 156, 22, 842],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    hint = format_scrollbar_context_hint(vision)
    assert hint == "最近的滾動條（無可辨識內容）"
    assert format_field_context_hint(vision) == hint


def test_format_field_context_hint_prefers_closer_input_over_scrollbar() -> None:
    vision = {
        "local_cursor": (700, 1056),
        "candidates": [
            {
                "bbox": [564, 1040, 221, 31],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [602, 1049, 33, 16],
                "class_name": "text",
                "text": "搜尋",
            },
            {
                "bbox": [3600, 272, 21, 172],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [3500, 320, 60, 14],
                "class_name": "text",
                "text": "資產總覽",
            },
        ],
    }
    assert (
        format_input_context_hint(vision)
        == "輸入欄內可見文字: 「搜尋」"
    )
    assert (
        format_field_context_hint(vision)
        == "輸入欄內可見文字: 「搜尋」"
    )


def test_format_drag_relative_offset_phrase_below() -> None:
    assert format_drag_relative_offset_phrase(-2, 49) == "下方49個像素"


def test_format_drag_relative_offset_phrase_right_and_below() -> None:
    assert format_drag_relative_offset_phrase(12, 49) == "右方12個像素、下方49個像素"


def test_format_drag_relative_offset_phrase_negligible() -> None:
    assert format_drag_relative_offset_phrase(2, -3) is None


def test_format_drag_candidate_anchor_text() -> None:
    assert format_drag_candidate_anchor({"class_name": "text", "text": "Desktop"}) == "「Desktop」文字"


def test_format_drag_candidate_anchor_uia_control_type() -> None:
    assert format_drag_candidate_anchor(
        {
            "class_name": "text",
            "text": "應用程式及其他",
            "source": "uia",
            "uia_control_type": "list_item",
        }
    ) == "「應用程式及其他」清單項目"
    assert format_drag_candidate_anchor(
        {
            "class_name": "text",
            "text": "確定",
            "source": "uia",
            "uia_control_type": "button",
        }
    ) == "「確定」按鈕"


def test_format_drag_candidate_anchor_icon() -> None:
    candidate = {
        "class_name": "element",
        "text": "",
        "icons": [{"chinese_id": "Chrome"}],
    }
    assert format_drag_candidate_anchor(candidate) == "「Chrome」圖示"


def test_format_drag_candidate_anchor_prefers_text_over_icon() -> None:
    candidate = {
        "class_name": "text",
        "text": "\ue024速的網域 (3)",
        "icons": [{"chinese_id": "下載"}],
    }
    assert format_drag_candidate_anchor(candidate) == "「速的網域 (3)」文字"


def test_format_drag_candidate_anchor_element_text() -> None:
    assert format_drag_candidate_anchor({"class_name": "element", "text": "a"}) == "「a」元素"


def test_format_drag_candidate_anchor_unknown_text() -> None:
    assert format_drag_candidate_anchor({"class_name": "unknown", "text": "搜"}) == "「搜」未知"


def test_candidate_label_for_hint_includes_unknown() -> None:
    from src.recorder.vision_context import _candidate_label_for_hint

    assert _candidate_label_for_hint({"class_name": "unknown", "text": "搜"}) == "「搜」未知"
    assert _candidate_label_for_hint({"class_name": "unknown", "text": ""}) == "未知"


def test_list_primary_target_options_includes_unknown() -> None:
    from src.recorder.vision_context import list_primary_target_options

    options = list_primary_target_options(
        {
            "candidates": [
                {"class_name": "unknown", "text": "搜", "bbox": [0, 0, 20, 20]},
                {"class_name": "text", "text": "設定", "bbox": [30, 0, 20, 20]},
            ]
        }
    )
    assert len(options) == 2
    assert options[0] == {
        "index": 0,
        "label": "「搜」未知",
        "display": "「搜」未知（目前）",
    }
    assert options[1]["label"] == "「設定」文字"


def test_list_nearby_landmark_options_skips_unknown() -> None:
    from src.recorder.vision_context import list_nearby_landmark_options

    options = list_nearby_landmark_options(
        {
            "local_cursor": [10, 10],
            "candidates": [
                {
                    "bbox": [0, 0, 20, 20],
                    "center": [10, 10],
                    "class_name": "element",
                    "text": "",
                    "icons": [{"chinese_id": "Chrome"}],
                },
                {
                    "bbox": [40, 0, 20, 20],
                    "center": [50, 10],
                    "class_name": "unknown",
                    "text": "\ue01a",
                },
                {
                    "bbox": [0, 40, 40, 20],
                    "center": [20, 50],
                    "class_name": "text",
                    "text": "OneNote",
                },
            ],
        },
        instruction="點擊「Chrome」圖示",
    )
    labels = [opt["label"] for opt in options]
    assert labels == ["「OneNote」文字"]
    assert not any("未知" in label for label in labels)


def test_format_drag_destination_offset_hints_desktop_like() -> None:
    destination = {
        "local_cursor": (189, 638),
        "candidates": [
            {
                "bbox": [166, 661, 37, 16],
                "center": [184, 669],
                "class_name": "text",
                "text": "拖銓",
            },
            {
                "bbox": [163, 581, 56, 16],
                "center": [191, 589],
                "class_name": "text",
                "text": "Desktop",
            },
        ],
    }
    hints = format_drag_destination_offset_hints(destination)
    assert "[index 1] 「Desktop」: 下方49個像素" in hints


def test_candidate_offset_for_instruction_matches_desktop() -> None:
    destination = {
        "local_cursor": (189, 638),
        "candidates": [
            {
                "center": [191, 589],
                "class_name": "text",
                "text": "Desktop",
            },
        ],
    }
    assert candidate_offset_for_instruction(destination, "Desktop") == "下方49個像素"


def test_format_drag_destination_offset_hints_when_drop_inside_anchor() -> None:
    destination = {
        "local_cursor": (188, 672),
        "candidates": [
            {
                "bbox": [171, 665, 35, 15],
                "center": [188, 672],
                "class_name": "text",
                "text": "振銓",
            },
        ],
    }
    hints = format_drag_destination_offset_hints(destination)
    assert "[index 0] 「振銓」: (on anchor, offset negligible)" in hints


def test_format_drag_destination_offset_hints_keeps_inside_box_offset_for_drag() -> None:
    destination = {
        "local_cursor": (718, 175),
        "candidates": [
            {
                "bbox": [694, 140, 70, 91],
                "center": [729, 185],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "選單"}],
            },
        ],
    }
    hints = format_drag_destination_offset_hints(destination, omit_when_inside=False)
    assert "[index 0] 「選單」圖示: 左方11個像素、上方10個像素" in hints


def test_candidate_offset_for_instruction_keeps_inside_box_offset_for_drag() -> None:
    destination = {
        "local_cursor": (718, 175),
        "candidates": [
            {
                "bbox": [694, 140, 70, 91],
                "center": [729, 185],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "選單"}],
            },
        ],
    }
    assert candidate_offset_for_instruction(
        destination,
        "選單",
        omit_when_inside=False,
    ) == "左方11個像素、上方10個像素"


def test_candidate_offset_for_instruction_when_drop_inside_anchor() -> None:
    destination = {
        "local_cursor": (188, 672),
        "candidates": [
            {
                "bbox": [171, 665, 35, 15],
                "center": [188, 672],
                "class_name": "text",
                "text": "振銓",
            },
        ],
    }
    assert candidate_offset_for_instruction(destination, "振銓") is None


def test_drop_point_inside_candidate_allows_small_tolerance() -> None:
    candidate = {"bbox": [57, 272, 27, 12], "center": [70, 278], "text": "下載"}
    assert _drop_point_inside_candidate(66, 271, candidate)
    assert _drop_point_inside_candidate(57, 272 - _BBOX_HIT_TOLERANCE_PX, candidate)
    assert not _drop_point_inside_candidate(
        57, 272 - _BBOX_HIT_TOLERANCE_PX - 1, candidate
    )


def test_primary_candidate_offset_none_when_click_within_bbox_tolerance() -> None:
    vision = {
        "local_cursor": (66, 271),
        "candidates": [
            {
                "bbox": [57, 272, 27, 12],
                "center": [70, 278],
                "class_name": "text",
                "text": "下載",
            },
        ],
    }
    assert primary_candidate_offset(vision) is None


@pytest.mark.asyncio
async def test_drag_destination_uses_hit_target_when_drop_inside_text(tmp_path) -> None:
    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"x")
    end_shot.write_bytes(b"x")
    event = RecordedEvent(
        index=7,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(43, 638),
        end_xy=(2108, 672),
        monitor_offset=(0, 0),
        end_monitor_offset=(1920, 0),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
    )
    start_detections = [
        _detection_from_bbox((12, 607, 51, 50), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Chrome"}]),
        _detection_from_bbox((10, 680, 58, 14), YOLO_CLASS_TEXT, text="Cbhrome"),
    ]
    end_detections = [
        _detection_from_bbox((171, 665, 35, 15), YOLO_CLASS_TEXT, text="振銓"),
        _detection_from_bbox((162, 580, 56, 15), YOLO_CLASS_TEXT, text="Desktop"),
    ]
    fake_imread, fake_build = _parallel_safe_drag_fakes(start_detections, end_detections)

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        side_effect=fake_imread,
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_build,
    ):
        vision = await build_vision_context(event, run_dir=tmp_path, persist_debug=False)

    destination = vision["destination"]
    assert destination["candidates"][0]["text"] == "振銓"
    assert "text='振銓'" in destination["candidate_text"]
    assert "text='Desktop'" in destination["candidate_text"]


@pytest.mark.asyncio
async def test_build_vision_context_drag_includes_destination_offset_hints(tmp_path) -> None:
    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"x")
    end_shot.write_bytes(b"x")
    event = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(33, 637),
        end_xy=(2100, 638),
        monitor_offset=(0, 0),
        end_monitor_offset=(1920, 0),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
    )
    start_detections = [
        _detection_from_bbox(
            (13, 607, 52, 50),
            YOLO_CLASS_ELEMENT,
            text="\ue007",
            icons=[{"chinese_id": "Chrome"}],
        ),
        _detection_from_bbox((10, 680, 58, 14), YOLO_CLASS_TEXT, text="Chrome"),
    ]
    end_detections = [
        _detection_from_bbox((162, 580, 56, 15), YOLO_CLASS_TEXT, text="Desktop"),
    ]
    fake_imread, fake_build = _parallel_safe_drag_fakes(start_detections, end_detections)

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        side_effect=fake_imread,
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_build,
    ):
        vision = await build_vision_context(event, run_dir=tmp_path, persist_debug=False)

    destination = vision["destination"]
    assert "destination_offset_hints" in destination
    assert "「Desktop」" in destination["destination_offset_hints"]


def test_list_primary_target_options_limits_to_ten_closest() -> None:
    from src.recorder.vision_context import (
        _MAX_PRIMARY_TARGET_OPTIONS,
        list_primary_target_options,
    )

    candidates = [
        {
            "bbox": [i * 30, 0, 20, 14],
            "center": [i * 30 + 10, 7],
            "class_name": "text",
            "text": f"項目{i}",
        }
        for i in range(15)
    ]
    options = list_primary_target_options({"candidates": candidates})

    assert _MAX_PRIMARY_TARGET_OPTIONS == 10
    assert len(options) == 10
    assert [opt["index"] for opt in options] == list(range(10))
    assert options[0]["display"] == "「項目0」文字（目前）"
    assert options[9]["label"] == "「項目9」文字"
    assert all(opt["index"] < 10 for opt in options)


def test_annotate_scrollbar_track_vertical_percent() -> None:
    from cua_mcp.scrollbar_arrows import scrollbar_axis_percent

    scrollbar = _detection_from_bbox((100, 0, 20, 100), YOLO_CLASS_SCROLLBAR)
    vision = {
        "candidates": [
            {
                "bbox": [105, 40, 10, 10],
                "center": [110, 45],
                "class_name": "element",
                "text": None,
                "icons": [{"chinese_id": "某個圖示"}],
            },
            {
                "bbox": list(scrollbar.bbox),
                "center": [110, 50],
                "class_name": "scrollbar",
                "text": None,
            },
        ]
    }
    track = annotate_scrollbar_track(
        vision,
        local_x=110,
        local_y=60,
        all_detections=[scrollbar],
    )
    assert track is not None
    assert track["axis"] == "vertical"
    assert track["percent"] == scrollbar_axis_percent(110, 60, scrollbar.bbox)
    assert vision["candidates"][0]["class_name"] == "scrollbar"
    assert scrollbar_track_percent_phrase(vision) == f"的{track['percent']}%處"


def test_annotate_scrollbar_track_uses_parent_bar_not_thumb_leaf() -> None:
    """Thumb press projected onto parent ScrollBar peer → vertical mid-track %."""
    from cua_mcp.scrollbar_arrows import scrollbar_axis_percent
    from src.recorder.vision_context import _efp_peer_detection_from_payload

    parent_bbox = (1735, 454, 15, 384)
    thumb_xy = (1743, 646)
    peer = _efp_peer_detection_from_payload(
        {
            "name": "Position",
            "value": "",
            "control_type": "thumb",
            "bbox": [1735, 642, 15, 8],
            "parents": [
                {
                    "control_type": "scrollbar",
                    "name": "Vertical scrollbar",
                    "bbox": list(parent_bbox),
                }
            ],
        },
        monitor_offset=(0, 0),
        local_x=thumb_xy[0],
        local_y=thumb_xy[1],
        existing=[],
    )
    assert peer is not None
    assert peer.bbox == parent_bbox
    vision = {
        "candidates": [
            {
                "bbox": list(peer.bbox),
                "center": [1742, 646],
                "class_name": "scrollbar",
                "source": "uia_efp",
            }
        ]
    }
    track = annotate_scrollbar_track(
        vision,
        local_x=thumb_xy[0],
        local_y=thumb_xy[1],
        all_detections=[peer],
    )
    assert track is not None
    assert track["axis"] == "vertical"
    assert track["bbox"] == list(parent_bbox)
    assert track["percent"] == scrollbar_axis_percent(*thumb_xy, parent_bbox)
    assert track["percent"] != 53

    end_vision: dict = {"candidates": []}
    end_track = annotate_scrollbar_track(
        end_vision,
        local_x=1761,
        local_y=536,
        require_point_inside=False,
        scrollbar_bbox=parent_bbox,
    )
    assert end_track is not None
    assert end_track["percent"] == scrollbar_axis_percent(1761, 536, parent_bbox)
    assert end_track["percent"] != 100


def test_annotate_scrollbar_track_skips_end_arrow() -> None:
    scrollbar = _detection_from_bbox((100, 0, 20, 100), YOLO_CLASS_SCROLLBAR)
    arrow = _detection_from_bbox(
        (100, 0, 20, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上滾動箭頭"}],
    )
    vision = {
        "candidates": [
            {
                "bbox": list(arrow.bbox),
                "center": [110, 8],
                "class_name": "element",
                "icons": [{"chinese_id": "向上滾動箭頭"}],
            },
            {
                "bbox": list(scrollbar.bbox),
                "center": [110, 50],
                "class_name": "scrollbar",
            },
        ]
    }
    track = annotate_scrollbar_track(
        vision,
        local_x=110,
        local_y=8,
        all_detections=[scrollbar, arrow],
    )
    assert track is None
    assert "scrollbar_track" not in vision


def test_annotate_scrollbar_track_horizontal_and_outside_cast() -> None:
    from cua_mcp.scrollbar_arrows import point_from_scrollbar_percent

    bbox = (0, 100, 200, 16)
    vision = {
        "candidates": [
            {
                "bbox": list(bbox),
                "center": [100, 108],
                "class_name": "scrollbar",
            }
        ]
    }
    track = annotate_scrollbar_track(
        vision,
        local_x=50,
        local_y=108,
        all_detections=[_detection_from_bbox(bbox, YOLO_CLASS_SCROLLBAR)],
    )
    assert track is not None
    assert track["axis"] == "horizontal"
    assert track["percent"] == 25

    end_vision: dict = {"candidates": []}
    end_track = annotate_scrollbar_track(
        end_vision,
        local_x=500,
        local_y=0,
        require_point_inside=False,
        scrollbar_bbox=bbox,
    )
    assert end_track is not None
    assert end_track["percent"] == 100
    assert point_from_scrollbar_percent(bbox, 100)[0] == 199


def test_annotate_scrollbar_track_skips_covering_pane_with_data_item() -> None:
    """Excel sheet pane scrollbar must not steal track % from a cell leaf."""
    pane = (0, 300, 1898, 672)
    cell = (610, 366, 72, 22)
    local_x, local_y = 647, 381
    scrollbar = _detection_from_bbox(pane, YOLO_CLASS_SCROLLBAR, source="uia")
    cell_det = _detection_from_bbox(
        cell,
        YOLO_CLASS_TEXT,
        text="I3",
        source="uia",
        uia_control_type="data_item",
    )
    vision = {
        "local_cursor": [local_x, local_y],
        "candidates": [
            {
                "bbox": list(pane),
                "center": [949, 636],
                "class_name": "scrollbar",
                "text": None,
                "source": "uia",
            },
            {
                "bbox": list(cell),
                "center": [646, 377],
                "class_name": "text",
                "text": "I3",
                "source": "uia",
                "uia_control_type": "data_item",
            },
        ],
    }
    track = annotate_scrollbar_track(
        vision,
        local_x=local_x,
        local_y=local_y,
        all_detections=[scrollbar, cell_det],
    )
    assert track is None
    assert "scrollbar_track" not in vision
    assert vision["candidates"][0]["class_name"] == "scrollbar"

    ensure_click_primary_candidate(vision)
    assert vision["candidates"][0].get("uia_control_type") == "data_item"
    assert vision["candidates"][0].get("text") == "I3"
    assert scrollbar_track_percent_phrase(vision) is None


def test_yolo_ocr_fallback_twin_skips_covering_scrollbar_with_data_item_leaf() -> None:
    """UIA data_item leaf must stop twin track-% on a pane-sized scrollbar."""
    pane = (0, 300, 1898, 672)
    cell = (754, 521, 72, 22)
    nearby_icon = (784, 303, 16, 14)
    local_x, local_y = 790, 532
    pane_sb = _detection_from_bbox(pane, YOLO_CLASS_SCROLLBAR, source="uia")
    icon = _detection_from_bbox(
        nearby_icon,
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "國旗"}],
        source="ocr",
    )
    cell_det = _detection_from_bbox(
        cell,
        YOLO_CLASS_TEXT,
        text="K10",
        source="uia",
        uia_control_type="data_item",
    )
    bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)

    without_leaf = _yolo_ocr_fallback_vision_from_detections(
        bgr,
        [pane_sb, icon],
        local_x,
        local_y,
    )
    assert without_leaf is not None
    assert isinstance(without_leaf.get("scrollbar_track"), dict)
    assert without_leaf["candidates"][0]["class_name"] == "scrollbar"
    assert scrollbar_track_percent_phrase(without_leaf) is not None

    twin = _yolo_ocr_fallback_vision_from_detections(
        bgr,
        [pane_sb, icon],
        local_x,
        local_y,
        content_leaf_detections=[cell_det],
    )
    assert twin is not None
    assert "scrollbar_track" not in twin
    assert twin["candidates"][0]["class_name"] != "scrollbar"
    assert scrollbar_track_percent_phrase(twin) is None
    # data_item stays out of the YOLO twin hub
    assert twin["candidates"][0].get("uia_control_type") != "data_item"


def test_scrollbar_track_percent_phrase_requires_scrollbar_primary() -> None:
    """Stale track metadata must not phrase when primary is a data_item leaf."""
    vision = {
        "scrollbar_track": {
            "bbox": [0, 300, 1898, 672],
            "axis": "horizontal",
            "percent": 34,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [610, 366, 72, 22],
                "center": [646, 377],
                "class_name": "text",
                "text": "I3",
                "uia_control_type": "data_item",
            },
            {
                "bbox": [0, 300, 1898, 672],
                "center": [949, 636],
                "class_name": "scrollbar",
            },
        ],
    }
    assert scrollbar_track_percent_phrase(vision) is None

    vision["candidates"] = list(reversed(vision["candidates"]))
    assert scrollbar_track_percent_phrase(vision) == "的34%處"


def test_align_drag_scrollbar_tracks_forces_yolo_twins_like_uia() -> None:
    """Off-bar release + start twin missing track still get %→% twin wording."""
    from src.recorder.analyze import instruction_for_drag
    from src.recorder.uia_replay_repair import build_yolo_ocr_fallback_from_vision

    bbox = [210, 120, 17, 236]
    start_track = {
        "bbox": bbox,
        "axis": "vertical",
        "percent": 65,
        "anchor_class": "scrollbar",
    }
    scrollbar_cand = {
        "bbox": list(bbox),
        "center": [218, 238],
        "class_name": "scrollbar",
        "text": None,
    }
    input_cand = {
        "bbox": [100, 120, 220, 236],
        "center": [210, 238],
        "class_name": "input",
        "text": None,
    }
    # Start twin saw a scrollbar candidate but point-inside track annotate missed.
    start_twin = {
        "used_vision": True,
        "vision_path": "yolo_ocr",
        "candidates": [dict(scrollbar_cand)],
        "candidate_text": "scrollbar",
        "local_cursor": (218, 273),
    }
    # Dest twin ranked the large adjacent input over the thin bar.
    dest_twin = {
        "used_vision": True,
        "vision_path": "yolo_ocr",
        "candidates": [dict(input_cand), dict(scrollbar_cand)],
        "candidate_text": "input",
        "local_cursor": (218, 155),
    }
    start_compact = {
        "used_vision": True,
        "scrollbar_track": start_track,
        "candidates": [dict(scrollbar_cand)],
        "candidate_text": "scrollbar",
        "local_cursor": (218, 273),
        "yolo_ocr_fallback_vision": start_twin,
    }
    end_compact = {
        "used_vision": True,
        "candidates": [dict(input_cand)],
        "candidate_text": "input",
        "local_cursor": (218, 155),
        "yolo_ocr_fallback_vision": dest_twin,
    }

    _align_drag_scrollbar_tracks_with_press(
        start_compact,
        end_compact,
        start_local=(218, 273),
        end_local=(218, 155),
        force_primary_end=True,
        force_dest_twin=True,
    )

    assert isinstance(end_compact.get("scrollbar_track"), dict)
    assert isinstance(start_twin.get("scrollbar_track"), dict)
    assert isinstance(dest_twin.get("scrollbar_track"), dict)
    assert dest_twin["candidates"][0]["class_name"] == "scrollbar"
    assert instruction_for_drag(start_twin, dest_twin) == (
        f"從滾動條的{start_twin['scrollbar_track']['percent']}%處"
        f"拖到{dest_twin['scrollbar_track']['percent']}%處"
    )

    event = RecordedEvent.from_dict(
        {
            "index": 8,
            "timestamp_utc": "2026-11-10T00:00:00+00:00",
            "kind": "drag",
            "button": "left",
            "cursor_xy": [218, 273],
            "end_xy": [218, 155],
            "click_window": {
                "hwnd": 1,
                "title": "另存新檔",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 960, 571],
                "class_name": "#32770",
            },
            "end_click_window": {
                "hwnd": 1,
                "title": "另存新檔",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 960, 571],
                "class_name": "#32770",
            },
        }
    )
    fallback = build_yolo_ocr_fallback_from_vision(
        event,
        {**start_compact, "destination": end_compact},
    )
    assert fallback is not None
    assert "從滾動條的" in fallback["instruction"]
    assert "%處拖到" in fallback["instruction"]
    assert "拖到輸入欄" not in fallback["instruction"]
    drag = next(call for call in fallback["tool_calls"] if call["name"] == "drag")
    assert "滾動條" in drag["arguments"]["start_instruction"]
    assert "%" in drag["arguments"]["start_instruction"]
    assert "%" in drag["arguments"]["destination_instruction"]


def test_force_drag_onto_press_scrollbar_noops_without_track() -> None:
    vision = {"candidates": [{"bbox": [0, 0, 10, 10], "class_name": "input"}]}
    assert (
        _force_drag_onto_press_scrollbar(
            vision,
            local_xy=(5, 5),
            start_track=None,
        )
        is None
    )
    assert "scrollbar_track" not in vision


# ---------------------------------------------------------------------------
# UIA-path targets are UIA-sourced only (EFP input vs nested OCR icon)
# ---------------------------------------------------------------------------


def test_select_click_primary_efp_input_beats_nested_ocr_icon() -> None:
    """UIA path: the injected EFP Input owns the click, not the OCR icon in it."""
    from uia_primary_fixture import CLICK_XY, EFP_NAME, uia_candidates

    candidates = uia_candidates()
    # Raw order with the icon first, as the nested-icon rule used to produce.
    candidates.insert(0, candidates.pop(1))
    primary = select_click_primary_candidate(candidates, *CLICK_XY)
    assert primary is not None
    assert primary["source"] == "uia_efp"
    assert primary["text"] == EFP_NAME
    promoted = promote_click_primary_candidates(candidates, *CLICK_XY)
    assert promoted[0]["source"] == "uia_efp"


def test_select_click_primary_pure_yolo_input_still_yields_nested_icon() -> None:
    """YOLO+OCR path (no EFP peer): the nested icon stays the primary."""
    from uia_primary_fixture import CLICK_XY, ICON_LABEL, yolo_ocr_candidates

    candidates = yolo_ocr_candidates()
    primary = select_click_primary_candidate(candidates, *CLICK_XY)
    assert primary is not None
    assert primary["icons"][0]["chinese_id"] == ICON_LABEL
    promoted = promote_click_primary_candidates(candidates, *CLICK_XY)
    assert promoted[0]["icons"][0]["chinese_id"] == ICON_LABEL
    assert promoted[1]["class_name"] == "input"


def test_select_click_primary_prefetched_uia_input_still_yields_nested_icon() -> None:
    """Prefetched ``uia`` Inputs on the YOLO path are not EFP hubs."""
    from uia_primary_fixture import (
        CLICK_XY,
        ICON_LABEL,
        efp_input_candidate,
        icon_candidate,
    )

    inp = efp_input_candidate()
    inp["source"] = "uia"
    primary = select_click_primary_candidate([inp, icon_candidate()], *CLICK_XY)
    assert primary is not None
    assert primary["icons"][0]["chinese_id"] == ICON_LABEL


def test_primary_candidate_offset_efp_input_with_nested_icon() -> None:
    """EFP Input primary + icon under the click → offset from the field center."""
    from uia_primary_fixture import CLICK_XY, uia_candidates

    vision = {"candidates": uia_candidates(), "local_cursor": CLICK_XY}
    # Input center x=978, click x=960 → 18px left; dy=3 is below the threshold.
    assert primary_candidate_offset(vision) == "左方18個像素"


def test_primary_candidate_offset_efp_input_body_click_has_no_offset() -> None:
    """Click on the field body (no icon under the cursor) keeps the bare hub."""
    from uia_primary_fixture import uia_candidates

    vision = {"candidates": uia_candidates(), "local_cursor": (1020, 406)}
    assert primary_candidate_offset(vision) is None


def test_uia_primary_guard_demotes_ocr_icon_primary() -> None:
    from cua_mcp.select_ui_element import UiDetection
    from src.recorder.vision_context import (
        VISION_PATH_UIA_PRIMARY_NOT_UIA_REASON,
        _maybe_demote_uia_path_for_non_uia_primary,
    )

    icon = UiDetection(
        bbox=(949, 398, 22, 22),
        cx=960,
        cy=409,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        text="",
        icons=[{"chinese_id": "空心圓圈、單選鈕"}],
        source="ocr",
    )
    efp = UiDetection(
        bbox=(903, 400, 150, 13),
        cx=978,
        cy=406,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="帳號|Textbox|txt_ID",
        source="uia_efp",
    )
    timing: dict = {"vision_path": "uia", "recording_uia_sufficient": True}
    assert _maybe_demote_uia_path_for_non_uia_primary(
        vision_timing=timing, uia_primary=icon, detections=[efp, icon]
    )
    assert timing["vision_path"] == "yolo_ocr"
    assert timing["vision_path_reason"] == VISION_PATH_UIA_PRIMARY_NOT_UIA_REASON
    assert timing["recording_uia_sufficient"] is False


def test_uia_primary_guard_keeps_uia_named_primaries() -> None:
    from cua_mcp.select_ui_element import UiDetection
    from src.recorder.vision_context import (
        _maybe_demote_uia_path_for_non_uia_primary,
    )

    efp = UiDetection(
        bbox=(903, 400, 150, 13),
        cx=978,
        cy=406,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="帳號|Textbox|txt_ID",
        source="uia_efp",
    )
    # YOLO box that borrowed the EFP Name stays UIA-named.
    borrowed = UiDetection(
        bbox=(897, 394, 159, 26),
        cx=976,
        cy=407,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="帳號|Textbox|txt_ID",
        source="yolo",
    )
    # Unlabeled YOLO box is not an OCR/YOLO name.
    bare = UiDetection(
        bbox=(897, 394, 159, 26),
        cx=976,
        cy=407,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text=None,
        source="yolo",
    )
    for primary in (efp, borrowed, bare):
        timing: dict = {"vision_path": "uia"}
        assert not _maybe_demote_uia_path_for_non_uia_primary(
            vision_timing=timing, uia_primary=primary, detections=[efp, primary]
        )
        assert timing["vision_path"] == "uia"
    # Already-YOLO paths are never touched.
    yolo_timing: dict = {"vision_path": "yolo_ocr"}
    assert not _maybe_demote_uia_path_for_non_uia_primary(
        vision_timing=yolo_timing, uia_primary=None, detections=[]
    )


def test_stored_unlabeled_tree_item_same_bbox_textbox_takes_uia_path(
    tmp_path: Path,
) -> None:
    """Old unlabeled hover EFP promotes the same-bbox Textbox wrapper hub."""
    from src.recorder.analyze import rebuild_pointer_instruction
    from src.recorder.compile_tool_calls import compile_tool_calls

    run_dir = tmp_path / "wrapper_hub"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_010.jpeg").write_bytes(b"x")
    field_name = "財產編號|Textbox|txt_PC_AssetSN"
    stored_efp = {
        "bbox": [215, 274, 1353, 21],
        "control_type": "tree_item",
        "name": "",
        "value": "",
        "parents": [
            {
                "control_type": "pane",
                "name": field_name,
                "automation_id": "txt_PC_AssetSN",
                "bbox": [215, 274, 1353, 21],
            },
            {
                "control_type": "pane",
                "automation_id": "EditPanel",
                "bbox": [115, 134, 1531, 649],
            },
        ],
    }
    event = RecordedEvent(
        index=10,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(500, 284),
        click_count=1,
        button="left",
        screenshot_path=str(run_dir / "screenshots" / "event_010.jpeg"),
        monitor_offset=(0, 0),
        element_from_point=dict(stored_efp),
    )
    ocr = _detection_from_bbox(
        (10, 10, 40, 14), YOLO_CLASS_TEXT, text="附近OCR", source="ocr"
    )
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((800, 1700, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[ocr],
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=500,
            local_y=284,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert vision.get("vision_path") == "uia"
    assert event.element_from_point is not None
    assert event.element_from_point["name"] == field_name
    assert event.element_from_point["control_type"] == "input"
    assert event.element_from_point.get("efp_host", {}).get("control_type") == "tree_item"
    assert vision["candidates"][0]["source"] == "uia_efp"
    assert vision["candidates"][0]["text"] == field_name
    instruction = rebuild_pointer_instruction(event, vision)
    assert instruction is not None
    calls = compile_tool_calls(event, instruction, vision=vision)
    assert calls is not None
    move = calls[0]["arguments"]
    assert move["hub_source"] == "uia_efp"
    assert move["name"] == field_name
    assert move["efp_control_type"] == "input"


def test_vision_from_yolo_payload_restores_in_hub_twin() -> None:
    from src.recorder.vision_context import (
        _compact_vision_point,
        _vision_from_yolo_payload,
    )

    block = {
        "candidates": [
            {
                "bbox": [845, 621, 58, 16],
                "center": [874, 629],
                "class_name": "text",
                "text": "檔案總管",
            }
        ],
        "candidate_text": "檔案總管",
        "local_cursor": [873, 616],
        "hub_bbox": [816, 559, 114, 111],
    }
    payload = {
        "candidates": [],
        "local_cursor": [873, 616],
        "in_hub_twin_checked": True,
        "in_hub_twin": block,
    }
    vision = _vision_from_yolo_payload(payload)
    assert vision["in_hub_twin_checked"] is True
    assert vision["in_hub_twin_vision"]["hub_bbox"] == [816, 559, 114, 111]
    assert vision["in_hub_twin_vision"]["candidates"] == block["candidates"]

    compact = _compact_vision_point(vision)
    assert compact["in_hub_twin_checked"] is True
    assert compact["in_hub_twin_vision"]["hub_bbox"] == [816, 559, 114, 111]

    # Legacy cache payload: no marker, no twin.
    legacy = _vision_from_yolo_payload({"candidates": [], "local_cursor": [1, 2]})
    assert "in_hub_twin_checked" not in legacy
    assert "in_hub_twin_vision" not in legacy


def test_build_vision_records_in_hub_twin_for_uia_primary(tmp_path: Path) -> None:
    """UIA-primary click: far landmark stays in the whole-screen twin only."""
    run_dir = tmp_path / "in_hub"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_010.jpeg").write_bytes(b"x")
    stored_efp = {
        "bbox": [816, 559, 114, 111],
        "control_type": "hyperlink",
        "name": "Launch 檔案總管",
        "value": "",
        "parents": [],
    }
    event = RecordedEvent(
        index=10,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(873, 616),
        click_count=1,
        button="left",
        screenshot_path=str(run_dir / "screenshots" / "event_010.jpeg"),
        monitor_offset=(0, 0),
        element_from_point=dict(stored_efp),
    )
    far_line = _detection_from_bbox(
        (526, 604, 60, 16), YOLO_CLASS_TEXT, text="LINE", source="ocr"
    )
    label = _detection_from_bbox(
        (845, 621, 58, 16), YOLO_CLASS_TEXT, text="檔案總管", source="ocr"
    )
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((800, 1000, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[far_line, label],
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=873,
            local_y=616,
            run_dir=run_dir,
            persist_debug=True,
        )
    assert vision.get("vision_path") == "uia"
    assert vision["in_hub_twin_checked"] is True
    in_hub = vision["in_hub_twin_vision"]
    assert in_hub["hub_bbox"] == [816, 559, 114, 111]
    texts = {c.get("text") for c in in_hub["candidates"]}
    assert "檔案總管" in texts and "LINE" not in texts
    whole = {c.get("text") for c in vision["yolo_ocr_fallback_vision"]["candidates"]}
    assert "LINE" in whole
    payload = json.loads(
        (run_dir / "yolo_ocr" / "event_010.json").read_text(encoding="utf-8")
    )
    assert payload["in_hub_twin_checked"] is True
    assert payload["in_hub_twin"]["hub_bbox"] == [816, 559, 114, 111]


def test_build_vision_marks_checked_without_in_hub_twin(tmp_path: Path) -> None:
    """Hub holds no detection: record the marker only, never a far landmark."""
    run_dir = tmp_path / "in_hub_none"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_011.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=11,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(873, 616),
        click_count=1,
        button="left",
        screenshot_path=str(run_dir / "screenshots" / "event_011.jpeg"),
        monitor_offset=(0, 0),
        element_from_point={
            "bbox": [816, 559, 114, 111],
            "control_type": "hyperlink",
            "name": "Launch 檔案總管",
            "value": "",
            "parents": [],
        },
    )
    far_line = _detection_from_bbox(
        (526, 604, 60, 16), YOLO_CLASS_TEXT, text="LINE", source="ocr"
    )
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((800, 1000, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[far_line],
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=873,
            local_y=616,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert vision.get("vision_path") == "uia"
    assert vision["in_hub_twin_checked"] is True
    assert "in_hub_twin_vision" not in vision
