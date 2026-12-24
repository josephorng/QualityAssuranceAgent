from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common.instruction_tool_cache import lookup_tool_calls
from src.recorder.compile_tool_calls import (
    compile_tool_calls,
    ensure_recording_tool_cache,
    rebuild_recording_instruction_tool_cache,
    recording_tool_cache_path,
    set_analysis_tool_calls,
)
from src.recorder.models import RecordedEvent


def _event(**kwargs) -> RecordedEvent:
    base = {
        "index": 1,
        "timestamp_utc": "t",
        "kind": "click",
    }
    base.update(kwargs)
    return RecordedEvent(**base)


def test_compile_text_input() -> None:
    event = _event(kind="text_input", text="hello")
    instruction = "輸入「hello」"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {"name": "type_text", "arguments": {"text": "hello", "instruction": instruction}}
    ]


def test_compile_key_press() -> None:
    event = _event(kind="key_press", key="enter")
    instruction = "按下 Enter 鍵"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {"name": "press_key", "arguments": {"key": "enter", "instruction": instruction}}
    ]


def test_compile_hotkey() -> None:
    event = _event(kind="hotkey", keys=["ctrl", "a"])
    instruction = "按下 Ctrl+A"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {
            "name": "hotkey",
            "arguments": {"keys": ["ctrl", "a"], "instruction": instruction},
        }
    ]


def test_compile_wait() -> None:
    event = _event(kind="wait", duration_seconds=2.5)
    instruction = "等待 3 秒"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {"name": "wait", "arguments": {"seconds": 2.5, "instruction": instruction}}
    ]


def test_compile_click_move_and_click() -> None:
    event = _event(kind="click", click_count=1)
    instruction = "將滑鼠移到「影片」文字，並點擊滑鼠一下。"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "click"]
    assert calls[0]["arguments"] == {
        "instruction": "「影片」文字",
        "anchor_text": "影片",
        "control_type": "text",
    }
    assert calls[1]["arguments"]["clicks"] == 1
    assert calls[1]["arguments"]["instruction"] == instruction


def test_compile_click_with_directed_nearby() -> None:
    event = _event(kind="click", click_count=1)
    instruction = (
        "將滑鼠移到「搜尋」文字（在輸入欄的裡面、在「取消圓圈」圖示的右下方、"
        "在「多雲時睛」文字的右邊、在「2026/9/15」文字的左邊），並點擊滑鼠一下。"
    )
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0] == {
        "name": "move_mouse",
        "arguments": {
            "instruction": "「搜尋」文字",
            "anchor_text": "搜尋",
            "control_type": "text",
            "nearby_objects": [
                "在輸入欄的裡面",
                "在「取消圓圈」圖示的右下方",
                "在「多雲時睛」文字的右邊",
                "在「2026/9/15」文字的左邊",
            ],
        },
    }
    assert calls[1]["name"] == "click"


def test_compile_click_keeps_pixel_offset_on_target() -> None:
    event = _event(kind="click", click_count=1)
    instruction = (
        "將滑鼠移到「自訂Office 範本」文字左方14個像素、下方39個像素的位置，並點擊滑鼠一下。"
    )
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["arguments"]["instruction"] == (
        "「自訂Office 範本」文字左方14個像素、下方39個像素的位置"
    )


def test_compile_click_keeps_vision_mode_on_short_target() -> None:
    event = _event(kind="click", click_count=1)
    instruction = (
        "（UIA）將滑鼠移到「應用程式及其他」清單項目"
        "（在「系統」按鈕的左邊），並點擊滑鼠一下。"
    )
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["arguments"]["instruction"] == "（UIA）「應用程式及其他」清單項目"
    assert calls[0]["arguments"]["nearby_objects"] == ["在「系統」按鈕的左邊"]
    assert calls[0]["arguments"]["vision_mode"] == "uia"
    assert calls[0]["arguments"]["anchor_text"] == "應用程式及其他"
    assert calls[0]["arguments"]["control_type"] == "list_item"


def test_compile_click_copies_element_from_point_name_value() -> None:
    event = _event(
        kind="click",
        click_count=1,
        element_from_point={
            "name": "展開",
            "value": "1",
            "parents": [
                {
                    "control_type": "tool_bar",
                    "name": "功能區",
                    "automation_id": "Ribbon",
                },
                {"control_type": "window", "name": "Excel"},
            ],
        },
    )
    instruction = "將滑鼠移到「展開」按鈕，並點擊滑鼠一下。"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["name"] == "move_mouse"
    assert calls[0]["arguments"]["name"] == "展開"
    assert calls[0]["arguments"]["value"] == "1"
    assert calls[0]["arguments"]["parents"] == [
        {
            "control_type": "tool_bar",
            "name": "功能區",
            "automation_id": "Ribbon",
        },
        {"control_type": "window", "name": "Excel"},
    ]
    assert "parent" not in calls[0]["arguments"]


def test_compile_hub_source_omitted_for_findall_uia_primary() -> None:
    """FindAll ``source=uia`` must never compile to ``hub_source=findall``."""
    event = _event(kind="click", click_count=1)
    instruction = "（UIA）將滑鼠移到「WinMaster7 Console」清單項目，並點擊滑鼠一下。"
    vision = {
        "candidates": [
            {
                "bbox": [167, 62, 10, 10],
                "class_name": "text",
                "text": "WinMaster7 Console",
                "uia_control_type": "list_item",
                "source": "uia",
                "hub_parent": {
                    "control_type": "tree",
                    "name": "導覽",
                    "automation_id": "ProperTreeHost",
                },
            }
        ],
        "local_cursor": [172, 67],
    }
    calls = compile_tool_calls(event, instruction, vision=vision)
    assert calls is not None
    assert "hub_source" not in calls[0]["arguments"]
    assert calls[0]["arguments"].get("hub_source") != "findall"
    assert "hub_parent" not in calls[0]["arguments"]


def test_compile_hub_source_uia_efp_from_efp_primary() -> None:
    event = _event(kind="click", click_count=1)
    instruction = "（UIA）將滑鼠移到「K11」資料項目，並點擊滑鼠一下。"
    vision = {
        "candidates": [
            {
                "bbox": [190, 190, 20, 20],
                "class_name": "text",
                "text": "K11",
                "uia_control_type": "data_item",
                "source": "uia_efp",
            }
        ],
        "local_cursor": [200, 200],
    }
    calls = compile_tool_calls(event, instruction, vision=vision)
    assert calls is not None
    assert calls[0]["arguments"]["hub_source"] == "uia_efp"
    assert "hub_parent" not in calls[0]["arguments"]


def test_compile_hub_source_omitted_for_yolo_primary() -> None:
    event = _event(kind="click", click_count=1)
    instruction = "將滑鼠移到「影片」文字，並點擊滑鼠一下。"
    vision = {
        "candidates": [
            {
                "bbox": [10, 10, 40, 16],
                "class_name": "text",
                "text": "影片",
                "source": "ocr",
            }
        ],
        "local_cursor": [30, 18],
    }
    calls = compile_tool_calls(event, instruction, vision=vision)
    assert calls is not None
    assert "hub_source" not in calls[0]["arguments"]
    assert calls[0]["arguments"].get("hub_source") != "findall"


def test_compile_click_office_bracket_tab_structured_fields() -> None:
    event = _event(kind="click", click_count=1)
    instruction = (
        "（UIA）將滑鼠移到「[檔案] 索引標籤」按鈕"
        "（在「註解」按鈕的左邊），並點擊滑鼠一下。"
    )
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["arguments"]["instruction"] == "（UIA）「[檔案] 索引標籤」按鈕"
    assert calls[0]["arguments"]["vision_mode"] == "uia"
    assert calls[0]["arguments"]["anchor_text"] == "[檔案] 索引標籤"
    assert calls[0]["arguments"]["control_type"] == "button"


def test_compile_scroll_keeps_vision_mode() -> None:
    event = _event(kind="scroll", scroll_delta=-3)
    instruction = "（YOLO+OCR）在「清單」文字附近向下捲動"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["arguments"]["instruction"] == "（YOLO+OCR）「清單」文字"


def test_compile_drag_keeps_vision_mode() -> None:
    event = _event(kind="drag")
    instruction = "（UIA）從「A」清單項目拖到「B」按鈕"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["arguments"]["start_instruction"] == "（UIA）「A」清單項目"
    assert calls[0]["arguments"]["destination_instruction"] == "（UIA）「B」按鈕"


def test_compile_right_click() -> None:
    event = _event(kind="right_click")
    instruction = "將滑鼠移到「檔案」文字，用右鍵點選。"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "right_click"]
    assert calls[0]["arguments"]["instruction"] == "「檔案」文字"


def test_compile_scroll_with_hover() -> None:
    event = _event(kind="scroll", scroll_delta=-3)
    instruction = "在「清單」文字附近向下捲動"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "scroll"]
    assert calls[0]["arguments"]["instruction"] == "「清單」文字"
    assert calls[1]["arguments"]["clicks"] == 3


def test_compile_scroll_offset_position_hover() -> None:
    event = _event(kind="scroll", scroll_delta=-3)
    instruction = (
        "（UIA）在「檔案清單」文字右方100個像素、下方10個像素的位置附近向下捲動"
        "（在「附近00」文字的左上方）"
    )
    vision = {
        "candidates": [
            {
                "bbox": [80, 180, 40, 20],
                "center": [100, 190],
                "class_name": "text",
                "text": "檔案清單",
            },
            {
                "bbox": [10, 10, 40, 16],
                "center": [30, 18],
                "class_name": "text",
                "text": "附近00",
            },
        ],
        "local_cursor": [200, 200],
    }
    calls = compile_tool_calls(event, instruction, vision=vision)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "scroll"]
    args = calls[0]["arguments"]
    assert args["instruction"] == (
        "（UIA）「檔案清單」文字右方100個像素、下方10個像素的位置"
    )
    assert args["vision_mode"] == "uia"
    assert args["anchor_text"] == "檔案清單"
    assert args["nearby_objects"] == ["在「附近00」文字的左上方"]
    assert "landmark_geometry" in args
    assert len(args["landmark_geometry"]["landmarks"]) >= 2
    assert calls[1]["arguments"]["clicks"] == 3


def test_compile_scroll_scrollbar_omits_leaf_element_from_point() -> None:
    event = _event(
        kind="scroll",
        scroll_delta=-3,
        element_from_point={"name": "Value", "value": "20"},
    )
    instruction = "（YOLO+OCR）在滾動條附近向下捲動"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "scroll"]
    args = calls[0]["arguments"]
    assert args["instruction"] == "（YOLO+OCR）滾動條"
    assert args["control_type"] == "scrollbar"
    assert "name" not in args
    assert "value" not in args


def test_compile_scroll_viewport_hover_uses_scroll_hover_local() -> None:
    event = _event(
        kind="scroll",
        scroll_delta=-1,
        element_from_point={"name": "Value", "value": "20"},
    )
    instruction = "在滾動條附近向下捲動1格（在「清單」文字的左邊）"
    vision = {
        "local_cursor": [950, 1010],
        "scroll_hover_local": [1100, 1100],
        "candidates": [
            {
                "bbox": [2200, 700, 20, 800],
                "center": [2210, 1100],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [900, 1000, 100, 20],
                "center": [950, 1010],
                "class_name": "text",
                "text": "清單",
            },
        ],
    }
    calls = compile_tool_calls(event, instruction, vision=vision)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "scroll"]
    args = calls[0]["arguments"]
    assert args["instruction"] == "滾動條"
    assert args["control_type"] == "scrollbar"
    assert "name" not in args
    assert "value" not in args
    geom = args["landmark_geometry"]
    assert geom["target_label"] == "滾動條"
    by_from = {row["from"]: row for row in geom["landmark_to_target"]}
    assert "滾動條" in by_from
    # Hover is left of the bar (viewport center), not on the track.
    assert by_from["滾動條"]["dx"] < 0
    assert by_from["滾動條"]["dy"] == pytest.approx(0.0)


def test_compile_scroll_leaf_hover_keeps_element_from_point() -> None:
    event = _event(
        kind="scroll",
        scroll_delta=-3,
        element_from_point={"name": "Value", "value": "20"},
    )
    instruction = "在「Value|20」資料項目附近向下捲動"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    args = calls[0]["arguments"]
    assert args["name"] == "Value"
    assert args["value"] == "20"


def test_compile_window_maximize() -> None:
    event = _event(
        kind="click",
        window_change={
            "action": "maximize",
            "title": "記事本",
            "confidence": "high",
            "process_name": "Notepad.exe",
        },
    )
    instruction = "最大化「記事本」視窗"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {
            "name": "maximize_windows",
            "arguments": {
                "window_title_contains": "記事本",
                "instruction": instruction,
                "process_name": "Notepad.exe",
            },
        }
    ]


def test_compile_office_caption_close_recovers_close_windows() -> None:
    """Recovered Office caption Close compiles to close_windows with the close instruction."""
    event = _event(
        kind="click",
        cursor_xy=(3805, 40),
        window_change={
            "action": "close",
            "title": "活頁簿1.xlsx - Excel",
            "confidence": "high",
            "from_title_bar_close": False,
            "process_name": "EXCEL.EXE",
        },
        window_snapshot_debug={
            "target_hwnd": 593092,
            "windows_before": [
                {
                    "hwnd": 593092,
                    "title": "活頁簿1.xlsx - Excel",
                    "pid": 41560,
                    "left": 1912,
                    "top": -9,
                    "width": 1936,
                    "height": 1048,
                    "is_minimized": False,
                    "is_maximized": True,
                    "class_name": "XLMAIN",
                    "process_name": "EXCEL.EXE",
                }
            ],
        },
        element_from_point={
            "name": "關閉",
            "value": "",
            "bbox": [3780, -1, 60, 60],
            "control_type": "button",
        },
    )
    instruction = "關閉「活頁簿1.xlsx - Excel」視窗"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {
            "name": "close_windows",
            "arguments": {
                "window_title_contains": "活頁簿1.xlsx - Excel",
                "instruction": instruction,
                "process_name": "EXCEL.EXE",
                "max_windows": 1,
            },
        }
    ]


def test_compile_window_close_emits_process_name_from_window_change() -> None:
    event = _event(
        kind="click",
        window_change={
            "action": "close",
            "title": "未命名 - 記事本",
            "confidence": "high",
            "from_title_bar_close": True,
            "process_name": "Notepad.exe",
        },
    )
    instruction = "關閉「未命名 - 記事本」視窗"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {
            "name": "close_windows",
            "arguments": {
                "window_title_contains": "未命名 - 記事本",
                "instruction": instruction,
                "process_name": "Notepad.exe",
                "max_windows": 1,
            },
        }
    ]


def test_compile_window_maximize_legacy_process_from_snapshot() -> None:
    """Older analyses omit window_change.process_name; use windows_before."""
    event = _event(
        kind="click",
        window_change={
            "action": "maximize",
            "title": "資料日期_20260821.json - 記事本",
            "confidence": "high",
        },
        window_snapshot_debug={
            "windows_before": [
                {
                    "title": "資料日期_20260821.json - 記事本",
                    "process_name": "Notepad.exe",
                    "class_name": "Notepad",
                }
            ]
        },
    )
    instruction = "最大化「資料日期_20260821.json - 記事本」視窗"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["name"] == "maximize_windows"
    assert calls[0]["arguments"]["process_name"] == "Notepad.exe"


def test_compile_window_maximize_legacy_process_from_click_window() -> None:
    event = _event(
        kind="click",
        window_change={
            "action": "maximize",
            "title": "記事本",
            "confidence": "high",
        },
        click_window={
            "title": "記事本",
            "process_name": "Notepad.exe",
            "class_name": "Notepad",
        },
    )
    instruction = "最大化「記事本」視窗"
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert calls[0]["arguments"]["process_name"] == "Notepad.exe"


def test_compile_flyout_close_falls_through_to_click() -> None:
    """Legacy analyses may mark 快顯主機 close + from_title_bar_close; never close_windows."""
    instruction = (
        "將滑鼠移到「並排」文字（在「快速存」文字的右邊、在「內容」文字的上面），"
        "並點擊滑鼠一下。"
    )
    event = _event(
        kind="click",
        click_count=1,
        window_change={
            "action": "close",
            "title": "快顯主機",
            "confidence": "medium",
            "from_title_bar_close": True,
        },
        click_window={
            "hwnd": 1,
            "title": "快顯主機",
            "process_name": "explorer.exe",
            "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
            "is_flyout": True,
        },
    )
    calls = compile_tool_calls(event, instruction)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "click"]
    assert calls[0]["arguments"]["instruction"] == "「並排」文字"
    assert "close_windows" not in {c["name"] for c in calls}


def test_compile_never_emits_close_windows_for_flyout_title() -> None:
    event = _event(
        kind="click",
        window_change={
            "action": "close",
            "title": "快顯主機",
            "confidence": "high",
            "from_title_bar_close": True,
        },
    )
    assert compile_tool_calls(event, "關閉「快顯主機」視窗") is None


def test_compile_ignores_agent_hub_minimize_window_change() -> None:
    event = _event(
        kind="click",
        click_count=1,
        window_change={
            "action": "minimize",
            "title": "電腦使用代理",
            "confidence": "medium",
            "process_name": "python.exe",
        },
    )
    calls = compile_tool_calls(event, "將滑鼠移到「搜尋方塊」輸入欄，並點擊滑鼠一下。")
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "click"]
    assert "minimize_windows" not in {c["name"] for c in calls}
    assert compile_tool_calls(event, "最小化「電腦使用代理」視窗") is None


def test_compile_drag() -> None:
    event = _event(kind="drag")
    instruction = "從「A」圖示拖到「B」文字（附近有「C」文字）"
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {
            "name": "drag",
            "arguments": {
                "start_instruction": "「A」圖示",
                "destination_instruction": "「B」文字",
                "start_nearby_objects": ["「C」文字"],
                "destination_nearby_objects": ["「C」文字"],
            },
        }
    ]


def test_compile_click_scrollbar_metric_drag_keeps_click_kind() -> None:
    event = _event(
        kind="click",
        button="left",
        click_window={"hwnd": 1, "title": "文件", "process_name": "explorer.exe"},
    )
    instruction = "從滾動條的值10處拖到值98處（在「文件」文字的左邊）"
    calls = compile_tool_calls(event, instruction)
    assert event.kind == "click"
    assert calls == [
        {
            "name": "drag",
            "arguments": {
                "start_instruction": "滾動條的值10處",
                "destination_instruction": "值98處",
                "start_nearby_objects": ["在「文件」文字的左邊"],
                "destination_nearby_objects": ["在「文件」文字的左邊"],
                "start_click_window": {
                    "hwnd": 1,
                    "title": "文件",
                    "process_name": "explorer.exe",
                },
            },
        }
    ]


def test_compile_hand_edited_click_sentence_stays_click() -> None:
    event = _event(kind="click", button="left")
    calls = compile_tool_calls(
        event, "將滑鼠移到滾動條的22%處，並點擊滑鼠一下。"
    )
    assert calls is not None
    assert [call["name"] for call in calls] == ["move_mouse", "click"]


def test_compile_drag_scrollbar_track_percent_trailing_nearby() -> None:
    event = _event(kind="drag")
    instruction = (
        "從滾動條的5%處拖到85%處（在「烏他總是跟家里X說」文字的右邊、"
        "在「登入」文字的右邊）"
    )
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {
            "name": "drag",
            "arguments": {
                "start_instruction": "滾動條的5%處",
                "destination_instruction": "85%處",
                "start_nearby_objects": [
                    "在「烏他總是跟家里X說」文字的右邊",
                    "在「登入」文字的右邊",
                ],
                "destination_nearby_objects": [
                    "在「烏他總是跟家里X說」文字的右邊",
                    "在「登入」文字的右邊",
                ],
            },
        }
    ]


def _scrollbar_thumb_efp() -> dict:
    """Press EFP on a scrollbar thumb; ScrollBar ancestor carries Name + bbox."""
    return {
        "name": "Position",
        "value": "",
        "bbox": [2271, 764, 23, 158],
        "control_type": "thumb",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Vertical scrollbar",
                "bbox": [2270, 737, 26, 764],
            },
            {"control_type": "group", "name": "Data Area", "bbox": [620, 737, 1676, 764]},
            {"automation_id": "grid_Info", "bbox": [620, 737, 1676, 764]},
        ],
    }


def _uia_scrollbar_vision(*, primary_source: str = "uia_efp") -> dict:
    def _text(label: str, bbox: tuple[int, int, int, int]) -> dict:
        return {"bbox": list(bbox), "class_name": "text", "text": label, "icons": []}

    return {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [2270, 737, 26, 764],
                "class_name": "scrollbar",
                "text": None,
                "icons": [],
                "source": primary_source,
            },
            _text("遠端操作", (2000, 600, 120, 30)),
            _text("登入", (2100, 900, 60, 30)),
        ],
    }


_SCROLLBAR_DRAG_INSTRUCTION = (
    "（UIA）從滾動條的值0處拖到值30處（在「遠端操作」文字的左邊、"
    "在「登入」文字的右邊）"
)


def test_compile_drag_scrollbar_start_carries_uia_identity() -> None:
    event = _event(kind="drag", element_from_point=_scrollbar_thumb_efp())
    calls = compile_tool_calls(
        event,
        _SCROLLBAR_DRAG_INSTRUCTION,
        vision=_uia_scrollbar_vision(),
    )
    assert calls is not None
    args = calls[0]["arguments"]
    assert args["start_hub_source"] == "uia_efp"
    assert args["start_control_type"] == "scrollbar"
    assert args["start_name"] == "Vertical scrollbar"
    # Chain starts at the ScrollBar (live chains from track points start there too).
    # Volatile bboxes are not embedded in tool args.
    assert args["start_parents"] == [
        {"control_type": "scrollbar", "name": "Vertical scrollbar"},
        {"control_type": "group", "name": "Data Area"},
        {"automation_id": "grid_Info"},
    ]
    assert "start_value" not in args
    geometry = args["start_landmark_geometry"]
    assert geometry["version"] == 1
    assert len(geometry["landmarks"]) == 2
    # Destination is a plain value target; no start identity leaks into it.
    assert not any(k.startswith("destination_") and "hub" in k for k in args)


def test_compile_drag_scrollbar_identity_skipped_for_ocr_twin() -> None:
    event = _event(kind="drag", element_from_point=_scrollbar_thumb_efp())
    calls = compile_tool_calls(
        event,
        _SCROLLBAR_DRAG_INSTRUCTION,
        vision=_uia_scrollbar_vision(primary_source="yolo"),
    )
    assert calls is not None
    args = calls[0]["arguments"]
    assert "start_hub_source" not in args
    assert "start_parents" not in args
    assert "start_landmark_geometry" not in args


def test_compile_drag_non_scrollbar_press_has_no_start_identity() -> None:
    efp = {
        "name": "Desktop",
        "value": "",
        "bbox": [0, 0, 100, 40],
        "control_type": "text",
        "parents": [{"control_type": "pane", "name": "Desktop"}],
    }
    event = _event(kind="drag", element_from_point=efp)
    calls = compile_tool_calls(
        event,
        "從「A」圖示拖到「B」文字",
        vision=_uia_scrollbar_vision(),
    )
    assert calls is not None
    args = calls[0]["arguments"]
    assert not any(k.startswith("start_") and k != "start_instruction" for k in args)


def test_compile_drag_passes_start_and_destination_click_windows() -> None:
    start_window = {"hwnd": 1, "title": "圖片", "rect": [0, 0, 800, 600]}
    end_window = {"hwnd": 2, "title": "下載", "rect": [900, 0, 700, 500]}
    event = _event(
        kind="drag",
        click_window=start_window,
        end_click_window=end_window,
    )
    calls = compile_tool_calls(event, "從「A」圖示拖到「B」文字")
    assert calls == [
        {
            "name": "drag",
            "arguments": {
                "start_instruction": "「A」圖示",
                "destination_instruction": "「B」文字",
                "start_click_window": start_window,
                "destination_click_window": end_window,
            },
        }
    ]


def test_compile_drag_with_start_and_end_landmarks() -> None:
    event = _event(kind="drag")
    instruction = (
        "從「A」圖示（起點在「Desktop」文字的左邊）拖到「B」文字"
        "（終點在「新增」文字的上面）"
    )
    calls = compile_tool_calls(event, instruction)
    assert calls == [
        {
            "name": "drag",
            "arguments": {
                "start_instruction": "「A」圖示",
                "destination_instruction": "「B」文字",
                "start_nearby_objects": ["在「Desktop」文字的左邊"],
                "destination_nearby_objects": ["在「新增」文字的上面"],
            },
        }
    ]


def test_compile_rejects_condition() -> None:
    event = _event(kind="condition")
    assert compile_tool_calls(event, "如果畫面上有「X」") is None


def test_compile_uia_landmark_geometry_from_yolo_ocr_sidecar(tmp_path: Path) -> None:
    """Empty/analysis-thin vision falls through to yolo_ocr/ for constellation."""
    run_dir = tmp_path / "rec"
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "analysis").mkdir(parents=True)
    (run_dir / "yolo_ocr").mkdir(parents=True)
    event = _event(kind="double_click", click_count=2)
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    instruction = (
        "（UIA）將滑鼠移到「WinMaster7 Console」清單項目"
        "（在「SourceAsk-0.1.4+cb42c94」清單項目的左邊、"
        "在「資源回收筒」清單項目的右邊），並連按2下。"
    )
    sidecar = {
        "vision_path": "uia",
        "local_cursor": [172, 67],
        "candidates": [
            {
                "bbox": [115, 5, 114, 125],
                "class_name": "text",
                "text": "WinMaster7 Console",
                "uia_control_type": "list_item",
            },
            {
                "bbox": [230, 5, 114, 102],
                "class_name": "text",
                "text": "SourceAsk-0.1.4+cb42c94",
                "uia_control_type": "list_item",
            },
            {
                "bbox": [0, 5, 114, 102],
                "class_name": "text",
                "text": "資源回收筒",
                "uia_control_type": "list_item",
            },
        ],
    }
    (run_dir / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(sidecar, ensure_ascii=False),
        encoding="utf-8",
    )
    analysis = {
        "event_index": 1,
        "instruction": instruction,
        "vision": {
            "used_vision": True,
            "candidate_text": "text only — no candidates array",
        },
    }
    # Empty candidates must not trap the sidecar fallback.
    calls = compile_tool_calls(
        event,
        instruction,
        analysis,
        vision={"used_vision": True, "candidates": []},
        run_dir=run_dir,
    )
    assert calls is not None
    args = calls[0]["arguments"]
    assert args["anchor_text"] == "WinMaster7 Console"
    assert args["control_type"] == "list_item"
    geom = args.get("landmark_geometry")
    assert isinstance(geom, dict)
    assert len(geom["landmarks"]) >= 2


def test_compile_empty_candidates_without_run_dir_skips_geometry() -> None:
    event = _event(kind="click", click_count=1)
    instruction = (
        "將滑鼠移到「WinMaster7 Console」清單項目"
        "（在「資源回收筒」清單項目的右邊），並點擊滑鼠一下。"
    )
    calls = compile_tool_calls(
        event,
        instruction,
        vision={"used_vision": True, "candidates": []},
    )
    assert calls is not None
    assert "landmark_geometry" not in calls[0]["arguments"]
    assert calls[0]["arguments"]["nearby_objects"]


def test_ensure_upgrades_full_hub_script_move_mouse(tmp_path: Path) -> None:
    run_dir = tmp_path / "rec"
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "analysis").mkdir(parents=True)
    event = _event(kind="click", click_count=1)
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    instruction = (
        "將滑鼠移到「搜尋」文字（在輸入欄的裡面），並點擊滑鼠一下。"
    )
    stale = [
        {
            "name": "move_mouse",
            "arguments": {"instruction": instruction},
        },
        {
            "name": "click",
            "arguments": {"button": "left", "clicks": 1, "instruction": instruction},
        },
    ]
    (run_dir / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": instruction,
                "tool_calls": stale,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ensure_recording_tool_cache(run_dir)
    analysis = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["tool_calls"][0]["arguments"] == {
        "instruction": "「搜尋」文字",
        "anchor_text": "搜尋",
        "control_type": "text",
        "nearby_objects": ["在輸入欄的裡面"],
    }


def test_rebuild_and_ensure_recording_cache(tmp_path: Path) -> None:
    run_dir = tmp_path / "rec"
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "analysis").mkdir(parents=True)
    event = _event(kind="text_input", text="abc")
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    instruction = "輸入「abc」"
    analysis = {"event_index": 1, "instruction": instruction}
    (run_dir / "analysis" / "event_001.json").write_text(
        json.dumps(analysis, ensure_ascii=False),
        encoding="utf-8",
    )

    ensure_recording_tool_cache(run_dir)
    analysis_after = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis_after["tool_calls"][0]["name"] == "type_text"
    cache_path = recording_tool_cache_path(run_dir)
    assert cache_path.is_file()
    assert lookup_tool_calls(instruction, path=cache_path) == analysis_after["tool_calls"]

    analysis_after["instruction"] = "輸入「xyz」"
    set_analysis_tool_calls(analysis_after, event, "輸入「xyz」")
    (run_dir / "analysis" / "event_001.json").write_text(
        json.dumps(analysis_after, ensure_ascii=False),
        encoding="utf-8",
    )
    rebuild_recording_instruction_tool_cache(run_dir)
    assert lookup_tool_calls(instruction, path=cache_path) is None
    assert lookup_tool_calls("輸入「xyz」", path=cache_path) is not None


def test_compile_click_efp_input_with_nested_icon_stamps_uia_hub() -> None:
    from src.recorder.analyze import rebuild_pointer_instruction
    from uia_primary_fixture import EFP_NAME, uia_vision

    event = _event(kind="click", click_count=1, button="left")
    vision = uia_vision(with_twin=False)
    instruction = rebuild_pointer_instruction(event, vision)
    assert instruction is not None
    calls = compile_tool_calls(event, instruction, vision=vision)
    assert calls is not None
    move = calls[0]["arguments"]
    assert move["vision_mode"] == "uia"
    assert move["hub_source"] == "uia_efp"
    assert move["anchor_text"] == EFP_NAME
    assert "左方18個像素的位置" in move["instruction"]
    geometry = move["landmark_geometry"]
    assert EFP_NAME in geometry["target_label"]
    assert geometry["target_label"].startswith("（UIA）")
