from __future__ import annotations

from cua_mcp.instruction_offset import (
    _parse_mouse_target_regex,
    _parse_relative_pixel_offset_regex,
    hub_match_fields,
    hub_phrase_from_match_fields,
    parse_mouse_target_instruction,
    split_vision_mode,
)
from src.common.nearby_side import NearbyHint, Side
from src.recorder.vision_context import format_drag_relative_offset_phrase


def test_parse_strips_vision_mode_prefix() -> None:
    mode, body = split_vision_mode("（UIA）將滑鼠移到「記事本」清單項目")
    assert mode == "uia"
    assert body == "將滑鼠移到「記事本」清單項目"
    anchor, dx, dy, _nearby, _char, _occ, _track = parse_mouse_target_instruction(
        "（YOLO+OCR）「空自文件」文字"
    )
    assert anchor == "「空自文件」文字"
    assert (dx, dy) == (0, 0)
    named, *_rest = parse_mouse_target_instruction("「清單項目」文字")
    assert named == "「清單項目」文字"


def test_hub_match_fields_office_bracket_tab() -> None:
    mode, anchor_text, control_type = hub_match_fields(
        "（UIA）「[檔案] 索引標籤」按鈕"
    )
    assert mode == "uia"
    assert anchor_text == "[檔案] 索引標籤"
    assert control_type == "button"
    assert (
        hub_phrase_from_match_fields(
            anchor_text, control_type, vision_mode=mode
        )
        == "（UIA）「[檔案] 索引標籤」按鈕"
    )


def test_hub_match_fields_yolo_icon_and_bare_input() -> None:
    assert hub_match_fields("「資料夾」圖示") == (None, "資料夾", "icon")
    assert hub_match_fields("輸入欄") == (None, None, "input")
    assert hub_match_fields("（YOLO+OCR）「清單」文字") == (
        "yolo_ocr",
        "清單",
        "text",
    )


def test_hub_match_fields_named_text_inside_input() -> None:
    assert hub_match_fields("「搜尋」文字所在的輸入欄") == (
        None,
        "搜尋",
        "input",
    )
    assert hub_match_fields("（UIA）「文件1」文字所在的輸入欄") == (
        "uia",
        "文件1",
        "input",
    )
    assert hub_match_fields("（UIA）「資料編輯列」輸入欄") == (
        "uia",
        "資料編輯列",
        "input",
    )
    assert (
        hub_phrase_from_match_fields("文件1", "input", vision_mode="uia")
        == "（UIA）「文件1」輸入欄"
    )


def test_parse_relative_pixel_offset_regex_right_and_up() -> None:
    anchor, dx, dy = _parse_relative_pixel_offset_regex(
        "「振銓」文字右方5個像素、上方28個像素的位置"
    )
    assert anchor == "「振銓」文字"
    assert dx == 5
    assert dy == -28


def test_parse_relative_pixel_offset_regex_down_only() -> None:
    anchor, dx, dy = _parse_relative_pixel_offset_regex(
        "「iniseape」文字下方57個像素的位置"
    )
    assert anchor == "「iniseape」文字"
    assert dx == 0
    assert dy == 57


def test_parse_relative_pixel_offset_regex_no_offset() -> None:
    anchor, dx, dy = _parse_relative_pixel_offset_regex("「Chrome」圖示")
    assert anchor == "「Chrome」圖示"
    assert dx == 0
    assert dy == 0


def test_parse_relative_pixel_offset_regex_round_trip_with_recorder_phrase() -> None:
    phrase = format_drag_relative_offset_phrase(12, 49)
    assert phrase is not None
    anchor, dx, dy = _parse_relative_pixel_offset_regex(f"「Desktop」文字{phrase}的位置")
    assert anchor == "「Desktop」文字"
    assert dx == 12
    assert dy == 49


def test_parse_relative_pixel_offset_regex_strips_trailing_nearby_comment() -> None:
    anchor, dx, dy = _parse_relative_pixel_offset_regex(
        "從「Chrome」圖示（起點附近有「Desktop」文字）拖到「OneNote」文字左方8個像素、下方58個像素的位置"
        "（終點附近有「Recycle Bin」圖示）"
    )
    assert anchor == "從「Chrome」圖示拖到「OneNote」文字"
    assert dx == -8
    assert dy == 58


def test_parse_mouse_target_instruction_offset_and_nearby() -> None:
    (
        anchor,
        dx,
        dy,
        nearby,
        char,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction(
        "「振銓」文字右方5個像素、上方28個像素的位置（附近有「圖片」文字）"
    )

    assert anchor == "「振銓」文字"
    assert dx == 5
    assert dy == -28
    assert nearby == [NearbyHint(label="「圖片」文字", side=None)]
    assert char is None
    assert char_occurrence == 0
    assert track_percent is None


def test_parse_mouse_target_instruction_empty() -> None:
    (
        anchor,
        dx,
        dy,
        nearby,
        char,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction("   ")

    assert anchor == ""
    assert dx == 0
    assert dy == 0
    assert nearby == []
    assert char is None
    assert char_occurrence == 0
    assert track_percent is None


def test_parse_mouse_target_instruction_directed_nearby() -> None:
    (
        anchor,
        dx,
        dy,
        nearby,
        char,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction(
        "「iniseape」文字下方57個像素的位置（附近有「圖片」文字）"
    )

    assert anchor == "「iniseape」文字"
    assert dx == 0
    assert dy == 57
    assert nearby == [NearbyHint(label="「圖片」文字", side=None)]
    assert char is None
    assert char_occurrence == 0
    assert track_percent is None

    _, _, _, directed, _, _, _ = parse_mouse_target_instruction(
        "「矩形框線」圖示（在「顯示已授權電腦」文字的左邊）"
    )
    assert directed == [
        NearbyHint(label="「顯示已授權電腦」文字", side=Side.LEFT),
    ]


def test_parse_mouse_target_instruction_drag_destination_only() -> None:
    (
        anchor,
        dx,
        dy,
        nearby,
        char,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction(
        "從「Chrome」圖示（起點附近有「Desktop」文字）拖到「OneNote」文字左方8個像素、下方58個像素的位置"
        "（終點附近有「Recycle Bin」圖示）"
    )

    assert anchor == "「OneNote」文字"
    assert dx == -8
    assert dy == 58
    assert nearby == [
        NearbyHint(label="「Desktop」文字", side=None),
        NearbyHint(label="「Recycle Bin」圖示", side=None),
    ]
    assert char is None
    assert char_occurrence == 0
    assert track_percent is None


def test_parse_mouse_target_regex_char_target() -> None:
    anchor, dx, dy, char, char_occurrence, track_percent = _parse_mouse_target_regex(
        "將滑鼠移到「搜尋」的「搜」字上，並點擊滑鼠一下。"
    )
    assert anchor == "「搜尋」文字"
    assert dx == 0
    assert dy == 0
    assert char == "搜"
    assert char_occurrence == 0
    assert track_percent is None


def test_parse_mouse_target_regex_duplicate_char() -> None:
    anchor, dx, dy, char, char_occurrence, track_percent = _parse_mouse_target_regex(
        "將滑鼠移到「Google」的第2個「o」字上"
    )
    assert anchor == "「Google」文字"
    assert char == "o"
    assert char_occurrence == 1
    assert track_percent is None


def test_parse_mouse_target_regex_scrollbar_track_percent() -> None:
    anchor, dx, dy, char, char_occurrence, track_percent = _parse_mouse_target_regex(
        "將滑鼠移到滾動條的60%處（在「資產總覽」文字的右邊）"
    )
    assert anchor == "將滑鼠移到滾動條"
    assert dx == 0
    assert dy == 0
    assert char is None
    assert track_percent == 60


def test_parse_mouse_target_regex_scrollbar_drag_end_percent() -> None:
    anchor, dx, dy, char, char_occurrence, track_percent = _parse_mouse_target_regex(
        "從滾動條的20%處拖到滾動條的80%處"
    )
    assert anchor == "滾動條"
    assert track_percent == 80
    assert dx == 0
    assert dy == 0


def test_parse_mouse_target_regex_scrollbar_drag_bare_end_percent() -> None:
    from cua_mcp.instruction_offset import extract_track_percent

    anchor, dx, dy, char, char_occurrence, track_percent = _parse_mouse_target_regex(
        "從滾動條的5%處拖到85%處"
    )
    assert track_percent == 85
    assert anchor == ""
    assert dx == 0
    assert dy == 0
    assert extract_track_percent("85%處") == 85
    assert extract_track_percent("滾動條的5%處") == 5


def test_parse_mouse_target_instruction_char_target() -> None:
    (
        anchor,
        dx,
        dy,
        nearby,
        char,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction("將滑鼠移到「搜尋」的「搜」字上")

    assert anchor == "「搜尋」文字"
    assert dx == 0
    assert dy == 0
    assert char == "搜"
    assert char_occurrence == 0
    assert nearby == []
    assert track_percent is None


def test_parse_mouse_target_instruction_track_percent() -> None:
    (
        anchor,
        dx,
        dy,
        nearby,
        char,
        char_occurrence,
        track_percent,
    ) = parse_mouse_target_instruction("將滑鼠移到滾動條的60%處")

    assert anchor == "將滑鼠移到滾動條"
    assert dx == 0
    assert dy == 0
    assert track_percent == 60


def test_parse_mouse_target_scroll_percent_decimal() -> None:
    from cua_mcp.instruction_offset import (
        extract_scrollbar_drag_scroll_percents,
        extract_track_percent,
    )

    assert extract_track_percent("滾動條的22.2%處") == 22.2
    assert extract_scrollbar_drag_scroll_percents(
        "（UIA）從滾動條的77.8%處拖到22.2%處"
    ) == (77.8, 22.2)
    _, _, _, _, _, track_percent = _parse_mouse_target_regex(
        "從滾動條的77.8%處拖到22.2%處"
    )
    assert track_percent == 22.2
