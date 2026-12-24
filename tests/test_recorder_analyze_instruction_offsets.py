"""Recorder analyze tests: click/drag/scroll instruction offsets and scrollbar tracks."""

from __future__ import annotations



from src.recorder.analyze import (
    _CLICK_TARGET_SUFFIX_RE,
    enrich_click_instruction_offset,
    enrich_drag_instruction,
    enrich_drag_instruction_offset,
    enrich_drag_instruction_source,
    instruction_for_click,
    instruction_for_drag,
    instruction_for_key,
    instruction_for_scroll,
    rebuild_pointer_instruction,
    use_char_target_enabled,
    use_expected_outcome_enabled,
)
from src.recorder.models import RecordedEvent
from src.recorder.vision_context import (
    append_drag_nearby_context_comments,
)
from recorder_analyze_support import (
    _VISION_WITH_NEARBY,
    _track_click_event,
    _track_click_vision,
)


def test_enrich_drag_instruction_offset_appends_exact_pixels() -> None:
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
    instruction = "從「Chrome」圖示拖到「Desktop」文字"
    enriched = enrich_drag_instruction_offset(instruction, destination)
    assert enriched == "從「Chrome」圖示拖到「Desktop」文字下方49個像素的位置"


def test_click_target_suffix_recognizes_expanded_uia_class_words() -> None:
    for suffix in (
        "索引標籤",
        "核取方塊",
        "選項按鈕",
        "分割按鈕",
        "標頭項目",
        "標頭",
        "自訂",
    ):
        match = _CLICK_TARGET_SUFFIX_RE.match(f"{suffix}附近")
        assert match is not None
        assert match.group(0) == suffix
    # Longer 標頭項目 must win before bare 標頭.
    match = _CLICK_TARGET_SUFFIX_RE.match("標頭項目附近")
    assert match is not None
    assert match.group(0) == "標頭項目"


def test_enrich_click_instruction_offset_skips_expanded_uia_suffix() -> None:
    vision = {
        "local_cursor": (390, 80),
        "candidates": [
            {
                "bbox": [330, 25, 120, 32],
                "center": [390, 41],
                "class_name": "text",
                "text": "面板設定|TopTab|Setting",
            },
        ],
    }
    instruction = "將滑鼠移到「面板設定|TopTab|Setting」索引標籤附近"
    enriched = enrich_click_instruction_offset(instruction, vision)
    assert enriched.startswith("將滑鼠移到「面板設定|TopTab|Setting」索引標籤")
    assert "附近" not in enriched
    assert "的位置" in enriched


def test_enrich_click_instruction_offset_replaces_nearby_with_pixels() -> None:
    vision = {
        "local_cursor": (419, 875),
        "candidates": [
            {
                "bbox": [380, 829, 106, 14],
                "center": [433, 836],
                "class_name": "text",
                "text": "自訂Office 範本",
            },
            {
                "bbox": [356, 828, 17, 15],
                "center": [364, 835],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "資料夾"}],
            },
        ],
    }
    instruction = "在「快顯主機」視窗中的「自訂Office 範本」文字附近按右鍵"
    enriched = enrich_click_instruction_offset(instruction, vision)
    assert enriched == (
        "在「快顯主機」視窗中的「自訂Office 範本」文字"
        "左方14個像素、下方39個像素的位置按右鍵"
    )


def test_enrich_click_instruction_offset_leaves_inside_bbox_unchanged() -> None:
    vision = {
        "local_cursor": (433, 836),
        "candidates": [
            {
                "bbox": [380, 829, 106, 14],
                "center": [433, 836],
                "class_name": "text",
                "text": "自訂Office 範本",
            },
        ],
    }
    instruction = "點擊「自訂Office 範本」文字附近"
    assert enrich_click_instruction_offset(instruction, vision) == instruction


def test_enrich_click_instruction_offset_inserts_when_no_nearby() -> None:
    vision = {
        "local_cursor": (419, 875),
        "candidates": [
            {
                "bbox": [380, 829, 106, 14],
                "center": [433, 836],
                "class_name": "text",
                "text": "自訂Office 範本",
            },
        ],
    }
    instruction = "點擊「自訂Office 範本」文字"
    enriched = enrich_click_instruction_offset(instruction, vision)
    assert enriched == "點擊「自訂Office 範本」文字左方14個像素、下方39個像素的位置"


def test_enrich_drag_instruction_source_replaces_wrong_llm_pick() -> None:
    vision = {
        "candidates": [
            {
                "center": [190, 567],
                "class_name": "text",
                "text": "DDocker",
            },
            {
                "center": [111, 531],
                "class_name": "element",
                "text": "a",
            },
        ],
    }
    instruction = "從「a」元素拖到「Edge」圖示"
    enriched = enrich_drag_instruction_source(instruction, vision)
    assert enriched == "從「DDocker」文字拖到「Edge」圖示"


def test_instruction_for_drag_builds_from_nearest_candidates() -> None:
    vision = {
        "candidates": [
            {
                "center": [38, 636],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
        ],
    }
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
    assert instruction_for_drag(vision, destination) == (
        "從「Chrome」圖示拖到「Desktop」文字下方49個像素的位置"
    )


def test_instruction_for_drag_event_six_like_case() -> None:
    vision = {
        "candidates": [
            {
                "center": [190, 567],
                "class_name": "text",
                "text": "DDocker",
            },
        ],
    }
    destination = {
        "local_cursor": (192, 39),
        "candidates": [
            {
                "center": [114, 30],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Edge"}],
            },
        ],
    }
    assert instruction_for_drag(vision, destination) == (
        "從「DDocker」文字拖到「Edge」圖示右方78個像素、下方9個像素的位置"
    )


def test_instruction_for_drag_keeps_offsets_inside_anchor_boxes() -> None:
    vision = {
        "local_cursor": (922, 309),
        "candidates": [
            {
                "bbox": [55, 302, 29, 15],
                "center": [69, 309],
                "class_name": "text",
                "text": "文件",
            },
        ],
    }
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
    assert instruction_for_drag(vision, destination) == (
        "從「文件」文字右方853個像素的位置"
        "拖到「選單」圖示左方11個像素、上方10個像素的位置"
    )


def test_instruction_for_drag_omits_subthreshold_offset_inside_box() -> None:
    vision = {
        "local_cursor": (70, 310),
        "candidates": [
            {
                "bbox": [55, 302, 29, 15],
                "center": [69, 309],
                "class_name": "text",
                "text": "文件",
            },
        ],
    }
    destination = {
        "local_cursor": (730, 186),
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
    assert instruction_for_drag(vision, destination) == "從「文件」文字拖到「選單」圖示"


def test_enrich_drag_instruction_keeps_source_and_inside_destination_offsets() -> None:
    vision = {
        "local_cursor": (922, 309),
        "candidates": [
            {
                "bbox": [55, 302, 29, 15],
                "center": [69, 309],
                "class_name": "text",
                "text": "文件",
            },
        ],
    }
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
    enriched = enrich_drag_instruction(
        "從「a」元素右方3個像素的位置拖到「b」圖示",
        vision=vision,
        destination=destination,
    )
    assert enriched == (
        "從「文件」文字右方853個像素的位置"
        "拖到「選單」圖示左方11個像素、上方10個像素的位置"
    )


def test_instruction_for_drag_returns_none_without_candidates() -> None:
    assert instruction_for_drag({"candidates": []}, {"candidates": [{"text": "x"}]}) is None
    assert instruction_for_drag({"candidates": [{"text": "x"}]}, {"candidates": []}) is None


def test_instruction_for_click_builds_from_nearest_candidate() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(38, 636),
        button="left",
        screenshot_path="",
    )
    assert instruction_for_click(event, _VISION_WITH_NEARBY) == "將滑鼠移到「Chrome」圖示"


def test_instruction_for_click_right_click_with_offset() -> None:
    event = RecordedEvent(
        index=6,
        timestamp_utc="t",
        kind="right_click",
        cursor_xy=(419, 875),
        button="right",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (419, 875),
        "candidates": [
            {
                "bbox": [380, 829, 106, 14],
                "center": [433, 836],
                "class_name": "text",
                "text": "自訂Office 範本",
            },
        ],
    }
    assert instruction_for_click(event, vision) == (
        "將滑鼠移到「自訂Office 範本」文字左方14個像素、下方39個像素的位置"
    )


def test_instruction_for_click_omits_offset_when_within_bbox_tolerance() -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(66, 271),
        button="left",
        screenshot_path="",
    )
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
    assert instruction_for_click(event, vision) == "將滑鼠移到「下載」文字"


def test_rebuild_pointer_instruction_marks_vision_mode() -> None:
    event = RecordedEvent(
        index=4,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(66, 271),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (66, 271),
        "vision_path": "uia",
        "candidates": [
            {
                "bbox": [57, 272, 27, 12],
                "center": [70, 278],
                "class_name": "text",
                "text": "應用程式及其他",
                "source": "uia",
                "uia_control_type": "button",
            },
        ],
    }
    assert rebuild_pointer_instruction(event, vision, include_nearby=False) == (
        "（UIA）將滑鼠移到「應用程式及其他」按鈕，並點擊滑鼠一下。"
    )
    vision["vision_path"] = "yolo_ocr"
    vision["candidates"][0].pop("uia_control_type")
    vision["candidates"][0]["text"] = "空自文件"
    assert rebuild_pointer_instruction(event, vision, include_nearby=False) == (
        "（YOLO+OCR）將滑鼠移到「空自文件」文字，並點擊滑鼠一下。"
    )

    drag = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(5, 5),
        screenshot_path="",
    )
    start = {
        "vision_path": "uia",
        "candidates": [
            {
                "bbox": [0, 0, 10, 10],
                "center": [5, 5],
                "class_name": "text",
                "text": "甲",
                "uia_control_type": "list_item",
            }
        ],
    }
    end_uia = {
        "vision_path": "uia",
        "candidates": [
            {
                "bbox": [20, 0, 10, 10],
                "center": [25, 5],
                "class_name": "text",
                "text": "乙",
                "uia_control_type": "button",
            }
        ],
    }
    end_yolo = {
        "vision_path": "yolo_ocr",
        "candidates": [
            {
                "bbox": [20, 0, 10, 10],
                "center": [25, 5],
                "class_name": "text",
                "text": "乙",
            }
        ],
    }
    assert rebuild_pointer_instruction(drag, start, end_uia, include_nearby=False) == (
        "（UIA）從「甲」清單項目拖到「乙」按鈕"
    )
    assert rebuild_pointer_instruction(drag, start, end_yolo, include_nearby=False).startswith(
        "（YOLO+OCR）"
    )


def test_instruction_for_click_double_click() -> None:
    event = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="double_click",
        cursor_xy=(1073, 184),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (1073, 184),
        "candidates": [
            {
                "bbox": [1057, 176, 31, 15],
                "center": [1073, 184],
                "class_name": "text",
                "text": "文件",
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到「文件」文字"


def test_instruction_for_click_defaults_to_parent_text() -> None:
    event = RecordedEvent(
        index=7,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(610, 1057),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (610, 1057),
        "candidates": [
            {
                "bbox": [602, 1049, 33, 16],
                "center": [619, 1057],
                "class_name": "text",
                "text": "搜尋",
                "clicked_char": "搜",
                "clicked_char_index": 0,
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到「搜尋」文字"


def test_instruction_for_click_char_target_unique() -> None:
    event = RecordedEvent(
        index=7,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(610, 1057),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (610, 1057),
        "candidates": [
            {
                "bbox": [602, 1049, 33, 16],
                "center": [619, 1057],
                "class_name": "text",
                "text": "搜尋",
                "clicked_char": "搜",
                "clicked_char_index": 0,
            },
        ],
    }
    assert instruction_for_click(event, vision, use_char_target=True) == (
        "將滑鼠移到「搜尋」的「搜」字上"
    )


def test_instruction_for_click_char_target_duplicate() -> None:
    event = RecordedEvent(
        index=8,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(50, 20),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (50, 20),
        "candidates": [
            {
                "bbox": [10, 10, 80, 20],
                "center": [50, 20],
                "class_name": "text",
                "text": "Google",
                "clicked_char": "o",
                "clicked_char_index": 1,
            },
        ],
    }
    assert instruction_for_click(event, vision, use_char_target=True) == (
        "將滑鼠移到「Google」的第2個「o」字上"
    )


def test_use_expected_outcome_enabled_defaults_false_without_text() -> None:
    assert use_expected_outcome_enabled(None) is False
    assert use_expected_outcome_enabled({}) is False
    assert use_expected_outcome_enabled({"expected_outcome": "  "}) is False
    assert use_expected_outcome_enabled({"use_expected_outcome": False, "expected_outcome": "done"}) is False
    assert use_expected_outcome_enabled({"use_expected_outcome": True}) is True
    assert use_expected_outcome_enabled({"expected_outcome": "done"}) is True


def test_skip_on_fail_and_continue_only_on_fail_helpers() -> None:
    from src.recorder.analyze import (
        continue_only_on_fail_enabled,
        skip_on_fail_enabled,
    )

    assert skip_on_fail_enabled(None) is False
    assert continue_only_on_fail_enabled(None) is False
    assert skip_on_fail_enabled({"skip_on_fail": True}) is True
    assert continue_only_on_fail_enabled({"continue_only_on_fail": True}) is True
    assert skip_on_fail_enabled({"skip_on_fail": False}) is False


def test_use_char_target_enabled_defaults_false_without_phrase() -> None:
    assert use_char_target_enabled(None) is False
    assert use_char_target_enabled({"instruction": "將滑鼠移到「搜尋」文字"}) is False
    assert use_char_target_enabled({"use_char_target": False, "instruction": "將滑鼠移到「搜尋」的「搜」字上"}) is False
    assert use_char_target_enabled({"use_char_target": True}) is True
    assert use_char_target_enabled({"instruction": "將滑鼠移到「搜尋」的「搜」字上"}) is True


def test_rebuild_pointer_instruction_char_target_opt_in() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(610, 1057),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (610, 1057),
        "candidates": [
            {
                "bbox": [602, 1049, 33, 16],
                "center": [619, 1057],
                "class_name": "text",
                "text": "搜尋",
                "clicked_char": "搜",
                "clicked_char_index": 0,
            },
        ],
    }
    assert rebuild_pointer_instruction(event, vision, include_nearby=False) == (
        "將滑鼠移到「搜尋」文字，並點擊滑鼠一下。"
    )
    assert rebuild_pointer_instruction(
        event, vision, include_nearby=False, use_char_target=True
    ) == "將滑鼠移到「搜尋」的「搜」字上，並點擊滑鼠一下。"


def test_instruction_for_click_input_field_with_visible_text() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(675, 1056),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (675, 1056),
        "candidates": [
            {
                "bbox": [564, 1040, 221, 31],
                "center": [675, 1056],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [602, 1049, 33, 16],
                "center": [619, 1057],
                "class_name": "text",
                "text": "搜尋",
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到「搜尋」文字所在的輸入欄"


def test_instruction_for_click_gap_between_input_rows_uses_side_landmark() -> None:
    """Click in the gap under a wide input: anchor on row label, not input center."""
    event = RecordedEvent(
        index=8,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(284, 314),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (284, 314),
        "candidates": [
            {
                "bbox": [215, 277, 1353, 18],
                "center": [891, 286],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [215, 345, 1353, 20],
                "center": [891, 355],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [219, 280, 44, 11],
                "center": [241, 285],
                "class_name": "text",
                "text": "LANNIE",
            },
            {
                "bbox": [130, 310, 57, 14],
                "center": [158, 317],
                "class_name": "text",
                "text": "識別名稱2",
            },
        ],
    }
    assert instruction_for_click(event, vision) == (
        "將滑鼠移到「識別名稱2」文字右方126個像素的位置"
    )


def test_instruction_for_click_empty_input_field() -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(408, 56),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (408, 56),
        "candidates": [
            {
                "bbox": [170, 34, 1243, 43],
                "center": [792, 56],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [413, 100, 17, 15],
                "center": [421, 108],
                "class_name": "element",
                "text": None,
                "icons": [{"chinese_id": "排序或同步"}],
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到輸入欄"


def test_instruction_for_click_scrollbar_with_adjacent_text() -> None:
    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(3611, 358),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (3611, 358),
        "candidates": [
            {
                "bbox": [3600, 272, 21, 172],
                "center": [3611, 358],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [3500, 320, 60, 14],
                "center": [3530, 327],
                "class_name": "text",
                "text": "資產總覽",
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到滾動條"


def test_instruction_for_click_empty_scrollbar() -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(2115, 577),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (2115, 577),
        "candidates": [
            {
                "bbox": [2104, 156, 22, 842],
                "center": [2115, 577],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [413, 100, 17, 15],
                "center": [421, 108],
                "class_name": "element",
                "text": None,
                "icons": [{"chinese_id": "排序或同步"}],
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到滾動條"


def test_instruction_for_click_scrollbar_track_percent() -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(2115, 577),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (2115, 577),
        "scrollbar_track": {
            "bbox": [2104, 156, 22, 842],
            "axis": "vertical",
            "percent": 60,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [2104, 156, 22, 842],
                "center": [2115, 577],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到滾動條的60%處"


def test_rebuild_track_click_with_scroll_becomes_drag() -> None:
    event = _track_click_event()
    before = {"scroll": {"vertical": 10.0}, "scroll_source": "scroll_pattern"}
    after = {"scroll": {"vertical": 80.0}, "scroll_source": "scroll_pattern"}
    instruction = rebuild_pointer_instruction(
        event,
        _track_click_vision(),
        include_nearby=False,
        signals_before=before,
        signals_after=after,
    )
    assert instruction == "從滾動條的10%處拖到80%處"


def test_rebuild_track_click_range_value_becomes_value_drag() -> None:
    event = _track_click_event()
    before = {"scroll": 20.0, "scroll_source": "range_value"}
    after = {"scroll": 98.0, "scroll_source": "range_value"}
    instruction = rebuild_pointer_instruction(
        event,
        _track_click_vision(),
        include_nearby=False,
        signals_before=before,
        signals_after=after,
    )
    assert instruction == "從滾動條的值20處拖到值98處"


def test_rebuild_track_click_without_scroll_change_stays_click() -> None:
    event = _track_click_event()
    sample = {"scroll": {"vertical": 40.0}, "scroll_source": "scroll_pattern"}
    instruction = rebuild_pointer_instruction(
        event,
        _track_click_vision(),
        include_nearby=False,
        signals_before=sample,
        signals_after=dict(sample),
    )
    assert instruction == "將滑鼠移到滾動條的60%處，並點擊滑鼠一下。"


def test_rebuild_arrow_click_with_scroll_change_stays_click() -> None:
    event = _track_click_event(cursor_xy=(1432, 137))
    vision = {
        "local_cursor": (1432, 137),
        "candidates": [
            {
                "bbox": [1427, 132, 10, 9],
                "center": [1432, 137],
                "class_name": "element",
                "text": None,
                "icons": [{"chinese_id": "向下滾動箭頭"}],
            }
        ],
    }
    before = {"scroll": {"vertical": 10.0}, "scroll_source": "scroll_pattern"}
    after = {"scroll": {"vertical": 80.0}, "scroll_source": "scroll_pattern"}
    instruction = rebuild_pointer_instruction(
        event,
        vision,
        include_nearby=False,
        signals_before=before,
        signals_after=after,
    )
    assert instruction is not None
    assert "拖到" not in instruction
    assert "並點擊滑鼠一下" in instruction


def test_rebuild_double_click_on_track_with_scroll_stays_click() -> None:
    event = _track_click_event(kind="double_click", click_count=2)
    before = {"scroll": {"vertical": 10.0}, "scroll_source": "scroll_pattern"}
    after = {"scroll": {"vertical": 80.0}, "scroll_source": "scroll_pattern"}
    instruction = rebuild_pointer_instruction(
        event,
        _track_click_vision(),
        include_nearby=False,
        signals_before=before,
        signals_after=after,
    )
    assert instruction is not None
    assert "拖到" not in instruction
    assert "連按2下" in instruction


def test_restored_metric_drag_is_not_a_track_percent_click() -> None:
    from src.recorder.analyze import restored_scrollbar_metric_drag_instruction

    stored = "（UIA）從滾動條的值20處拖到值98處（在「文件」文字的左邊）"
    vision = _track_click_vision()
    vision["vision_path"] = "uia"
    vision["used_vision"] = True
    restored = restored_scrollbar_metric_drag_instruction(stored, vision)
    assert restored is not None
    assert restored.startswith("（UIA）從滾動條的值20處拖到值98處")
    assert "的60%處" not in restored
    assert "並點擊" not in restored


def test_instruction_for_click_data_item_ignores_covering_scrollbar_track() -> None:
    """Cell primary must not keep a pane scrollbar's 的N%處 phrase."""
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(647, 381),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (647, 381),
        "scrollbar_track": {
            "bbox": [0, 300, 1898, 672],
            "axis": "horizontal",
            "percent": 34,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [0, 300, 1898, 672],
                "center": [949, 636],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [610, 366, 72, 22],
                "center": [646, 377],
                "class_name": "text",
                "text": "I3",
                "source": "uia",
                "uia_control_type": "data_item",
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到「I3」資料項目"


def test_instruction_for_click_scrollbar_track_percent_with_adjacent() -> None:
    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(3611, 358),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (3611, 358),
        "scrollbar_track": {
            "bbox": [3600, 272, 21, 172],
            "axis": "vertical",
            "percent": 45,
            "anchor_class": "scrollbar",
        },
        "field_context": "滾動條旁可見內容: 「資產總覽」",
        "candidates": [
            {
                "bbox": [3600, 272, 21, 172],
                "center": [3611, 358],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [3500, 320, 60, 14],
                "center": [3530, 327],
                "class_name": "text",
                "text": "資產總覽",
            },
        ],
    }
    assert instruction_for_click(event, vision) == "將滑鼠移到滾動條的45%處"


def test_instruction_for_drag_scrollbar_track_percent() -> None:
    vision = {
        "local_cursor": (100, 20),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 20,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    destination = {
        "local_cursor": (100, 80),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 80,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    assert (
        instruction_for_drag(vision, destination)
        == "從滾動條的20%處拖到80%處"
    )


def test_instruction_for_drag_scrollbar_uses_scroll_percent_signals() -> None:
    """UIA ScrollPercent rewrites Chinese % when before/after signals changed."""
    vision = {
        "local_cursor": (100, 20),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 57,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    destination = {
        "local_cursor": (100, 5),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 0,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    assert (
        instruction_for_drag(
            vision,
            destination,
            signals_before={
                "scroll": {"vertical": 77.8, "horizontal": 0.0},
                "scroll_source": "scroll_pattern",
            },
            signals_after={
                "scroll": {"vertical": 22.2, "horizontal": 0.0},
                "scroll_source": "scroll_pattern",
            },
        )
        == "從滾動條的77.8%處拖到22.2%處"
    )


def test_instruction_for_drag_scrollbar_uses_range_value_signals() -> None:
    """RangeValue raw Values rewrite Chinese 值N when before/after changed."""
    vision = {
        "local_cursor": (100, 20),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 47,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    destination = {
        "local_cursor": (100, 80),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 67,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    assert (
        instruction_for_drag(
            vision,
            destination,
            signals_before={
                "scroll": {"vertical": 470.0},
                "scroll_source": "range_value",
            },
            signals_after={
                "scroll": {"vertical": 890.0},
                "scroll_source": "range_value",
            },
        )
        == "從滾動條的值470處拖到值890處"
    )


def test_append_drag_nearby_scrollbar_track_percent_merges_trailing() -> None:
    vision = {
        "used_vision": True,
        "local_cursor": (100, 20),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 5,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [40, 30, 40, 16],
                "center": [60, 38],
                "class_name": "text",
                "text": "登入",
            },
            {
                "bbox": [10, 80, 50, 14],
                "center": [35, 87],
                "class_name": "text",
                "text": "訪客",
            },
        ],
    }
    destination = {
        "used_vision": True,
        "local_cursor": (100, 85),
        "scrollbar_track": {
            "bbox": [90, 0, 20, 100],
            "axis": "vertical",
            "percent": 85,
            "anchor_class": "scrollbar",
        },
        "candidates": [
            {
                "bbox": [90, 0, 20, 100],
                "center": [100, 50],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [40, 30, 40, 16],
                "center": [60, 38],
                "class_name": "text",
                "text": "登入",
            },
        ],
    }
    instruction = instruction_for_drag(vision, destination)
    assert instruction == "從滾動條的5%處拖到85%處"
    result = append_drag_nearby_context_comments(instruction, vision, destination)
    assert "起點" not in result and "終點" not in result
    assert result.startswith("從滾動條的5%處拖到85%處（")
    assert "在「登入」文字的右邊" in result


def test_collect_nearby_hints_forces_scrollbar_adjacent_content() -> None:
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "local_cursor": (3611, 358),
        "candidates": [
            {
                "bbox": [3600, 272, 21, 172],
                "center": [3611, 358],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [3500, 320, 60, 14],
                "center": [3530, 327],
                "class_name": "text",
                "text": "資產總覽",
            },
        ],
    }
    hints = collect_nearby_hints(vision, instruction="將滑鼠移到滾動條的45%處")
    labels = [h.label for h in hints]
    assert "「資產總覽」文字" in labels
    content = next(h for h in hints if h.label == "「資產總覽」文字")
    assert content.side is not None


def test_instruction_for_scroll_on_scrollbar() -> None:
    event = RecordedEvent(
        index=4,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(2115, 577),
        scroll_delta=-3,
        screenshot_path="",
    )
    vision = {
        "local_cursor": (2115, 577),
        "candidates": [
            {
                "bbox": [2104, 156, 22, 842],
                "center": [2115, 577],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    assert instruction_for_scroll(event, vision) == "在滾動條附近向下捲動3格"


def test_rebuild_scroll_promotes_owning_scrollbar_for_content_area() -> None:
    """Content-area wheel promotes owning bar; hover stashed at viewport center."""
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(1571, 1043),
        scroll_delta=-3,
        screenshot_path="",
    )
    vision = {
        "local_cursor": (1571, 1043),
        "vision_path": "yolo_ocr",
        "candidates": [
            {
                "bbox": [872, 1025, 1398, 36],
                "center": [1571, 1043],
                "class_name": "text",
                "text": "Value|20",
                "uia_control_type": "data_item",
            },
            {
                "bbox": [2266, 740, 31, 758],
                "center": [2282, 1119],
                "class_name": "scrollbar",
                "text": None,
            },
        ],
    }
    assert rebuild_pointer_instruction(event, vision, include_nearby=False) == (
        "（YOLO+OCR）在滾動條附近向下捲動3格"
    )
    assert vision["candidates"][0]["class_name"] == "scrollbar"
    assert vision["scroll_hover_local"] == [1133, 1119]


def test_instruction_for_scroll_empty_uses_offset_position() -> None:
    event = RecordedEvent(
        index=4,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(200, 200),
        scroll_delta=-2,
        screenshot_path="",
    )
    vision = {
        "local_cursor": (200, 200),
        "candidates": [
            {
                "bbox": [80, 180, 40, 20],
                "center": [100, 190],
                "class_name": "text",
                "text": "檔案清單",
            },
        ],
    }
    assert instruction_for_scroll(event, vision) == (
        "在「檔案清單」文字右方100個像素、下方10個像素的位置附近向下捲動2格"
    )


def test_rebuild_scroll_keeps_named_leaf_without_scrollbar() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(100, 200),
        scroll_delta=-3,
        screenshot_path="",
    )
    vision = {
        "local_cursor": (100, 200),
        "candidates": [
            {
                "bbox": [80, 180, 40, 20],
                "center": [100, 190],
                "class_name": "text",
                "text": "檔案清單",
            },
        ],
    }
    assert rebuild_pointer_instruction(event, vision, include_nearby=False) == (
        "在「檔案清單」文字附近向下捲動3格"
    )


def test_instruction_for_click_returns_none_for_generic_anchor() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 10),
        button="left",
        screenshot_path="",
    )
    vision = {
        "local_cursor": (10, 10),
        "candidates": [
            {"bbox": [0, 0, 20, 20], "center": [10, 10], "class_name": "element", "text": None},
        ],
    }
    assert instruction_for_click(event, vision) is None


def test_instruction_for_key_enter() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="key_press",
        key="enter",
        screenshot_path="",
    )
    assert instruction_for_key(event) == "按下 Enter 鍵"


def test_instruction_for_key_hotkey_ctrl_c() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="hotkey",
        keys=["ctrl", "c"],
        screenshot_path="",
    )
    assert instruction_for_key(event) == "按下 Ctrl+C"


def test_instruction_for_key_hotkey_legacy_ctrl_a_control_char() -> None:
    """Older recordings stored Ctrl+A as keys=['ctrl', '\\u0001']."""
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="hotkey",
        keys=["ctrl", "\u0001"],
        screenshot_path="",
    )
    assert instruction_for_key(event) == "按下 Ctrl+A"


def test_instruction_for_key_hotkey_orders_modifiers() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="hotkey",
        keys=["shift", "ctrl", "s"],
        screenshot_path="",
    )
    assert instruction_for_key(event) == "按下 Ctrl+Shift+S"


def test_instruction_for_key_returns_none_for_unknown_vk() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="key_press",
        key="vk_123",
        screenshot_path="",
    )
    assert instruction_for_key(event) is None


def test_instruction_for_scroll_with_named_target() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(100, 200),
        scroll_delta=-3,
        screenshot_path="",
    )
    vision = {
        "local_cursor": (100, 200),
        "candidates": [
            {
                "bbox": [80, 180, 40, 20],
                "center": [100, 190],
                "class_name": "text",
                "text": "檔案清單",
            },
        ],
    }
    assert instruction_for_scroll(event, vision) == "在「檔案清單」文字附近向下捲動3格"


def test_instruction_for_scroll_without_named_target() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(100, 200),
        scroll_delta=2,
        screenshot_path="",
    )
    vision = {
        "local_cursor": (100, 200),
        "candidates": [
            {"bbox": [0, 0, 20, 20], "center": [10, 10], "class_name": "element", "text": None},
        ],
    }
    assert instruction_for_scroll(event, vision) == "向上捲動2格"


def test_instruction_for_scroll_returns_none_without_delta() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(100, 200),
        scroll_delta=None,
        screenshot_path="",
    )
    assert instruction_for_scroll(event, {"candidates": []}) is None


def test_enrich_drag_instruction_normalizes_source_destination_and_offset() -> None:
    vision = {
        "candidates": [
            {
                "center": [190, 567],
                "class_name": "text",
                "text": "DDocker",
            },
        ],
    }
    destination = {
        "local_cursor": (192, 39),
        "candidates": [
            {
                "center": [114, 30],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Edge"}],
            },
        ],
    }
    instruction = "從「a」元素拖到「Edge」圖示下方9個像素的位置"
    enriched = enrich_drag_instruction(
        instruction,
        vision=vision,
        destination=destination,
    )
    assert enriched == "從「DDocker」文字拖到「Edge」圖示右方78個像素、下方9個像素的位置"


def test_enrich_drag_instruction_offset_replaces_partial_llm_offset() -> None:
    destination = {
        "local_cursor": (192, 39),
        "candidates": [
            {
                "center": [114, 30],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Edge"}],
            },
        ],
    }
    instruction = "從「a」元素拖到「Edge」圖示下方9個像素的位置"
    enriched = enrich_drag_instruction_offset(instruction, destination)
    assert enriched == "從「a」元素拖到「Edge」圖示右方78個像素、下方9個像素的位置"


def test_enrich_drag_instruction_offset_replaces_incorrect_llm_offset() -> None:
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
    instruction = "從「Chrome」圖示拖到「Desktop」文字右方12個像素的位置"
    enriched = enrich_drag_instruction_offset(instruction, destination)
    assert enriched == "從「Chrome」圖示拖到「Desktop」文字下方49個像素的位置"
