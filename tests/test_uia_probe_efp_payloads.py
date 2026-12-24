"""UIA probe tests: ElementFromPoint payloads, labels, scrollbar rects, and rect filters."""

from __future__ import annotations

import os
import time

from src.recorder.uia_probe import (
    _UIA_DATAGRID_CONTROL_TYPE_ID,
    canonicalize_uia_shell_status_label,
    compose_uia_input_landmark_label,
    control_type_token_from_id,
    efp_payload_belongs_to_flyout,
    efp_payload_is_behind_flyout_fallthrough,
    efp_payload_is_child_hosting_container,
    efp_payload_is_combo_list_part,
    efp_payload_is_scrollbar_part,
    efp_payload_is_usable_labeled_leaf,
    efp_payload_opens_uia_hub,
    flyout_hwnd_at_point,
    is_input_host_control_type,
    select_efp_point_child_promotee,
    filter_uia_input_rects,
    filter_uia_scrollbar_rects,
    is_oversized_uia_rect,
    is_uia_input_container_rect,
    is_usable_uia_landmark_label,
    split_uia_name_value_label,
    uia_label_combine_name_value,
    uia_label_prefer_value,
    uia_shell_status_names_agree,
    uia_snapshot_image_local,
)
from package_patch import patch_package_global


def test_is_oversized_uia_rect_near_full_window() -> None:
    window = (0, 0, 1000, 800)
    assert is_oversized_uia_rect((10, 10, 950, 750), window) is True
    assert is_oversized_uia_rect((100, 100, 200, 40), window) is False
    assert is_oversized_uia_rect((0, 0, 0, 10), window) is True


def test_filter_uia_input_rects_drops_oversized_and_out_of_roi() -> None:
    window = (100, 50, 400, 300)  # screen xywh
    screen_boxes = [
        (120, 80, 300, 120),  # good field
        (100, 50, 500, 350),  # near-window oversized
        (600, 80, 700, 120),  # outside ocr_roi after convert
    ]
    boxes = filter_uia_input_rects(
        screen_boxes,
        window_screen_xywh=window,
        monitor_offset=(100, 50),
        image_w=500,
        image_h=400,
        ocr_roi=(0, 0, 250, 200),
        ocr_roi_pad=0,
    )
    assert boxes == [(20, 30, 180, 40)]


def test_filter_uia_input_rects_drops_tall_containers_keeps_wide_thin() -> None:
    window = (0, 0, 1400, 900)
    screen_boxes = [
        (100, 100, 300, 128),  # normal field
        (20, 200, 1368, 221),  # wide thin single-line (keep)
        (20, 50, 1368, 500),  # tall wide container (~36% area, w/h frac)
        (10, 10, 1560, 820),  # huge area container (>=0.4)
    ]
    boxes = filter_uia_input_rects(
        screen_boxes,
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1400,
        image_h=900,
        drop_container_inputs=True,
    )
    assert (100, 100, 200, 28) in boxes
    assert (20, 200, 1348, 21) in boxes
    assert all(box[3] < 100 or box[2] < 900 for box in boxes)
    scrollbars = filter_uia_scrollbar_rects(
        [(1380, 20, 1396, 870)],
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1400,
        image_h=900,
        drop_container_inputs=True,
    )
    assert scrollbars == [(1380, 20, 16, 850)]


def test_compose_uia_input_landmark_label_keeps_embedded_automation_id() -> None:
    assert (
        compose_uia_input_landmark_label("傳真號碼|Textbox|txt_Fax", "txt_Fax")
        == "傳真號碼|Textbox|txt_Fax"
    )
    assert compose_uia_input_landmark_label("傳真號碼", "txt_Fax") == "傳真號碼|txt_Fax"
    assert compose_uia_input_landmark_label("", "txt_Fax") == "txt_Fax"


def test_uia_snapshot_image_local_keeps_input_labels() -> None:
    inputs, scrollbars, texts = uia_snapshot_image_local(
        {
            "window": [0, 0, 800, 600],
            "inputs": [[100, 200, 300, 230], [10, 10, 700, 500]],
            "input_labels": ["傳真號碼|txt_Fax", ""],
            "scrollbars": [],
            "texts": [],
        },
        monitor_offset=(0, 0),
        image_w=800,
        image_h=600,
    )
    assert scrollbars is None
    assert texts == []
    assert inputs is not None
    # Tall container dropped; labeled fax field kept as labeled row.
    assert len(inputs) == 1
    box, label, _ct = inputs[0]
    assert box == (100, 200, 200, 30)
    assert label == "傳真號碼|txt_Fax"
    assert is_uia_input_container_rect((10, 10, 690, 490), (0, 0, 800, 600)) is True


def test_filter_uia_input_rects_drops_edge_sliver_from_wrong_monitor() -> None:
    """Off-monitor boxes with no true intersection must not become targets."""
    window = (1912, -9, 1936, 1048)  # maximized on secondary, left overlaps primary
    # Real control on secondary; no overlap with primary (0..1920).
    screen_boxes = [
        (2100, 300, 2250, 330),
        (100, 200, 220, 240),  # fully on primary — keep
    ]
    boxes = filter_uia_input_rects(
        screen_boxes,
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1920,
        image_h=1080,
    )
    assert boxes == [(100, 200, 120, 40)]


def test_filter_uia_input_rects_drops_fully_off_and_intersects_partial() -> None:
    from src.recorder.uia_probe import filter_uia_labeled_text_rects

    window = (0, 0, 1920, 1080)
    boxes = filter_uia_input_rects(
        [
            (-500, 300, -350, 330),  # fully off left
            (100, -400, 250, -370),  # fully off top
            (2100, 300, 2102, 330),  # tiny fully off right
            (-50, 300, 100, 330),  # partial left → true intersect
        ],
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1920,
        image_h=1080,
    )
    assert boxes == [(0, 300, 100, 30)]

    labeled = filter_uia_labeled_text_rects(
        [
            ((-500, 300, -350, 330), "A", "text"),
            ((-500, 300, -350, 330), "B", "text"),
            ((100, 200, 220, 240), "Keep", "text"),
        ],
        window_screen_xywh=window,
        monitor_offset=(0, 0),
        image_w=1920,
        image_h=1080,
    )
    assert [(box, label) for box, label, _ct in labeled] == [
        ((100, 200, 120, 40), "Keep")
    ]


def test_is_clipped_uia_sliver_keeps_uncropped_small_box() -> None:
    from src.recorder.uia_probe import _is_clipped_uia_sliver

    assert (
        _is_clipped_uia_sliver(orig_w=2, orig_h=16, clipped_w=2, clipped_h=16) is False
    )
    assert (
        _is_clipped_uia_sliver(orig_w=100, orig_h=20, clipped_w=1, clipped_h=20) is True
    )
    assert (
        _is_clipped_uia_sliver(orig_w=100, orig_h=20, clipped_w=40, clipped_h=20) is True
    )


def test_hough_path_still_drops_inputs_overlapping_h_scrollbar() -> None:
    """Hough/YOLO merge still drops boxes that overlap horizontal scrollbars."""
    from cua_mcp.input_box_rectangles import (
        _drop_xywh_boxes_overlapping_horizontal_scrollbars,
    )

    inputs = [(10, 70, 180, 25), (10, 10, 80, 30)]
    h_scrollbars = [(0, 80, 200, 15)]
    kept = _drop_xywh_boxes_overlapping_horizontal_scrollbars(inputs, h_scrollbars)
    assert kept == [(10, 10, 80, 30)]


def test_uia_label_prefer_value_over_name() -> None:
    assert uia_label_prefer_value("  val  ", "name") == "val"
    assert uia_label_prefer_value("", "  name  ") == "name"
    assert uia_label_prefer_value("   ", "name") == "name"
    assert uia_label_prefer_value("", "") == ""


def test_uia_label_combine_name_value() -> None:
    assert uia_label_combine_name_value("龜速的網域", "1") == "龜速的網域|1"
    assert uia_label_combine_name_value("  name  ", "  val  ") == "name|val"
    assert uia_label_combine_name_value("same", "same") == "same"
    assert uia_label_combine_name_value("name", "") == "name"
    assert uia_label_combine_name_value("", "val") == "val"
    assert uia_label_combine_name_value("", "") == ""
    assert uia_label_combine_name_value("Excel - 已釘選", "1") == "Excel|1"
    # Chrome hyperlink: Name is usable, Value is a URL -> keep Name only.
    assert (
        uia_label_combine_name_value(
            "第 5 頁",
            "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&start=40",
        )
        == "第 5 頁"
    )
    # URL-only (no usable Name) still returns the URL so the landmark gate rejects it.
    assert (
        uia_label_combine_name_value("", "https://www.google.com/search?q=test")
        == "https://www.google.com/search?q=test"
    )


def test_efp_payload_opens_uia_hub_for_hyperlink_with_url_value() -> None:
    payload = {
        "name": "第 5 頁",
        "value": "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&start=40&sa=N",
        "bbox": [2504, 773, 27, 76],
        "control_type": "hyperlink",
    }
    assert efp_payload_opens_uia_hub(payload) is True


def test_efp_payload_opens_uia_hub_allows_document_with_efp_host() -> None:
    payload = {
        "name": "文件1",
        "value": "",
        "bbox": [1920, 213, 1383, 791],
        "control_type": "document",
        "efp_host": {
            "name": "文件1",
            "control_type": "document",
            "bbox": [1920, 213, 1383, 791],
        },
    }
    assert efp_payload_opens_uia_hub(payload) is True


def test_efp_payload_opens_uia_hub_still_rejects_group_with_efp_host() -> None:
    payload = {
        "name": "Scrolling Region",
        "value": "",
        "bbox": [100, 100, 800, 600],
        "control_type": "group",
        "efp_host": {
            "name": "Scrolling Region",
            "control_type": "group",
            "bbox": [100, 100, 800, 600],
        },
    }
    assert efp_payload_opens_uia_hub(payload) is False


def test_split_uia_name_value_label() -> None:
    assert split_uia_name_value_label("龜速的網域 (3)|1") == ("龜速的網域 (3)", "1")
    assert split_uia_name_value_label("龜速的網域 (3)") == ("龜速的網域 (3)", "")
    assert split_uia_name_value_label("電腦資產|LeftMenu|Asset_PC") == (
        "電腦資產",
        "LeftMenu|Asset_PC",
    )
    assert split_uia_name_value_label("") == ("", "")
    assert split_uia_name_value_label(None) == ("", "")
    assert split_uia_name_value_label("Excel - 已釘選|1") == ("Excel", "1")
    combined = uia_label_combine_name_value("龜速的網域", "1")
    assert split_uia_name_value_label(combined) == ("龜速的網域", "1")
    combined_pipe_value = uia_label_combine_name_value(
        "電腦資產", "LeftMenu|Asset_PC"
    )
    assert split_uia_name_value_label(combined_pipe_value) == (
        "電腦資產",
        "LeftMenu|Asset_PC",
    )


def test_resolve_usable_uia_probe_label_combines_name_and_value() -> None:
    from src.recorder.uia_probe import resolve_usable_uia_probe_label

    assert (
        resolve_usable_uia_probe_label(preferred="1", name="自訂勾選", value="1")
        == "自訂勾選|1"
    )
    assert resolve_usable_uia_probe_label(preferred="1", name="1", value="") == "1"
    assert resolve_usable_uia_probe_label(preferred="False", name="", value="False") == (
        "False"
    )
    assert (
        resolve_usable_uia_probe_label(
            preferred="1", name="龜速的網域", value="1"
        )
        == "龜速的網域|1"
    )
    assert resolve_usable_uia_probe_label(preferred="", name="", value="") == ""


def test_canonicalize_uia_shell_status_label_strips_taskbar_tails() -> None:
    assert canonicalize_uia_shell_status_label("Excel - 已釘選") == "Excel"
    assert (
        canonicalize_uia_shell_status_label("Cursor - 2 個執行中視窗") == "Cursor"
    )
    assert (
        canonicalize_uia_shell_status_label(
            "Google Chrome - 1 個執行中視窗 - 已釘選"
        )
        == "Google Chrome"
    )
    assert (
        canonicalize_uia_shell_status_label("日月晶耀 - 晶鑰系統 - 已釘選")
        == "日月晶耀 - 晶鑰系統"
    )
    assert canonicalize_uia_shell_status_label("文件 (已釘選)") == "文件"
    assert (
        canonicalize_uia_shell_status_label("Chrome - 3 running windows")
        == "Chrome"
    )
    assert canonicalize_uia_shell_status_label("Notes - Pinned") == "Notes"
    assert canonicalize_uia_shell_status_label("Excel") == "Excel"
    assert uia_shell_status_names_agree(
        "Outlook - 1 個執行中視窗 - 已釘選",
        "Outlook - 已釘選",
    )
    assert uia_shell_status_names_agree("Outlook", "Outlook - 已釘選")
    assert not uia_shell_status_names_agree(
        "Chrome - 已釘選",
        "Outlook - 已釘選",
    )
    assert not uia_shell_status_names_agree("已釘選", "Outlook - 已釘選")
    assert uia_label_prefer_value("Excel - 已釘選", "name") == "Excel"
    assert is_usable_uia_landmark_label("Excel - 已釘選") is True
    assert is_usable_uia_landmark_label("（已釘選）") is False
    from src.recorder.uia_probe import is_weak_efp_hub_label

    assert is_weak_efp_hub_label("CoreInput") is True
    assert is_weak_efp_hub_label("Windows.UI.Core.CoreWindow") is True
    assert is_weak_efp_hub_label("Launch 檔案總管") is False
    assert is_weak_efp_hub_label("下載 (已釘選)") is False


def test_canonicalize_keeps_dash_only_placeholder_labels() -> None:
    """Combo placeholder ``---`` is a real Name, not a shell-status tail."""
    from src.recorder.uia_probe import is_weak_efp_hub_label

    assert canonicalize_uia_shell_status_label("---") == "---"
    assert canonicalize_uia_shell_status_label("--") == "--"
    assert canonicalize_uia_shell_status_label("Excel -") == "Excel"
    assert canonicalize_uia_shell_status_label("--- - 已釘選") == "---"
    assert is_usable_uia_landmark_label("---") is True
    assert is_weak_efp_hub_label("---") is False
    payload = {
        "name": "---",
        "value": "",
        "bbox": [291, 95, 266, 12],
        "control_type": "list_item",
    }
    assert efp_payload_is_usable_labeled_leaf(payload) is True
    assert efp_payload_opens_uia_hub(payload) is True


def test_uia_snapshot_image_local_strips_shell_status_from_old_texts() -> None:
    from src.recorder.uia_probe import uia_snapshot_image_local

    _inputs, _scrollbars, texts = uia_snapshot_image_local(
        {
            "window": [0, 0, 200, 100],
            "inputs": [],
            "scrollbars": [],
            "texts": [
                {
                    "bbox": [10, 10, 80, 30],
                    "text": "Google Chrome - 1 個執行中視窗 - 已釘選",
                    "control_type": "button",
                }
            ],
        },
        monitor_offset=(0, 0),
        image_w=200,
        image_h=100,
    )
    assert texts == [((10, 10, 70, 20), "Google Chrome", "button")]


def test_match_scrollbar_thumb_center_picks_aligned_shorter_thumb() -> None:
    from src.recorder.uia_probe import match_scrollbar_thumb_center

    # Vertical bar at x=900; live thumb mid-track.
    bar = (900, 160, 16, 840)
    thumb = (900, 400, 916, 520)
    wrong_column = (200, 400, 216, 520)
    too_tall = (900, 160, 916, 1000)
    center = match_scrollbar_thumb_center(bar, [wrong_column, too_tall, thumb])
    assert center == (908, 460)


def test_match_scrollbar_thumb_center_rejects_edge_clip_only() -> None:
    from src.recorder.uia_probe import match_scrollbar_thumb_center

    bar = (900, 160, 16, 840)
    # Only clips the right edge of the bar column.
    clipped = (910, 400, 940, 520)
    assert match_scrollbar_thumb_center(bar, [clipped]) is None


def test_scrollbar_thumb_unions_same_line_arrow_buttons() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    thumb = (900, 400, 916, 520)
    up = (900, 160, 916, 176)
    down = (898, 980, 918, 996)
    other_column = (200, 160, 216, 176)
    rects, used = compose_scrollbar_screen_rects([], [thumb], [up, down, other_column])
    assert rects == [(898, 160, 918, 996)]
    assert used == [0, 1]


def test_scrollbar_thumb_alone_is_a_scrollbar() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    thumb = (900, 400, 916, 520)
    rects, used = compose_scrollbar_screen_rects([], [thumb], [])
    assert rects == [thumb]
    assert used == []


def test_scrollbar_thumb_ignores_button_that_only_clips_the_edge() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    thumb = (900, 400, 916, 520)
    clipped = (910, 160, 940, 176)
    rects, used = compose_scrollbar_screen_rects([], [thumb], [clipped])
    assert rects == [thumb]
    assert used == []


def test_scrollbar_thumbs_keep_separate_columns() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    left_thumb = (100, 400, 116, 520)
    right_thumb = (400, 400, 416, 520)
    left_up = (100, 160, 116, 176)
    right_down = (400, 800, 416, 816)
    rects, used = compose_scrollbar_screen_rects(
        [],
        [left_thumb, right_thumb],
        [left_up, right_down],
    )
    assert rects == [(100, 160, 116, 520), (400, 400, 416, 816)]
    assert used == [0, 1]


def test_scrollbar_thumb_inside_control_is_not_added_again() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    control = (890, 150, 920, 1000)
    thumb = (900, 400, 916, 520)
    up = (900, 160, 916, 176)
    down = (900, 980, 916, 996)
    rects, used = compose_scrollbar_screen_rects([control], [thumb], [up, down])
    assert rects == [control]
    assert used == [0, 1]


def test_scrollbar_thumb_inside_huge_control_is_kept() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    window_sized = (0, 0, 800, 900)
    thumb = (780, 400, 796, 520)
    rects, used = compose_scrollbar_screen_rects([window_sized], [thumb], [])
    assert rects == [window_sized, thumb]
    assert used == []


def test_winforms_position_thumb_unions_line_up_down_by_name_gates() -> None:
    """Name gates accept Position + Line up/down; compose unions same column."""
    from src.recorder.uia_probe import (
        compose_scrollbar_screen_rects,
        is_uia_scrollbar_line_button_part,
        is_uia_scrollbar_thumb_part,
    )

    assert is_uia_scrollbar_thumb_part(name="Position")
    assert is_uia_scrollbar_thumb_part(automation_id="ScrollbarThumb")
    assert not is_uia_scrollbar_thumb_part(name="", automation_id="")
    assert not is_uia_scrollbar_thumb_part(name="Slider", automation_id="")
    assert is_uia_scrollbar_line_button_part(name="Line up")
    assert is_uia_scrollbar_line_button_part(name="Line down")
    assert is_uia_scrollbar_line_button_part(name="Page down")
    assert is_uia_scrollbar_line_button_part(name="Column left")
    assert is_uia_scrollbar_line_button_part(automation_id="UpButton")
    assert not is_uia_scrollbar_line_button_part(name="Next")

    # Geometry from recording_20261113_062457 thumb + ends (screen xyxy).
    thumb = (2289, 162, 2312, 413)  # Position bbox xywh → xyxy
    line_up = (2289, 137, 2312, 163)
    line_down = (2289, 579, 2312, 605)
    page_down = (2289, 413, 2312, 580)
    other_column = (278, 71, 301, 97)
    rects, used = compose_scrollbar_screen_rects(
        [],
        [thumb],
        [line_up, line_down, page_down, other_column],
    )
    assert rects == [(2289, 137, 2312, 605)]
    assert used == [0, 1, 2]


def test_line_up_without_thumb_does_not_create_scrollbar() -> None:
    from src.recorder.uia_probe import compose_scrollbar_screen_rects

    line_up = (2289, 137, 2312, 163)
    line_down = (2289, 579, 2312, 605)
    rects, used = compose_scrollbar_screen_rects([], [], [line_up, line_down])
    assert rects == []
    assert used == []


def test_labeled_text_control_types_include_interactive_items() -> None:
    from src.recorder import uia_probe as uia

    assert uia._UIA_BUTTON_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_MENUITEM_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_TREEITEM_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    # DataItem stays out of FindAll (Excel cell blow-up); EFP names cells.
    assert uia._UIA_DATAITEM_CONTROL_TYPE_ID not in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia.UIA_CONTROL_TYPE_SUFFIX["data_item"] == "資料項目"
    assert uia._UIA_LISTITEM_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_TEXT_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES
    assert uia._UIA_HYPERLINK_CONTROL_TYPE_ID in uia._LABELED_TEXT_CONTROL_TYPES


def test_efp_payload_is_usable_data_item() -> None:
    from src.recorder.uia_probe import efp_payload_is_usable_data_item

    assert efp_payload_is_usable_data_item(
        {
            "name": "G8",
            "value": "",
            "control_type": "data_item",
            "bbox": [466, 477, 72, 22],
        }
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "G8", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "Position", "control_type": "data_item", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "CoreInput", "control_type": "data_item", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_data_item(
        {"name": "G8", "control_type": "data_item"}
    )


def test_efp_payload_is_usable_labeled_leaf() -> None:
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "G8",
            "value": "",
            "control_type": "data_item",
            "bbox": [466, 477, 72, 22],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "[檔案] 索引標籤",
            "value": "",
            "control_type": "button",
            "bbox": [40, 10, 60, 24],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "Home",
            "value": "",
            "control_type": "tab_item",
            "bbox": [100, 10, 48, 22],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "龜速的網域 (3)",
            "value": "1",
            "control_type": "tree_item",
            "bbox": [228, 108, 125, 24],
        }
    )
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "龜速的網域 (3)",
            "value": "1",
            "bbox": [228, 108, 125, 24],
        }
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "Position", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "CoreInput", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "檔案", "control_type": "pane", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "檔案", "control_type": "button"}
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {"name": "Position", "value": "50", "bbox": [1, 1, 10, 10]}
    )


def test_is_input_host_control_type() -> None:
    assert is_input_host_control_type("input")
    assert is_input_host_control_type("combo_box")
    assert is_input_host_control_type("INPUT")
    assert not is_input_host_control_type("list_item")
    assert not is_input_host_control_type(None)


def test_efp_payload_is_combo_list_part() -> None:
    assert efp_payload_is_combo_list_part(
        {
            "control_type": "list_item",
            "name": "Option A",
            "parents": [
                {"control_type": "list", "name": "Items"},
                {"control_type": "combo_box", "name": "City"},
            ],
        }
    )
    assert efp_payload_is_combo_list_part(
        {
            "control_type": "list",
            "parents": [{"control_type": "combo_box"}],
        }
    )
    assert not efp_payload_is_combo_list_part(
        {
            "control_type": "list_item",
            "parents": [{"control_type": "list"}, {"control_type": "input"}],
        }
    )
    assert not efp_payload_is_combo_list_part(
        {"control_type": "button", "parents": [{"control_type": "combo_box"}]}
    )
    assert not efp_payload_is_combo_list_part(None)


def test_efp_payload_is_scrollbar_part() -> None:
    assert efp_payload_is_scrollbar_part(
        {"name": "位置", "control_type": "thumb", "bbox": [1423, 145, 17, 695]}
    )
    assert efp_payload_is_scrollbar_part({"control_type": "scrollbar"})
    assert efp_payload_is_scrollbar_part(
        {
            "name": "位置",
            "parents": [{"name": "垂直", "automation_id": "VerticalScrollBar"}],
        }
    )
    assert efp_payload_is_scrollbar_part(
        {
            "name": "thumb",
            "parents": [{"control_type": "scrollbar", "name": "垂直"}],
        }
    )
    assert efp_payload_is_scrollbar_part(
        {"parents": [{"automation_id": "HorizontalScrollBar"}]}
    )
    # Localized Name alone is not structural.
    assert not efp_payload_is_scrollbar_part({"name": "位置", "bbox": [1, 1, 10, 10]})
    assert not efp_payload_is_scrollbar_part(
        {"name": "關閉", "control_type": "button"}
    )
    assert not efp_payload_is_scrollbar_part(None)
    # Excel cell under Grid/格線 (DataGrid=50028): parent must not count as scrollbar.
    assert (
        control_type_token_from_id(_UIA_DATAGRID_CONTROL_TYPE_ID) == "data_grid"
    )
    assert not efp_payload_is_scrollbar_part(
        {
            "name": "I9",
            "control_type": "data_item",
            "bbox": [2525, 495, 72, 22],
            "parents": [
                {
                    "control_type": "data_grid",
                    "name": "格線",
                    "automation_id": "Grid",
                }
            ],
        }
    )


def test_efp_payload_opens_uia_hub() -> None:
    assert efp_payload_opens_uia_hub(
        {
            "name": "G8",
            "value": "",
            "control_type": "data_item",
            "bbox": [466, 477, 72, 22],
        }
    )
    # Structural Explorer thumb (event_020 shape).
    assert efp_payload_opens_uia_hub(
        {
            "name": "位置",
            "value": "",
            "control_type": "thumb",
            "bbox": [1423, 145, 17, 695],
            "parents": [{"name": "垂直", "automation_id": "VerticalScrollBar"}],
        }
    )
    assert efp_payload_opens_uia_hub(
        {
            "control_type": "thumb",
            "bbox": [1900, 400, 17, 200],
        }
    )
    assert efp_payload_opens_uia_hub(
        {
            "name": "x",
            "bbox": [1, 1, 10, 10],
            "parents": [{"automation_id": "VerticalScrollBar"}],
        }
    )
    # Legacy WinForms Name=Position without typed leaf/parents.
    assert efp_payload_opens_uia_hub(
        {"name": "Position", "value": "", "bbox": [1900, 400, 17, 200]}
    )
    assert efp_payload_opens_uia_hub(
        {"name": "Position", "value": "50", "bbox": [1, 1, 10, 10]}
    )
    # Usable input Name|Value (event_021 shape).
    assert efp_payload_opens_uia_hub(
        {
            "name": "名稱",
            "value": "活頁簿2.xlsx",
            "control_type": "input",
            "bbox": [375, 981, 462, 21],
        }
    )
    assert not efp_payload_opens_uia_hub(
        {"name": "CoreInput", "control_type": "input", "bbox": [1, 1, 10, 10]}
    )
    assert not efp_payload_opens_uia_hub(
        {"name": "CoreInput", "control_type": "button", "bbox": [1, 1, 10, 10]}
    )
    # Explorer Items View List host must not open hub (forces child drill).
    items_view_list = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
    }
    assert efp_payload_is_child_hosting_container(items_view_list)
    assert not efp_payload_opens_uia_hub(items_view_list)
    assert not efp_payload_is_usable_labeled_leaf(items_view_list)
    # After failed point-child promote, recording stamps efp_host so empty
    # background clicks can reopen the Items View list as the UIA hub.
    assert efp_payload_opens_uia_hub(
        {
            **items_view_list,
            "efp_host": {
                "name": "項目檢視",
                "value": "",
                "control_type": "list",
                "bbox": [339, 128, 1101, 876],
            },
        }
    )
    # Syncfusion/grid ``group`` hosts must NOT reopen after a failed drill —
    # ``Scrolling Region`` / ``Data Area`` otherwise steal checkbox clicks.
    scrolling_region = {
        "name": "Scrolling Region",
        "value": "",
        "control_type": "group",
        "bbox": [120, 174, 1515, 605],
        "efp_host": {
            "name": "Scrolling Region",
            "value": "",
            "control_type": "group",
            "bbox": [120, 174, 1515, 605],
        },
    }
    assert efp_payload_is_child_hosting_container(scrolling_region)
    assert not efp_payload_opens_uia_hub(scrolling_region)
    data_area = {
        "name": "Data Area",
        "value": "",
        "control_type": "group",
        "bbox": [810, 446, 109, 137],
        "efp_host": {
            "name": "Data Area",
            "value": "",
            "control_type": "group",
            "bbox": [810, 446, 109, 137],
        },
    }
    assert efp_payload_is_child_hosting_container(data_area)
    assert not efp_payload_opens_uia_hub(data_area)
    # Small pane (well under any former ~40% window-area gate) with efp_host.
    small_pane = {
        "name": "內容區",
        "value": "",
        "control_type": "pane",
        "bbox": [100, 100, 80, 60],
    }
    assert efp_payload_is_child_hosting_container(small_pane)
    assert not efp_payload_opens_uia_hub(small_pane)
    assert efp_payload_opens_uia_hub(
        {
            **small_pane,
            "efp_host": {
                "name": "內容區",
                "value": "",
                "control_type": "pane",
                "bbox": [100, 100, 80, 60],
            },
        }
    )
    # Weak chrome / Desktop exclusions even among container types.
    assert not efp_payload_is_child_hosting_container(
        {
            "name": "CoreInput",
            "value": "",
            "control_type": "pane",
            "bbox": [1, 1, 100, 100],
        }
    )
    assert not efp_payload_is_child_hosting_container(
        {
            "name": "桌面",
            "value": "",
            "control_type": "list",
            "bbox": [0, 0, 1918, 920],
        }
    )
    # Shell Desktop root (event_001 shape: empty control_type + full desktop
    # bbox) must not open hub so point-child drill can promote the icon.
    desktop_root = {
        "name": "桌面",
        "value": "",
        "bbox": [0, 0, 1918, 920],
        "parents": [
            {"control_type": "input", "name": "Program Manager"},
            {"control_type": "input", "name": "桌面 1"},
        ],
    }
    assert not efp_payload_is_usable_labeled_leaf(desktop_root)
    assert not efp_payload_opens_uia_hub(desktop_root)
    assert not efp_payload_opens_uia_hub(
        {"name": "Desktop 1", "value": "", "bbox": [0, 0, 1920, 1080]}
    )
    assert not efp_payload_opens_uia_hub(
        {
            "name": "桌面",
            "value": "",
            "control_type": "list",
            "bbox": [0, 0, 1918, 920],
        }
    )
    assert not efp_payload_opens_uia_hub(
        {
            "name": "桌面",
            "value": "",
            "control_type": "list_item",
            "bbox": [0, 0, 1918, 920],
        }
    )
    assert not efp_payload_opens_uia_hub(
        {"name": "Position", "value": "", "bbox": [1, 1, 0, 10]}
    )
    assert not efp_payload_opens_uia_hub(None)


def test_efp_payload_is_usable_labeled_leaf_allows_input() -> None:
    assert efp_payload_is_usable_labeled_leaf(
        {
            "name": "名稱",
            "value": "活頁簿2.xlsx",
            "control_type": "input",
            "bbox": [375, 981, 462, 21],
        }
    )
    assert not efp_payload_is_usable_labeled_leaf(
        {
            "name": "CoreInput",
            "value": "",
            "control_type": "input",
            "bbox": [500, 155, 832, 864],
        }
    )


def test_select_efp_point_child_promotee_picks_smallest_usable() -> None:
    large = {
        "name": "檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 560, 80, 80],
    }
    small = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "button",
        "bbox": [910, 570, 40, 40],
    }
    weak = {
        "name": "CoreInput",
        "value": "",
        "control_type": "input",
        "bbox": [500, 155, 10, 10],
    }
    picked = select_efp_point_child_promotee([large, weak, small])
    assert picked is not None
    assert picked["name"] == "Launch 檔案總管"
    assert picked["bbox"] == [910, 570, 40, 40]
    assert select_efp_point_child_promotee([weak]) is None
    assert select_efp_point_child_promotee([]) is None
    assert select_efp_point_child_promotee(None) is None


def test_select_efp_point_child_promotee_list_item_under_items_view() -> None:
    """List host is non-hub; under-cursor Explorer folder list_item still opens hub."""
    host = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
    }
    folder = {
        "name": "新增資料夾 (2)",
        "value": "新增資料夾 (2)",
        "control_type": "list_item",
        "bbox": [800, 200, 90, 100],
    }
    assert not efp_payload_opens_uia_hub(host)
    picked = select_efp_point_child_promotee([host, folder])
    assert picked is not None
    assert picked["name"] == "新增資料夾 (2)"
    assert picked["control_type"] == "list_item"
    assert efp_payload_opens_uia_hub(picked)


def test_select_efp_point_child_promotee_list_item_under_desktop_root() -> None:
    """Desktop root is non-hub; under-cursor shortcut list_item still opens hub."""
    host = {
        "name": "桌面",
        "value": "",
        "bbox": [0, 0, 1918, 920],
    }
    icon = {
        "name": "WinMaster7 Console",
        "value": "",
        "control_type": "list_item",
        "bbox": [76, 110, 76, 85],
    }
    assert not efp_payload_opens_uia_hub(host)
    picked = select_efp_point_child_promotee([host, icon])
    assert picked is not None
    assert picked["name"] == "WinMaster7 Console"
    assert picked["control_type"] == "list_item"
    assert efp_payload_opens_uia_hub(picked)


def test_efp_host_snapshot_and_promoted_payload_open_hub() -> None:
    from src.recorder.uia_probe import _efp_host_snapshot_from_leaf_payload

    host = {
        "name": "CoreInput",
        "value": "",
        "control_type": "input",
        "bbox": [500, 155, 832, 864],
        "parents": [{"name": "搜尋"}],
    }
    child = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 570, 50, 50],
    }
    assert not efp_payload_opens_uia_hub(host)
    snap = _efp_host_snapshot_from_leaf_payload(host)
    assert snap == {
        "name": "CoreInput",
        "value": "",
        "control_type": "input",
        "bbox": [500, 155, 832, 864],
    }
    promotee = select_efp_point_child_promotee([child])
    assert promotee is not None
    assert efp_payload_opens_uia_hub(promotee)
    # Wire-shaped payload after promote keeps host sidecar.
    out = dict(promotee)
    out["efp_host"] = snap
    out["children"] = [child]
    assert efp_payload_opens_uia_hub(out)
    assert out["efp_host"]["name"] == "CoreInput"


def test_efp_behind_flyout_fallthrough_detector() -> None:
    """Fail event_006 punch-through vs success event_002 popup leaf."""
    fallthrough = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
        "parents": [
            {
                "control_type": "pane",
                "name": "Shell 資料夾檢視",
                "automation_id": "listview",
            }
        ],
        "efp_host": {
            "name": "項目檢視",
            "value": "",
            "control_type": "list",
            "bbox": [339, 128, 1101, 876],
        },
    }
    popup_leaf = {
        "name": "新增",
        "value": "",
        "control_type": "menu_item",
        "bbox": [859, 519, 255, 37],
        "parents": [
            {"name": "快顯", "automation_id": "OverflowPopup"},
            {"control_type": "input", "name": "快顯主機"},
        ],
    }
    assert efp_payload_belongs_to_flyout(popup_leaf) is True
    assert efp_payload_belongs_to_flyout(fallthrough) is False
    assert efp_payload_is_behind_flyout_fallthrough(fallthrough, 28707682) is True
    assert efp_payload_is_behind_flyout_fallthrough(popup_leaf, 28707682) is False
    assert efp_payload_is_behind_flyout_fallthrough(fallthrough, None) is False
    assert efp_payload_opens_uia_hub(fallthrough) is True
    from src.recorder.uia_probe import _strip_behind_flyout_fallthrough_hub

    stripped = dict(fallthrough)
    _strip_behind_flyout_fallthrough_hub(stripped)
    assert "efp_host" not in stripped
    assert efp_payload_opens_uia_hub(stripped) is False


def test_flyout_hwnd_at_point_uses_resolve_click_window(monkeypatch) -> None:
    from src.recorder.window_snapshot import ClickWindowInfo

    calls: list[tuple[int, int]] = []

    def fake_resolve(x: int, y: int):
        calls.append((x, y))
        return ClickWindowInfo(
            hwnd=59642694,
            title="快顯主機",
            process_name="explorer.exe",
            left=843,
            top=356,
            width=287,
            height=388,
            is_maximized=False,
            is_flyout=True,
            class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        )

    monkeypatch.setattr(os, "name", "nt")
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_click_window", fake_resolve
    )
    assert flyout_hwnd_at_point(923, 536) == 59642694
    assert calls == [(923, 536)]

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_click_window",
        lambda *_a, **_k: ClickWindowInfo(
            hwnd=1,
            title="檔案總管",
            process_name="explorer.exe",
            left=0,
            top=0,
            width=100,
            height=100,
            is_maximized=False,
            is_flyout=False,
            class_name="CabinetWClass",
        ),
    )
    assert flyout_hwnd_at_point(10, 10) is None


def test_try_flyout_hwnd_scoped_leaf_promotes_menu_item(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    menu_el = object()
    released: list[object] = []
    menu_payload = {
        "name": "新增",
        "value": "",
        "control_type": "menu_item",
        "bbox": [859, 519, 255, 37],
        "parents": [{"name": "快顯", "automation_id": "OverflowPopup"}],
    }
    handle_calls: list[tuple[int, int, int]] = []

    def fake_handle_leaf(_a, hwnd, x, y):
        handle_calls.append((int(hwnd), int(x), int(y)))
        return menu_el, [dict(menu_payload)]

    patch_package_global(monkeypatch, mod, "_element_from_handle_point_leaf", fake_handle_leaf)

    def fake_apply(out, element, automation=None):
        assert element is menu_el
        out.clear()
        out.update(menu_payload)

    patch_package_global(monkeypatch, mod, "_apply_efp_leaf_fields", fake_apply)
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))
    patch_package_global(monkeypatch, mod, "_FLYOUT_EFP_RETRY_DELAY_S", 0.0)

    out: dict = {}
    promoted = mod._try_flyout_hwnd_scoped_leaf(None, 59642694, 923, 536, out)
    assert promoted is menu_el
    assert out["name"] == "新增"
    assert out["control_type"] == "menu_item"
    assert efp_payload_opens_uia_hub(out) is True
    assert handle_calls == [(59642694, 923, 536)]
    assert released == []


def test_try_flyout_hwnd_scoped_leaf_retries_then_misses(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    calls = {"n": 0}
    sleeps: list[float] = []

    def fake_handle_leaf(*_a, **_k):
        calls["n"] += 1
        return None, []

    patch_package_global(monkeypatch, mod, "_element_from_handle_point_leaf", fake_handle_leaf)
    patch_package_global(monkeypatch, mod, "_FLYOUT_EFP_RETRY_DELAY_S", 0.01)
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(float(s)))

    out: dict = {"keep": 1}
    promoted = mod._try_flyout_hwnd_scoped_leaf(None, 1, 10, 20, out)
    assert promoted is None
    assert calls["n"] == 2
    assert sleeps == [0.01]
    assert out == {"keep": 1}


def test_element_from_handle_point_leaf_releases_root(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    root = object()
    promotee = object()
    released: list[object] = []

    patch_package_global(monkeypatch, mod, "_element_from_handle", lambda _a, _h: root)
    patch_package_global(
        monkeypatch,
        mod,
        "_efp_point_children_and_promote",
        lambda _a, r, _x, _y: (promotee, [{"name": "新增"}])
        if r is root
        else (None, []),
    )
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))

    el, children = mod._element_from_handle_point_leaf(None, 99, 1, 2)
    assert el is promotee
    assert children == [{"name": "新增"}]
    assert released == [root]
