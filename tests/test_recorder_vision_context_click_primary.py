"""Vision context tests: click primary, vision at a point, and nearest candidates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cua_mcp.select_mouse_target import _detection_from_bbox
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_TEXT,
)
from src.recorder.models import RecordedEvent
from src.recorder.vision_context import (
    _local_cursor,
    _nearest_candidates,
    build_vision_context_at_point,
    ensure_click_primary_candidate,
    ensure_scroll_primary_candidate,
    _find_owning_scrollbar_for_point,
    _owning_scroll_viewport_region,
    promote_click_primary_candidates,
    owning_scrollbar_screen_xyxy,
    resolve_event_screenshot_path,
    select_click_primary_candidate,
    list_nearby_landmark_options,
)
from package_patch import patch_package
from recorder_vision_context_support import (
    _parent_chain,
    _split_color_segment_result,
)


def test_resolve_event_screenshot_path_falls_back_to_run_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "選擇文字測試"
    (run_dir / "screenshots").mkdir(parents=True)
    shot = run_dir / "screenshots" / "event_001.jpeg"
    shot.write_bytes(b"jpeg")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(tmp_path / "recording_old" / "screenshots" / "event_001.jpeg"),
    )
    assert resolve_event_screenshot_path(event, run_dir) == shot


def test_build_vision_context_at_point_uses_run_dir_screenshot_fallback(tmp_path: Path) -> None:
    run_dir = tmp_path / "選擇文字測試"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(tmp_path / "recording_old" / "screenshots" / "event_001.jpeg"),
    )
    fake_detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="搜尋"),
    ]
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=fake_detections,
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=10,
            local_y=10,
            run_dir=run_dir,
        )
    assert vision["used_vision"] is True
    assert vision["candidates"]
    assert vision["candidates"][0]["text"] == "搜尋"


def test_build_vision_passes_click_window_as_ocr_roi(tmp_path: Path) -> None:
    run_dir = tmp_path / "roi_vis"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        click_window={
            "hwnd": 1,
            "title": "Small",
            "rect": [20, 30, 100, 80],
            "is_maximized": False,
        },
    )
    seen: dict = {}

    def fake_detect(_bgr, **kwargs):
        seen["ocr_roi"] = kwargs.get("ocr_roi")
        seen["live_input_hwnd"] = kwargs.get("live_input_hwnd")
        return [_detection_from_bbox((25, 35, 20, 20), YOLO_CLASS_TEXT, text="A")]

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((400, 600, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_detect,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=30,
            local_y=40,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert seen["ocr_roi"] == (20, 30, 100, 80)
    assert seen["live_input_hwnd"] is None
    assert vision["used_vision"] is True


def test_build_vision_passes_live_hwnd_when_click_window_matches(tmp_path: Path) -> None:
    from src.recorder.window_snapshot import ClickWindowInfo

    run_dir = tmp_path / "uia_live"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        monitor_offset=(100, 50),
        click_window={
            "hwnd": 42,
            "title": "App",
            "rect": [20, 30, 100, 80],
            "is_maximized": False,
        },
    )
    seen: dict = {}
    live = ClickWindowInfo(
        hwnd=99,
        title="App",
        process_name="app.exe",
        left=120,
        top=80,
        width=100,
        height=80,
        is_maximized=False,
    )

    def fake_detect(_bgr, **kwargs):
        seen.update(kwargs)
        return [_detection_from_bbox((25, 35, 20, 20), YOLO_CLASS_TEXT, text="A")]

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((400, 600, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_detect,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=live,
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=30,
            local_y=40,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert seen.get("live_input_hwnd") is None
    assert seen.get("uia_prefetched") is None
    assert seen.get("refine_with_uia") is True
    assert vision["used_vision"] is True
    assert vision.get("vision_path") == "yolo_ocr"


def test_build_vision_live_hwnd_none_when_match_fails(tmp_path: Path) -> None:
    run_dir = tmp_path / "uia_miss"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        click_window={
            "hwnd": 42,
            "title": "Gone",
            "rect": [20, 30, 100, 80],
            "is_maximized": False,
        },
    )
    seen: dict = {}

    def fake_detect(_bgr, **kwargs):
        seen["live_input_hwnd"] = kwargs.get("live_input_hwnd")
        seen["live_input_window_screen_xywh"] = kwargs.get(
            "live_input_window_screen_xywh"
        )
        return []

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((400, 600, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_detect,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        build_vision_context_at_point(
            event,
            local_x=30,
            local_y=40,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert seen["live_input_hwnd"] is None
    assert seen["live_input_window_screen_xywh"] is None


def test_build_vision_persists_debug_layers(tmp_path: Path) -> None:
    run_dir = tmp_path / "debug_layers"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
    )

    def fake_detect(_bgr, **kwargs):
        timing_out = kwargs.get("timing_out")
        if isinstance(timing_out, dict):
            timing_out.clear()
            timing_out["debug_layers"] = {
                "yolo": [{"bbox": [1, 2, 3, 4], "class_name": "text"}],
                "uia": [
                    {
                        "bbox": [5, 6, 7, 8],
                        "class_name": "uia_text",
                        "text": "Start",
                    }
                ],
            }
        return [_detection_from_bbox((1, 2, 3, 4), YOLO_CLASS_TEXT, text="x")]

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_detect,
    ):
        build_vision_context_at_point(
            event,
            local_x=10,
            local_y=10,
            run_dir=run_dir,
            persist_debug=True,
        )
    payload = json.loads((run_dir / "yolo_ocr" / "event_001.json").read_text(encoding="utf-8"))
    assert payload["debug_layers"]["yolo"][0]["class_name"] == "text"
    assert payload["debug_layers"]["uia"][0]["text"] == "Start"


def test_build_vision_passes_ocr_roi_when_click_window_maximized(tmp_path: Path) -> None:
    run_dir = tmp_path / "roi_max"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        click_window={
            "hwnd": 1,
            "title": "Max",
            "rect": [0, 0, 100, 80],
            "is_maximized": True,
        },
    )
    seen: dict = {}

    def fake_detect(_bgr, **kwargs):
        seen["ocr_roi"] = kwargs.get("ocr_roi")
        return []

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((400, 600, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_detect,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        build_vision_context_at_point(
            event,
            local_x=30,
            local_y=40,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert seen["ocr_roi"] == (0, 0, 100, 80)


def test_build_vision_converts_live_secondary_monitor_window(tmp_path: Path) -> None:
    """Live screen rects are shifted by the screenshot monitor, not left at offset 0."""
    from src.recorder.window_snapshot import ClickWindowInfo

    run_dir = tmp_path / "roi_mon2"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(2620, 27),
        monitor_offset=(1920, -1),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        click_window={
            "hwnd": 7,
            "title": "Chrome",
            "rect": [-8, -8, 1936, 1048],
            "is_maximized": True,
        },
    )
    live = ClickWindowInfo(
        hwnd=7,
        title="Chrome",
        process_name="chrome.exe",
        left=1912,
        top=-9,
        width=1936,
        height=1048,
        is_maximized=True,
    )
    seen: dict = {}

    def fake_detect(_bgr, **kwargs):
        seen["ocr_roi"] = kwargs.get("ocr_roi")
        return [_detection_from_bbox((691, 19, 16, 16), YOLO_CLASS_ELEMENT, text="+")]

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((1080, 1920, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_detect,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=live,
    ):
        build_vision_context_at_point(
            event,
            local_x=700,
            local_y=28,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert seen["ocr_roi"] == (0, 0, 1920, 1040)


def test_build_vision_context_at_point_records_missing_screenshot(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 20),
        screenshot_path=str(tmp_path / "missing.jpeg"),
    )
    vision = build_vision_context_at_point(
        event,
        local_x=10,
        local_y=10,
        run_dir=tmp_path,
    )
    assert vision["used_vision"] is False
    assert vision["yolo_error"] == "找不到截圖檔"


def test_local_cursor_uses_monitor_offset() -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(150, 250),
        monitor_offset=(100, 200),
        screenshot_path="",
    )
    assert _local_cursor(event) == (50, 50)


def test_nearest_candidates_sorted_by_distance() -> None:
    detections = [
        _detection_from_bbox((40, 40, 20, 20), YOLO_CLASS_TEXT, text="Far"),
        _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="Near"),
    ]
    nearest = _nearest_candidates(detections, 10, 10)
    assert nearest[0].text == "Near"
    assert nearest[1].text == "Far"


def test_select_click_primary_prefers_containing_input_over_nearby_text() -> None:
    candidates = [
        {
            "bbox": [170, 34, 1243, 43],
            "center": [792, 56],
            "class_name": "input",
            "text": None,
        },
        {
            "bbox": [200, 100, 40, 14],
            "center": [220, 107],
            "class_name": "text",
            "text": "標籤",
        },
    ]
    primary = select_click_primary_candidate(candidates, 408, 56)
    assert primary is not None
    assert primary["class_name"] == "input"


def test_select_click_primary_prefers_nested_icon_over_textless_input() -> None:
    """Cursor on nested non-decorative icon → icon primary, Input secondary."""
    inp = {
        "bbox": [83, 1528, 924, 72],
        "center": [545, 1564],
        "class_name": "input",
        "text": None,
        "source": "uia",
    }
    icon = {
        "bbox": [892, 1544, 32, 35],
        "center": [908, 1561],
        "class_name": "element",
        "text": "\ue065",
        "icons": [{"chinese_id": "SMR WM7、神網7"}],
        "source": "ocr",
    }
    candidates = [inp, icon]
    primary = select_click_primary_candidate(candidates, 908, 1561)
    assert primary is icon
    promoted = promote_click_primary_candidates(candidates, 908, 1561)
    assert promoted[0] is icon
    assert promoted[1] is inp


def test_select_click_primary_prefers_chrome_icon_over_huge_efp_scrolling_region() -> None:
    """Checkbox under Syncfusion ``Scrolling Region`` EFP text wins the click."""
    region = {
        "bbox": [120, 174, 1515, 605],
        "center": [877, 476],
        "class_name": "text",
        "text": "Scrolling Region",
        "source": "uia_efp",
    }
    icon = {
        "bbox": [1080, 419, 25, 26],
        "center": [1092, 432],
        "class_name": "element",
        "text": "\ue099",
        "icons": [{"chinese_id": "已勾選方框"}],
        "source": "ocr",
    }
    candidates = [region, icon]
    primary = select_click_primary_candidate(candidates, 1092, 433)
    assert primary is icon


def test_select_click_primary_prefers_chrome_icon_over_valueless_data_area_efp() -> None:
    """Valueless Syncfusion ``Data Area`` group hosts still lose to the checkbox."""
    group = {
        "bbox": [695, 154, 533, 610],
        "center": [961, 459],
        "class_name": "text",
        "text": "Data Area",
        "source": "uia_efp",
    }
    icon = {
        "bbox": [753, 399, 14, 15],
        "center": [760, 406],
        "class_name": "element",
        "text": "",
        "icons": [{"chinese_id": "方框、矩形框線"}],
        "source": "ocr",
    }
    candidates = [group, icon]
    primary = select_click_primary_candidate(candidates, 760, 406)
    assert primary is icon


def test_select_click_primary_keeps_named_checkbox_efp_over_nested_chrome_icon() -> None:
    """Tree row with Name|Value stays the EFP primary; the chevron is a subtarget.

    WinForms tree row EFP ``工程部|2`` (check_box) spans the whole row while the
    OCR expand glyph sits inside its left edge. The EFP carries a real
    Name|Value, so the icon must not replace it.
    """
    row = {
        "bbox": [733, 244, 100, 24],
        "center": [783, 256],
        "class_name": "text",
        "text": "工程部|2",
        "source": "uia_efp",
        "uia_control_type": "check_box",
    }
    expand = {
        "bbox": [737, 249, 10, 12],
        "center": [742, 255],
        "class_name": "element",
        "text": "",
        "icons": [{"chinese_id": "展開節點"}],
        "source": "ocr",
    }
    candidates = [row, expand]
    primary = select_click_primary_candidate(candidates, 743, 256)
    assert primary is row
    promoted = promote_click_primary_candidates(candidates, 743, 256)
    assert promoted[0] is row
    assert promoted[1] is expand


def test_select_click_primary_prefers_nested_icon_over_named_input() -> None:
    """Chevron / eye on a named Edit still wins over 「…」輸入欄."""
    inp = {
        "bbox": [200, 240, 120, 40],
        "center": [260, 260],
        "class_name": "input",
        "text": "密碼|Textbox|txt_Password",
        "source": "uia",
    }
    icon = {
        "bbox": [300, 248, 12, 10],
        "center": [306, 253],
        "class_name": "element",
        "text": "\ue084",
        "icons": [{"chinese_id": "向下V箭頭"}],
        "source": "ocr",
    }
    name_text = {
        "bbox": [210, 250, 60, 16],
        "center": [240, 258],
        "class_name": "text",
        "text": "密碼|Textbox|txt_Password",
        "source": "uia",
        "uia_control_type": "input",
    }
    candidates = [inp, icon, name_text]
    primary = select_click_primary_candidate(candidates, 306, 253)
    assert primary is icon
    promoted = promote_click_primary_candidates(candidates, 306, 253)
    assert promoted[0] is icon
    assert promoted[1] is inp


def test_select_click_primary_prefers_efp_button_over_nested_hallucinated_icon() -> None:
    """Combo dropdown: EFP button leaf beats OCR icon hallucinated as LINE/無限."""
    inp = {
        "bbox": [290, 76, 267, 17],
        "center": [423, 84],
        "class_name": "input",
        "text": None,
        "source": "yolo",
    }
    icon = {
        "bbox": [535, 76, 23, 22],
        "center": [546, 87],
        "class_name": "element",
        "text": "\ue013",
        "icons": [{"chinese_id": "LINE"}],
        "source": "ocr",
    }
    efp_button = {
        "bbox": [542, 75, 15, 18],
        "center": [549, 84],
        "class_name": "text",
        "text": "開啟",
        "source": "uia_efp",
        "uia_control_type": "button",
    }
    candidates = [icon, inp, efp_button]
    primary = select_click_primary_candidate(candidates, 546, 86)
    assert primary is efp_button
    promoted = promote_click_primary_candidates(candidates, 546, 86)
    assert promoted[0] is efp_button


def test_select_click_primary_named_input_body_keeps_input_not_side_icon() -> None:
    """Click on named field body (not on icon) keeps Input as primary."""
    inp = {
        "bbox": [200, 240, 120, 40],
        "center": [260, 260],
        "class_name": "input",
        "text": "密碼|Textbox|txt_Password",
        "source": "uia",
    }
    icon = {
        "bbox": [300, 248, 12, 10],
        "center": [306, 253],
        "class_name": "element",
        "text": "\ue084",
        "icons": [{"chinese_id": "向下V箭頭"}],
        "source": "ocr",
    }
    name_text = {
        "bbox": [210, 250, 60, 16],
        "center": [240, 258],
        "class_name": "text",
        "text": "密碼|Textbox|txt_Password",
        "source": "uia",
        "uia_control_type": "input",
    }
    candidates = [inp, icon, name_text]
    # Body click inside Name text / Input, outside icon.
    primary = select_click_primary_candidate(candidates, 240, 258)
    assert primary is not None
    assert primary["class_name"] == "input"
    assert primary.get("text") == "密碼|Textbox|txt_Password"


def test_select_click_primary_decorative_icon_inside_input_keeps_input() -> None:
    """Decorative-only nested icon must not steal the Input hub."""
    inp = {
        "bbox": [200, 240, 120, 40],
        "center": [260, 260],
        "class_name": "input",
        "text": None,
        "source": "uia",
    }
    icon = {
        "bbox": [220, 250, 16, 16],
        "center": [228, 258],
        "class_name": "element",
        "text": "\ue02d",
        "icons": [{"chinese_id": "頭像、使用者頭像"}],
        "source": "ocr",
    }
    candidates = [inp, icon]
    primary = select_click_primary_candidate(candidates, 228, 258)
    assert primary is inp


def test_select_click_primary_gap_click_prefers_side_text_landmark() -> None:
    """Gap between wide input rows: pick landmark text, not the nearer wide input."""
    candidates = [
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
        {
            "bbox": [217, 314, 7, 14],
            "center": [220, 321],
            "class_name": "text",
            "text": "!",
        },
    ]
    primary = select_click_primary_candidate(candidates, 284, 314)
    assert primary is not None
    assert primary.get("text") == "識別名稱2"
    promoted = promote_click_primary_candidates(candidates, 284, 314)
    assert promoted[0].get("text") == "識別名稱2"
    assert promoted[1]["class_name"] == "input"


def test_ensure_click_primary_candidate_reorders_vision() -> None:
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
                "bbox": [130, 310, 57, 14],
                "center": [158, 317],
                "class_name": "text",
                "text": "識別名稱2",
            },
        ],
    }
    ensure_click_primary_candidate(vision)
    assert vision["candidates"][0].get("text") == "識別名稱2"


def test_ensure_scroll_primary_promotes_owning_bar_and_on_bar() -> None:
    leaf = {
        "bbox": [872, 1025, 1398, 36],
        "center": [1571, 1043],
        "class_name": "text",
        "text": "Value|20",
    }
    owning = {
        "bbox": [2266, 740, 31, 758],
        "center": [2282, 1119],
        "class_name": "scrollbar",
        "text": None,
    }
    # Content-area wheel: promote owning bar + stash viewport center.
    content = {
        "local_cursor": (1571, 1043),
        "candidates": [leaf, owning],
    }
    ensure_scroll_primary_candidate(content)
    assert content["candidates"][0] is owning
    assert content["scroll_hover_local"] == [1133, 1119]

    # On-bar wheel: promote the scrollbar under the cursor (no viewport hover).
    on_bar = {
        "local_cursor": (2280, 900),
        "candidates": [leaf, owning],
    }
    ensure_scroll_primary_candidate(on_bar)
    assert on_bar["candidates"][0] is owning
    assert "scroll_hover_local" not in on_bar


def test_ensure_scroll_primary_no_op_without_owning_scrollbar() -> None:
    leaf = {
        "bbox": [80, 180, 40, 20],
        "center": [100, 190],
        "class_name": "text",
        "text": "檔案清單",
    }
    vision = {"local_cursor": (100, 200), "candidates": [leaf]}
    ensure_scroll_primary_candidate(vision)
    assert vision["candidates"][0] is leaf
    assert "scroll_hover_local" not in vision


def test_owning_scroll_viewport_region_clamps_at_intervening_bar() -> None:
    outer = {
        "bbox": [2500, 700, 20, 800],
        "center": [2510, 1100],
        "class_name": "scrollbar",
        "text": None,
    }
    inner = {
        "bbox": [2200, 700, 20, 800],
        "center": [2210, 1100],
        "class_name": "scrollbar",
        "text": None,
    }
    leaf = {
        "bbox": [900, 1000, 100, 20],
        "center": [950, 1010],
        "class_name": "text",
        "text": "row",
    }
    region = _owning_scroll_viewport_region([leaf, outer, inner], 950, 1010)
    assert region is not None
    bbox, bar = region
    assert bar is inner
    # Left of inner, clamped by nothing to the left → starts at 0.
    assert bbox == (0, 700, 2200, 800)
    # Between bars: owning is outer; left clamped by inner's right edge.
    between = _owning_scroll_viewport_region([leaf, outer, inner], 2300, 1010)
    assert between is not None
    between_bbox, between_bar = between
    assert between_bar is outer
    assert between_bbox == (2220, 700, 280, 800)
    # On-bar: no content viewport.
    assert _owning_scroll_viewport_region([leaf, outer, inner], 2210, 1010) is None


def test_find_owning_scrollbar_picks_nearer_of_two_vertical_bars() -> None:
    far = {
        "bbox": [2500, 700, 20, 800],
        "center": [2510, 1100],
        "class_name": "scrollbar",
        "text": None,
    }
    near = {
        "bbox": [2200, 700, 20, 800],
        "center": [2210, 1100],
        "class_name": "scrollbar",
        "text": None,
    }
    leaf = {
        "bbox": [900, 1000, 100, 20],
        "center": [950, 1010],
        "class_name": "text",
        "text": "row",
    }
    found = _find_owning_scrollbar_for_point([leaf, far, near], 950, 1010)
    assert found is near


def test_find_owning_scrollbar_skips_far_bar_when_nearer_exists() -> None:
    """Content left of two vertical tracks owns the nearer (intervening) bar."""
    outer = {
        "bbox": [2500, 700, 20, 800],
        "center": [2510, 1100],
        "class_name": "scrollbar",
        "text": None,
    }
    inner = {
        "bbox": [2200, 700, 20, 800],
        "center": [2210, 1100],
        "class_name": "scrollbar",
        "text": None,
    }
    # From content, outer is blocked by intervening inner → pick inner.
    assert _find_owning_scrollbar_for_point([outer, inner], 950, 1010) is inner
    # Between the two bars: only outer sits to the right (no intervening).
    assert _find_owning_scrollbar_for_point([outer, inner], 2300, 1010) is outer


def test_find_owning_scrollbar_when_cursor_on_track() -> None:
    bar = {
        "bbox": [2104, 156, 22, 842],
        "center": [2115, 577],
        "class_name": "scrollbar",
        "text": None,
    }
    leaf = {
        "bbox": [100, 500, 40, 20],
        "center": [120, 510],
        "class_name": "text",
        "text": "other",
    }
    found = _find_owning_scrollbar_for_point([leaf, bar], 2115, 577)
    assert found is bar


def test_owning_scrollbar_screen_xyxy_content_on_bar_and_missing() -> None:
    bar = [2200, 700, 2220, 1500]
    content = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(1131, 1000),
        scroll_delta=-1,
        screenshot_path="",
        uia_snapshot={"scrollbars": [bar]},
    )
    assert owning_scrollbar_screen_xyxy(content) == (2200, 700, 2220, 1500)

    on_bar = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(2210, 1000),
        scroll_delta=-1,
        screenshot_path="",
        uia_snapshot={"scrollbars": [bar]},
    )
    assert owning_scrollbar_screen_xyxy(on_bar) == (2200, 700, 2220, 1500)

    no_bars = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(1131, 1000),
        scroll_delta=-1,
        screenshot_path="",
        uia_snapshot={"scrollbars": []},
    )
    assert owning_scrollbar_screen_xyxy(no_bars) is None

    no_snap = RecordedEvent(
        index=4,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(1131, 1000),
        scroll_delta=-1,
        screenshot_path="",
    )
    assert owning_scrollbar_screen_xyxy(no_snap) is None


def test_nearest_candidates_spatial_neighbor_reorder() -> None:
    result = _split_color_segment_result()
    primary = _detection_from_bbox((10, 10, 30, 30), YOLO_CLASS_TEXT, text="primary")
    left_near = _detection_from_bbox((50, 10, 20, 20), YOLO_CLASS_TEXT, text="left")
    right_near = _detection_from_bbox((110, 10, 20, 20), YOLO_CLASS_TEXT, text="right")
    nearest = _nearest_candidates(
        [primary, right_near, left_near],
        25,
        25,
        min_multi_char_text_neighbors=3,
        min_icon_neighbors=0,
        segment_result=result,
    )
    texts = [det.text for det in nearest]
    assert texts[0] == "primary"
    assert texts.index("left") < texts.index("right")


def test_build_vision_context_at_point_passes_yolo_detections_to_segment(tmp_path: Path) -> None:
    run_dir = tmp_path / "spatial_segment"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(25, 25),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
    )
    fake_detections = [
        _detection_from_bbox((10, 10, 30, 30), YOLO_CLASS_TEXT, text="primary"),
        _detection_from_bbox((110, 10, 20, 20), YOLO_CLASS_TEXT, text="right"),
        _detection_from_bbox((50, 10, 20, 20), YOLO_CLASS_TEXT, text="left"),
    ]
    segment_result = _split_color_segment_result()
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 200, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=fake_detections,
    ), patch_package(
        "src.recorder.vision_context.segment_image_by_color",
        return_value=segment_result,
    ) as mock_segment:
        vision = build_vision_context_at_point(
            event,
            local_x=25,
            local_y=25,
            run_dir=run_dir,
            persist_debug=False,
        )
    mock_segment.assert_called_once()
    passed = mock_segment.call_args.kwargs["detections"]
    assert len(passed) == len(fake_detections)
    assert vision["candidates"][0]["spatial_region_rank"] == 0
    assert vision["candidates"][0]["text"] == "primary"


def test_list_nearby_landmark_options_prefers_same_color_region() -> None:
    options = list_nearby_landmark_options(
        {
            "local_cursor": [20, 20],
            "candidates": [
                {
                    "bbox": [0, 0, 40, 40],
                    "class_name": "text",
                    "text": "Primary",
                    "spatial_region_rank": 0,
                },
                {
                    "bbox": [50, 10, 30, 20],
                    "class_name": "text",
                    "text": "SamePanel",
                    "spatial_region_rank": 0,
                },
                {
                    "bbox": [110, 10, 30, 20],
                    "class_name": "text",
                    "text": "OtherPanel",
                    "spatial_region_rank": 1,
                },
            ],
        },
        instruction="",
    )
    labels = [opt["label"] for opt in options]
    assert labels.index("「SamePanel」文字") < labels.index("「OtherPanel」文字")


def test_list_nearby_landmark_options_prefers_closer_uia_parent() -> None:
    options = list_nearby_landmark_options(
        {
            "local_cursor": [20, 20],
            "candidates": [
                {"bbox": [0, 0, 40, 40], "class_name": "text", "text": "Primary"},
                {
                    "bbox": [50, 10, 30, 20],
                    "class_name": "text",
                    "text": "FarGrandparent",
                    "uia_parent_rank": 1,
                    "spatial_region_rank": 0,
                },
                {
                    "bbox": [150, 10, 30, 20],
                    "class_name": "text",
                    "text": "FarImmediate",
                    "uia_parent_rank": 0,
                    "spatial_region_rank": 5,
                },
                {
                    "bbox": [60, 10, 30, 20],
                    "class_name": "text",
                    "text": "NoParent",
                    "uia_parent_rank": 10_000,
                    "spatial_region_rank": 0,
                },
            ],
        },
        instruction="",
    )
    labels = [opt["label"] for opt in options]
    assert (
        labels.index("「FarImmediate」文字")
        < labels.index("「FarGrandparent」文字")
        < labels.index("「NoParent」文字")
    )


def test_uia_parent_rank_immediate_parent_beats_grandparent() -> None:
    from src.recorder.vision_context import (
        UNASSIGNED_UIA_PARENT_RANK,
        uia_parent_rank_for_detections,
        usable_uia_parent_boxes_local,
    )

    parents = _parent_chain(
        ("list_item", "row", [100, 100, 200, 40]),  # screen xywh, offset (100, 100)
        ("group", "panel", [100, 100, 600, 400]),
    )
    boxes = usable_uia_parent_boxes_local(
        parents,
        click_xy=(20, 20),
        monitor_offset=(100, 100),
        leaf_screen_bbox=[110, 110, 20, 20],
        image_size=(1920, 1080),
    )
    assert boxes == [(0, 0, 200, 40), (0, 0, 600, 400)]
    dets = [
        _detection_from_bbox((150, 10, 20, 20), YOLO_CLASS_TEXT, text="inRow"),
        _detection_from_bbox((300, 100, 20, 20), YOLO_CLASS_TEXT, text="inPanel"),
        _detection_from_bbox((900, 900, 20, 20), YOLO_CLASS_TEXT, text="outside"),
    ]
    ranks = uia_parent_rank_for_detections(boxes, dets)
    assert ranks[(150, 10, 20, 20)] == 0
    assert ranks[(300, 100, 20, 20)] == 1
    assert ranks[(900, 900, 20, 20)] == UNASSIGNED_UIA_PARENT_RANK


def test_uia_parent_boxes_skip_unusable_parents() -> None:
    from src.recorder.vision_context import usable_uia_parent_boxes_local

    parents = _parent_chain(
        ("button", "same as leaf", [10, 10, 20, 20]),  # not larger than the leaf
        ("pane", "no bbox", None),
        ("group", "does not contain click", [500, 500, 100, 100]),
        ("group", "good", [0, 0, 300, 200]),
        ("window", "top level", [0, 0, 400, 300]),  # window type skipped
        ("pane", "whole screen", [0, 0, 1900, 1070]),  # near-full image
    )
    boxes = usable_uia_parent_boxes_local(
        parents,
        click_xy=(15, 15),
        monitor_offset=(0, 0),
        leaf_screen_bbox=[10, 10, 20, 20],
        image_size=(1920, 1080),
    )
    assert boxes == [(0, 0, 300, 200)]
    assert (
        usable_uia_parent_boxes_local(
            [],
            click_xy=(15, 15),
            monitor_offset=(0, 0),
            image_size=(1920, 1080),
        )
        == []
    )


def test_nearest_candidates_parent_ranks_reorder_neighbors() -> None:
    near_far_parent = _detection_from_bbox((40, 10, 20, 20), YOLO_CLASS_TEXT, text="nearOuter")
    far_in_parent = _detection_from_bbox((300, 10, 20, 20), YOLO_CLASS_TEXT, text="farInner")
    primary = _detection_from_bbox((10, 10, 20, 20), YOLO_CLASS_TEXT, text="primary")
    nearest = _nearest_candidates(
        [near_far_parent, far_in_parent, primary],
        20,
        20,
        min_multi_char_text_neighbors=None,
        parent_ranks={
            tuple(primary.bbox): 0,
            tuple(near_far_parent.bbox): 1,
            tuple(far_in_parent.bbox): 0,
        },
    )
    assert [d.text for d in nearest] == ["primary", "farInner", "nearOuter"]


def test_build_vision_context_uses_parent_bbox_rank_and_skips_segmentation(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "parent_rank"
    (run_dir / "screenshots").mkdir(parents=True)
    (run_dir / "screenshots" / "event_001.jpeg").write_bytes(b"x")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(25, 25),
        screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        element_from_point={
            "name": "primary",
            "bbox": [10, 10, 30, 30],
            "control_type": "button",
            "parents": [
                {"control_type": "group", "name": "row", "bbox": [0, 0, 100, 60]},
            ],
        },
    )
    fake_detections = [
        _detection_from_bbox((10, 10, 30, 30), YOLO_CLASS_TEXT, text="primary"),
        _detection_from_bbox((150, 10, 20, 20), YOLO_CLASS_TEXT, text="outside"),
        _detection_from_bbox((60, 20, 20, 20), YOLO_CLASS_TEXT, text="inside"),
    ]
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 200, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=fake_detections,
    ), patch_package(
        # The YOLO/OCR fallback twin (no EFP) may still segment; the primary
        # ranking must not.
        "src.recorder.vision_context.segment_image_by_color",
        return_value=_split_color_segment_result(),
    ):
        vision = build_vision_context_at_point(
            event,
            local_x=25,
            local_y=25,
            run_dir=run_dir,
            persist_debug=False,
        )
    assert "color_segment" not in vision
    by_text = {c["text"]: c for c in vision["candidates"]}
    assert by_text["inside"]["uia_parent_rank"] == 0
    assert by_text["outside"]["uia_parent_rank"] >= 10_000


def test_nearest_candidates_uses_bbox_distance_not_center() -> None:
    """A tall control clicked on its edge ranks above text with a nearer center."""
    detections = [
        _detection_from_bbox((30, 45, 40, 10), YOLO_CLASS_TEXT, text="Side label"),
        _detection_from_bbox((10, 0, 12, 200), YOLO_CLASS_ELEMENT, text="Scrollbar"),
    ]
    nearest = _nearest_candidates(
        detections, 15, 50, min_multi_char_text_neighbors=None, limit=2
    )
    assert nearest[0].text == "Scrollbar"
    assert nearest[1].text == "Side label"


def test_nearest_candidates_collects_all_when_no_multi_char_text() -> None:
    detections = [
        _detection_from_bbox((i * 30, 0, 10, 10), YOLO_CLASS_ELEMENT)
        for i in range(12)
    ]
    nearest = _nearest_candidates(detections, 0, 0)
    assert len(nearest) == 12


def test_nearest_candidates_grows_until_eight_text_and_five_icon() -> None:
    """Keep collecting until both text and icon quotas are filled."""
    primary = _detection_from_bbox(
        (0, 0, 10, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "Chrome"}],
    )
    icons = [
        _detection_from_bbox(
            (20 + i * 20, 0, 10, 10),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": f"Icon{i}"}],
        )
        for i in range(6)
    ]
    texts = [
        _detection_from_bbox(
            (200 + i * 40, 0, 40, 10),
            YOLO_CLASS_TEXT,
            text=f"Text{i}",
        )
        for i in range(8)
    ]
    detections = [primary, *icons, *texts]
    nearest = _nearest_candidates(detections, 5, 5)
    assert nearest[0] is primary
    text_count = sum(
        1 for d in nearest if d.class_id == YOLO_CLASS_TEXT and len(d.text or "") > 1
    )
    icon_count = sum(1 for d in nearest if d.icons)
    assert text_count >= 8
    assert icon_count >= 5
    # All same-row (right-band) icons/texts are kept for HTML side choices.
    assert all(det in nearest for det in icons)
    assert all(det in nearest for det in texts)


def test_nearest_candidates_stops_after_two_multi_char_texts_when_configured() -> None:
    """Legacy text-only quota still works when icon min is zero."""
    primary = _detection_from_bbox(
        (0, 0, 10, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "Chrome"}],
    )
    close_icons = [
        _detection_from_bbox(
            (20 + i * 20, 0, 10, 10),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": f"Icon{i}"}],
        )
        for i in range(3)
    ]
    single = _detection_from_bbox((200, 0, 10, 10), YOLO_CLASS_TEXT, text="中")
    text_a = _detection_from_bbox((300, 0, 40, 10), YOLO_CLASS_TEXT, text="OneNote")
    text_b = _detection_from_bbox((400, 0, 40, 10), YOLO_CLASS_TEXT, text="Slack")
    detections = [primary, *close_icons, single, text_a, text_b]
    nearest = _nearest_candidates(
        detections,
        5,
        5,
        min_multi_char_text_neighbors=2,
        min_icon_neighbors=0,
    )
    assert nearest[0] is primary
    assert single in nearest
    assert [d.text for d in nearest if d.class_id == YOLO_CLASS_TEXT] == [
        "中",
        "OneNote",
        "Slack",
    ]
    # Cardinal right-band icons beyond the quota are still retained.
    assert all(det in nearest for det in close_icons)


def test_nearest_candidates_keeps_all_directional_side_neighbors() -> None:
    """All eight directed sides of the primary stay available after quota fill."""
    primary = _detection_from_bbox(
        (100, 100, 20, 20),
        YOLO_CLASS_TEXT,
        text="Target",
    )
    left = _detection_from_bbox((40, 105, 30, 10), YOLO_CLASS_TEXT, text="LeftLabel")
    right = _detection_from_bbox((160, 105, 30, 10), YOLO_CLASS_TEXT, text="RightLabel")
    above = _detection_from_bbox((105, 40, 30, 10), YOLO_CLASS_TEXT, text="AboveLabel")
    below = _detection_from_bbox((105, 160, 30, 10), YOLO_CLASS_TEXT, text="BelowLabel")
    upper_left = _detection_from_bbox(
        (40, 40, 30, 10), YOLO_CLASS_TEXT, text="UpperLeftA"
    )
    upper_right = _detection_from_bbox(
        (160, 40, 30, 10), YOLO_CLASS_TEXT, text="UpperRightA"
    )
    lower_left = _detection_from_bbox(
        (40, 160, 30, 10), YOLO_CLASS_TEXT, text="LowerLeftA"
    )
    lower_right = _detection_from_bbox(
        (160, 160, 30, 10), YOLO_CLASS_TEXT, text="LowerRightA"
    )
    # Nested center-cell icons (away from the click) fill the global icon quota.
    fillers = [
        _detection_from_bbox(
            (101 + (i % 3) * 3, 101 + (i // 3) * 3, 2, 2),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": f"Mid{i}"}],
        )
        for i in range(6)
    ]
    detections = [
        primary,
        left,
        right,
        above,
        below,
        upper_left,
        upper_right,
        lower_left,
        lower_right,
        *fillers,
    ]
    nearest = _nearest_candidates(detections, 110, 110)
    assert nearest[0] is primary
    for side_det in (
        left,
        right,
        above,
        below,
        upper_left,
        upper_right,
        lower_left,
        lower_right,
    ):
        assert side_det in nearest


def test_nearest_candidates_keeps_two_multi_char_texts_per_side() -> None:
    """Prefer at least two multi-char text landmarks on each directed side."""
    primary = _detection_from_bbox(
        (100, 100, 20, 20),
        YOLO_CLASS_TEXT,
        text="Target",
    )
    # Two multi-char texts on every directed side, plus a third on lower-right.
    sides = {
        "Left": [(20, 105), (50, 108)],
        "Right": [(160, 105), (190, 108)],
        "Above": [(105, 20), (108, 50)],
        "Below": [(105, 160), (108, 190)],
        "UL": [(20, 20), (50, 50)],
        "UR": [(160, 20), (190, 50)],
        "LL": [(20, 160), (50, 190)],
        "LR": [(160, 160), (190, 190), (220, 220)],
    }
    side_texts: list = []
    for prefix, centers in sides.items():
        for i, (cx, cy) in enumerate(centers):
            side_texts.append(
                _detection_from_bbox(
                    (cx - 15, cy - 5, 30, 10),
                    YOLO_CLASS_TEXT,
                    text=f"{prefix}{i}",
                )
            )
    # Nested center-cell icons that would otherwise fill the global quota first.
    fillers = [
        _detection_from_bbox(
            (101 + (i % 3) * 3, 101 + (i // 3) * 3, 2, 2),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": f"Mid{i}"}],
        )
        for i in range(8)
    ]
    nearest = _nearest_candidates(
        [primary, *fillers, *side_texts],
        110,
        110,
    )
    assert nearest[0] is primary
    from src.common.nearby_side import LandmarkCell, landmark_cell_from_anchor_bbox

    primary_bbox = primary.bbox
    per_side: dict[LandmarkCell, int] = {}
    for det in nearest[1:]:
        if det.class_id != YOLO_CLASS_TEXT or len(det.text or "") <= 1:
            continue
        cell = landmark_cell_from_anchor_bbox(primary_bbox, det.cx, det.cy)
        per_side[cell] = per_side.get(cell, 0) + 1
    for cell in (
        LandmarkCell.LEFT,
        LandmarkCell.RIGHT,
        LandmarkCell.ABOVE,
        LandmarkCell.BELOW,
        LandmarkCell.UPPER_LEFT,
        LandmarkCell.UPPER_RIGHT,
        LandmarkCell.LOWER_LEFT,
        LandmarkCell.LOWER_RIGHT,
    ):
        assert per_side.get(cell, 0) >= 2, f"{cell} has {per_side.get(cell, 0)}"
    # Extra third lower-right text is also kept (all directed sides retained).
    assert sum(1 for d in nearest if (d.text or "").startswith("LR")) == 3
