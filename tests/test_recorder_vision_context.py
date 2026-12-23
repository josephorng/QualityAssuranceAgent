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
    VISION_PATH_EFP_MISS_REASON,
    VISION_PATH_SCROLLBAR_EFP_NO_TRACK_REASON,
    VISION_PATH_UIA_NOT_UNIQUE_REASON,
    _BBOX_HIT_TOLERANCE_PX,
    _MIN_NEARBY_TEXT_CANDIDATES,
    _align_drag_scrollbar_tracks_with_press,
    _detect_recording_mouse_targets,
    _drag_ends_share_monitor,
    _drop_point_inside_candidate,
    _force_drag_onto_press_scrollbar,
    _local_cursor,
    _nearest_candidates,
    _usable_uia_landmark_label,
    _yolo_ocr_fallback_vision_from_detections,
    annotate_scrollbar_track,
    build_vision_context,
    build_vision_context_at_point,
    candidate_offset_for_instruction,
    ensure_click_primary_candidate,
    ensure_scroll_primary_candidate,
    _find_owning_scrollbar_for_point,
    _owning_scroll_viewport_region,
    format_drag_candidate_anchor,
    format_drag_destination_offset_hints,
    format_drag_relative_offset_phrase,
    format_field_context_hint,
    format_input_context_hint,
    format_scrollbar_context_hint,
    primary_candidate_offset,
    promote_click_primary_candidates,
    owning_scrollbar_screen_xyxy,
    press_scrollbar_screen_xyxy,
    recording_uia_detections_sufficient,
    recording_uia_findall_hub_label_at_point,
    recording_uia_skip_reason,
    recording_uia_snapshot_ready_at_point,
    resolve_event_screenshot_path,
    scrollbar_track_percent_phrase,
    select_click_primary_candidate,
    list_nearby_landmark_options,
)
from package_patch import patch_package_global
from package_patch import patch_package


def _split_color_segment_result():
    from PIL import Image

    from cua_mcp.color_spatial_segment import ColorRegion, ColorSegmentResult

    label_map = np.zeros((100, 200), dtype=np.int32)
    label_map[:, :100] = 0
    label_map[:, 100:] = 1
    regions = [
        ColorRegion(region_id=0, bbox=(0, 0, 99, 99), mean_color=(40, 80, 120), area=10000),
        ColorRegion(region_id=1, bbox=(100, 0, 199, 99), mean_color=(40, 80, 120), area=10000),
    ]
    return ColorSegmentResult(
        regions=regions,
        quantized=Image.new("RGB", (200, 100)),
        label_map=label_map,
    )


def _parallel_safe_drag_fakes(start_detections, end_detections):
    """Distinguish start vs end frames without depending on call order (parallel drag)."""
    start_img = np.zeros((100, 100, 3), dtype=np.uint8)
    end_img = np.full((100, 100, 3), 1, dtype=np.uint8)

    def fake_imread(path):
        name = Path(path).name.lower()
        return end_img if "end" in name else start_img

    def fake_build(bgr, **_kwargs):
        return end_detections if int(bgr[0, 0, 0]) == 1 else start_detections

    return fake_imread, fake_build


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


def _parent_chain(*boxes: tuple[str, str, list[int] | None]) -> list[dict]:
    chain: list[dict] = []
    for control_type, name, bbox in boxes:
        node: dict = {"control_type": control_type, "name": name}
        if bbox is not None:
            node["bbox"] = bbox
        chain.append(node)
    return chain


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


def test_nearest_candidates_skips_extra_center_cell_beyond_quota() -> None:
    """Center-band neighbors are not force-kept after global quotas are met."""
    primary = _detection_from_bbox(
        (100, 100, 80, 80),
        YOLO_CLASS_ELEMENT,
    )
    # Close nested multi-char texts + icons fill both quotas near the click.
    # Keep them off the click point so primary stays rank-0.
    close_texts = [
        _detection_from_bbox(
            (110 + (i % 4) * 4, 110 + (i // 4) * 4, 3, 3),
            YOLO_CLASS_TEXT,
            text=f"Tx{i}",
        )
        for i in range(8)
    ]
    close_icons = [
        _detection_from_bbox(
            (130 + i * 3, 110, 2, 2),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": f"Near{i}"}],
        )
        for i in range(5)
    ]
    # Still inside the primary (center cell), but farther from the click.
    far_center_icon = _detection_from_bbox(
        (170, 170, 4, 4),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "FarCen"}],
    )
    # Directed-side texts must remain available for HTML.
    side_text = _detection_from_bbox(
        (40, 135, 30, 10), YOLO_CLASS_TEXT, text="LeftSide"
    )
    nearest = _nearest_candidates(
        [primary, *close_texts, *close_icons, far_center_icon, side_text],
        120,
        120,
    )
    assert nearest[0] is primary
    assert all(det in nearest for det in close_texts)
    assert all(det in nearest for det in close_icons)
    assert side_text in nearest
    assert far_center_icon not in nearest


def test_nearest_candidates_prefers_icon_over_scrollbar() -> None:
    """Nested icon on a scrollbar thumb ranks above the scrollbar."""
    scrollbar = _detection_from_bbox((1411, 386, 24, 563), YOLO_CLASS_SCROLLBAR)
    thumb = _detection_from_bbox(
        (1415, 945, 14, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    detections = [scrollbar, thumb]
    nearest = _nearest_candidates(
        detections, 1421, 947, min_multi_char_text_neighbors=None, limit=2
    )
    assert nearest[0] is thumb
    assert nearest[1] is scrollbar


def test_nearest_candidates_prefers_content_priority_on_overlap() -> None:
    """Overlapping hits: multi-char text > control icon > other text > other icons."""
    scrollbar = _detection_from_bbox((0, 0, 100, 100), YOLO_CLASS_SCROLLBAR)
    single = _detection_from_bbox((10, 10, 20, 20), YOLO_CLASS_TEXT, text="中")
    icon = _detection_from_bbox(
        (15, 15, 30, 30),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "Chrome"}],
    )
    multi = _detection_from_bbox((5, 5, 80, 80), YOLO_CLASS_TEXT, text="Submit")
    detections = [scrollbar, single, icon, multi]
    nearest = _nearest_candidates(
        detections, 25, 25, min_multi_char_text_neighbors=None, limit=4
    )
    assert [d for d in nearest] == [multi, single, icon, scrollbar]


def test_nearest_candidates_prefers_control_icon_over_single_char_text() -> None:
    icon = _detection_from_bbox(
        (0, 0, 40, 40),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
    )
    single = _detection_from_bbox((5, 5, 10, 10), YOLO_CLASS_TEXT, text="×")
    nearest = _nearest_candidates(
        [single, icon], 10, 10, min_multi_char_text_neighbors=None, limit=2
    )
    assert nearest[0] is icon
    assert nearest[1] is single


def test_nearest_candidates_prefers_single_char_text_over_decorative_icon() -> None:
    icon = _detection_from_bbox(
        (0, 0, 40, 40),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "頭像、使用者頭像"}],
    )
    single = _detection_from_bbox((5, 5, 10, 10), YOLO_CLASS_TEXT, text="是")
    nearest = _nearest_candidates(
        [single, icon], 10, 10, min_multi_char_text_neighbors=None, limit=2
    )
    assert nearest[0] is single
    assert nearest[1] is icon


def test_nearest_candidates_prefers_multi_char_text_over_icon() -> None:
    icon = _detection_from_bbox(
        (5, 5, 10, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "下載"}],
    )
    multi = _detection_from_bbox((0, 0, 40, 40), YOLO_CLASS_TEXT, text="下載檔案")
    nearest = _nearest_candidates(
        [icon, multi], 10, 10, min_multi_char_text_neighbors=None, limit=2
    )
    assert nearest[0] is multi
    assert nearest[1] is icon


def test_select_click_primary_prefers_yes_text_over_avatar_icon() -> None:
    """「是」 OCR must beat overlapping decorative 頭像 at the same click."""
    click_xy = [1219, 828]
    candidates = [
        {
            "bbox": [1209, 818, 20, 20],
            "center": click_xy,
            "class_name": "element",
            "text": "\ue02d",
            "icons": [{"chinese_id": "頭像、使用者頭像"}],
        },
        {
            "bbox": [1208, 818, 21, 20],
            "center": click_xy,
            "class_name": "text",
            "text": "是",
        },
    ]
    primary = select_click_primary_candidate(candidates, click_xy[0], click_xy[1])
    assert primary is not None
    assert primary["text"] == "是"
    assert primary["class_name"] == "text"


def test_select_click_primary_prefers_checkbox_icon_over_single_char() -> None:
    click_xy = [100, 100]
    candidates = [
        {
            "bbox": [95, 95, 14, 14],
            "center": click_xy,
            "class_name": "text",
            "text": "×",
        },
        {
            "bbox": [90, 90, 20, 20],
            "center": click_xy,
            "class_name": "element",
            "icons": [{"chinese_id": "方框、矩形框線"}],
        },
    ]
    primary = select_click_primary_candidate(candidates, click_xy[0], click_xy[1])
    assert primary is not None
    assert primary.get("icons")
    assert primary["icons"][0]["chinese_id"] == "方框、矩形框線"


def test_usable_uia_landmark_label_rejects_urls_and_short() -> None:
    assert _usable_uia_landmark_label("側邊欄") is True
    assert _usable_uia_landmark_label("摺疊側邊欄") is True
    assert _usable_uia_landmark_label("此") is False
    assert (
        _usable_uia_landmark_label(
            "https://m365.cloud.microsoft/hwav2/chat?version=1"
        )
        is False
    )
    assert _usable_uia_landmark_label("www.example.com/path") is False
    assert _usable_uia_landmark_label("a" * 60) is False


def test_recording_uia_detections_sufficient_requires_cover_and_uniqueness() -> None:
    click = (100, 100)
    rich = [
        _detection_from_bbox(
            (90 + i * 30, 90, 24, 16),
            YOLO_CLASS_TEXT,
            text=f"標籤{i}",
            source="uia",
        )
        for i in range(_MIN_NEARBY_TEXT_CANDIDATES)
    ]
    # First box covers the click.
    rich[0] = _detection_from_bbox(
        (95, 95, 20, 20), YOLO_CLASS_TEXT, text="主按鈕", source="uia"
    )
    assert recording_uia_detections_sufficient(
        rich, local_x=click[0], local_y=click[1]
    )

    url_only = [
        _detection_from_bbox(
            (95, 95, 20, 20),
            YOLO_CLASS_TEXT,
            text="https://m365.cloud.microsoft/chat",
            source="uia",
        ),
    ]
    # Click covered only by URL-like UIA and no usable hubs → insufficient.
    assert (
        recording_uia_detections_sufficient(
            url_only, local_x=click[0], local_y=click[1]
        )
        is False
    )
    assert (
        recording_uia_skip_reason(url_only, local_x=click[0], local_y=click[1])
        == "點擊處沒有可用的 UIA 文字"
    )
    # URL under cursor with unique nearby hubs → empty-synth UIA win.
    url_with_hubs = [
        url_only[0],
        *[
            _detection_from_bbox(
                (10, 10 + i * 20, 40, 16),
                YOLO_CLASS_TEXT,
                text=f"附近{i}",
                source="uia",
            )
            for i in range(_MIN_NEARBY_TEXT_CANDIDATES)
        ],
    ]
    assert recording_uia_detections_sufficient(
        url_with_hubs, local_x=click[0], local_y=click[1]
    )

    # Unique labeled cover needs no landmark quota — a few texts are enough.
    thin = rich[:3]
    assert recording_uia_detections_sufficient(
        thin, local_x=click[0], local_y=click[1]
    )


def _uia_landmark_texts(count: int) -> list:
    """Usable UIA text boxes that do not cover ``(100, 100)``."""
    return [
        _detection_from_bbox(
            (10, 10 + i * 18, 40, 14),
            YOLO_CLASS_TEXT,
            text=f"附近{i:02d}",
            source="uia",
        )
        for i in range(count)
    ]


def test_recording_uia_accepts_textless_scrollbar_or_input() -> None:
    click = (100, 100)
    landmarks = _uia_landmark_texts(_MIN_NEARBY_TEXT_CANDIDATES)
    scrollbar = _detection_from_bbox(
        (90, 40, 16, 160), YOLO_CLASS_SCROLLBAR, source="uia_efp"
    )
    field = _detection_from_bbox(
        (80, 90, 40, 24), YOLO_CLASS_INPUT, source="uia_efp"
    )
    assert recording_uia_detections_sufficient(
        [*landmarks, scrollbar], local_x=click[0], local_y=click[1]
    )
    assert recording_uia_detections_sufficient(
        [*landmarks, field], local_x=click[0], local_y=click[1]
    )
    # Single textless control has no ambiguous peers — sparse landmarks still pass.
    assert recording_uia_detections_sufficient(
        [*landmarks[:3], scrollbar], local_x=click[0], local_y=click[1]
    )
    ocr_bar = _detection_from_bbox(
        (90, 40, 16, 160), YOLO_CLASS_SCROLLBAR, source="ocr"
    )
    # OCR scrollbar is not a UIA hub; FindAll-only landmark empty-synth is gone.
    assert (
        recording_uia_detections_sufficient(
            [*landmarks, ocr_bar], local_x=click[0], local_y=click[1]
        )
        is False
    )
    assert (
        recording_uia_detections_sufficient(
            [ocr_bar], local_x=click[0], local_y=click[1]
        )
        is False
    )


def test_recording_uia_two_inputs_need_distinguishing_landmarks() -> None:
    click = (100, 100)
    account = _detection_from_bbox(
        (80, 90, 40, 24), YOLO_CLASS_INPUT, source="uia"
    )
    password = _detection_from_bbox(
        (80, 130, 40, 24), YOLO_CLASS_INPUT, source="uia"
    )
    assert (
        recording_uia_skip_reason(
            [account, password], local_x=click[0], local_y=click[1]
        )
        == VISION_PATH_UIA_NOT_UNIQUE_REASON
    )

    account_label = _detection_from_bbox(
        (20, 92, 40, 14), YOLO_CLASS_TEXT, text="帳號", source="uia"
    )
    password_label = _detection_from_bbox(
        (20, 132, 40, 14), YOLO_CLASS_TEXT, text="密碼", source="uia"
    )
    assert recording_uia_detections_sufficient(
        [account, password, account_label, password_label],
        local_x=click[0],
        local_y=click[1],
    )


def test_recording_uia_text_on_click_still_passes_with_scrollbar() -> None:
    click = (100, 100)
    labeled = _detection_from_bbox(
        (90, 90, 24, 16), YOLO_CLASS_TEXT, text="主按鈕", source="uia"
    )
    scrollbar = _detection_from_bbox(
        (80, 40, 40, 160), YOLO_CLASS_SCROLLBAR, source="uia"
    )
    assert recording_uia_detections_sufficient(
        [labeled, *_uia_landmark_texts(2), scrollbar],
        local_x=click[0],
        local_y=click[1],
    )


def test_recording_uia_empty_point_accepts_efp_labeled_hub() -> None:
    """Whitespace with a covering EFP labeled leaf is UIA-sufficient (no FindAll hub)."""
    empty = (200, 200)
    hub = _detection_from_bbox(
        (190, 190, 40, 16), YOLO_CLASS_TEXT, text="唯一標籤", source="uia_efp"
    )
    landmarks = _uia_landmark_texts(3)
    assert recording_uia_detections_sufficient(
        [hub, *landmarks], local_x=empty[0], local_y=empty[1]
    )
    assert (
        recording_uia_skip_reason([hub, *landmarks], local_x=empty[0], local_y=empty[1])
        is None
    )
    # FindAll-only nearest hub without EFP is not sufficient for new format.
    findall_only = _detection_from_bbox(
        (10, 10, 40, 16), YOLO_CLASS_TEXT, text="唯一標籤", source="uia"
    )
    assert (
        recording_uia_detections_sufficient(
            [findall_only, *landmarks], local_x=empty[0], local_y=empty[1]
        )
        is False
    )


def test_recording_uia_empty_point_rejects_no_hubs() -> None:
    assert (
        recording_uia_skip_reason([], local_x=50, local_y=50)
        == "點擊處沒有可用的 UIA 文字"
    )


def test_recording_uia_empty_point_rejects_ambiguous_nearest_hubs() -> None:
    empty = (200, 200)
    twin_a = _detection_from_bbox(
        (10, 10, 40, 16), YOLO_CLASS_TEXT, text="同名", source="uia"
    )
    twin_b = _detection_from_bbox(
        (10, 40, 40, 16), YOLO_CLASS_TEXT, text="同名", source="uia"
    )
    assert (
        recording_uia_skip_reason(
            [twin_a, twin_b], local_x=empty[0], local_y=empty[1]
        )
        == VISION_PATH_UIA_NOT_UNIQUE_REASON
    )


def test_recording_uia_release_past_track_counts_as_press_scrollbar() -> None:
    bar = (100, 100, 20, 200)
    landmarks = _uia_landmark_texts(_MIN_NEARBY_TEXT_CANDIDATES)
    # FindAll landmarks alone no longer open a UIA hub (EFP-only sufficiency).
    assert (
        recording_uia_detections_sufficient(landmarks, local_x=90, local_y=40)
        is False
    )
    # No hubs at all → only forced press scrollbar can cover the release.
    assert (
        recording_uia_detections_sufficient([], local_x=90, local_y=40)
        is False
    )
    assert recording_uia_detections_sufficient(
        [],
        local_x=90,
        local_y=40,
        forced_scrollbar_bbox=bar,
    )
    assert recording_uia_detections_sufficient(
        landmarks,
        local_x=90,
        local_y=40,
        forced_scrollbar_bbox=bar,
    )


def test_recording_uia_snapshot_ready_at_point_list_items() -> None:
    """ComboLBox-style FindAll texts covering the cursor → UIA path ready."""
    snapshot = {
        "window": [290, 94, 268, 314],
        "inputs": [],
        "scrollbars": [],
        "texts": [
            {
                "bbox": [291, 131, 557, 143],
                "text": "可攜式裝置",
                "control_type": "list_item",
            },
            {
                "bbox": [291, 143, 557, 155],
                "text": "列印佇列",
                "control_type": "list_item",
            },
            {
                "bbox": [291, 155, 557, 167],
                "text": "存放(SCSI及RAID)控制器",
                "control_type": "list_item",
            },
        ],
    }
    assert recording_uia_snapshot_ready_at_point(
        snapshot, screen_xy=(335, 149)
    )
    # Far from every list item: still UIA-ready via unique nearest-hub synth.
    assert recording_uia_snapshot_ready_at_point(snapshot, screen_xy=(10, 10))


def test_recording_uia_findall_hub_label_prefers_nested_leaf() -> None:
    """LED FA / analysis hub: smaller covering leaf beats larger parent tile."""
    snapshot = {
        "window": [500, 100, 800, 900],
        "inputs": [],
        "scrollbars": [],
        "texts": [
            {
                "bbox": [872, 507, 1092, 791],
                "text": "Top apps",
                "control_type": "hyperlink",
            },
            {
                "bbox": [882, 559, 996, 670],
                "text": "Launch 檔案總管",
                "control_type": "hyperlink",
            },
        ],
    }
    assert (
        recording_uia_findall_hub_label_at_point(
            snapshot, screen_xy=(942, 626)
        )
        == "Launch 檔案總管"
    )
    assert recording_uia_findall_hub_label_at_point(None, screen_xy=(942, 626)) == ""


def test_recording_uia_snapshot_ready_at_point_empty_texts() -> None:
    empty = {
        "window": [290, 94, 268, 314],
        "inputs": [],
        "scrollbars": [],
        "texts": [],
    }
    assert (
        recording_uia_snapshot_ready_at_point(empty, screen_xy=(335, 149))
        is False
    )
    assert recording_uia_snapshot_ready_at_point(None, screen_xy=(335, 149)) is False


def test_recording_uia_snapshot_ready_at_point_tab_item_and_custom() -> None:
    snapshot = {
        "window": [0, 0, 800, 600],
        "inputs": [],
        "scrollbars": [],
        "texts": [
            {
                "bbox": [330, 25, 450, 57],
                "text": "面板設定|TopTab|Setting",
                "control_type": "tab_item",
            },
            {
                "bbox": [500, 25, 620, 57],
                "text": "資產編覽|TopTab|Browse",
                "control_type": "custom",
            },
        ],
    }
    assert recording_uia_snapshot_ready_at_point(
        snapshot, screen_xy=(390, 40)
    )
    # Same label peers under different boxes → not unique when both match? They
    # have different labels, so each point is unique.
    assert recording_uia_snapshot_ready_at_point(
        snapshot, screen_xy=(560, 40)
    )
    ambiguous = {
        "window": [0, 0, 800, 600],
        "inputs": [],
        "scrollbars": [],
        "texts": [
            {
                "bbox": [100, 10, 200, 40],
                "text": "重複",
                "control_type": "tab_item",
            },
            {
                "bbox": [300, 10, 400, 40],
                "text": "重複",
                "control_type": "tab_item",
            },
        ],
    }
    assert (
        recording_uia_snapshot_ready_at_point(ambiguous, screen_xy=(150, 25))
        is False
    )


def test_press_scrollbar_screen_xyxy_skips_text_hit() -> None:
    bar = [1423, 128, 1440, 1004]
    texts = [
        {"bbox": [10, 10 + i * 20, 80, 24 + i * 20], "text": f"列{i:02d}"}
        for i in range(8)
    ]
    on_bar = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(1432, 372),
        monitor_index=2,
        end_monitor_index=2,
        uia_snapshot={"scrollbars": [bar], "texts": texts},
    )
    assert press_scrollbar_screen_xyxy(on_bar) == tuple(bar)

    on_text = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(40, 18),
        monitor_index=2,
        end_monitor_index=2,
        uia_snapshot={"scrollbars": [bar], "texts": texts},
    )
    assert press_scrollbar_screen_xyxy(on_text) is None
    other_monitor = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(1432, 372),
        monitor_index=2,
        end_monitor_index=1,
        uia_snapshot={"scrollbars": [bar], "texts": texts},
    )
    assert press_scrollbar_screen_xyxy(other_monitor) == tuple(bar)
    assert _drag_ends_share_monitor(on_bar) is True
    assert _drag_ends_share_monitor(other_monitor) is False


def test_press_scrollbar_screen_xyxy_falls_back_to_efp_parent_without_findall() -> None:
    """Drag has no FindAll snapshot; press EFP parent still arms the forced bar."""
    parent_xywh = (1736, 90, 17, 314)
    efp = {
        "name": "Position",
        "value": "",
        "control_type": "thumb",
        "bbox": [1737, 108, 15, 139],
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Vertical scrollbar",
                "bbox": list(parent_xywh),
            }
        ],
    }
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(1744, 146),
        end_xy=(1756, 266),
        monitor_index=0,
        end_monitor_index=0,
        element_from_point=efp,
        # Intentionally no uia_snapshot — drag path skips FindAll.
    )
    sx, sy, sw, sh = parent_xywh
    assert press_scrollbar_screen_xyxy(event) == (sx, sy, sx + sw, sy + sh)

    # Non-scrollbar EFP must not invent a forced bar.
    other = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(1744, 146),
        end_xy=(1756, 266),
        monitor_index=0,
        end_monitor_index=0,
        element_from_point={
            "name": "儲存",
            "value": "",
            "control_type": "button",
            "bbox": [1737, 108, 15, 20],
            "parents": [],
        },
    )
    assert press_scrollbar_screen_xyxy(other) is None


def test_select_click_primary_prefers_grid_icon_over_ocr_ci() -> None:
    """OCR「此」 must lose to overlapping 網格檢視 control icon."""
    click_xy = [262, 30]
    candidates = [
        {
            "bbox": [251, 19, 22, 22],
            "center": click_xy,
            "class_name": "text",
            "text": "此",
            "source": "ocr",
        },
        {
            "bbox": [251, 19, 22, 22],
            "center": click_xy,
            "class_name": "element",
            "icons": [{"chinese_id": "網格檢視"}],
            "source": "ocr",
        },
    ]
    primary = select_click_primary_candidate(candidates, click_xy[0], click_xy[1])
    assert primary is not None
    assert primary.get("icons")
    assert primary["icons"][0]["chinese_id"] == "網格檢視"


def test_select_click_primary_prefers_uia_text_over_ocr_at_same_place() -> None:
    click_xy = [100, 100]
    candidates = [
        {
            "bbox": [90, 90, 40, 20],
            "center": click_xy,
            "class_name": "text",
            "text": "誤讀",
            "source": "ocr",
        },
        {
            "bbox": [90, 90, 40, 20],
            "center": click_xy,
            "class_name": "text",
            "text": "應用程式及其他",
            "source": "uia",
        },
    ]
    primary = select_click_primary_candidate(candidates, click_xy[0], click_xy[1])
    assert primary is not None
    assert primary["text"] == "應用程式及其他"
    assert primary["source"] == "uia"


def test_detect_recording_mouse_targets_findall_rich_without_efp_uses_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FindAll snapshot alone is not a UIA hub; EFP miss → YOLO nearby/path."""
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    yolo_calls: list[object] = []
    ocr = _detection_from_bbox(
        (95, 95, 20, 20), YOLO_CLASS_TEXT, text="主按鈕OCR", source="ocr"
    )

    def fake_detect(*_a, **_k):
        yolo_calls.append("yolo")
        return [ocr]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    labeled = [((95, 95, 20, 20), "主按鈕")] + [
        ((10, 10 + i * 18, 50, 14), f"附近{i:02d}")
        for i in range(_MIN_NEARBY_TEXT_CANDIDATES)
    ]
    timing: dict = {}
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        timing_out=timing,
        local_x=100,
        local_y=100,
        uia_prefetched=(None, None, labeled),
    )
    assert yolo_calls == ["yolo"]
    assert timing.get("vision_path") == "yolo_ocr"
    assert timing.get("vision_path_reason") == VISION_PATH_EFP_MISS_REASON
    assert timing.get("recording_ocr_deferred") is False
    assert timing.get("recording_uia_sufficient") is False
    assert [d.text for d in detections] == ["主按鈕OCR"]
    assert timing.get("yolo_ocr_fallback_detections") is None


def test_detect_recording_mouse_targets_efp_hub_keeps_yolo_nearby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Usable press EFP opens UIA path; nearby peers stay YOLO(+OCR) only."""
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    ocr = _detection_from_bbox(
        (10, 10, 40, 14), YOLO_CLASS_TEXT, text="附近OCR", source="ocr"
    )

    def fake_detect(*_a, **_k):
        return [ocr]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    efp = {
        "name": "主按鈕",
        "value": "",
        "control_type": "button",
        "bbox": [95, 95, 20, 20],
    }
    timing: dict = {}
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        timing_out=timing,
        local_x=100,
        local_y=100,
        uia_prefetched=(None, None, [((95, 95, 20, 20), "主按鈕")]),
        element_from_point=efp,
        efp_monitor_offset=(0, 0),
    )
    assert timing.get("vision_path") == "uia"
    assert "vision_path_reason" not in timing
    assert timing.get("recording_uia_sufficient") is True
    assert timing.get("efp_peer_injected") is True
    assert detections[0].text == "主按鈕"
    assert detections[0].source == "uia_efp"
    assert any(d.text == "附近OCR" and d.source == "ocr" for d in detections)
    assert all(d.source != "uia" for d in detections)
    twin = timing.get("yolo_ocr_fallback_detections")
    assert isinstance(twin, list) and [d.text for d in twin] == ["附近OCR"]


def test_detect_recording_mouse_targets_dash_placeholder_list_item_opens_uia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combo placeholder Name ``---`` is a usable EFP hub, not an empty miss."""
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    ocr = _detection_from_bbox(
        (10, 60, 80, 14), YOLO_CLASS_TEXT, text="附近OCR", source="ocr"
    )

    def fake_detect(*_a, **_k):
        return [ocr]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    efp = {
        "name": "---",
        "value": "",
        "control_type": "list_item",
        "bbox": [291, 95, 266, 12],
    }
    timing: dict = {}
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        timing_out=timing,
        local_x=421,
        local_y=101,
        element_from_point=efp,
        efp_monitor_offset=(0, 0),
    )
    assert timing.get("vision_path") == "uia"
    assert "vision_path_reason" not in timing
    assert timing.get("recording_uia_sufficient") is True
    assert timing.get("efp_peer_injected") is True
    assert detections[0].text == "---"
    assert detections[0].source == "uia_efp"


def test_detect_recording_mouse_targets_off_track_scrollbar_release_stays_uia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Press scrollbar + forced bar keeps UIA when the release misses the track."""
    bgr = np.zeros((920, 1918, 3), dtype=np.uint8)
    bar = (1734, 455, 17, 384)
    ocr = _detection_from_bbox(
        (1661, 619, 49, 13), YOLO_CLASS_TEXT, text="系統服務", source="ocr"
    )

    def fake_detect(*_a, **_k):
        return [ocr]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    efp = {
        "name": "Page up",
        "value": "",
        "control_type": "button",
        "bbox": [1735, 473, 15, 142],
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Vertical scrollbar",
                "bbox": list(bar),
            }
        ],
    }
    miss_timing: dict = {}
    _detections, miss_timing = _detect_recording_mouse_targets(
        bgr,
        timing_out=miss_timing,
        local_x=1779,
        local_y=620,
        element_from_point=efp,
        efp_monitor_offset=(0, 0),
    )
    assert miss_timing.get("vision_path") == "yolo_ocr"
    assert (
        miss_timing.get("vision_path_reason")
        == VISION_PATH_SCROLLBAR_EFP_NO_TRACK_REASON
    )

    timing: dict = {}
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        timing_out=timing,
        local_x=1779,
        local_y=620,
        element_from_point=efp,
        efp_monitor_offset=(0, 0),
        forced_scrollbar_bbox=bar,
    )
    assert timing.get("vision_path") == "uia"
    assert "vision_path_reason" not in timing
    assert timing.get("efp_peer_injected") is True
    assert timing.get("efp_peer_bbox_source") == "forced_press_scrollbar"
    assert detections[0].class_name == "scrollbar"
    assert detections[0].bbox == bar
    assert detections[0].source == "uia_efp"


def test_detect_recording_mouse_targets_finishes_ocr_when_uia_thin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    ocr = _detection_from_bbox(
        (95, 95, 20, 20), YOLO_CLASS_TEXT, text="搜尋", source="ocr"
    )
    thin_prefetched = (
        None,
        None,
        [((95, 95, 80, 24), "https://m365.cloud.microsoft/hwav2/a/b")],
    )

    def fake_detect(*_a, **kwargs):
        # YOLO fallback still receives the snapshot so inputs/scrollbars can merge.
        assert kwargs.get("uia_prefetched") == thin_prefetched
        return [ocr]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    timing: dict = {}
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        timing_out=timing,
        local_x=100,
        local_y=100,
        uia_prefetched=thin_prefetched,
    )
    assert timing.get("vision_path") == "yolo_ocr"
    assert timing.get("vision_path_reason") == VISION_PATH_EFP_MISS_REASON
    assert timing.get("recording_ocr_deferred") is False
    assert timing.get("recording_uia_sufficient") is False
    assert [d.text for d in detections] == ["搜尋"]
    assert all(d.source != "uia" for d in detections)


def test_detect_recording_empty_click_findall_hubs_without_efp_uses_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FindAll landmarks alone no longer open UIA path for empty-space clicks."""
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    neighbor = _detection_from_bbox(
        (10, 10, 40, 14), YOLO_CLASS_TEXT, text="搜尋", source="ocr"
    )
    labeled = [
        ((10, 10 + i * 16, 40, 12), f"列{i:02d}")
        for i in range(_MIN_NEARBY_TEXT_CANDIDATES)
    ]
    empty_click_prefetched = (None, None, labeled)

    def fake_detect(*_a, **kwargs):
        assert kwargs.get("uia_prefetched") == empty_click_prefetched
        return [neighbor]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        local_x=300,
        local_y=150,
        uia_prefetched=empty_click_prefetched,
    )
    assert timing.get("vision_path") == "yolo_ocr"
    assert timing.get("vision_path_reason") == VISION_PATH_EFP_MISS_REASON
    assert timing.get("recording_uia_sufficient") is False
    assert [d.text for d in detections] == ["搜尋"]


def test_detect_recording_empty_click_no_uia_hubs_uses_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    neighbor = _detection_from_bbox(
        (10, 10, 40, 14), YOLO_CLASS_TEXT, text="搜尋", source="ocr"
    )
    empty_click_prefetched = (None, None, [])

    def fake_detect(*_a, **kwargs):
        assert kwargs.get("uia_prefetched") == empty_click_prefetched
        return [neighbor]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        local_x=300,
        local_y=150,
        uia_prefetched=empty_click_prefetched,
    )
    assert timing.get("vision_path") == "yolo_ocr"
    assert timing.get("vision_path_reason") == VISION_PATH_EFP_MISS_REASON
    assert [d.text for d in detections] == ["搜尋"]
    assert all(d.source != "uia" for d in detections)


def test_detect_recording_yolo_fallback_merges_uia_scrollbar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without usable EFP, YOLO path still receives prefer-replaced UIA bars."""
    from cua_mcp.yolo_onnx import YOLO_CLASS_SCROLLBAR

    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    yolo_bar = _detection_from_bbox(
        (180, 10, 15, 80), YOLO_CLASS_SCROLLBAR, source="yolo"
    )
    uia_bar_bbox = (178, 8, 18, 100)
    peer_bar_bbox = (40, 8, 18, 100)
    prefetched = (None, [uia_bar_bbox, peer_bar_bbox], [])

    def fake_detect(*_a, **kwargs):
        assert kwargs.get("uia_prefetched") == prefetched
        return [
            yolo_bar,
            _detection_from_bbox(
                uia_bar_bbox, YOLO_CLASS_SCROLLBAR, source="uia"
            ),
        ]

    patch_package_global(
        monkeypatch,
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        fake_detect,
    )
    detections, timing = _detect_recording_mouse_targets(
        bgr,
        local_x=185,
        local_y=50,
        uia_prefetched=prefetched,
    )
    assert timing.get("vision_path") == "yolo_ocr"
    assert timing.get("vision_path_reason") == VISION_PATH_EFP_MISS_REASON
    assert any(
        d.source == "uia" and d.class_id == YOLO_CLASS_SCROLLBAR for d in detections
    )


@pytest.mark.asyncio
async def test_build_vision_context_formats_yolo_candidates(tmp_path) -> None:
    shot = tmp_path / "event.jpeg"
    shot.write_bytes(b"not-a-real-jpeg")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(110, 210),
        monitor_offset=(100, 200),
        screenshot_path=str(shot),
    )
    pua = "\ue002"
    fake_detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT, text=pua),
        _detection_from_bbox((30, 0, 80, 20), YOLO_CLASS_TEXT, text="AWS"),
    ]

    with patch_package("src.recorder.vision_context.imread_bgr", return_value=np.zeros((100, 100, 3), dtype=np.uint8)), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=fake_detections,
    ):
        vision = await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    assert vision["used_vision"] is True
    assert vision["local_cursor"] == (10, 10)
    assert vision["field_context"] == "(none)"
    text = vision["candidate_text"]
    assert "[index 0]" in text
    assert "class=元素(Element)" in text
    assert "icons=向下V箭頭" in text
    assert "text='AWS'" in text
    assert len(vision["candidates"]) == 2
    assert (tmp_path / "yolo_ocr" / "event_001.json").is_file()
    payload = json.loads(
        (tmp_path / "yolo_ocr" / "event_001.json").read_text(encoding="utf-8")
    )
    color_seg = payload.get("color_segment")
    assert isinstance(color_seg, dict)
    assert isinstance(color_seg.get("regions"), list)
    if color_seg["regions"]:
        region = color_seg["regions"][0]
        assert "region_id" in region
        assert "bbox" in region
        assert "mean_color" in region
        assert "area" in region
        assert "spatial_region_rank" in region


@pytest.mark.asyncio
async def test_build_vision_context_drag_includes_start_and_destination(tmp_path) -> None:
    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"not-a-real-jpeg")
    end_shot.write_bytes(b"not-a-real-jpeg")
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(110, 210),
        end_xy=(310, 210),
        monitor_offset=(100, 200),
        end_monitor_offset=(100, 200),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
    )
    start_detections = [
        _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="音量"),
    ]
    end_detections = [
        _detection_from_bbox((200, 8, 40, 10), YOLO_CLASS_TEXT, text="100%"),
    ]
    fake_imread, fake_build = _parallel_safe_drag_fakes(start_detections, end_detections)

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        side_effect=fake_imread,
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_build,
    ):
        vision = await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    assert vision["used_vision"] is True
    assert vision["local_cursor"] == (10, 10)
    assert "text='音量'" in vision["candidate_text"]
    destination = vision["destination"]
    assert destination["local_cursor"] == (210, 10)
    assert "text='100%'" in destination["candidate_text"]
    assert (tmp_path / "yolo_ocr" / "event_003.json").is_file()
    assert (tmp_path / "yolo_ocr" / "event_003_end.json").is_file()
    assert (tmp_path / "yolo_ocr" / "event_003_end_filtered.json").is_file()


@pytest.mark.asyncio
async def test_drag_vision_uses_separate_click_windows(tmp_path) -> None:
    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"not-a-real-jpeg")
    end_shot.write_bytes(b"not-a-real-jpeg")
    event = RecordedEvent(
        index=8,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(110, 210),
        end_xy=(310, 210),
        monitor_offset=(100, 200),
        end_monitor_offset=(1920, 0),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
        click_window={"hwnd": 1, "title": "圖片", "rect": [1, 2, 30, 40]},
        end_click_window={"hwnd": 2, "title": "下載", "rect": [50, 60, 40, 30]},
    )
    rois: dict[int, tuple[int, int, int, int] | None] = {}
    start_img = np.zeros((100, 100, 3), dtype=np.uint8)
    end_img = np.full((100, 100, 3), 1, dtype=np.uint8)

    def fake_imread(path):
        name = Path(path).name.lower()
        return end_img if "end" in name else start_img

    def fake_build(bgr, **kwargs):
        rois[int(bgr[0, 0, 0])] = kwargs.get("ocr_roi")
        text = "end" if int(bgr[0, 0, 0]) == 1 else "start"
        return [_detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text=text)]

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        side_effect=fake_imread,
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_build,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        await build_vision_context(event, run_dir=tmp_path, persist_debug=False)

    assert rois[0] == (1, 2, 30, 40)
    assert rois[1] == (50, 60, 40, 30)


@pytest.mark.asyncio
async def test_drag_end_live_window_uses_end_monitor_offset(tmp_path) -> None:
    from src.recorder.window_snapshot import ClickWindowInfo

    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"not-a-real-jpeg")
    end_shot.write_bytes(b"not-a-real-jpeg")
    event = RecordedEvent(
        index=8,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(110, 210),
        end_xy=(2620, 27),
        monitor_offset=(0, 0),
        end_monitor_offset=(1920, -1),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
        click_window={"hwnd": 1, "title": "Start", "rect": [1, 2, 30, 40]},
        end_click_window={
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
    rois: dict[int, tuple[int, int, int, int] | None] = {}
    start_img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    end_img = np.full((1080, 1920, 3), 1, dtype=np.uint8)

    def fake_imread(path):
        name = Path(path).name.lower()
        return end_img if "end" in name else start_img

    def fake_build(bgr, **kwargs):
        rois[int(bgr[0, 0, 0])] = kwargs.get("ocr_roi")
        text = "end" if int(bgr[0, 0, 0]) == 1 else "start"
        return [_detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text=text)]

    def fake_live(info):
        hwnd = getattr(info, "hwnd", None)
        if hwnd is None and isinstance(info, dict):
            hwnd = info.get("hwnd")
        return live if int(hwnd or 0) == 7 else None

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        side_effect=fake_imread,
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_build,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        side_effect=fake_live,
    ):
        await build_vision_context(event, run_dir=tmp_path, persist_debug=False)

    assert rois[0] == (1, 2, 30, 40)
    assert rois[1] == (0, 0, 1920, 1040)


@pytest.mark.asyncio
async def test_drag_destination_keeps_nearest_candidates_without_exclusion(tmp_path) -> None:
    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"not-a-real-jpeg")
    end_shot.write_bytes(b"not-a-real-jpeg")
    event = RecordedEvent(
        index=4,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(110, 210),
        end_xy=(310, 210),
        monitor_offset=(100, 200),
        end_monitor_offset=(100, 200),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
    )
    start_detections = [
        _detection_from_bbox((8, 8, 60, 20), YOLO_CLASS_TEXT, text="報告.pdf"),
        _detection_from_bbox((8, 30, 60, 20), YOLO_CLASS_TEXT, text="內嵌標籤"),
    ]
    end_detections = [
        _detection_from_bbox((8, 8, 60, 20), YOLO_CLASS_TEXT, text="報告.pdf"),
        _detection_from_bbox((200, 8, 80, 20), YOLO_CLASS_TEXT, text="文件"),
    ]
    fake_imread, fake_build = _parallel_safe_drag_fakes(start_detections, end_detections)

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        side_effect=fake_imread,
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_build,
    ):
        vision = await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    destination = vision["destination"]
    assert "text='文件'" in destination["candidate_text"]





@pytest.mark.asyncio
async def test_drag_destination_lists_nearest_candidates_at_drop(tmp_path) -> None:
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
        _detection_from_bbox((8, 560, 61, 18), YOLO_CLASS_TEXT, text="Inkscape"),
    ]
    end_detections = [
        _detection_from_bbox(
            (159, 609, 51, 49),
            YOLO_CLASS_ELEMENT,
            text="\ue007",
            icons=[{"chinese_id": "Chrome"}],
        ),
        _detection_from_bbox((157, 681, 55, 13), YOLO_CLASS_TEXT, text="Chrome"),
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
    assert "Chrome" in destination["candidate_text"]


@pytest.mark.asyncio
async def test_drag_destination_uses_nearest_when_drop_not_inside_text(tmp_path) -> None:
    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"x")
    end_shot.write_bytes(b"x")
    event = RecordedEvent(
        index=6,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(43, 638),
        end_xy=(2100, 638),
        monitor_offset=(0, 0),
        end_monitor_offset=(1920, 0),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
    )
    start_detections = [
        _detection_from_bbox((12, 607, 51, 50), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Chrome"}]),
        _detection_from_bbox((16, 659, 33, 16), YOLO_CLASS_TEXT, text="帳多"),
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
    assert "振銓" in destination["candidate_text"]
    assert "text='Desktop'" in destination["candidate_text"]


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
