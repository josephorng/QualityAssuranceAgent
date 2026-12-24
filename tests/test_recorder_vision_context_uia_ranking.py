"""Vision context tests: recording UIA detections, UIA ranking, and the per-event pipeline."""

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
    _MIN_NEARBY_TEXT_CANDIDATES,
    _detect_recording_mouse_targets,
    _drag_ends_share_monitor,
    _nearest_candidates,
    _usable_uia_landmark_label,
    build_vision_context,
    press_scrollbar_screen_xyxy,
    recording_uia_detections_sufficient,
    recording_uia_findall_hub_label_at_point,
    recording_uia_skip_reason,
    recording_uia_snapshot_ready_at_point,
    select_click_primary_candidate,
)
from package_patch import patch_package_global
from package_patch import patch_package
from recorder_vision_context_support import (
    _parallel_safe_drag_fakes,
    _uia_landmark_texts,
)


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
