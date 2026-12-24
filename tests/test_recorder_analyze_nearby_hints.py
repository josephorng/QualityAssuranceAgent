"""Recorder analyze tests: nearby hint labels, icon hints, and cached click analysis."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.recorder.analyze import (
    analyze_event_to_cache,
)
from src.recorder.models import RecordedEvent
from src.recorder.orchestrator import (
    _write_final_after_from_source,
)
from src.recorder.vision_context import (
    append_drag_nearby_context_comments,
    append_nearby_context_comment,
    collect_nearby_hint_labels,
    format_nearby_context_comment,
)
from recorder_analyze_support import (
    _ASSET_GRID_ROW_ICON,
    _ASSET_GRID_ROW_TEXT,
    _VISION_WITH_NEARBY,
    _assert_prefilter_unique_primary,
    _asset_grid_checkboxes,
    _asset_grid_repeated_company_texts,
    _grid_text,
    _icon_candidate,
    _input_candidate,
    _scrollbar_candidate,
    _text_candidate,
)


def test_collect_nearby_hint_labels_skips_primary_and_instruction_duplicates() -> None:
    labels = collect_nearby_hint_labels(
        _VISION_WITH_NEARBY,
        instruction="點擊「Chrome」圖示",
    )
    assert "「OneNote」文字" in labels
    assert "「Chrome」圖示" not in labels


def test_write_final_after_keeps_existing_on_multi_monitor(tmp_path: Path) -> None:
    """Do not replace all-screens final_after with a single-monitor restore shot."""
    run_dir = tmp_path / "rec"
    shots = run_dir / "screenshots"
    shots.mkdir(parents=True)
    existing = shots / "final_after.jpeg"
    existing.write_bytes(b"all-screens")
    restore = shots / "event_restore.jpeg"
    restore.write_bytes(b"single-monitor")
    (run_dir / "session.json").write_text("{}", encoding="utf-8")

    class _FakeSct:
        monitors = [{}, {}, {}]  # virtual + 2 physical

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    with patch("mss.mss", return_value=_FakeSct()):
        assert _write_final_after_from_source(run_dir, str(restore)) is True

    assert existing.read_bytes() == b"all-screens"
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert session["final_after_screenshot"] == "screenshots/final_after.jpeg"


def test_write_final_after_copies_when_single_monitor(tmp_path: Path) -> None:
    run_dir = tmp_path / "rec"
    shots = run_dir / "screenshots"
    shots.mkdir(parents=True)
    existing = shots / "final_after.jpeg"
    existing.write_bytes(b"old")
    restore = shots / "event_restore.jpeg"
    restore.write_bytes(b"from-restore")
    (run_dir / "session.json").write_text("{}", encoding="utf-8")

    class _FakeSct:
        monitors = [{}, {}]  # virtual + 1 physical

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    with patch("mss.mss", return_value=_FakeSct()):
        assert _write_final_after_from_source(run_dir, str(restore)) is True

    assert existing.read_bytes() == b"from-restore"


def test_collect_nearby_hint_labels_prefers_text_over_icons() -> None:
    """On a side that has both, unique text beats a closer icon."""
    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [100, 100, 20, 20],
                "center": [110, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
            # Closer on the right than OneNote, but decorative icons lose to text.
            {
                "bbox": [140, 100, 20, 20],
                "center": [150, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "頭像、使用者頭像"}],
            },
            {
                "bbox": [180, 100, 40, 16],
                "center": [200, 108],
                "class_name": "text",
                "text": "OneNote",
            },
            {
                "bbox": [40, 140, 40, 16],
                "center": [60, 148],
                "class_name": "text",
                "text": "Slack",
            },
        ],
    }
    labels = collect_nearby_hint_labels(vision, instruction="點擊「Chrome」圖示")
    assert "「OneNote」文字" in labels
    assert "「Slack」文字" in labels
    # Directed sides prefer text; decorative icons may still fill spare slots later.
    assert labels.index("「OneNote」文字") < labels.index("「頭像、使用者頭像」圖示")


def test_collect_nearby_hints_prefers_closest_directed_texts() -> None:
    """Closest unique multi-char text on each directed side, including diagonals."""
    from src.common.nearby_side import NearbyHint, Side
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "candidates": [
            _icon_candidate([200, 96, 16, 16], "網格檢視"),
            _text_candidate([120, 96, 40, 16], "Copilot"),  # left → 右邊
            _text_candidate([270, 96, 30, 16], "視窗"),  # right → 左邊
            _text_candidate([200, 130, 16, 16], "筆記"),  # below → 上面
            _text_candidate([140, 140, 40, 16], "對角"),  # lower-left → 右上方
            # Farther on the left than Copilot — must not replace it.
            _text_candidate([40, 96, 40, 16], "遠左"),
        ],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「網格檢視」圖示")
    assert NearbyHint("「Copilot」文字", Side.RIGHT) in hints
    assert NearbyHint("「視窗」文字", Side.LEFT) in hints
    assert NearbyHint("「筆記」文字", Side.ABOVE) in hints
    assert NearbyHint("「對角」文字", Side.UPPER_RIGHT) in hints
    # Farther left text must not replace Copilot; it may appear only as spare.
    assert sum(1 for h in hints if h.label == "「遠左」文字") <= 1


def test_collect_nearby_hints_minimal_set_plus_spare_text() -> None:
    """Directed sides always get another unique text spare when one remains."""
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "candidates": [
            _icon_candidate([200, 96, 16, 16], "網格檢視"),
            _text_candidate([120, 96, 40, 16], "Copilot"),
            _text_candidate([270, 96, 30, 16], "視窗"),
            _text_candidate([200, 130, 16, 16], "筆記"),
        ],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「網格檢視」圖示")
    text_hints = [h for h in hints if h.label.endswith("文字")]
    assert len(text_hints) >= 2


def test_collect_nearby_hints_empty_sides_grow_spare_then_icons() -> None:
    """Empty directed sides raise spare budget; icons fill when no unused text."""
    from src.recorder.vision_context import collect_nearby_hints

    # Primary at center. Four cardinal texts fill four sides; four diagonals empty
    # → spare budget 1+4=5. Only one unused text remains, so four icon spares.
    vision = {
        "used_vision": True,
        "candidates": [
            _text_candidate([200, 100, 20, 16], "搜尋"),
            _text_candidate([80, 100, 40, 16], "晴時多雲"),  # left
            _text_candidate([320, 100, 60, 16], "2026/10/14"),  # right
            _text_candidate([200, 60, 50, 14], "上午十點"),  # above
            _text_candidate([200, 140, 40, 14], "日期列"),  # below
            _text_candidate([40, 100, 30, 16], "備用字"),  # farther left → spare text
            _icon_candidate([250, 100, 16, 16], "Edge"),
            _icon_candidate([160, 100, 16, 16], "Windows"),
            _icon_candidate([280, 100, 16, 16], "Chrome"),
            _icon_candidate([140, 100, 16, 16], "Copilot"),
            _icon_candidate([300, 80, 16, 16], "Outlook"),
        ],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「搜尋」文字")
    text_labels = [h.label for h in hints if h.label.endswith("文字")]
    icon_labels = [h.label for h in hints if h.label.endswith("圖示")]
    assert "「備用字」文字" in text_labels
    assert len(icon_labels) >= 4
    # Four directed texts + one spare text + four spare icons (empty diagonals).
    assert len(hints) >= 9


def test_collect_nearby_hints_adds_icon_when_text_cannot_locate() -> None:
    """Known icons fill directed sides when no unique multi-char text is available."""
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "candidates": [
            _icon_candidate([200, 96, 16, 16], "網格檢視"),
            _icon_candidate([240, 96, 16, 16], "側邊欄"),
            _icon_candidate([160, 96, 16, 16], "Copilot"),
            # Repeated texts cannot be landmarks (freq > 1).
            _text_candidate([200, 130, 16, 16], "標籤"),
            _text_candidate([0, 0, 40, 16], "標籤"),
        ],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「網格檢視」圖示")
    assert any(h.label.endswith("圖示") for h in hints)
    assert all(not h.label.endswith("文字") for h in hints)


def test_collect_nearby_hints_skips_unknown_icon() -> None:
    """Unknown icons are never auto-picked as landmarks."""
    from cua_mcp.icon_map import unknown_icon_record
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "candidates": [
            _icon_candidate([200, 96, 16, 16], "網格檢視"),
            {
                "bbox": [240, 96, 16, 16],
                "center": [248, 104],
                "class_name": "element",
                "text": "",
                "icons": [unknown_icon_record()],
            },
            _text_candidate([120, 96, 40, 16], "Copilot"),
            _text_candidate([270, 96, 30, 16], "視窗"),
        ],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「網格檢視」圖示")
    assert all("未知" not in h.label for h in hints)


def test_collect_nearby_hints_same_box_text_icon_swap() -> None:
    """「此」文字 primary still gets directed nearby landmarks for replay."""
    from src.recorder.vision_context import collect_nearby_hints

    text_primary = _text_candidate([251, 19, 22, 22], "此")
    grid_icon = _icon_candidate([251, 19, 22, 22], "網格檢視")
    apps = _text_candidate([205, 65, 113, 15], "應用程式及其他")
    auto = _text_candidate([368, 84, 34, 18], "自動")
    vision = {
        "used_vision": True,
        "candidates": [text_primary, grid_icon, apps, auto],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「此」文字")
    labels = {h.label for h in hints}
    assert "「應用程式及其他」文字" in labels
    assert "「自動」文字" in labels


def test_collect_nearby_hints_includes_closest_icon_on_its_side() -> None:
    """Closest unique icon on a side is kept alongside closest texts on others."""
    from src.common.nearby_side import NearbyHint, Side
    from src.recorder.vision_context import collect_nearby_hints

    text_primary = _text_candidate([251, 19, 22, 22], "此")
    grid_icon = _icon_candidate([251, 19, 22, 22], "網格檢視")
    sidebar = _icon_candidate([293, 21, 22, 19], "側邊欄")
    apps = _text_candidate([205, 65, 113, 15], "應用程式及其他")
    chat = _text_candidate([56, 81, 55, 16], "新聊天")
    vision = {
        "used_vision": True,
        "candidates": [text_primary, grid_icon, sidebar, apps, chat],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「此」文字")
    assert NearbyHint("「側邊欄」圖示", Side.LEFT) in hints or any(
        h.label == "「側邊欄」圖示" for h in hints
    )
    assert any(h.label == "「應用程式及其他」文字" for h in hints)
    assert any(h.label == "「新聊天」文字" for h in hints)


def test_collect_nearby_hints_grows_until_unique_among_multiple_inputs() -> None:
    """Excel-style: multiple 輸入欄; grow landmarks until prefilter keeps name box."""
    from src.recorder.vision_context import collect_nearby_hints

    # Name box (primary) at formula-bar row; title-bar search/upgrade are peers.
    name_box = _input_candidate([100, 200, 80, 24])
    search = _input_candidate([300, 20, 120, 30])
    upgrade = _input_candidate([500, 20, 80, 30])
    # Discriminators that only the name box satisfies (right of A1, below 字型).
    a1 = _text_candidate([50, 200, 20, 14], "A1")
    font = _text_candidate([100, 160, 30, 14], "字型")
    # Shared landmark both title-bar inputs can claim (above 國旗 under search).
    flag = _icon_candidate([340, 100, 20, 20], "國旗")
    vision = {
        "used_vision": True,
        "local_cursor": [140, 212],
        "candidates": [name_box, search, upgrade, a1, font, flag],
    }
    hints = collect_nearby_hints(vision, instruction="將滑鼠移到輸入欄")
    assert hints
    labels = {h.label for h in hints}
    assert "「A1」文字" in labels
    assert "「字型」文字" in labels
    _assert_prefilter_unique_primary(
        vision, hints, instruction="將滑鼠移到輸入欄"
    )


def test_collect_nearby_hints_skips_grow_for_uia_efp_primary() -> None:
    """``uia_efp`` hubs use seed-only nearby (replay verifies via EFP Name/Value)."""
    import time

    from src.recorder.vision_context import collect_nearby_hints

    primary = {
        **_text_candidate([100, 100, 40, 16], "N14"),
        "source": "uia_efp",
        "control_type": "data_item",
    }
    # Many lookalike peers that would otherwise force a long uniqueness walk.
    peers = [
        _text_candidate([100 + (i % 20) * 40, 100 + (i // 20) * 22, 30, 16], f"N{i}")
        for i in range(80)
    ]
    landmarks = [
        _text_candidate([20, 100, 20, 14], "14"),
        _text_candidate([100, 40, 30, 14], "設定"),
    ]
    vision = {
        "used_vision": True,
        "local_cursor": [120, 108],
        "vision_path": "uia",
        "candidates": [primary, *peers, *landmarks],
    }
    started = time.perf_counter()
    hints = collect_nearby_hints(vision, instruction="點擊「N14」資料項目")
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0
    assert hints  # seed directed landmarks still present


def test_grow_locating_hints_respects_trial_budget() -> None:
    """Ambiguous peer sets finish under a tight bound via the trial cap."""
    import time

    from src.recorder.vision_context import (
        _MAX_UNIQUENESS_GROW_TRIALS,
        _grow_locating_hints_for_prefilter_uniqueness,
        _candidates_to_detections,
        _dict_to_detection,
        _eligible_locate_landmarks,
        _ambiguous_primary_peers,
    )
    from src.common.nearby_side import NearbyHint

    primary = _text_candidate([500, 500, 20, 16], "X")
    peers = [
        _text_candidate([20 + (i % 25) * 30, 20 + (i // 25) * 20, 18, 14], "X")
        for i in range(200)
    ]
    # Unique-looking labels that never fully isolate the primary among 200 peers.
    decoys = [
        _text_candidate([10 + i * 8, 700, 16, 12], f"L{i}")
        for i in range(60)
    ]
    candidates = [primary, *peers, *decoys]
    primary_det = _dict_to_detection(primary)
    assert primary_det is not None
    detections = _candidates_to_detections(candidates)
    primary_bound = next(
        det for det in detections if det.text == primary_det.text and det.bbox == primary_det.bbox
    )
    amb_peers = _ambiguous_primary_peers(primary_bound, detections)
    assert len(amb_peers) >= 50
    pool = _eligible_locate_landmarks(
        candidates,
        instruction="點擊「X」文字",
        primary=primary_bound,
        primary_bbox=tuple(primary["bbox"]),
        click_xy=(510, 508),
        reserved_labels=set(),
    )
    started = time.perf_counter()
    result = _grow_locating_hints_for_prefilter_uniqueness(
        primary=primary_bound,
        peers=amb_peers,
        detections=detections,
        prefix_hints=[],
        seed=[NearbyHint(label="「L0」文字", side=None)],
        pool=pool,
        max_trials=_MAX_UNIQUENESS_GROW_TRIALS,
    )
    elapsed = time.perf_counter() - started
    assert isinstance(result, list)
    assert elapsed < 2.0


def test_collect_nearby_hints_grows_until_unique_among_duplicate_text() -> None:
    """Two identical 「確定」文字; directed landmarks isolate the clicked one."""
    from src.recorder.vision_context import collect_nearby_hints

    primary = _text_candidate([100, 100, 40, 16], "確定")
    peer = _text_candidate([400, 100, 40, 16], "確定")
    cancel = _text_candidate([160, 100, 40, 16], "取消")  # right of primary
    title = _text_candidate([100, 60, 40, 16], "標題")  # above primary
    vision = {
        "used_vision": True,
        "local_cursor": [120, 108],
        "candidates": [primary, peer, cancel, title],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「確定」文字")
    assert hints
    _assert_prefilter_unique_primary(
        vision, hints, instruction="點擊「確定」文字"
    )


def test_collect_nearby_hints_grows_until_unique_among_duplicate_icons() -> None:
    """Two identical V-arrows; unique neighbor texts isolate the clicked icon."""
    from src.recorder.vision_context import collect_nearby_hints

    primary = _icon_candidate([200, 200, 14, 14], "向下V箭頭")
    peer = _icon_candidate([400, 200, 14, 14], "向下V箭頭")
    left = _text_candidate([140, 200, 40, 16], "開始")
    below = _text_candidate([200, 240, 40, 16], "結束")
    vision = {
        "used_vision": True,
        "local_cursor": [207, 207],
        "candidates": [primary, peer, left, below],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「向下V箭頭」圖示")
    assert hints
    _assert_prefilter_unique_primary(
        vision, hints, instruction="點擊「向下V箭頭」圖示"
    )


def test_collect_nearby_hints_grows_until_unique_among_multiple_scrollbars() -> None:
    """Two scrollbars; adjacent content landmark isolates the primary."""
    from src.recorder.vision_context import collect_nearby_hints

    primary = _scrollbar_candidate([380, 100, 16, 200])
    peer = _scrollbar_candidate([780, 100, 16, 200])
    content = _text_candidate([300, 180, 40, 16], "登入")
    other = _text_candidate([700, 180, 40, 16], "設定")
    vision = {
        "used_vision": True,
        "local_cursor": [388, 200],
        "candidates": [primary, peer, content, other],
    }
    hints = collect_nearby_hints(vision, instruction="將滑鼠移到滾動條")
    assert hints
    assert any(h.label == "「登入」文字" for h in hints)
    _assert_prefilter_unique_primary(
        vision, hints, instruction="將滑鼠移到滾動條"
    )


def test_collect_nearby_hints_unique_text_skips_uniqueness_grow() -> None:
    """Already-unique text has no peers; seed closest-per-side hints are unchanged."""
    from src.recorder.vision_context import (
        _ambiguous_primary_peers,
        _candidates_to_detections,
        collect_nearby_hints,
    )

    primary = _text_candidate([200, 96, 40, 16], "唯一")
    left = _text_candidate([120, 96, 40, 16], "左側")
    right = _text_candidate([280, 96, 40, 16], "右側")
    vision = {
        "used_vision": True,
        "candidates": [primary, left, right],
    }
    detections = _candidates_to_detections(vision["candidates"])
    assert _ambiguous_primary_peers(detections[0], detections) == []
    hints = collect_nearby_hints(vision, instruction="點擊「唯一」文字")
    labels = {h.label for h in hints}
    assert "「左側」文字" in labels
    assert "「右側」文字" in labels


def test_collect_nearby_hints_unprovable_keeps_best_effort() -> None:
    """When peers cannot be separated, still emit non-empty best-effort landmarks."""
    from src.recorder.vision_context import (
        _hints_uniquely_prefilter_primary,
        _ambiguous_primary_peers,
        _candidates_to_detections,
        collect_nearby_hints,
    )

    # Two inputs sharing the only landmark geometry equally (both above 標籤).
    primary = _input_candidate([100, 40, 80, 24])
    peer = _input_candidate([220, 40, 80, 24])
    tag = _text_candidate([150, 100, 40, 16], "標籤")
    vision = {
        "used_vision": True,
        "local_cursor": [140, 52],
        "candidates": [primary, peer, tag],
    }
    hints = collect_nearby_hints(vision, instruction="將滑鼠移到輸入欄")
    assert hints
    detections = _candidates_to_detections(vision["candidates"])
    peers = _ambiguous_primary_peers(detections[0], detections)
    assert peers
    # May still be tied; must not blank out landmarks.
    _ = _hints_uniquely_prefilter_primary(detections[0], peers, detections, hints)


def test_collect_nearby_hint_labels_skips_single_char_text() -> None:
    """Single-character text (often an icon miss) does not count as a text landmark."""
    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [100, 100, 20, 20],
                "center": [110, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "展開節點"}],
            },
            {
                "bbox": [130, 100, 12, 16],
                "center": [136, 108],
                "class_name": "text",
                "text": "中",
            },
            {
                "bbox": [160, 100, 20, 20],
                "center": [170, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "資料夾"}],
            },
            {
                "bbox": [40, 100, 40, 16],
                "center": [60, 108],
                "class_name": "text",
                "text": "報表",
            },
            {
                "bbox": [40, 140, 40, 16],
                "center": [60, 148],
                "class_name": "text",
                "text": "設定",
            },
        ],
    }
    labels = collect_nearby_hint_labels(vision, instruction="點擊「展開節點」圖示")
    assert "「中」文字" not in labels
    assert "「報表」文字" in labels


def test_collect_nearby_hint_labels_skips_unknown_class() -> None:
    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [100, 100, 20, 20],
                "center": [110, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
            {
                "bbox": [130, 100, 12, 16],
                "center": [136, 108],
                "class_name": "unknown",
                "text": "v",
            },
            {
                "bbox": [40, 100, 40, 16],
                "center": [60, 108],
                "class_name": "text",
                "text": "OneNote",
            },
            # Far below so side-only uniqueness still leaves only Chrome for OneNote/right.
            {
                "bbox": [100, 300, 20, 20],
                "center": [110, 310],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Docker"}],
            },
        ],
    }
    labels = collect_nearby_hint_labels(vision, instruction="點擊「Chrome」圖示")
    assert "「v」未知" not in labels
    assert labels  # some safe landmark still locates Chrome


def test_list_prioritized_nearby_hints_returns_all_ranked() -> None:
    """Uncapped ranking keeps every eligible neighbor after the primary."""
    from src.recorder.vision_context import list_prioritized_nearby_hints

    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [100, 100, 20, 20],
                "center": [110, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
            {
                "bbox": [140, 100, 20, 20],
                "center": [150, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Docker"}],
            },
            {
                "bbox": [40, 100, 40, 16],
                "center": [60, 108],
                "class_name": "text",
                "text": "OneNote",
            },
            {
                "bbox": [180, 100, 20, 20],
                "center": [190, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Edge"}],
            },
            {
                "bbox": [40, 140, 40, 16],
                "center": [60, 148],
                "class_name": "text",
                "text": "Slack",
            },
            {
                "bbox": [40, 180, 40, 16],
                "center": [60, 188],
                "class_name": "text",
                "text": "Teams",
            },
        ],
    }
    labels = [
        hint.label
        for hint in list_prioritized_nearby_hints(
            vision, instruction="點擊「Chrome」圖示"
        )
    ]
    assert labels[:3] == ["「OneNote」文字", "「Slack」文字", "「Teams」文字"]
    assert "「Docker」圖示" in labels
    assert "「Edge」圖示" in labels


def test_format_nearby_context_comment() -> None:
    assert format_nearby_context_comment(["「OneNote」文字", "「Docker」圖示"]) == (
        "（附近有「OneNote」文字、「Docker」圖示）"
    )
    assert format_nearby_context_comment([]) is None


def test_append_nearby_context_comment() -> None:
    result = append_nearby_context_comment("點擊「Chrome」圖示", _VISION_WITH_NEARBY)
    assert result.startswith("點擊「Chrome」圖示（")
    assert "「OneNote」文字" in result


def test_append_nearby_context_comment_directed_from_geometry() -> None:
    from src.common.nearby_side import NearbyHint, Side
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [40, 40, 20, 20],
                "center": [50, 50],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "矩形框線"}],
            },
            {
                "bbox": [90, 40, 40, 20],
                "center": [110, 50],
                "class_name": "text",
                "text": "顯示已授權電腦",
            },
            {
                "bbox": [200, 200, 20, 20],
                "center": [210, 210],
                "class_name": "text",
                "text": "其他",
            },
        ],
    }
    hints = collect_nearby_hints(vision, instruction="點擊「矩形框線」圖示")
    assert NearbyHint("「顯示已授權電腦」文字", Side.LEFT) in hints
    result = append_nearby_context_comment("點擊「矩形框線」圖示", vision)
    assert "顯示已授權電腦" in result


def test_list_nearby_landmark_options_returns_all_neighbors() -> None:
    from src.recorder.vision_context import list_nearby_landmark_options

    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [40, 40, 20, 20],
                "center": [50, 50],
                "class_name": "text",
                "text": "搜尋",
            },
            {
                "bbox": [90, 40, 40, 20],
                "center": [110, 50],
                "class_name": "text",
                "text": "已選取 2 個項目",
            },
            {
                "bbox": [10, 80, 30, 20],
                "center": [25, 90],
                "class_name": "text",
                "text": "45 個項目",
            },
            {
                "bbox": [200, 40, 20, 20],
                "center": [210, 50],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
            {
                "bbox": [300, 40, 10, 10],
                "center": [305, 45],
                "class_name": "unknown",
                "text": None,
            },
        ],
    }
    options = list_nearby_landmark_options(
        vision, instruction="將滑鼠移到「搜尋」文字"
    )
    labels = [item["label"] for item in options]
    # Ordered by distance to primary center when local_cursor is absent.
    # Unknown-class neighbors are not offered as landmarks.
    assert labels == [
        "「45 個項目」文字",
        "「已選取 2 個項目」文字",
        "「Chrome」圖示",
    ]
    assert len(options) == 3
    assert options[1]["side"] == "left"
    assert "（左邊）" in options[1]["display"]


def test_list_nearby_landmark_options_limits_to_ten_closest_per_side() -> None:
    from src.recorder.vision_context import (
        _MAX_NEARBY_LANDMARK_OPTIONS_PER_SIDE,
        list_nearby_landmark_options,
    )

    primary = {
        "bbox": [100, 100, 20, 20],
        "center": [110, 110],
        "class_name": "text",
        "text": "目標",
    }
    # 15 neighbors to the right of primary → schema side "left" (landmark is left of click).
    right_of_primary = [
        {
            "bbox": [200 + i * 40, 100, 30, 14],
            "center": [215 + i * 40, 107],
            "class_name": "text",
            "text": f"右鄰{i}",
        }
        for i in range(15)
    ]
    # 3 neighbors to the left of primary → schema side "right".
    left_of_primary = [
        {
            "bbox": [10 + i * 25, 103, 20, 14],
            "center": [20 + i * 25, 110],
            "class_name": "text",
            "text": f"左鄰{i}",
        }
        for i in range(3)
    ]
    vision = {
        "used_vision": True,
        "local_cursor": [110, 110],
        # Farthest right neighbors first so distance ranking (not list order) decides.
        "candidates": [primary, *reversed(right_of_primary), *left_of_primary],
    }
    options = list_nearby_landmark_options(
        vision, instruction="將滑鼠移到「目標」文字"
    )
    by_side: dict[str | None, list[str]] = {}
    for item in options:
        by_side.setdefault(item["side"], []).append(item["label"])

    assert _MAX_NEARBY_LANDMARK_OPTIONS_PER_SIDE == 10
    assert len(by_side["left"]) == 10
    assert by_side["left"] == [f"「右鄰{i}」文字" for i in range(10)]
    assert len(by_side["right"]) == 3
    # Closest to click first (左鄰2 is nearest the primary).
    assert by_side["right"] == [f"「左鄰{i}」文字" for i in (2, 1, 0)]
    assert len(options) == 13


def test_list_nearby_landmark_options_includes_input_and_scrollbar() -> None:
    from src.recorder.vision_context import list_nearby_landmark_options

    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [40, 40, 20, 20],
                "center": [50, 50],
                "class_name": "text",
                "text": "搜尋",
            },
            {
                "bbox": [80, 40, 200, 30],
                "center": [180, 55],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [300, 0, 16, 200],
                "center": [308, 100],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [90, 90, 40, 14],
                "center": [110, 97],
                "class_name": "text",
                "text": "標題",
            },
        ],
    }
    options = list_nearby_landmark_options(
        vision, instruction="將滑鼠移到「搜尋」文字"
    )
    labels = [item["label"] for item in options]
    assert "輸入欄" in labels
    assert "滾動條" in labels
    assert "「標題」文字" in labels


def test_collect_nearby_hints_force_includes_containing_input() -> None:
    from src.common.nearby_side import NearbyHint, Side
    from src.recorder.vision_context import (
        collect_nearby_hints,
        list_nearby_landmark_options,
    )

    vision = {
        "used_vision": True,
        "local_cursor": [100, 50],
        "candidates": [
            {
                "bbox": [90, 45, 30, 14],
                "center": [105, 52],
                "class_name": "text",
                "text": "搜尋",
            },
            {
                "bbox": [40, 30, 200, 50],
                "center": [140, 55],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [300, 0, 40, 14],
                "center": [320, 7],
                "class_name": "text",
                "text": "標題",
            },
            {
                "bbox": [300, 40, 40, 14],
                "center": [320, 47],
                "class_name": "text",
                "text": "副標",
            },
        ],
    }
    hints = collect_nearby_hints(vision, instruction="將滑鼠移到「搜尋」文字")
    assert hints[0] == NearbyHint("輸入欄", Side.INSIDE)
    # Cardinal right (副標) beats upper-right diagonal (標題) within Tier 0.
    assert [h.label for h in hints[1:]] == ["「副標」文字", "「標題」文字"]

    options = list_nearby_landmark_options(
        vision, instruction="將滑鼠移到「搜尋」文字"
    )
    by_label = {item["label"]: item for item in options}
    assert by_label["輸入欄"]["side"] == "inside"
    assert "（裡面）" in by_label["輸入欄"]["display"]


def test_collect_nearby_hints_force_includes_containing_scrollbar() -> None:
    from src.common.nearby_side import NearbyHint, Side
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "local_cursor": [308, 80],
        "candidates": [
            {
                "bbox": [300, 70, 16, 20],
                "center": [308, 80],
                "class_name": "text",
                "text": "握柄",
            },
            {
                "bbox": [300, 0, 16, 200],
                "center": [308, 100],
                "class_name": "scrollbar",
                "text": None,
            },
            {
                "bbox": [40, 40, 40, 14],
                "center": [60, 47],
                "class_name": "text",
                "text": "旁標",
            },
        ],
    }
    hints = collect_nearby_hints(vision, instruction="將滑鼠移到「握柄」文字")
    assert hints[0] == NearbyHint("滾動條", Side.INSIDE)


def test_collect_nearby_hints_skips_container_when_it_is_primary() -> None:
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "local_cursor": [140, 55],
        "candidates": [
            {
                "bbox": [40, 30, 200, 50],
                "center": [140, 55],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [40, 100, 40, 14],
                "center": [60, 107],
                "class_name": "text",
                "text": "旁標",
            },
        ],
    }
    hints = collect_nearby_hints(vision, instruction="將滑鼠移到輸入欄")
    assert all(h.label != "輸入欄" for h in hints)


def test_collect_nearby_hints_prefers_unique_label_over_repeated() -> None:
    """A label repeated across grid rows is skipped; unique text locates instead."""
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "local_cursor": [276, 121],
        "candidates": [
            *_asset_grid_checkboxes(),
            _ASSET_GRID_ROW_TEXT,
            _grid_text(263, 80, 72, 13, "資產設備清單"),
            _grid_text(349, 99, 49, 13, "資產名稱"),
            *_asset_grid_repeated_company_texts(),
        ],
    }
    labels = [
        hint.label
        for hint in collect_nearby_hints(
            vision, instruction="將滑鼠移到「方框、矩形框線」圖示"
        )
    ]
    assert "「資產名稱」文字" in labels or "「test1」文字" in labels
    assert "「新竹公司」文字" not in labels


def test_collect_nearby_hints_uses_icon_when_only_repeated_text() -> None:
    """When every text label repeats, a known icon may locate the click."""
    from src.recorder.vision_context import collect_nearby_hints

    vision = {
        "used_vision": True,
        "local_cursor": [276, 121],
        "candidates": [
            *_asset_grid_checkboxes(),
            _ASSET_GRID_ROW_ICON,
            *_asset_grid_repeated_company_texts(),
        ],
    }
    labels = [
        hint.label
        for hint in collect_nearby_hints(
            vision, instruction="將滑鼠移到「方框、矩形框線」圖示"
        )
    ]
    assert "「Python 終端機」圖示" in labels
    assert "「新竹公司」文字" not in labels


def test_collect_nearby_hints_set_cover_disambiguates_2x2_v_arrows() -> None:
    """Containing input plus closest unique texts frame one of four V-arrows."""
    from src.common.nearby_side import NearbyHint, Side
    from src.recorder.vision_context import collect_nearby_hints

    def _v_arrow(cx: int, cy: int, *, w: int = 11, h: int = 10) -> dict:
        return {
            "bbox": [cx - w // 2, cy - h // 2, w, h],
            "center": [cx, cy],
            "class_name": "element",
            "text": "",
            "icons": [{"chinese_id": "向下V箭頭"}],
            "spatial_region_rank": 0,
        }

    vision = {
        "used_vision": True,
        "local_cursor": [820, 397],
        "candidates": [
            _v_arrow(818, 396),
            {
                "bbox": [731, 384, 98, 22],
                "center": [780, 395],
                "class_name": "input",
                "text": None,
                "spatial_region_rank": 0,
            },
            _v_arrow(818, 430, w=14, h=13),
            {
                "bbox": [849, 387, 320, 19],
                "center": [1009, 396],
                "class_name": "input",
                "text": None,
                "spatial_region_rank": 0,
            },
            {
                "bbox": [736, 390, 47, 13],
                "center": [759, 396],
                "class_name": "text",
                "text": "資產名稱",
                "spatial_region_rank": 0,
            },
            {
                "bbox": [736, 426, 36, 12],
                "center": [754, 432],
                "class_name": "text",
                "text": "IP位址",
                "spatial_region_rank": 0,
            },
            _v_arrow(1160, 396, w=15, h=16),
            _v_arrow(1160, 433, w=9, h=6),
            {
                "bbox": [1054, 505, 25, 12],
                "center": [1066, 511],
                "class_name": "text",
                "text": "確定",
                "spatial_region_rank": 0,
            },
            {
                "bbox": [400, 858, 6, 8],
                "center": [403, 862],
                "class_name": "element",
                "icons": [{"chinese_id": "向左滾動箭頭"}],
                "spatial_region_rank": 0,
            },
        ],
    }
    hints = collect_nearby_hints(
        vision, instruction="將滑鼠移到「向下V箭頭」圖示"
    )
    assert NearbyHint("輸入欄", Side.INSIDE) in hints
    labels = {hint.label for hint in hints}
    assert "「資產名稱」文字" in labels
    assert "「確定」文字" in labels or "「IP位址」文字" in labels


def test_append_drag_nearby_context_comments() -> None:
    vision = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [100, 100, 20, 20],
                "center": [110, 110],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
            {
                "bbox": [40, 100, 40, 16],
                "center": [60, 108],
                "class_name": "text",
                "text": "OneNote",
            },
        ],
    }
    destination = {
        "used_vision": True,
        "candidates": [
            {
                "bbox": [200, 200, 40, 16],
                "center": [220, 208],
                "class_name": "text",
                "text": "Desktop",
            },
            {
                "bbox": [280, 200, 20, 20],
                "center": [290, 210],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Recycle Bin"}],
            },
        ],
    }
    instruction = "從「Chrome」圖示拖到「Desktop」文字下方49個像素的位置"
    result = append_drag_nearby_context_comments(instruction, vision, destination)
    assert "起點" in result and "OneNote" in result
    assert "終點" in result and "Recycle Bin" in result


@pytest.mark.asyncio
async def test_analyze_event_to_cache_key_press_is_deterministic(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="key_press",
        key="enter",
        screenshot_path="",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
        )

    assert result is not None
    assert result["instruction"] == "按下 Enter 鍵"
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_text_input_is_deterministic(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=7,
        timestamp_utc="t",
        kind="text_input",
        text="打電話的時候",
        screenshot_path="",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(event, run_dir=tmp_path)

    assert result == {"instruction": "輸入「打電話的時候」"}
    llm_mock.assert_not_called()


def test_typed_text_from_instruction_round_trips() -> None:
    from src.recorder.analyze import instruction_for_text_input, typed_text_from_instruction

    instruction = instruction_for_text_input("hello」world")
    assert instruction == "輸入「hello」world」"
    assert typed_text_from_instruction(instruction) == "hello」world"
    assert typed_text_from_instruction("點擊「搜尋」按鈕") is None
    assert typed_text_from_instruction("輸入「」") is None


@pytest.mark.asyncio
async def test_analyze_event_to_cache_window_change_is_deterministic(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(400, 120),
        button="left",
        screenshot_path="",
        window_change={"action": "minimize", "title": "Google Chrome", "confidence": "high"},
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
        )

    assert result == {"instruction": "最小化「Google Chrome」視窗"}
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_ignores_agent_hub_minimize(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(579, 1062),
        button="left",
        screenshot_path="",
        window_change={
            "action": "minimize",
            "title": "電腦使用代理",
            "confidence": "medium",
            "process_name": "python.exe",
        },
    )
    vision = {
        "used_vision": True,
        "candidate_text": "",
        "local_cursor": None,
        "candidates": [
            {
                "text": "搜尋方塊",
                "class_name": "輸入欄",
                "center": [579, 1062],
                "width": 165,
                "height": 32,
            }
        ],
    }

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision=vision,
        )

    assert result is not None
    assert "最小化" not in result["instruction"]
    assert "電腦使用代理" not in result["instruction"]
    assert "搜尋方塊" in result["instruction"]
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_medium_close_is_deterministic(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(640, 70),
        button="left",
        screenshot_path="",
        window_change={
            "action": "close",
            "title": "連線資訊.txt - 記事本",
            "confidence": "medium",
            "from_title_bar_close": True,
        },
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
        )

    assert result == {"instruction": "關閉「連線資訊.txt - 記事本」視窗"}
    llm_mock.assert_not_called()
