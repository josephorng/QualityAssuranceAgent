from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.recorder.analyze import (
    _CLICK_TARGET_SUFFIX_RE,
    after_screenshot_for_outcome,
    analyze_event_to_cache,
    before_screenshot_for_outcome,
    caption_role_from_recorded_event,
    enrich_click_instruction_offset,
    enrich_drag_instruction,
    enrich_drag_instruction_offset,
    enrich_drag_instruction_source,
    infer_expected_outcome,
    instruction_for_caption_button_click,
    instruction_for_click,
    instruction_for_drag,
    instruction_for_key,
    instruction_for_scroll,
    rebuild_pointer_instruction,
    use_char_target_enabled,
    use_expected_outcome_enabled,
)
from src.recorder.models import RecordedEvent
from src.recorder.orchestrator import (
    _elapsed_seconds,
    _llm_max_workers,
    _vision_max_workers,
    _write_final_after_from_source,
    analyze_recording_session,
    prepare_event_vision,
)
from src.recorder.vision_context import (
    append_drag_nearby_context_comments,
    append_nearby_context_comment,
    collect_nearby_hint_labels,
    format_nearby_context_comment,
)

_VISION_WITH_NEARBY = {
    "used_vision": True,
    "local_cursor": (38, 636),
    "candidates": [
        {
            "bbox": [28, 626, 20, 20],
            "center": [38, 636],
            "class_name": "element",
            "text": "",
            "icons": [{"chinese_id": "Chrome"}],
        },
        {
            "bbox": [0, 626, 24, 16],
            "center": [12, 634],
            "class_name": "text",
            "text": "OneNote",
        },
        {
            "bbox": [60, 626, 20, 20],
            "center": [70, 636],
            "class_name": "element",
            "text": "",
            "icons": [{"chinese_id": "Docker"}],
        },
    ],
}


def _icon_candidate(bbox: list[int], icon_id: str) -> dict:
    x, y, w, h = bbox
    return {
        "bbox": bbox,
        "center": [x + w // 2, y + h // 2],
        "class_name": "element",
        "text": "",
        "icons": [{"chinese_id": icon_id}],
    }


def _text_candidate(bbox: list[int], text: str) -> dict:
    x, y, w, h = bbox
    return {
        "bbox": bbox,
        "center": [x + w // 2, y + h // 2],
        "class_name": "text",
        "text": text,
    }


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


def _input_candidate(bbox: list[int]) -> dict:
    x, y, w, h = bbox
    return {
        "bbox": bbox,
        "center": [x + w // 2, y + h // 2],
        "class_name": "input",
        "text": None,
    }


def _scrollbar_candidate(bbox: list[int]) -> dict:
    x, y, w, h = bbox
    return {
        "bbox": bbox,
        "center": [x + w // 2, y + h // 2],
        "class_name": "scrollbar",
        "text": None,
    }


def _assert_prefilter_unique_primary(
    vision: dict,
    hints: list,
    *,
    instruction: str,
) -> None:
    """Replay nearby prefilter must keep only candidates[0] among ambiguous peers."""
    from cua_mcp.select_mouse_target import (
        _detections_same_place,
        _prefilter_anchors_by_nearby,
    )
    from src.recorder.vision_context import (
        _ambiguous_primary_peers,
        _candidates_to_detections,
        _hints_uniquely_prefilter_primary,
        _nearby_matches_for_hints,
    )

    detections = _candidates_to_detections(vision["candidates"])
    primary = detections[0]
    peers = _ambiguous_primary_peers(primary, detections)
    assert peers, f"expected ambiguous peers for {instruction!r}"
    assert _hints_uniquely_prefilter_primary(primary, peers, detections, hints)
    kept = _prefilter_anchors_by_nearby(
        [primary, *peers],
        _nearby_matches_for_hints(detections, hints),
        hints,
    )
    assert len(kept) == 1
    assert _detections_same_place(kept[0], primary)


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



def _asset_grid_checkboxes() -> list[dict]:
    """資產設備 row/header checkboxes from 7_7.log (primary = the test1 row)."""

    def _checkbox(bbox: list[int], center: list[int]) -> dict:
        return {
            "bbox": bbox,
            "center": center,
            "class_name": "element",
            "text": "",
            "icons": [{"chinese_id": "方框、矩形框線"}],
        }

    return [
        _checkbox([268, 114, 16, 15], [276, 121]),  # primary: test1 row
        _checkbox([264, 94, 14, 15], [271, 101]),  # select-all header
        _checkbox([269, 139, 14, 14], [276, 146]),
        _checkbox([269, 160, 14, 15], [276, 167]),
        _checkbox([269, 184, 14, 14], [276, 191]),
        _checkbox([269, 207, 14, 14], [276, 214]),
    ]


_ASSET_GRID_ROW_ICON = {
    "bbox": [296, 115, 17, 13],
    "center": [304, 122],
    "class_name": "element",
    "text": "",
    "icons": [{"chinese_id": "Python 終端機"}],
}
_ASSET_GRID_ROW_TEXT = {
    "bbox": [316, 117, 20, 10],
    "center": [326, 122],
    "class_name": "text",
    "text": "test1",
}


def _grid_text(cx: int, cy: int, w: int, h: int, s: str) -> dict:
    return {
        "bbox": [cx - w // 2, cy - h // 2, w, h],
        "center": [cx, cy],
        "class_name": "text",
        "text": s,
    }


def _asset_grid_repeated_company_texts() -> list[dict]:
    """「新竹公司」repeats down every row and across two columns of the grid."""
    return [
        _grid_text(cx, cy, 48, 14, "新竹公司")
        for cx, cy in (
            (450, 120),
            (580, 120),
            (450, 144),
            (580, 143),
            (450, 166),
            (450, 189),
            (450, 212),
        )
    ]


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


def test_caption_role_from_recorded_event_prefers_stored_debug() -> None:
    event = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(2351, 289),
        button="left",
        screenshot_path="",
        window_snapshot_debug={"caption_button_role": "關閉視窗"},
    )
    assert caption_role_from_recorded_event(event) == "關閉視窗"
    assert (
        instruction_for_caption_button_click(event, "關閉視窗")
        == "將滑鼠移到「關閉視窗」圖示，並點擊滑鼠一下。"
    )


def test_caption_role_from_recorded_event_vetoes_efp_input_control() -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(951, 406),
        button="left",
        screenshot_path="",
        window_snapshot_debug={
            "caption_button_role": "最小化視窗",
            "title_bar_click": True,
        },
        element_from_point={
            "name": "帳號|Textbox|txt_ID",
            "value": "",
            "bbox": [903, 404, 150, 13],
            "control_type": "input",
        },
    )
    assert caption_role_from_recorded_event(event) is None


@pytest.mark.asyncio
async def test_analyze_event_to_cache_efp_input_blocks_caption_role(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(951, 406),
        button="left",
        screenshot_path="",
        window_snapshot_debug={
            "caption_button_role": "最小化視窗",
            "title_bar_click": True,
        },
        element_from_point={
            "name": "帳號|Textbox|txt_ID",
            "value": "",
            "bbox": [903, 404, 150, 13],
            "control_type": "input",
        },
    )
    vision = {
        "used_vision": True,
        "candidate_text": "",
        "local_cursor": (978, 410),
        "candidates": [
            {
                "bbox": [903, 404, 150, 13],
                "center": [978, 410],
                "class_name": "input",
                "text": None,
            },
            {
                "bbox": [903, 404, 150, 13],
                "center": [978, 410],
                "class_name": "text",
                "text": "帳號|Textbox|txt_ID",
            },
        ],
    }

    with patch(
        "src.recorder.analyze.build_vision_context",
        new=AsyncMock(side_effect=AssertionError("vision already provided")),
    ), patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(event, run_dir=tmp_path, vision=vision)

    assert result is not None
    instruction = result.get("instruction") or ""
    assert "最小化視窗" not in instruction
    assert "帳號|Textbox|txt_ID" in instruction
    llm_mock.assert_not_called()


def test_caption_role_from_recorded_event_ignores_right_click() -> None:
    event = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="right_click",
        cursor_xy=(2351, 289),
        button="right",
        screenshot_path="",
        window_snapshot_debug={"caption_button_role": "關閉視窗"},
    )
    assert caption_role_from_recorded_event(event) is None


@pytest.mark.asyncio
async def test_analyze_event_to_cache_caption_role_skips_vision(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(2351, 289),
        button="left",
        screenshot_path="",
        window_snapshot_debug={
            "caption_button_role": "關閉視窗",
            "title_bar_click": True,
        },
    )

    with patch(
        "src.recorder.analyze.build_vision_context",
        new=AsyncMock(side_effect=AssertionError("vision must be skipped")),
    ), patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(event, run_dir=tmp_path, vision=None)

    assert result == {
        "instruction": "將滑鼠移到「關閉視窗」圖示，並點擊滑鼠一下。"
    }
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_window_change_beats_caption_role(
    tmp_path: Path,
) -> None:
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
        window_snapshot_debug={"caption_button_role": "關閉視窗"},
    )

    result = await analyze_event_to_cache(
        event,
        run_dir=tmp_path,
        vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
    )
    assert result == {"instruction": "關閉「連線資訊.txt - 記事本」視窗"}


@pytest.mark.asyncio
async def test_prepare_event_vision_skips_yolo_for_caption_role(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(2351, 289),
        button="left",
        screenshot_path="",
        window_snapshot_debug={"caption_button_role": "關閉視窗"},
    )
    logs: list[str] = []

    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(side_effect=AssertionError("YOLO must be skipped")),
    ), patch(
        "src.recorder.orchestrator.try_rebuild_vision_from_cache",
        return_value={"used_vision": True},
    ):
        prepared = await prepare_event_vision(
            event,
            run_dir=tmp_path,
            log_info=logs.append,
        )

    assert prepared.vision["selection_method"] == "caption_button"
    assert prepared.vision["caption_role"] == "關閉視窗"
    assert prepared.vision["used_vision"] is False
    assert any("caption button skip vision" in line for line in logs)


@pytest.mark.asyncio
async def test_analyze_event_to_cache_non_caption_close_keeps_click(tmp_path: Path) -> None:
    """儲存/取消 dismissals still detect close, but emit the click instruction."""
    event = RecordedEvent(
        index=4,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(280, 420),
        button="left",
        screenshot_path="",
        window_change={
            "action": "close",
            "title": "另存新檔",
            "confidence": "high",
            "from_title_bar_close": False,
        },
    )
    vision = {
        "used_vision": True,
        "local_cursor": (280, 420),
        "candidate_text": "儲存",
        "candidates": [
            {
                "bbox": [250, 410, 60, 24],
                "center": [280, 422],
                "class_name": "text",
                "text": "儲存",
            },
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
    assert result["instruction"] == "將滑鼠移到「儲存」文字，並點擊滑鼠一下。"
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_office_caption_close_recovers_instruction(
    tmp_path: Path,
) -> None:
    """A 60px Office Close UIA hit is a title-bar close even if the stored flag is false."""
    event = RecordedEvent(
        index=14,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(3805, 40),
        button="left",
        screenshot_path="",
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

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
        )

    assert result == {"instruction": "關閉「活頁簿1.xlsx - Excel」視窗"}
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_cancel_close_keeps_click(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=5,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(360, 420),
        button="left",
        screenshot_path="",
        window_change={
            "action": "close",
            "title": "確認",
            "confidence": "high",
            "from_title_bar_close": False,
        },
    )
    vision = {
        "used_vision": True,
        "local_cursor": (360, 420),
        "candidate_text": "取消",
        "candidates": [
            {
                "bbox": [330, 410, 60, 24],
                "center": [360, 422],
                "class_name": "text",
                "text": "取消",
            },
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
    assert result["instruction"] == "將滑鼠移到「取消」文字，並點擊滑鼠一下。"
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_ignores_shell_host_close(tmp_path: Path) -> None:
    """Closing 快顯主機 is a side effect; keep the click instruction instead."""
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(624, 1059),
        button="left",
        screenshot_path="",
        window_change={"action": "close", "title": "快顯主機", "confidence": "medium"},
    )
    vision = {
        "used_vision": True,
        "local_cursor": (619, 1057),
        "candidate_text": "",
        "candidates": [
            {
                "bbox": [603, 1049, 32, 16],
                "center": [619, 1057],
                "class_name": "text",
                "text": "搜尋",
            },
            {
                "bbox": [577, 1048, 14, 15],
                "center": [584, 1056],
                "class_name": "element",
                "icons": [{"chinese_id": "搜尋"}],
            },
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

    assert result == {"instruction": "將滑鼠移到「搜尋」文字，並點擊滑鼠一下。"}
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_recording_session_binds_run_state(tmp_path: Path) -> None:
    from src.common.run_state import get_run_state_manager, reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_bind_test"
    (run_dir / "events").mkdir(parents=True)
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="key_press",
        key="enter",
        screenshot_path="",
    )
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": "screen_record_bind_test",
                "started_at_utc": "t",
                "stopped_at_utc": "t",
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )

    llm_payload = {"instruction": "按下 Enter 鍵"}

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value=llm_payload),
    ) as llm_mock:
        report = await analyze_recording_session(run_dir)

    assert report["cached"] == 1
    assert (run_dir / "run.log").is_file()
    llm_mock.assert_not_called()
    reset_run_state_manager()
    with pytest.raises(RuntimeError, match="Run state not initialized"):
        get_run_state_manager().require_paths()


@pytest.mark.asyncio
async def test_analyze_recording_session_writes_instructions(tmp_path: Path) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_test"
    (run_dir / "events").mkdir(parents=True)
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="text_input",
        text="2832u04cj842k7g6c.4",
        screenshot_path="",
    )
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": "screen_record_test",
                "started_at_utc": "t",
                "stopped_at_utc": "t",
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )

    llm_payload = {"instruction": "should not be used"}

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value=llm_payload),
    ), patch(
        "src.recorder.orchestrator.resolve_text_input_text",
        new=AsyncMock(
            return_value={
                "text": "打電話的時候",
                "recorded_text": "2832u04cj842k7g6c.4",
                "ocr_text": "打電話的時候",
                "source": "ocr",
                "meaningful": False,
                "reason": "ime",
                "vision": None,
            }
        ),
    ):
        report = await analyze_recording_session(run_dir)

    assert report["cached"] == 1
    assert report["skipped"] == 0
    assert report["instructions"] == ["輸入「打電話的時候」"]
    analysis_timing = report.get("analysis_timing")
    assert isinstance(analysis_timing, dict)
    assert isinstance(analysis_timing.get("duration_seconds"), (int, float))
    assert analysis_timing["duration_seconds"] >= 0
    phase_kinds = [
        phase.get("kind")
        for phase in analysis_timing.get("phases") or []
        if isinstance(phase, dict)
    ]
    assert "coalesce" in phase_kinds
    assert "vision" in phase_kinds
    assert "instruction" in phase_kinds
    assert "assemble" in phase_kinds
    summary = analysis_timing.get("summary")
    assert isinstance(summary, dict)
    assert summary.get("total_seconds") == analysis_timing["duration_seconds"]
    analysis = json.loads((run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8"))
    assert analysis["instruction"] == "輸入「打電話的時候」"
    time_profile = analysis.get("time_profile")
    assert isinstance(time_profile, list)
    assert {entry.get("kind") for entry in time_profile} >= {"vision", "instruction"}
    for entry in time_profile:
        assert isinstance(entry.get("duration_seconds"), (int, float))
    assert analysis["tool_calls"] == [
        {
            "name": "type_text",
            "arguments": {
                "text": "打電話的時候",
                "instruction": "輸入「打電話的時候」",
            },
        }
    ]
    cache = json.loads(
        (run_dir / "instruction_tool_cache.json").read_text(encoding="utf-8")
    )
    assert "輸入「打電話的時候」" in cache["entries"]
    assert analysis["text_resolution"]["resolved_text"] == "打電話的時候"
    recording_html = run_dir / "recording_steps.html"
    assert recording_html.is_file()
    html = recording_html.read_text(encoding="utf-8")
    assert "輸入「打電話的時候」" in html
    assert "分析過程時間" in html
    assert "錄製時間軸" in html
    assert not (run_dir / "script.txt").exists()


@pytest.mark.asyncio
async def test_analyze_recording_session_llm_chooses_ocr_on_disagreement(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_text_choice"
    (run_dir / "events").mkdir(parents=True)
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="text_input",
        text="winwinmaster7",
        screenshot_path="",
        cursor_xy=(10, 10),
    )
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": "screen_record_text_choice",
                "started_at_utc": "t",
                "stopped_at_utc": "t",
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value={"instruction": "should not be used"}),
    ), patch(
        "src.recorder.orchestrator.resolve_text_input_text",
        new=AsyncMock(
            return_value={
                "text": "winwinmaster7",
                "recorded_text": "winwinmaster7",
                "ocr_text": "winmaster7",
                "ocr_options": ["winmaster7"],
                "source": "recorded",
                "meaningful": None,
                "reason": "prefer recorded text; after-screenshot OCR available as alternate",
                "vision": {
                    "used_vision": True,
                    "candidate_text": "",
                    "local_cursor": (10, 10),
                    "candidates": [],
                    "detection_count": 0,
                },
            }
        ),
    ), patch(
        "src.recorder.text_choose.request_json_with_retry",
        new=AsyncMock(return_value={"chosen_index": 1, "reason": "doubled chars"}),
    ) as choose_mock:
        report = await analyze_recording_session(run_dir)

    assert report["cached"] == 1
    # English typing with recorded text uses hard rules; LLM is not consulted.
    assert report["instructions"] == ["輸入「winwinmaster7」"]
    choose_mock.assert_not_awaited()
    analysis = json.loads((run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8"))
    assert analysis["text_resolution"]["resolved_text"] == "winwinmaster7"
    assert analysis["text_resolution"]["source"] == "recorded"
    assert analysis["text_resolution"]["recorded_text"] == "winwinmaster7"
    assert analysis["text_resolution"]["ocr_text"] == "winmaster7"


def test_elapsed_seconds_requires_valid_ordered_timezone_aware_timestamps() -> None:
    assert (
        _elapsed_seconds(
            "2026-07-30T03:00:00+00:00",
            "2026-07-30T03:00:03.250+00:00",
        )
        == 3.25
    )
    assert _elapsed_seconds("invalid", "2026-07-30T03:00:04+00:00") is None
    assert _elapsed_seconds("2026-07-30T03:00:00", "2026-07-30T03:00:04") is None
    assert (
        _elapsed_seconds(
            "2026-07-30T03:00:04+00:00",
            "2026-07-30T03:00:00+00:00",
        )
        is None
    )


def test_vision_max_workers_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECORDING_VISION_WORKERS", raising=False)
    assert _vision_max_workers() == 4
    monkeypatch.setenv("RECORDING_VISION_WORKERS", "5")
    assert _vision_max_workers() == 5
    monkeypatch.setenv("RECORDING_VISION_WORKERS", "0")
    assert _vision_max_workers() == 1
    monkeypatch.setenv("RECORDING_VISION_WORKERS", "nope")
    assert _vision_max_workers() == 4


def test_llm_max_workers_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RECORDING_LLM_WORKERS", raising=False)
    assert _llm_max_workers() == 4
    monkeypatch.setenv("RECORDING_LLM_WORKERS", "6")
    assert _llm_max_workers() == 6
    monkeypatch.setenv("RECORDING_LLM_WORKERS", "0")
    assert _llm_max_workers() == 1
    monkeypatch.setenv("RECORDING_LLM_WORKERS", "nope")
    assert _llm_max_workers() == 4


@pytest.mark.asyncio
async def test_analyze_recording_session_runs_vision_in_parallel(tmp_path: Path) -> None:
    """Vision prep for independent events should overlap (bounded concurrency)."""
    import asyncio

    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_parallel_vision"
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=i,
            timestamp_utc=f"2026-07-30T03:00:0{i}+00:00",
            kind="key_press",
            key="enter",
            screenshot_path="",
        )
        for i in range(1, 4)
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    active = 0
    max_active = 0
    lock = asyncio.Lock()
    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}

    async def slow_vision(*_args, **_kwargs):
        nonlocal active, max_active
        async with lock:
            active += 1
            max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        async with lock:
            active -= 1
        return no_vision

    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=slow_vision,
    ), patch.dict("os.environ", {"RECORDING_VISION_WORKERS": "3"}):
        report = await analyze_recording_session(run_dir)

    assert report["cached"] == 3
    assert max_active >= 2


@pytest.mark.asyncio
async def test_analyze_recording_session_runs_llm_in_parallel(tmp_path: Path) -> None:
    """Instruction LLM for independent events should overlap (bounded concurrency)."""
    import asyncio

    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_parallel_llm"
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=i,
            timestamp_utc=f"2026-07-30T03:00:0{i}+00:00",
            kind="click",
            cursor_xy=(10 * i, 10 * i),
            screenshot_path="",
        )
        for i in range(1, 4)
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    active = 0
    max_active = 0
    lock = asyncio.Lock()
    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}

    async def slow_analyze(event, **_kwargs):
        nonlocal active, max_active
        async with lock:
            active += 1
            max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        async with lock:
            active -= 1
        return {"instruction": f"點擊事件 {event.index}"}

    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.orchestrator.analyze_event_to_cache",
        new=slow_analyze,
    ), patch.dict("os.environ", {"RECORDING_LLM_WORKERS": "3"}):
        report = await analyze_recording_session(run_dir)

    assert report["cached"] == 3
    assert max_active >= 2
    assert report["instructions"] == ["點擊事件 1", "點擊事件 2", "點擊事件 3"]


@pytest.mark.asyncio
async def test_analyze_recording_session_reports_multi_phase_progress(tmp_path: Path) -> None:
    """Progress advances through vision + instruction units and reports UI detail."""
    from src.common.run_state import reset_run_state_manager
    from src.recorder.orchestrator import _PROGRESS_UNITS_PER_EVENT

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_progress"
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=i,
            timestamp_utc=f"2026-07-30T03:00:0{i}+00:00",
            kind="key_press",
            key="enter",
            screenshot_path="",
        )
        for i in range(1, 3)
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    ticks: list[tuple[int, int, str]] = []
    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}

    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ):
        report = await analyze_recording_session(
            run_dir,
            on_progress=lambda cur, tot, detail="": ticks.append((cur, tot, detail)),
        )

    assert report["cached"] == 2
    expected_total = 2 * _PROGRESS_UNITS_PER_EVENT
    unit_ticks = [(cur, tot, detail) for cur, tot, detail in ticks if tot == expected_total]
    assert unit_ticks, "expected progress ticks with vision+instruction total"
    assert unit_ticks[0][0] == 0
    assert unit_ticks[-1][0] == expected_total
    # Must advance during vision (before all instruction units would finish alone).
    assert any(cur > 0 for cur, _tot, _detail in unit_ticks[:-1])
    assert any(cur >= 2 for cur, _tot, _detail in unit_ticks)  # both vision units
    # Monotonic non-decreasing among stable-total ticks
    for prev, nxt in zip(unit_ticks, unit_ticks[1:]):
        assert nxt[0] >= prev[0]
        assert nxt[1] == prev[1]
    details = [detail for _cur, _tot, detail in ticks]
    assert any(detail == "整理事件" for detail in details)
    assert any("視覺辨識" in detail for detail in details)
    assert any("產生指令" in detail for detail in details)
    assert any("事件 1" in detail or "事件 2" in detail for detail in details)


@pytest.mark.asyncio
async def test_analyze_recording_session_writes_settle_after_not_wait_instruction(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_settle_test"
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="enter",
            screenshot_path="",
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:10+00:00",
            kind="key_press",
            key="tab",
            screenshot_path="",
        ),
        RecordedEvent(
            index=3,
            timestamp_utc="2026-07-30T03:00:20.250+00:00",
            kind="key_press",
            key="esc",
            screenshot_path="",
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": "2026-07-30T03:00:28.250+00:00",
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ):
        report = await analyze_recording_session(run_dir)

    assert report["instructions"] == [
        "按下 Enter 鍵",
        "按下 Tab 鍵",
        "按下 Esc 鍵",
    ]
    assert report["expected_outcomes"] == [None, None, None]
    first_analysis = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    second_analysis = json.loads(
        (run_dir / "analysis" / "event_002.json").read_text(encoding="utf-8")
    )
    third_analysis = json.loads(
        (run_dir / "analysis" / "event_003.json").read_text(encoding="utf-8")
    )
    assert "wait_instruction" not in first_analysis
    assert "wait_instruction" not in second_analysis
    assert "wait_instruction" not in third_analysis
    assert "settle_after_seconds" not in first_analysis
    assert "settle_after_seconds" not in second_analysis
    assert "settle_after_seconds" not in third_analysis
    assert second_analysis["elapsed_since_previous_seconds"] == 10.0
    assert third_analysis["elapsed_since_previous_seconds"] == 10.25


@pytest.mark.asyncio
async def test_analyze_recording_session_omits_settle_under_one_second(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_settle_short"
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="enter",
            screenshot_path="",
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:00.500+00:00",
            kind="key_press",
            key="tab",
            screenshot_path="",
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ):
        await analyze_recording_session(run_dir)

    first_analysis = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    second_analysis = json.loads(
        (run_dir / "analysis" / "event_002.json").read_text(encoding="utf-8")
    )
    assert "settle_after_seconds" not in first_analysis
    assert "settle_after_seconds" not in second_analysis
    assert "wait_instruction" not in first_analysis


@pytest.mark.asyncio
async def test_analyze_recording_session_drops_trailing_agent_restore(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_drop_agent_restore"
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="enter",
            screenshot_path="",
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:01+00:00",
            kind="click",
            cursor_xy=(612, 894),
            button="left",
            screenshot_path="",
            window_change={
                "action": "restored",
                "title": "電腦使用代理",
                "confidence": "medium",
            },
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ):
        report = await analyze_recording_session(run_dir)

    assert report["recorded"] == 1
    assert report["cached"] == 1
    assert report["instructions"] == ["按下 Enter 鍵"]
    assert (run_dir / "analysis" / "event_001.json").is_file()
    assert not (run_dir / "analysis" / "event_002.json").is_file()
    assert not (run_dir / "events" / "event_002.json").exists()
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 1
    assert session["events"] == ["events/event_001.json"]
    import_log = (run_dir / "import.log").read_text(encoding="utf-8")
    assert "dropping trailing agent restore event index=2" in import_log
    assert "purged trailing agent restore event index=2 remaining=1" in import_log
    first_analysis = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert "settle_after_seconds" not in first_analysis
    assert first_analysis.get("elapsed_since_previous_seconds") is None


@pytest.mark.asyncio
async def test_analyze_recording_session_persists_coalesced_clicks(tmp_path: Path) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_persist_coalesce"
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "screenshots").mkdir()
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-08-13T08:00:00+00:00",
            kind="click",
            cursor_xy=(100, 200),
            button="left",
            screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-08-13T08:00:00.300000+00:00",
            kind="click",
            cursor_xy=(101, 200),
            button="left",
            screenshot_path=str(run_dir / "screenshots" / "event_002.jpeg"),
        ),
        RecordedEvent(
            index=3,
            timestamp_utc="2026-08-13T08:00:00.600000+00:00",
            kind="click",
            cursor_xy=(102, 201),
            button="left",
            screenshot_path=str(run_dir / "screenshots" / "event_003.jpeg"),
        ),
        RecordedEvent(
            index=4,
            timestamp_utc="2026-08-13T08:00:05+00:00",
            kind="click",
            cursor_xy=(400, 400),
            button="left",
            screenshot_path=str(run_dir / "screenshots" / "event_004.jpeg"),
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        shot = Path(event.screenshot_path)
        shot.write_bytes(b"jpeg")
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    async def _fake_analyze(event, **_kwargs):
        if event.kind == "triple_click":
            return {"instruction": "將滑鼠移到目標，並連按3下。"}
        return {"instruction": "將滑鼠移到另一目標，並點擊滑鼠一下。"}

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.orchestrator.analyze_event_to_cache",
        new=AsyncMock(side_effect=_fake_analyze),
    ):
        report = await analyze_recording_session(run_dir)

    assert report["recorded"] == 2
    assert report["cached"] == 2
    assert report["instructions"] == [
        "將滑鼠移到目標，並連按3下。",
        "將滑鼠移到另一目標，並點擊滑鼠一下。",
    ]
    assert (run_dir / "events" / "event_001.json").is_file()
    assert not (run_dir / "events" / "event_002.json").exists()
    assert not (run_dir / "events" / "event_003.json").exists()
    assert (run_dir / "events" / "event_004.json").is_file()
    kept = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert kept["kind"] == "triple_click"
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 2
    assert session["events"] == ["events/event_001.json", "events/event_004.json"]
    html = (run_dir / "recording_steps.html").read_text(encoding="utf-8")
    assert "將滑鼠移到目標，並連按3下。" in html
    assert "將滑鼠移到另一目標，並點擊滑鼠一下。" in html
    assert html.count('instruction-title">點擊<') == 0
    assert "連按3下" in html
    import_log = (run_dir / "import.log").read_text(encoding="utf-8")
    assert "persisted coalesced events kept=2 purged=[2, 3]" in import_log


@pytest.mark.asyncio
async def test_analyze_recording_session_persists_coalesced_scrolls(tmp_path: Path) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_persist_coalesce_scrolls"
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "screenshots").mkdir()
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-08-13T08:00:00+00:00",
            kind="scroll",
            cursor_xy=(100, 200),
            scroll_delta=-2,
            screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-08-13T08:00:00.200000+00:00",
            kind="scroll",
            cursor_xy=(101, 200),
            scroll_delta=-1,
            screenshot_path=str(run_dir / "screenshots" / "event_002.jpeg"),
        ),
        RecordedEvent(
            index=3,
            timestamp_utc="2026-08-13T08:00:00.400000+00:00",
            kind="scroll",
            cursor_xy=(102, 201),
            scroll_delta=-3,
            screenshot_path=str(run_dir / "screenshots" / "event_003.jpeg"),
        ),
        RecordedEvent(
            index=4,
            timestamp_utc="2026-08-13T08:00:05+00:00",
            kind="click",
            cursor_xy=(400, 400),
            button="left",
            screenshot_path=str(run_dir / "screenshots" / "event_004.jpeg"),
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        shot = Path(event.screenshot_path)
        shot.write_bytes(b"jpeg")
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    async def _fake_analyze(event, **_kwargs):
        if event.kind == "scroll":
            return {"instruction": "在「清單」文字附近向下捲動"}
        return {"instruction": "將滑鼠移到另一目標，並點擊滑鼠一下。"}

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.orchestrator.analyze_event_to_cache",
        new=AsyncMock(side_effect=_fake_analyze),
    ):
        report = await analyze_recording_session(run_dir)

    assert report["recorded"] == 2
    assert report["cached"] == 2
    assert report["instructions"] == [
        "在「清單」文字附近向下捲動",
        "將滑鼠移到另一目標，並點擊滑鼠一下。",
    ]
    assert (run_dir / "events" / "event_001.json").is_file()
    assert not (run_dir / "events" / "event_002.json").exists()
    assert not (run_dir / "events" / "event_003.json").exists()
    assert (run_dir / "events" / "event_004.json").is_file()
    assert not (run_dir / "screenshots" / "event_002.jpeg").exists()
    assert not (run_dir / "screenshots" / "event_003.jpeg").exists()
    kept = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert kept["kind"] == "scroll"
    assert kept["scroll_delta"] == -6
    analysis = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["tool_calls"] is not None
    scroll_calls = [call for call in analysis["tool_calls"] if call["name"] == "scroll"]
    assert len(scroll_calls) == 1
    assert scroll_calls[0]["arguments"]["clicks"] == 6
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 2
    assert session["events"] == ["events/event_001.json", "events/event_004.json"]
    import_log = (run_dir / "import.log").read_text(encoding="utf-8")
    assert "persisted coalesced events kept=2 purged=[2, 3]" in import_log


@pytest.mark.asyncio
async def test_analyze_recording_session_drops_trailing_agent_restore_from_snapshot_debug(
    tmp_path: Path,
) -> None:
    """Older captures may lack window_change; re-diff snapshot debug instead."""
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_drop_agent_restore_debug"
    (run_dir / "events").mkdir(parents=True)
    taskbar = {
        "hwnd": 65714,
        "title": "",
        "pid": 6324,
        "left": 0,
        "top": 880,
        "width": 1918,
        "height": 40,
        "is_minimized": False,
        "is_maximized": False,
    }
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="tab",
            screenshot_path="",
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:01+00:00",
            kind="click",
            cursor_xy=(612, 894),
            button="left",
            screenshot_path="",
            window_snapshot_debug={
                "windows_before": [
                    {
                        "hwnd": 459206,
                        "title": "電腦使用代理",
                        "pid": 9284,
                        "left": -32000,
                        "top": -32000,
                        "width": 160,
                        "height": 28,
                        "is_minimized": True,
                        "is_maximized": False,
                    },
                    taskbar,
                ],
                "windows_after": [
                    {
                        "hwnd": 459206,
                        "title": "電腦使用代理",
                        "pid": 9284,
                        "left": 156,
                        "top": 156,
                        "width": 976,
                        "height": 719,
                        "is_minimized": False,
                        "is_maximized": False,
                    },
                    taskbar,
                ],
            },
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ):
        report = await analyze_recording_session(run_dir)

    assert report["instructions"] == ["按下 Tab 鍵"]
    assert not (run_dir / "analysis" / "event_002.json").is_file()
    assert not (run_dir / "events" / "event_002.json").exists()
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 1
    assert session["events"] == ["events/event_001.json"]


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


def _track_click_vision() -> dict:
    return {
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
            {
                "bbox": [1800, 560, 80, 16],
                "center": [1840, 568],
                "class_name": "text",
                "text": "文件",
            },
        ],
    }


def _track_click_event(**kwargs) -> RecordedEvent:
    base = {
        "index": 3,
        "timestamp_utc": "t",
        "kind": "click",
        "cursor_xy": (2115, 577),
        "button": "left",
        "screenshot_path": "",
    }
    base.update(kwargs)
    return RecordedEvent(**base)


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


@pytest.mark.asyncio
async def test_analyze_event_to_cache_drag_is_deterministic(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(38, 636),
        end_xy=(2109, 637),
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "candidate_text": "[index 0] icons=Chrome",
        "local_cursor": (38, 636),
        "candidates": [
            {
                "center": [38, 636],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
        ],
        "destination": {
            "local_cursor": (189, 638),
            "candidate_text": "[index 1] text='Desktop'",
            "candidates": [
                {
                    "center": [191, 589],
                    "class_name": "text",
                    "text": "Desktop",
                },
            ],
            "destination_offset_hints": "[index 0] 「Desktop」: 下方49個像素",
        },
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
    assert result["instruction"] == "從「Chrome」圖示拖到「Desktop」文字下方49個像素的位置"
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_hotkey_is_deterministic(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="hotkey",
        keys=["ctrl", "c"],
        screenshot_path="",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(event, run_dir=tmp_path)

    assert result == {"instruction": "按下 Ctrl+C"}
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_scroll_is_deterministic(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="scroll",
        cursor_xy=(100, 200),
        scroll_delta=-1,
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "local_cursor": (100, 200),
        "candidates": [
            {
                "bbox": [80, 180, 40, 20],
                "center": [100, 190],
                "class_name": "text",
                "text": "檔案清單",
            },
            {
                "bbox": [140, 180, 40, 20],
                "center": [160, 190],
                "class_name": "text",
                "text": "其他",
            },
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
    assert result["instruction"].startswith("在「檔案清單」文字附近向下捲動1格")
    assert "其他" in result["instruction"]
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_key_falls_back_to_llm_for_unknown_vk(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="key_press",
        key="vk_999",
        screenshot_path="",
    )
    llm_payload = {"instruction": "按下未知按鍵"}

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value=llm_payload),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
        )

    assert result is not None
    assert result["instruction"] == "按下未知按鍵"
    llm_mock.assert_called_once()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_click_appends_nearby_context(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(38, 636),
        button="left",
        screenshot_path="",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision=_VISION_WITH_NEARBY,
        )

    assert result is not None
    assert result["instruction"].startswith("將滑鼠移到「Chrome」圖示（")
    assert "「OneNote」文字" in result["instruction"]
    assert result["instruction"].endswith("，並點擊滑鼠一下。")
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_click_defaults_to_parent_text(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(610, 1057),
        button="left",
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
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
    assert result["instruction"] == "將滑鼠移到「搜尋」文字，並點擊滑鼠一下。"
    assert result["use_char_target"] is False
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_click_uses_ranked_landmarks(tmp_path: Path) -> None:
    shot = tmp_path / "event.jpeg"
    shot.write_bytes(b"jpeg")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(38, 636),
        button="left",
        screenshot_path=str(shot),
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision=_VISION_WITH_NEARBY,
        )

    assert result is not None
    assert result["instruction"].startswith("將滑鼠移到「Chrome」圖示（")
    assert "「OneNote」文字" in result["instruction"]
    assert result["instruction"].endswith("，並點擊滑鼠一下。")
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_ctrl_click_suffix(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(38, 636),
        button="left",
        modifiers=["ctrl"],
        screenshot_path="",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision=_VISION_WITH_NEARBY,
        )

    assert result is not None
    assert "將滑鼠移到「Chrome」圖示（" in result["instruction"]
    assert "「OneNote」文字" in result["instruction"]
    assert result["instruction"].endswith("，並Ctrl+點擊。")
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_hold_suffix(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="hold",
        cursor_xy=(38, 636),
        button="left",
        duration_seconds=1.2,
        screenshot_path="",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision=_VISION_WITH_NEARBY,
        )

    assert result is not None
    assert "將滑鼠移到「Chrome」圖示（" in result["instruction"]
    assert "「OneNote」文字" in result["instruction"]
    assert result["instruction"].endswith("，並按住約1.2秒。")
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_right_hold_suffix(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="hold",
        cursor_xy=(38, 636),
        button="right",
        duration_seconds=2.0,
        screenshot_path="",
    )

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision=_VISION_WITH_NEARBY,
        )

    assert result is not None
    assert "將滑鼠移到「Chrome」圖示（" in result["instruction"]
    assert "「OneNote」文字" in result["instruction"]
    assert result["instruction"].endswith("，並用右鍵按住約2秒。")
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_shift_double_click_suffix(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="double_click",
        cursor_xy=(38, 636),
        button="left",
        modifiers=["shift"],
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "local_cursor": (38, 636),
        "candidates": [
            {
                "bbox": [28, 626, 20, 20],
                "center": [38, 636],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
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
    assert result["instruction"] == "將滑鼠移到「Chrome」圖示，並Shift+連按2下。"
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_triple_click_suffix(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="triple_click",
        cursor_xy=(38, 636),
        button="left",
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "local_cursor": (38, 636),
        "candidates": [
            {
                "bbox": [28, 626, 20, 20],
                "center": [38, 636],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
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
    assert result["instruction"] == "將滑鼠移到「Chrome」圖示，並連按3下。"
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_multi_click_count_suffix(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(38, 636),
        button="left",
        click_count=4,
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "local_cursor": (38, 636),
        "candidates": [
            {
                "bbox": [28, 626, 20, 20],
                "center": [38, 636],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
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
    assert result["instruction"] == "將滑鼠移到「Chrome」圖示，並連按4下。"
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_click_enriches_offset_then_nearby(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=6,
        timestamp_utc="t",
        kind="right_click",
        cursor_xy=(419, 875),
        button="right",
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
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
            {
                "bbox": [378, 800, 143, 12],
                "center": [449, 806],
                "class_name": "text",
                "text": "WindowsPowerShell",
            },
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
    assert "自訂Office 範本」文字左方14個像素、下方39個像素的位置" in result["instruction"]
    assert "WindowsPowerShell" in result["instruction"]
    assert result["instruction"].endswith("，用右鍵點選。")
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_click_falls_back_to_llm_when_generic(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 10),
        button="left",
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "local_cursor": (10, 10),
        "candidates": [
            {"bbox": [0, 0, 20, 20], "center": [10, 10], "class_name": "element", "text": None},
        ],
    }
    llm_payload = {"instruction": "將滑鼠移到空白區域"}

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value=llm_payload),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision=vision,
        )

    assert result is not None
    assert result["instruction"] == "將滑鼠移到空白區域，並點擊滑鼠一下。"
    llm_mock.assert_called_once()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_click_skips_llm_when_yolo_error(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 10),
        button="left",
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "local_cursor": (10, 10),
        "candidates": [],
        "yolo_error": "Triton infer timed out after 20s",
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

    assert result is None
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_click_skips_llm_when_no_candidates(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(10, 10),
        button="left",
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "local_cursor": (10, 10),
        "candidates": [],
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

    assert result is None
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_unmapped_hotkey_still_uses_llm(
    tmp_path: Path,
) -> None:
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="hotkey",
        keys=["vk_123"],
        screenshot_path="",
    )
    llm_payload = {"instruction": "按下特殊熱鍵"}

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value=llm_payload),
    ) as llm_mock:
        result = await analyze_event_to_cache(
            event,
            run_dir=tmp_path,
            vision={"used_vision": False, "candidates": []},
        )

    assert result is not None
    assert result["instruction"] == "按下特殊熱鍵"
    llm_mock.assert_called_once()


@pytest.mark.asyncio
async def test_analyze_event_to_cache_drag_appends_nearby_after_enrichment(tmp_path: Path) -> None:
    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(38, 636),
        end_xy=(189, 638),
        screenshot_path="",
    )
    vision = {
        "used_vision": True,
        "candidate_text": "[index 0] icons=Chrome",
        "local_cursor": (38, 636),
        "candidates": [
            {
                "bbox": [28, 626, 20, 20],
                "center": [38, 636],
                "class_name": "element",
                "text": "",
                "icons": [{"chinese_id": "Chrome"}],
            },
            {
                "bbox": [80, 592, 40, 16],
                "center": [100, 600],
                "class_name": "text",
                "text": "OneNote",
            },
        ],
        "destination": {
            "local_cursor": (189, 638),
            "candidate_text": "[index 1] text='Desktop'",
            "candidates": [
                {
                    "bbox": [171, 581, 40, 16],
                    "center": [191, 589],
                    "class_name": "text",
                    "text": "Desktop",
                },
                {
                    "bbox": [240, 610, 20, 20],
                    "center": [250, 620],
                    "class_name": "element",
                    "text": "",
                    "icons": [{"chinese_id": "Recycle Bin"}],
                },
            ],
            "destination_offset_hints": "[index 0] 「Desktop」: 下方49個像素",
        },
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
    assert "從「Chrome」圖示" in result["instruction"]
    assert "OneNote" in result["instruction"]
    assert "Desktop」文字下方49個像素" in result["instruction"]
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_infer_expected_outcome_uses_before_after_screenshots(tmp_path: Path) -> None:
    before = tmp_path / "before.jpeg"
    after = tmp_path / "after.jpeg"
    before.write_bytes(b"before")
    after.write_bytes(b"after")

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value={"expected_outcome": "對話框已開啟"}),
    ) as llm_mock:
        outcome = await infer_expected_outcome(
            instruction="將滑鼠移到「開啟」按鈕，並點擊滑鼠一下。",
            before_screenshot=str(before),
            after_screenshot=str(after),
        )

    assert outcome == "對話框已開啟"
    assert llm_mock.await_count == 1
    messages = llm_mock.await_args.kwargs["messages"]
    assert messages[0]["images"] == [str(before), str(after)]
    prompt = messages[0]["content"]
    assert "WindowChangeHint" in prompt
    assert "(none)" in prompt
    assert "Do not return null for Enter/Esc/Tab/hotkeys" in prompt


@pytest.mark.asyncio
async def test_infer_expected_outcome_includes_window_change_hint(tmp_path: Path) -> None:
    before = tmp_path / "before.jpeg"
    after = tmp_path / "after.jpeg"
    before.write_bytes(b"before")
    after.write_bytes(b"after")

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(return_value={"expected_outcome": "「檔案總管」視窗已開啟"}),
    ) as llm_mock:
        outcome = await infer_expected_outcome(
            instruction="按下 Enter 鍵",
            before_screenshot=str(before),
            after_screenshot=str(after),
            window_change_hint="action=opened, title='常用 - 檔案總管', confidence=medium",
        )

    assert outcome == "「檔案總管」視窗已開啟"
    prompt = llm_mock.await_args.kwargs["messages"][0]["content"]
    assert "按下 Enter 鍵" in prompt
    assert "常用 - 檔案總管" in prompt


@pytest.mark.asyncio
async def test_infer_expected_outcome_skips_identical_paths(tmp_path: Path) -> None:
    shot = tmp_path / "same.jpeg"
    shot.write_bytes(b"x")
    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(),
    ) as llm_mock:
        outcome = await infer_expected_outcome(
            instruction="點擊確定",
            before_screenshot=str(shot),
            after_screenshot=str(shot),
        )
    assert outcome is None
    llm_mock.assert_not_called()


@pytest.mark.asyncio
async def test_infer_expected_outcome_soft_fails_on_timeout(tmp_path: Path) -> None:
    import httpx

    before = tmp_path / "before.jpeg"
    after = tmp_path / "after.jpeg"
    before.write_bytes(b"before")
    after.write_bytes(b"after")
    logs: list[str] = []

    with patch(
        "src.recorder.analyze.request_json_with_retry",
        new=AsyncMock(side_effect=httpx.ReadTimeout("timed out")),
    ):
        outcome = await infer_expected_outcome(
            instruction="將滑鼠移到「開啟」按鈕，並點擊滑鼠一下。",
            before_screenshot=str(before),
            after_screenshot=str(after),
            log_info=logs.append,
        )

    assert outcome is None
    assert any("infer_expected_outcome failed" in line for line in logs)
    assert any("ReadTimeout" in line for line in logs)


@pytest.mark.asyncio
async def test_analyze_recording_session_continues_when_one_outcome_times_out(
    tmp_path: Path,
) -> None:
    """Analysis completes without an expected-outcome phase."""
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_outcome_timeout"
    shots = run_dir / "screenshots"
    shots.mkdir(parents=True)
    before1 = shots / "event_001.jpeg"
    before2 = shots / "event_002.jpeg"
    final_after = shots / "final_after.jpeg"
    before1.write_bytes(b"b1")
    before2.write_bytes(b"b2")
    final_after.write_bytes(b"final")
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="enter",
            screenshot_path=str(before1),
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:01+00:00",
            kind="key_press",
            key="tab",
            screenshot_path=str(before2),
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
                "final_after_screenshot": "screenshots/final_after.jpeg",
            }
        ),
        encoding="utf-8",
    )

    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value={"used_vision": False, "candidate_text": ""}),
    ), patch(
        "src.recorder.orchestrator.analyze_event_to_cache",
        new=AsyncMock(
            side_effect=[
                {"instruction": "按下 Enter 鍵"},
                {"instruction": "按下 Tab 鍵"},
            ]
        ),
    ):
        report = await analyze_recording_session(run_dir)

    assert report["cached"] == 2
    assert report["cancelled"] is False
    assert report["instructions"] == ["按下 Enter 鍵", "按下 Tab 鍵"]
    assert report["expected_outcomes"] == [None, None]
    assert (run_dir / "report.json").is_file()
    assert (run_dir / "analysis" / "event_001.json").is_file()
    assert (run_dir / "analysis" / "event_002.json").is_file()


def test_after_screenshot_prefers_next_event_before_shot(tmp_path: Path) -> None:
    before = tmp_path / "event_001.jpeg"
    next_before = tmp_path / "event_002.jpeg"
    before.write_bytes(b"a")
    next_before.write_bytes(b"b")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        screenshot_path=str(before),
    )
    next_event = RecordedEvent(
        index=2,
        timestamp_utc="t2",
        kind="click",
        screenshot_path=str(next_before),
    )
    assert before_screenshot_for_outcome(event) == str(before)
    assert after_screenshot_for_outcome(event, next_event) == str(next_before)


def test_after_screenshot_uses_final_after_when_no_next(tmp_path: Path) -> None:
    before = tmp_path / "event_001.jpeg"
    final_after = tmp_path / "final_after.jpeg"
    before.write_bytes(b"a")
    final_after.write_bytes(b"final")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="click",
        screenshot_path=str(before),
    )
    assert after_screenshot_for_outcome(event, None) is None
    assert after_screenshot_for_outcome(
        event,
        None,
        final_after_screenshot=str(final_after),
    ) == str(final_after)


def test_after_screenshot_prefers_next_over_final_after(tmp_path: Path) -> None:
    next_before = tmp_path / "event_002.jpeg"
    final_after = tmp_path / "final_after.jpeg"
    next_before.write_bytes(b"next")
    final_after.write_bytes(b"final")
    event = RecordedEvent(index=1, timestamp_utc="t", kind="click", screenshot_path="")
    next_event = RecordedEvent(
        index=2,
        timestamp_utc="t2",
        kind="click",
        screenshot_path=str(next_before),
    )
    assert after_screenshot_for_outcome(
        event,
        next_event,
        final_after_screenshot=str(final_after),
    ) == str(next_before)


def test_after_screenshot_for_text_input_prefers_next_before(tmp_path: Path) -> None:
    before = tmp_path / "event_001.jpeg"
    chained_after = tmp_path / "event_002.jpeg"
    ocr_after = tmp_path / "event_001_end.jpeg"
    before.write_bytes(b"before")
    chained_after.write_bytes(b"chained")
    ocr_after.write_bytes(b"ocr")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="text_input",
        screenshot_path=str(before),
        end_screenshot_path=str(chained_after),
    )
    next_event = RecordedEvent(
        index=2,
        timestamp_utc="t2",
        kind="click",
        screenshot_path=str(chained_after),
    )
    assert before_screenshot_for_outcome(event) == str(before)
    assert after_screenshot_for_outcome(event, next_event) == str(chained_after)


def test_after_screenshot_for_text_input_falls_back_to_end_without_next(tmp_path: Path) -> None:
    end_only = tmp_path / "event_001_end.jpeg"
    end_only.write_bytes(b"end")
    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="text_input",
        end_screenshot_path=str(end_only),
    )
    assert after_screenshot_for_outcome(event, None) == str(end_only)


@pytest.mark.asyncio
async def test_analyze_recording_session_skips_expected_outcome_by_default(
    tmp_path: Path,
) -> None:
    """Expected outcomes are opt-in; analysis does not auto-infer them."""
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_expected_outcome"
    shots = run_dir / "screenshots"
    shots.mkdir(parents=True)
    before = shots / "event_001.jpeg"
    after = shots / "event_002.jpeg"
    before.write_bytes(b"before-bytes")
    after.write_bytes(b"after-bytes")
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="enter",
            screenshot_path=str(before),
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:01+00:00",
            kind="key_press",
            key="tab",
            screenshot_path=str(after),
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.analyze.infer_expected_outcome",
        new=AsyncMock(return_value="對話框已開啟"),
    ) as outcome_mock:
        report = await analyze_recording_session(run_dir)

    assert report["instructions"] == ["按下 Enter 鍵", "按下 Tab 鍵"]
    assert report["expected_outcomes"] == [None, None]
    first_analysis = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    last_analysis = json.loads(
        (run_dir / "analysis" / "event_002.json").read_text(encoding="utf-8")
    )
    assert first_analysis.get("expected_outcome") is None
    assert first_analysis["use_expected_outcome"] is False
    assert last_analysis["use_expected_outcome"] is False
    assert outcome_mock.await_count == 0


@pytest.mark.asyncio
async def test_analyze_recording_session_enter_skips_window_outcome_by_default(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_enter_window"
    shots = run_dir / "screenshots"
    shots.mkdir(parents=True)
    before = shots / "event_001.jpeg"
    after = shots / "event_002.jpeg"
    before.write_bytes(b"before-bytes")
    after.write_bytes(b"after-bytes")
    (run_dir / "events").mkdir(parents=True)
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="enter",
            screenshot_path=str(before),
            window_change={
                "action": "opened",
                "title": "常用 - 檔案總管",
                "confidence": "medium",
            },
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:01+00:00",
            kind="key_press",
            key="tab",
            screenshot_path=str(after),
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.analyze.infer_expected_outcome",
        new=AsyncMock(return_value="should-not-be-used"),
    ) as outcome_mock:
        report = await analyze_recording_session(run_dir)

    assert report["instructions"] == ["按下 Enter 鍵", "按下 Tab 鍵"]
    assert report["expected_outcomes"] == [None, None]
    first_analysis = json.loads(
        (run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    last_analysis = json.loads(
        (run_dir / "analysis" / "event_002.json").read_text(encoding="utf-8")
    )
    assert first_analysis.get("expected_outcome") is None
    assert first_analysis["use_expected_outcome"] is False
    assert last_analysis["use_expected_outcome"] is False
    assert outcome_mock.await_count == 0


@pytest.mark.asyncio
async def test_analyze_recording_session_uses_final_after_for_last_action(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_final_after"
    shots = run_dir / "screenshots"
    shots.mkdir(parents=True)
    before = shots / "event_001.jpeg"
    final_after = shots / "final_after.jpeg"
    before.write_bytes(b"before-bytes")
    final_after.write_bytes(b"final-after-bytes")
    (run_dir / "events").mkdir(parents=True)
    event = RecordedEvent(
        index=1,
        timestamp_utc="2026-07-30T03:00:00+00:00",
        kind="key_press",
        key="enter",
        screenshot_path=str(before),
    )
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": event.timestamp_utc,
                "stopped_at_utc": event.timestamp_utc,
                "event_count": 1,
                "events": ["events/event_001.json"],
                "final_after_screenshot": "screenshots/final_after.jpeg",
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.analyze.infer_expected_outcome",
        new=AsyncMock(return_value="畫面已捲動"),
    ) as outcome_mock:
        report = await analyze_recording_session(run_dir)

    assert report["expected_outcomes"] == [None]
    assert outcome_mock.await_count == 0


@pytest.mark.asyncio
async def test_analyze_recording_session_drops_multiple_trailing_agent_restores(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_drop_multi_agent_restore"
    shots = run_dir / "screenshots"
    shots.mkdir(parents=True)
    (run_dir / "events").mkdir(parents=True)
    before = shots / "event_001.jpeg"
    restore_shot = shots / "event_002.jpeg"
    before.write_bytes(b"before")
    restore_shot.write_bytes(b"pre-restore-ui")
    events = [
        RecordedEvent(
            index=1,
            timestamp_utc="2026-07-30T03:00:00+00:00",
            kind="key_press",
            key="enter",
            screenshot_path=str(before),
        ),
        RecordedEvent(
            index=2,
            timestamp_utc="2026-07-30T03:00:01+00:00",
            kind="click",
            cursor_xy=(612, 894),
            button="left",
            screenshot_path=str(restore_shot),
            window_change={
                "action": "restored",
                "title": "電腦使用代理",
                "confidence": "medium",
            },
        ),
        RecordedEvent(
            index=3,
            timestamp_utc="2026-07-30T03:00:02+00:00",
            kind="click",
            cursor_xy=(612, 894),
            button="left",
            screenshot_path="",
            window_change={
                "action": "restored",
                "title": "電腦使用代理",
                "confidence": "medium",
            },
        ),
    ]
    event_paths: list[str] = []
    for event in events:
        relative_path = f"events/event_{event.index:03d}.json"
        event_paths.append(relative_path)
        (run_dir / relative_path).write_text(
            json.dumps(event.to_dict(), ensure_ascii=False),
            encoding="utf-8",
        )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": events[0].timestamp_utc,
                "stopped_at_utc": events[-1].timestamp_utc,
                "event_count": len(events),
                "events": event_paths,
            }
        ),
        encoding="utf-8",
    )

    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.analyze.infer_expected_outcome",
        new=AsyncMock(return_value="動作完成"),
    ) as outcome_mock:
        report = await analyze_recording_session(run_dir)

    assert report["recorded"] == 1
    assert report["instructions"] == ["按下 Enter 鍵"]
    assert report["expected_outcomes"] == [None]
    assert not (run_dir / "events" / "event_002.json").exists()
    assert not (run_dir / "events" / "event_003.json").exists()
    final_after = run_dir / "screenshots" / "final_after.jpeg"
    assert final_after.is_file()
    assert final_after.read_bytes() == b"pre-restore-ui"
    session = json.loads((run_dir / "session.json").read_text(encoding="utf-8"))
    assert session["final_after_screenshot"] == "screenshots/final_after.jpeg"
    assert outcome_mock.await_count == 0


def test_format_recording_analysis_done_message_includes_failed_steps() -> None:
    from src.common.ctk_dialogs import format_recording_analysis_done_message

    plain = format_recording_analysis_done_message(
        recorded=4,
        cached=4,
        skipped=0,
        yolo_ocr_failed=0,
    )
    assert plain == (
        "錄製 4 個事件。\n"
        "已寫入快取 4 筆，略過 0 筆。\n"
        "YOLO/OCR 未偵測到目標：0 個步驟。"
    )
    retried = format_recording_analysis_done_message(
        recorded=4,
        cached=4,
        skipped=0,
        yolo_ocr_failed=1,
        yolo_ocr_retried=3,
        yolo_ocr_recovered=2,
    )
    assert "YOLO/OCR 未偵測到目標：1 個步驟" in retried
    assert "已自動重新偵測 3 個，修復 2 個" in retried
    cancelled = format_recording_analysis_done_message(recorded=1, cached=0, skipped=0)
    assert "YOLO/OCR" not in cancelled


def test_format_analysis_timing_summary_includes_phase_percent_and_slowest() -> None:
    from src.common.ctk_dialogs import (
        format_analysis_timing_summary,
        parse_analysis_timing_phases,
    )

    assert format_analysis_timing_summary(None) == ""
    assert format_analysis_timing_summary({}) == ""
    assert parse_analysis_timing_phases(None)["phases"] == []
    assert parse_analysis_timing_phases({})["phases"] == []

    payload = {
        "duration_seconds": 10.0,
        "summary": {
            "total_seconds": 10.0,
            "vision_seconds": 8.0,
            "instruction_seconds": 1.5,
            "assemble_seconds": 0.5,
        },
    }
    parsed = parse_analysis_timing_phases(payload)
    assert parsed["total"] == 10.0
    assert parsed["phases"][0]["label"] == "視覺階段"
    assert parsed["phases"][0]["pct"] == 80
    assert parsed["phases"][0]["fraction"] == 0.8
    assert parsed["slowest"] == {"label": "視覺階段", "seconds": 8.0}

    text = format_analysis_timing_summary(payload)
    assert "總長 10.00s" in text
    assert "視覺階段 8.00s (80%)" in text
    assert "指令生成 1.50s (15%)" in text
    assert "寫入分析 0.50s (5%)" in text
    assert "最慢階段：視覺階段 8.00s" in text


def test_collect_recording_analysis_timing_rows_maps_time_profile(tmp_path: Path) -> None:
    from src.common.ctk_dialogs import (
        collect_recording_analysis_timing_rows,
        format_event_timing_table,
    )

    analysis = tmp_path / "analysis"
    analysis.mkdir()
    (analysis / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「搜尋」按鈕",
                "time_profile": [
                    {
                        "kind": "vision",
                        "label": "Vision prep",
                        "duration_seconds": 1.25,
                        "findall_s": 0.312,
                    },
                    {
                        "kind": "instruction",
                        "label": "Instruction build",
                        "duration_seconds": 0.8,
                    },
                    {
                        "kind": "assemble",
                        "label": "Write analysis JSON",
                        "duration_seconds": 0.1,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (analysis / "event_002.json").write_text(
        json.dumps(
            {
                "event_index": 2,
                "instruction": "按下 Enter 鍵",
                "time_profile": [
                    {
                        "kind": "vision",
                        "duration_seconds": 0.05,
                    },
                    {
                        "kind": "instruction",
                        "duration_seconds": 0.01,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rows = collect_recording_analysis_timing_rows(tmp_path)
    assert len(rows) == 2
    assert rows[0]["index"] == 1
    assert rows[0]["instruction"] == "點擊「搜尋」按鈕"
    assert "findall" not in rows[0]
    assert rows[0]["vision"] == 1.25
    assert rows[0]["instruction_s"] == 0.8
    assert rows[0]["assemble"] == 0.1
    assert rows[0]["total"] == 2.15
    assert rows[1]["index"] == 2
    assert rows[1]["total"] == 0.06

    table = format_event_timing_table(rows)
    assert "各事件分析耗時" in table
    assert "FindAll" not in table
    assert any(line.startswith("*") and "點擊「搜尋」按鈕" in line for line in table.splitlines())
    assert "最慢事件：#1 2.15s" in table
    assert "按下 Enter 鍵" in table


def _write_click_recording(run_dir: Path, *, yolo_error: str | None) -> None:
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "yolo_ocr").mkdir()
    event = RecordedEvent(
        index=1,
        timestamp_utc="2026-09-23T08:00:00+00:00",
        kind="click",
        cursor_xy=(56, 48),
        button="left",
        screenshot_path="",
    )
    (run_dir / "events" / "event_001.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "started_at_utc": event.timestamp_utc,
                "stopped_at_utc": event.timestamp_utc,
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )
    payload: dict[str, object] = {
        "event_index": 1,
        "candidates": [],
        "detection_count": 0,
    }
    if yolo_error:
        payload["yolo_error"] = yolo_error
    (run_dir / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_analyze_recording_session_retries_failed_yolo_ocr(tmp_path: Path) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_yolo_retry"
    _write_click_recording(run_dir, yolo_error="Triton infer timed out after 20s")
    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    candidates = [
        {
            "bbox": [40, 40, 32, 16],
            "center": [56, 48],
            "class_name": "text",
            "text": "搜尋",
        }
    ]

    def fake_yolo(event, *, run_dir, persist_debug=True):
        del persist_debug
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(
                {
                    "event_index": event.index,
                    "candidates": candidates,
                    "detection_count": 1,
                    "candidate_text": "搜尋",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return {
            "used_vision": True,
            "candidate_text": "搜尋",
            "candidates": candidates,
            "detection_count": 1,
            "local_cursor": (56, 48),
        }

    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.orchestrator.analyze_event_to_cache",
        new=AsyncMock(return_value={"instruction": "將滑鼠移到目標，並點擊滑鼠一下。"}),
    ), patch(
        "src.recorder.orchestrator.run_pointer_event_yolo_ocr",
        fake_yolo,
    ):
        report = await analyze_recording_session(run_dir)

    assert report["yolo_ocr_retried"] == 1
    assert report["yolo_ocr_recovered"] == 1
    assert report["yolo_ocr_failed"] == 0
    assert "搜尋" in report["instructions"][0]
    analysis = json.loads((run_dir / "analysis" / "event_001.json").read_text(encoding="utf-8"))
    assert "搜尋" in analysis["instruction"]
    html = (run_dir / "recording_steps.html").read_text(encoding="utf-8")
    assert "YOLO/OCR 未偵測到目標" not in html


@pytest.mark.asyncio
async def test_analyze_recording_session_keeps_yolo_failure_after_retry(
    tmp_path: Path,
) -> None:
    from src.common.run_state import reset_run_state_manager

    reset_run_state_manager()
    run_dir = tmp_path / "screen_record_yolo_retry_fail"
    _write_click_recording(run_dir, yolo_error="Triton infer timed out after 20s")
    no_vision = {"used_vision": False, "candidate_text": "", "local_cursor": None}
    original = "將滑鼠移到目標，並點擊滑鼠一下。"

    def fake_yolo(event, *, run_dir, persist_debug=True):
        del persist_debug
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(
                {
                    "event_index": event.index,
                    "candidates": [],
                    "detection_count": 0,
                    "yolo_error": "Triton infer timed out after 20s",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return {
            "used_vision": False,
            "candidate_text": "",
            "candidates": [],
            "detection_count": 0,
            "yolo_error": "Triton infer timed out after 20s",
            "local_cursor": (56, 48),
        }

    with patch(
        "src.recorder.orchestrator.build_vision_context",
        new=AsyncMock(return_value=no_vision),
    ), patch(
        "src.recorder.orchestrator.analyze_event_to_cache",
        new=AsyncMock(return_value={"instruction": original}),
    ), patch(
        "src.recorder.orchestrator.run_pointer_event_yolo_ocr",
        fake_yolo,
    ):
        report = await analyze_recording_session(run_dir)

    assert report["yolo_ocr_retried"] == 1
    assert report["yolo_ocr_recovered"] == 0
    assert report["yolo_ocr_failed"] == 1
    assert report["instructions"] == [original]
    html = (run_dir / "recording_steps.html").read_text(encoding="utf-8")
    assert "YOLO/OCR 未偵測到目標" in html


def test_rebuild_pointer_instruction_efp_input_with_nested_icon_names_textbox() -> None:
    """UIA path names the EFP textbox (plus offset), never the OCR icon inside it."""
    from uia_primary_fixture import EFP_NAME, ICON_LABEL, uia_vision

    event = RecordedEvent(
        index=2, timestamp_utc="t", kind="click", button="left", click_count=1
    )
    instruction = rebuild_pointer_instruction(event, uia_vision(with_twin=False))
    assert instruction is not None
    assert instruction.startswith("（UIA）將滑鼠移到「" + EFP_NAME + "」輸入欄")
    assert "左方18個像素的位置" in instruction
    target_part = instruction.split("（", 2)[-1].split("）", 1)[0]
    assert ICON_LABEL not in instruction.split("左方18個像素的位置")[0]
    # The EFP textbox is not listed as a landmark of itself.
    assert target_part.count(EFP_NAME) == 0
