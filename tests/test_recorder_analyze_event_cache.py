"""Recorder analyze tests: per-event cache analysis, outcomes, and rebuilt pointer instructions."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.recorder.analyze import (
    after_screenshot_for_outcome,
    analyze_event_to_cache,
    before_screenshot_for_outcome,
    infer_expected_outcome,
    rebuild_pointer_instruction,
)
from src.recorder.models import RecordedEvent
from src.recorder.orchestrator import (
    analyze_recording_session,
)
from recorder_analyze_support import (
    _VISION_WITH_NEARBY,
    _write_click_recording,
)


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
