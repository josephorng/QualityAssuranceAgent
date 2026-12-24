"""Recorder analyze tests: caption roles and whole-session analysis."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.recorder.analyze import (
    analyze_event_to_cache,
    caption_role_from_recorded_event,
    instruction_for_caption_button_click,
)
from src.recorder.models import RecordedEvent
from src.recorder.orchestrator import (
    _elapsed_seconds,
    _llm_max_workers,
    _vision_max_workers,
    analyze_recording_session,
    prepare_event_vision,
)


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
