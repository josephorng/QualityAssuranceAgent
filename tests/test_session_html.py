from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from src.common import settings as settings_module
from src.common.io_utils import imread_bgr
from src.common.run_state import step_artifact_name
from src.common.session_html import (
    _typed_text_candidates,
    recording_html_path,
    runs_index_html_path,
    session_html_path,
    write_recording_html_from_run,
    write_runs_index_html,
    write_session_html_from_run,
)


def _make_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color=(20, 120, 200)).save(path)
    return path


def _make_jpeg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), color=(20, 120, 200)).save(path, format="JPEG")
    return path


def _write_recording_fixture(
    run_root: Path,
    *,
    with_analysis: bool = True,
    with_html: bool = False,
) -> Path:
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "events").mkdir(exist_ok=True)
    (run_root / "screenshots").mkdir(exist_ok=True)
    shot = _make_jpeg(run_root / "screenshots" / "event_001.jpeg")
    event = {
        "index": 1,
        "timestamp_utc": "2026-07-21T04:00:00+00:00",
        "kind": "click",
        "cursor_xy": [10, 20],
        "screenshot_path": str(shot),
        "text": None,
    }
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(event, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:30+00:00",
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )
    if with_analysis:
        (run_root / "analysis").mkdir(exist_ok=True)
        (run_root / "analysis" / "event_001.json").write_text(
            json.dumps({"event_index": 1, "instruction": "點擊「搜尋」按鈕"}, ensure_ascii=False),
            encoding="utf-8",
        )
        (run_root / "report.json").write_text(
            json.dumps(
                {
                    "run_id": run_root.name,
                    "recorded": 1,
                    "processed": 1,
                    "cached": 1,
                    "skipped": 0,
                    "cancelled": False,
                    "errors": [],
                    "instructions": ["點擊「搜尋」按鈕"],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    if with_html:
        (run_root / "recording_steps.html").write_text("<html></html>", encoding="utf-8")
    return run_root


_HAND_CSV_FIELDS = [
    "timestamp",
    "action",
    "args",
    "ok",
    "screenshot_name",
    "screenshot_before_path",
    "screenshot_after_path",
    "message",
]


def _write_step(
    run_root: Path,
    *,
    transcript_counter: int,
    script_step_index: int,
    goal: str,
    started_at: str,
    finished_at: str,
) -> None:
    steps_dir = run_root / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "messages": [],
        "step_timing": {
            "started_at_utc": started_at,
            "finished_at_utc": finished_at,
            "duration_seconds": 10.0,
            "status": "completed",
            "step_index": script_step_index,
            "goal": goal,
        },
    }
    (steps_dir / step_artifact_name(transcript_counter, script_step_index)).write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def _write_hand_csv(run_root: Path, rows: list[dict], *, header: bool = True) -> Path:
    run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "hand.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_HAND_CSV_FIELDS)
        if header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def test_write_session_html_renders_all_steps(tmp_path: Path) -> None:
    run_root = tmp_path / "task_html"
    before = _make_png(run_root / "eye" / "before.png")
    after = _make_png(run_root / "eye" / "after.png")

    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "click",
                "args": {"button": "left", "instruction": "搜尋欄"},
                "ok": True,
                "screenshot_name": str(before),
                "screenshot_before_path": str(before),
                "screenshot_after_path": str(after),
                "message": "executed",
            },
            {
                "timestamp": "2026-06-11T06:00:05+00:00",
                "action": "type_text",
                "args": {"text": "hello"},
                "ok": False,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "failed",
            },
        ],
    )

    path = write_session_html_from_run(run_root)

    assert path == session_html_path(run_root)
    html = path.read_text(encoding="utf-8")

    assert html.startswith("<!DOCTYPE html>")
    assert "<h1>task_html</h1>" in html
    assert "動作 1：click" in html
    assert "動作 2：type_text" in html
    assert 'id="add-step-dialog"' not in html
    assert "data-event-index" not in html
    assert '<a href="../index.html#runs">← 報告列表</a>' in html
    assert 'class="delete-page"' in html
    assert 'data-kind-label="報告"' in html
    assert 'data-index-href="../index.html#runs"' in html
    assert "/api/runs/" in html
    assert 'button.delete-page' in html
    assert html.count('class="instruction-group"') == 1
    assert '<span class="instruction-number">1.</span>' in html
    assert "手部動作" in html
    assert html.count('<details class="args"><summary>參數</summary>') == 2
    assert "<th>button</th><td>left</td>" in html
    assert "<dt>指令</dt><dd>搜尋欄</dd>" in html
    assert "<th>text</th><td>hello</td>" in html
    assert "<details open" not in html
    assert "成功" in html
    assert "失敗" in html
    # first step references screenshots relative to the run folder
    assert 'src="eye/before.png"' in html
    assert 'src="eye/after.png"' in html
    # second step has no screenshots
    assert "無螢幕截圖" in html
    assert 'id="step-1"' in html
    frames = _playback_frames(html)
    assert frames == [
        {
            "src": "eye/after.png",
            "label": "手部動作 · click",
            "anchor": "step-1",
            "step": 1,
        },
    ]
    playback_json = html.split('id="recording-playback-frames"', 1)[1].split("</script>", 1)[0]
    assert "type_text" not in playback_json


def test_write_session_html_playback_skips_duplicate_final_after(tmp_path: Path) -> None:
    run_root = tmp_path / "task_playback_same_shot"
    shot = _make_png(run_root / "eye" / "only.png")
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "click",
                "args": {},
                "ok": True,
                "screenshot_name": str(shot),
                "screenshot_before_path": "",
                "screenshot_after_path": str(shot),
                "message": "",
            },
        ],
    )

    frames = _playback_frames(write_session_html_from_run(run_root).read_text(encoding="utf-8"))
    assert frames == [
        {
            "src": "eye/only.png",
            "label": "手部動作 · click",
            "anchor": "step-1",
            "step": 1,
        }
    ]


def test_write_session_html_playback_separates_move_and_click(tmp_path: Path) -> None:
    run_root = tmp_path / "task_playback_move_click"
    shared_before = _make_png(run_root / "eye" / "before.png")
    moved = _make_png(run_root / "eye" / "moved.png")
    clicked = _make_png(run_root / "eye" / "clicked.png")
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "move_mouse",
                "args": {"instruction": "「搜尋」文字"},
                "ok": True,
                "screenshot_name": str(shared_before),
                "screenshot_before_path": str(shared_before),
                "screenshot_after_path": str(moved),
                "message": "executed",
            },
            {
                "timestamp": "2026-06-11T06:00:01+00:00",
                "action": "click",
                "args": {"button": "left"},
                "ok": True,
                "screenshot_name": str(shared_before),
                "screenshot_before_path": str(shared_before),
                "screenshot_after_path": str(clicked),
                "message": "executed",
            },
        ],
    )

    frames = _playback_frames(write_session_html_from_run(run_root).read_text(encoding="utf-8"))
    assert frames == [
        {
            "src": "eye/moved.png",
            "label": "手部動作 · move_mouse",
            "anchor": "step-1",
            "step": 1,
        },
        {
            "src": "eye/clicked.png",
            "label": "手部動作 · click",
            "anchor": "step-1",
            "step": 1,
        },
    ]


def test_write_session_html_groups_hand_operations_by_user_instruction(tmp_path: Path) -> None:
    run_root = tmp_path / "task_grouped"
    _write_step(
        run_root,
        transcript_counter=0,
        script_step_index=0,
        goal="最小化所有視窗。",
        started_at="2026-06-11T06:00:00+00:00",
        finished_at="2026-06-11T06:00:10+00:00",
    )
    _write_step(
        run_root,
        transcript_counter=1,
        script_step_index=0,
        goal="點擊「資料夾」圖示",
        started_at="2026-06-11T06:00:11+00:00",
        finished_at="2026-06-11T06:00:20+00:00",
    )
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:05+00:00",
                "action": "minimize_windows",
                "args": {"instruction": "最小化所有視窗"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            },
            {
                "timestamp": "2026-06-11T06:00:12+00:00",
                "action": "move_mouse",
                "args": {"instruction": "「資料夾」圖示"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            },
            {
                "timestamp": "2026-06-11T06:00:15+00:00",
                "action": "click",
                "args": {"instruction": "「資料夾」圖示"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            },
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert html.count('class="instruction-group"') == 2
    assert '<span class="instruction-number">1.</span>' in html
    assert '<span class="instruction-number">2.</span>' in html
    assert "最小化所有視窗。" in html
    assert "點擊「資料夾」圖示" in html
    assert html.index("最小化所有視窗。") < html.index("點擊「資料夾」圖示")
    assert html.index('instruction-number">1.') < html.index("最小化所有視窗。")
    assert html.index('instruction-number">2.') < html.index("點擊「資料夾」圖示")
    assert html.index("最小化所有視窗。") < html.index("動作 1：minimize_windows")
    assert html.index("點擊「資料夾」圖示") < html.index("動作 2：move_mouse")
    assert "動作 3：click" in html
    assert "<details open" not in html


def test_write_session_html_includes_verification_result(tmp_path: Path) -> None:
    run_root = tmp_path / "task_verify_html"
    _write_step(
        run_root,
        transcript_counter=0,
        script_step_index=0,
        goal="點擊「搜尋」",
        started_at="2026-06-11T06:00:00+00:00",
        finished_at="2026-06-11T06:00:10+00:00",
    )
    step_path = run_root / "steps" / step_artifact_name(0, 0)
    payload = json.loads(step_path.read_text(encoding="utf-8"))
    payload["step_timing"].update(
        {
            "status": "verify_failed",
            "expected_outcome": "搜尋介面已開啟。",
            "verify": {
                "accomplished": False,
                "branch": "retry",
                "target_step": None,
                "clearly_unmet": True,
                "reason": "Search panel is still closed",
            },
        }
    )
    step_path.write_text(json.dumps(payload), encoding="utf-8")
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:05+00:00",
                "action": "click",
                "args": {"instruction": "「搜尋」"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert '<span class="badge fail">retry</span>' in html
    assert 'session-verify-title">驗證結果' in html
    assert "<dt>Status</dt><dd>verify_failed</dd>" in html
    assert "預期結果：搜尋介面已開啟。" in html
    assert "session-expected-outcome" not in html
    assert "<dt>Accomplished</dt><dd>false</dd>" in html
    assert "<dt>Branch</dt><dd>retry</dd>" in html
    assert "<dt>Clearly unmet</dt><dd>true</dd>" in html
    assert "<dt>Reason</dt><dd>Search panel is still closed</dd>" in html
    assert "動作 1：click" in html
    assert "<dt>Expected</dt>" not in html


def test_write_session_html_shows_baseline_and_live_verify_shots(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    recordings_root = tmp_path / "recordings"
    run_root = runs_root / "task_baseline_html"
    recording = recordings_root / "demo_rec"
    live = _make_png(run_root / "eye" / "live_verify.png")
    baseline = _make_jpeg(recording / "screenshots" / "event_003.jpeg")
    foreign_live = Path(
        r"C:\OtherMachine\ComputerUseAgent\runs\task_baseline_html\eye\live_verify.png"
    )
    foreign_baseline = Path(
        r"C:\OtherMachine\ComputerUseAgent\recordings\demo_rec\screenshots\event_003.jpeg"
    )

    _write_step(
        run_root,
        transcript_counter=0,
        script_step_index=0,
        goal="輸入「winmaster7 console」",
        started_at="2026-06-11T06:00:00+00:00",
        finished_at="2026-06-11T06:00:10+00:00",
    )
    step_path = run_root / "steps" / step_artifact_name(0, 0)
    payload = json.loads(step_path.read_text(encoding="utf-8"))
    payload["verification"] = [
        {
            "role": "user",
            "content": "Compare two screenshots only.",
            "images": [str(foreign_live), str(foreign_baseline)],
        },
        {
            "role": "assistant",
            "content": '{"match":false,"confidence":"high","reason":"mismatch"}',
        },
    ]
    payload["step_timing"].update(
        {
            "status": "completed",
            "verify": {
                "accomplished": True,
                "branch": "advance",
                "target_step": None,
                "clearly_unmet": False,
                "reason": "advanced after baseline mismatch recovery",
                "baseline_after_path": str(foreign_baseline),
            },
        }
    )
    step_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:05+00:00",
                "action": "type_text",
                "args": {"text": "winmaster7 console"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert "錄製基準截圖（after）" in html
    assert "驗證時截圖（即時）" in html
    assert 'src="eye/live_verify.png"' in html
    assert 'src="../../recordings/demo_rec/screenshots/event_003.jpeg"' in html
    assert baseline.exists()
    assert "OtherMachine" not in html
    verify_panel = html.split('session-verify-title">驗證結果', 1)[1].split(
        '<ul class="hand-ops"', 1
    )[0]
    assert "file://" not in verify_panel
    assert "event_003.jpeg" in verify_panel


def _write_playback_recording(recording: Path, instructions: list[str]) -> None:
    """Recording fixture with verification switched off for every step."""
    (recording / "events").mkdir(parents=True, exist_ok=True)
    event_names: list[str] = []
    for index, instruction in enumerate(instructions, start=1):
        shot = _make_jpeg(recording / "screenshots" / f"event_{index:03d}.jpeg")
        (recording / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T04:0{index}:00+00:00",
                    "kind": "click",
                    "cursor_xy": [10, 20],
                    "screenshot_path": str(shot),
                    "text": None,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        event_names.append(f"events/event_{index:03d}.json")
        (recording / "analysis").mkdir(exist_ok=True)
        (recording / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "event_index": index,
                    "instruction": instruction,
                    "use_expected_outcome": False,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    final_after = _make_jpeg(recording / "screenshots" / "final_after.jpeg")
    (recording / "session.json").write_text(
        json.dumps(
            {
                "run_id": recording.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:05:00+00:00",
                "event_count": len(instructions),
                "events": event_names,
                "final_after_screenshot": str(final_after),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_write_session_html_shows_recording_baseline_when_verify_skipped(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = runs_root / "task_skipped_verify"
    recording = tmp_path / "recordings" / "demo_rec"
    instructions = ["點擊「搜尋」", "輸入「hello」"]
    _write_playback_recording(recording, instructions)

    first_after = _make_png(run_root / "eye" / "after_1.png")
    second_after = _make_png(run_root / "eye" / "after_2.png")
    timestamps = ["2026-06-11T06:00:05+00:00", "2026-06-11T06:00:15+00:00"]
    for index, (instruction, timestamp) in enumerate(zip(instructions, timestamps)):
        _write_step(
            run_root,
            transcript_counter=index,
            script_step_index=index,
            goal=instruction,
            started_at=timestamp,
            finished_at=timestamp,
        )
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": timestamps[0],
                "action": "click",
                "args": {"instruction": "「搜尋」"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": str(first_after),
                "message": "executed",
            },
            {
                "timestamp": timestamps[1],
                "action": "type_text",
                "args": {"text": "hello"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": str(second_after),
                "message": "executed",
            },
        ],
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                # Relocated machine path: only the recording folder name still matches.
                "script_path": r"C:\OtherMachine\ComputerUseAgent\recordings\demo_rec",
                "script_name": "demo_rec",
                "steps": [
                    {
                        "transcript_counter": index,
                        "script_step_index": index,
                        "goal": instruction,
                    }
                    for index, instruction in enumerate(instructions)
                ],
                "tool_results": [
                    {
                        "transcript_counter": index,
                        "script_step_index": index,
                        "timestamp_utc": timestamp,
                    }
                    for index, timestamp in enumerate(timestamps)
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert html.count("錄製基準截圖（after）") == 4
    assert "執行後截圖（即時）" in html
    assert "驗證時截圖（即時）" not in html
    # Step 1 compares against the next event's before shot; the last step uses final_after.
    assert 'src="../../recordings/demo_rec/screenshots/event_002.jpeg"' in html
    assert 'src="../../recordings/demo_rec/screenshots/final_after.jpeg"' in html
    assert 'src="eye/after_1.png"' in html
    assert 'src="eye/after_2.png"' in html
    assert "OtherMachine" not in html


def test_write_session_html_shows_recording_verify_conditions(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = runs_root / "task_verify_conditions"
    recording = tmp_path / "recordings" / "demo_rec"
    instructions = ["點擊「搜尋」", "輸入「hello」"]
    _write_playback_recording(recording, instructions)
    (recording / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": instructions[0],
                "use_expected_outcome": False,
                "expected_outcome": "搜尋介面已開啟",
                "window_verify": {
                    "disappeared": [
                        {
                            "class_name": "Popup",
                            "title": "快顯主機",
                            "process_name": "explorer.exe",
                        },
                        {
                            "class_name": "CabinetWClass",
                            "title": "檔案總管",
                            "process_name": "explorer.exe",
                        },
                    ],
                    "foreground": {
                        "class_name": "ApplicationManager_DesktopShellWindow",
                        "title": "",
                        "process_name": "explorer.exe",
                    },
                    "click_window": {
                        "class_name": "Shell_TrayWnd",
                        "title": "",
                        "process_name": "explorer.exe",
                    },
                },
                "window_verify_disabled": ["disappeared:0", "click_window"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "analysis" / "event_002.json").write_text(
        json.dumps(
            {
                "event_index": 2,
                "instruction": instructions[1],
                "use_expected_outcome": True,
                "expected_outcome": "輸入欄顯示 hello",
                "window_verify": {
                    "focused": {"name": "位址列", "value": "hello"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    timestamps = ["2026-06-11T06:00:05+00:00", "2026-06-11T06:00:15+00:00"]
    for index, (instruction, timestamp) in enumerate(zip(instructions, timestamps)):
        _write_step(
            run_root,
            transcript_counter=index,
            script_step_index=index,
            goal=instruction,
            started_at=timestamp,
            finished_at=timestamp,
        )
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": timestamps[0],
                "action": "click",
                "args": {"instruction": "「搜尋」"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            },
            {
                "timestamp": timestamps[1],
                "action": "type_text",
                "args": {"text": "hello"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            },
        ],
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "script_path": str(recording),
                "steps": [
                    {
                        "transcript_counter": index,
                        "script_step_index": index,
                        "goal": instruction,
                    }
                    for index, instruction in enumerate(instructions)
                ],
                "tool_results": [
                    {
                        "transcript_counter": index,
                        "script_step_index": index,
                        "timestamp_utc": timestamp,
                    }
                    for index, timestamp in enumerate(timestamps)
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    step_one = html.split('id="step-1"', 1)[1].split('id="step-2"', 1)[0]
    step_two = html.split('id="step-2"', 1)[1]
    assert 'class="verify-conditions"' in step_one
    assert "is-readonly" not in step_one
    assert 'data-run-id="demo_rec"' in step_one
    assert 'data-event-index="1"' in step_one
    assert 'data-kind="click"' in step_one
    assert 'class="apply-step-instruction"' in step_one
    assert 'class="delete-instruction"' in step_one
    assert 'class="add-instruction"' in step_one
    assert 'class="use-expected-outcome"' in step_one
    assert "驗證條件" in step_one
    assert "視窗消失" in step_one
    assert "快顯主機" in step_one
    assert "檔案總管" in step_one
    assert "前景視窗" in step_one
    assert "ApplicationManager_DesktopShellWindow" in step_one
    assert "點擊視窗" in step_one
    assert "畫面預期結果" in step_one
    assert "搜尋介面已開啟" in step_one
    assert 'data-verify-key="disappeared" data-verify-index="0">' in step_one
    assert 'data-verify-key="disappeared" data-verify-index="1" checked>' in step_one
    assert 'data-verify-key="foreground" checked>' in step_one
    assert 'data-verify-key="click_window">' in step_one
    assert 'data-verify-key="expected_outcome">' in step_one
    assert "焦點元素" in step_two
    assert "位址列" in step_two
    assert "輸入欄顯示 hello" in step_two
    assert 'data-verify-key="expected_outcome" checked>' in step_two
    assert 'data-event-index="2"' in step_two
    assert 'is-mismatch"' not in html
    assert 'class="instruction-verify-miss"' not in html
    assert 'id="add-step-dialog"' in html
    assert 'class="recording-toolbar" data-run-id="demo_rec"' in html
    assert "此執行來自錄製" in html


def _verify_condition_row(html: str, key: str, index: int | None = None) -> str:
    needle = f'data-verify-key="{key}"'
    if index is not None:
        needle += f' data-verify-index="{index}"'
    key_at = html.find(needle)
    assert key_at >= 0
    start = html.rfind('<li class="verify-condition-row', 0, key_at)
    end = html.find("</li>", key_at)
    return html[start:end]


def test_write_session_html_highlights_mismatched_verify_condition(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = runs_root / "task_verify_mismatch"
    recording = tmp_path / "recordings" / "demo_rec"
    instructions = ["點擊「搜尋」", "開啟 Word", "確認搜尋介面"]
    _write_playback_recording(recording, instructions)
    (recording / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": instructions[0],
                "use_expected_outcome": False,
                "window_verify": {
                    "disappeared": [
                        {
                            "class_name": "Popup",
                            "title": "快顯主機",
                            "process_name": "explorer.exe",
                        }
                    ],
                    "foreground": {
                        "class_name": "ApplicationManager_DesktopShellWindow",
                        "title": "",
                        "process_name": "explorer.exe",
                    },
                    "click_window": {
                        "class_name": "Shell_TrayWnd",
                        "title": "",
                        "process_name": "explorer.exe",
                    },
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "analysis" / "event_002.json").write_text(
        json.dumps(
            {
                "event_index": 2,
                "instruction": instructions[1],
                "use_expected_outcome": False,
                "window_verify": {
                    "disappeared": [
                        {
                            "class_name": "Popup",
                            "title": "快顯主機",
                            "process_name": "explorer.exe",
                        },
                        {
                            "class_name": "CabinetWClass",
                            "title": "檔案總管",
                            "process_name": "explorer.exe",
                        },
                    ],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "analysis" / "event_003.json").write_text(
        json.dumps(
            {
                "event_index": 3,
                "instruction": instructions[2],
                "use_expected_outcome": True,
                "expected_outcome": "搜尋介面已開啟",
                "window_verify": {"focused": {"name": "搜尋", "value": ""}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    reasons = [
        (
            "verify_failed",
            "window verify missed foreground: "
            "{'class_name': 'ApplicationManager_DesktopShellWindow', "
            "'title': '', 'process_name': 'explorer.exe'}",
        ),
        ("verify_failed", "window verify missed disappeared: 檔案總管"),
        ("verify_failed", "Search panel is still closed"),
    ]
    timestamps = [
        "2026-06-11T06:00:05+00:00",
        "2026-06-11T06:00:15+00:00",
        "2026-06-11T06:00:25+00:00",
    ]
    for index, (instruction, timestamp, (status, reason)) in enumerate(
        zip(instructions, timestamps, reasons)
    ):
        _write_step(
            run_root,
            transcript_counter=index,
            script_step_index=index,
            goal=instruction,
            started_at=timestamp,
            finished_at=timestamp,
        )
        step_path = run_root / "steps" / step_artifact_name(index, index)
        payload = json.loads(step_path.read_text(encoding="utf-8"))
        payload["step_timing"].update(
            {
                "status": status,
                "verify": {
                    "accomplished": False,
                    "branch": "retry",
                    "target_step": None,
                    "clearly_unmet": True,
                    "reason": reason,
                },
            }
        )
        step_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": timestamp,
                "action": "click",
                "args": {"instruction": instruction},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
            for instruction, timestamp in zip(instructions, timestamps)
        ],
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "script_path": str(recording),
                "steps": [
                    {
                        "transcript_counter": index,
                        "script_step_index": index,
                        "goal": instruction,
                    }
                    for index, instruction in enumerate(instructions)
                ],
                "tool_results": [
                    {
                        "transcript_counter": index,
                        "script_step_index": index,
                        "timestamp_utc": timestamp,
                    }
                    for index, timestamp in enumerate(timestamps)
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    step_one = html.split('id="step-1"', 1)[1].split('id="step-2"', 1)[0]
    step_two = html.split('id="step-2"', 1)[1].split('id="step-3"', 1)[0]
    step_three = html.split('id="step-3"', 1)[1]

    foreground = _verify_condition_row(step_one, "foreground")
    click_window = _verify_condition_row(step_one, "click_window")
    assert "is-mismatch" in foreground
    assert "is-mismatch" not in click_window
    assert "不符：前景視窗" in step_one
    assert "ApplicationManager_DesktopShellWindow" in step_one

    missed = _verify_condition_row(step_two, "disappeared", 1)
    kept = _verify_condition_row(step_two, "disappeared", 0)
    assert "is-mismatch" in missed
    assert "is-mismatch" not in kept
    assert "不符：視窗消失 · 檔案總管" in step_two

    outcome = _verify_condition_row(step_three, "expected_outcome")
    focused = _verify_condition_row(step_three, "focused")
    assert "is-mismatch" in outcome
    assert "is-mismatch" not in focused
    assert "不符：畫面預期結果" in step_three


def test_write_session_html_skips_baseline_when_step_goal_shifted(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = runs_root / "task_shifted_script"
    recording = tmp_path / "recordings" / "demo_rec"
    _write_playback_recording(recording, ["點擊「搜尋」", "輸入「hello」"])

    after = _make_png(run_root / "eye" / "after_1.png")
    timestamp = "2026-06-11T06:00:05+00:00"
    _write_step(
        run_root,
        transcript_counter=0,
        script_step_index=0,
        goal="點擊「設定」",
        started_at=timestamp,
        finished_at=timestamp,
    )
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": timestamp,
                "action": "click",
                "args": {"instruction": "「設定」"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": str(after),
                "message": "executed",
            }
        ],
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "script_path": str(recording),
                "script_name": "demo_rec",
                "steps": [
                    {"transcript_counter": 0, "script_step_index": 0, "goal": "點擊「設定」"}
                ],
                "tool_results": [
                    {
                        "transcript_counter": 0,
                        "script_step_index": 0,
                        "timestamp_utc": timestamp,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert "錄製基準截圖（after）" not in html
    assert "執行後截圖（即時）" not in html


def test_write_session_html_merges_smart_cycle_with_executed_tools(tmp_path: Path) -> None:
    run_root = tmp_path / "smart_20260730_090228_245442"
    timestamp = "2026-07-30T09:02:46+00:00"
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": timestamp,
                "action": "double_click",
                "args": {"instruction": "Telegram 圖示"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "smart_goal": "Send a message",
                "smart_cycles": [
                    {
                        "cycle": 1,
                        "plan": {
                            "instruction": "double_click(Telegram 圖示)",
                            "expected_outcome": "Telegram opens",
                            "rationale": "Open Telegram first",
                        },
                        "act": {"ok": True, "reason": "Actor completed"},
                        "verify": {
                            "branch": "advance",
                            "reason": "Telegram is visible",
                            "updated_state": "Telegram is open",
                        },
                    },
                    {
                        "cycle": 2,
                        "plan": {
                            "status": "completed",
                            "rationale": "The goal is complete",
                        },
                        "act": None,
                        "verify": None,
                    },
                ],
                "steps": [
                    {
                        "transcript_counter": 0,
                        "script_step_index": 0,
                        "goal": "double_click(Telegram 圖示)",
                    }
                ],
                "tool_results": [
                    {
                        "transcript_counter": 0,
                        "script_step_index": 0,
                        "timestamp_utc": timestamp,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert html.count('class="instruction-group"') == 2
    assert html.count("Executed tools (1)") == 1
    assert "Open Telegram first" in html
    assert "Telegram opens" in html
    assert "Actor completed" in html
    assert "Telegram is visible" in html
    assert "Telegram is open" in html
    assert "動作 1：double_click" in html
    assert 'href="../index.html#smart"' in html
    assert 'class="delete-page"' in html
    assert 'data-kind-label="報告"' in html
    assert 'data-index-href="../index.html#smart"' in html
    first_cycle_end = html.index("</details>", html.index("Open Telegram first"))
    assert html.index("動作 1：double_click") < first_cycle_end
    assert html.index("The goal is complete") > first_cycle_end


def test_write_session_html_shows_instruction_above_status(tmp_path: Path) -> None:
    run_root = tmp_path / "task_instruction"
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "click",
                "args": {"button": "left", "instruction": "點擊「搜尋」欄位"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert "<dt>指令</dt><dd>點擊「搜尋」欄位</dd>" in html
    assert html.index("點擊「搜尋」欄位") < html.index("<dt>狀態</dt>")
    assert "<th>instruction</th>" not in html
    assert "動作 1：click" in html


def test_write_session_html_omits_instruction_when_absent(tmp_path: Path) -> None:
    run_root = tmp_path / "task_no_instruction"
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "press_key",
                "args": {"key": "enter"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert "<dt>指令</dt>" not in html


def test_write_session_html_formats_timestamp(tmp_path: Path) -> None:
    run_root = tmp_path / "task_time"
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-07-17T06:30:32.126232+00:00",
                "action": "click",
                "args": {"button": "left"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    # Raw ISO artifacts should be gone, replaced by a readable form. The exact wall-clock value
    # depends on the local timezone, so assert on the format rather than a fixed date.
    assert "2026-07-17T06:30:32.126232+00:00" not in html
    assert ".126232" not in html
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(UTC[+-]\d{2}:\d{2}\)", html)


def test_write_session_html_escapes_markup(tmp_path: Path) -> None:
    run_root = tmp_path / "task_escape"
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "type_text",
                "args": {"text": "<script>alert(1)</script>"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "done",
            }
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_write_session_html_handles_headerless_csv(tmp_path: Path) -> None:
    run_root = tmp_path / "task_headerless"
    before = _make_png(run_root / "eye" / "b.png")

    # Legacy hand.csv written without a header row.
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "move_mouse",
                "args": {"x": 1, "y": 2},
                "ok": True,
                "screenshot_name": str(before),
                "screenshot_before_path": str(before),
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
        header=False,
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    # The single data row is rendered (not consumed as a header).
    assert "動作 1：move_mouse" in html
    assert "<th>x</th><td>1</td>" in html
    assert "<th>y</th><td>2</td>" in html


def test_write_session_html_is_idempotent(tmp_path: Path) -> None:
    run_root = tmp_path / "task_twice"
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "click",
                "args": {"button": "left"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    write_session_html_from_run(run_root)
    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert html.count("動作 1：click") == 1


def test_write_session_html_without_hand_csv(tmp_path: Path) -> None:
    run_root = tmp_path / "task_no_actions"
    path = write_session_html_from_run(run_root)

    assert path.is_file()
    html = path.read_text(encoding="utf-8")
    assert "<h1>task_no_actions</h1>" in html
    assert "動作 1" not in html


def test_write_session_html_title_uses_script_name_and_datetime(tmp_path: Path) -> None:
    run_root = tmp_path / "task_20260722_060427_312875"
    run_root.mkdir()
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "script_name": "click_folder.txt",
                "started_at_utc": "2026-07-22T06:04:27.373338+00:00",
            }
        ),
        encoding="utf-8",
    )
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-07-22T06:04:27+00:00",
                "action": "click",
                "args": {"button": "left"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")

    assert "工作階段步驟紀錄：" not in html
    assert "task_20260722_060427_312875" not in html.split("<h1>")[1].split("</h1>")[0]
    assert "click_folder.txt · " in html
    assert re.search(
        r"<h1>click_folder\.txt · \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(UTC[+-]\d{2}:\d{2}\)</h1>",
        html,
    )


def test_write_session_html_rebuilds_runs_index(tmp_path: Path) -> None:
    run_root = tmp_path / "task_20260721_120000_000001"
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-07-21T04:00:00+00:00",
                "action": "click",
                "args": {"button": "left"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": "",
                "message": "executed",
            }
        ],
    )

    write_session_html_from_run(run_root)

    index_path = runs_index_html_path(tmp_path)
    assert index_path.is_file()
    index_html = index_path.read_text(encoding="utf-8")
    assert 'href="task_20260721_120000_000001/session_steps.html"' in index_html
    assert "task_20260721_120000_000001" in index_html


def test_write_runs_index_lists_multiple_runs_newest_first(tmp_path: Path) -> None:
    older = tmp_path / "task_20260720_100000_000001"
    newer = tmp_path / "task_20260721_100000_000002"
    for run_root in (older, newer):
        run_root.mkdir()
        (run_root / "session_steps.html").write_text("<html></html>", encoding="utf-8")
        (run_root / "report.json").write_text(
            json.dumps(
                {
                    "script_name": f"{run_root.name}.txt",
                    "started_at_utc": "2026-07-21T10:00:00+00:00"
                    if run_root is newer
                    else "2026-07-20T10:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )

    skipped = tmp_path / "task_20260721_110000_000003"
    skipped.mkdir()
    (skipped / "report.json").write_text('{"run_id": "skipped"}', encoding="utf-8")

    index_path = write_runs_index_html(tmp_path)
    html = index_path.read_text(encoding="utf-8")

    assert 'href="task_20260721_100000_000002/session_steps.html"' in html
    assert 'href="task_20260720_100000_000001/session_steps.html"' in html
    assert "task_20260721_100000_000002.txt" in html
    assert "task_20260720_100000_000001.txt" in html
    assert "task_20260721_110000_000003" not in html
    assert html.index("task_20260721_100000_000002.txt") < html.index("task_20260720_100000_000001.txt")


def test_write_runs_index_includes_report_json_summary(tmp_path: Path) -> None:
    run_root = tmp_path / "task_20260721_130000_000010"
    run_root.mkdir()
    (run_root / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (run_root / "report.json").write_text(
        """
        {
          "version": 1,
          "run_id": "task_20260721_130000_000010",
          "script_name": "drag_file_to_folder.txt",
          "started_at_utc": "2026-07-21T13:00:10+00:00",
          "session_end_reason": "completed",
          "summary": {
            "step_count": 4,
            "tool_call_count": 7,
            "failed_step_count": 1,
            "failed_tool_count": 2,
            "total_duration_seconds": 95.4
          }
        }
        """.strip(),
        encoding="utf-8",
    )

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert "drag_file_to_folder.txt" in html
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(UTC[+-]\d{2}:\d{2}\)", html)
    assert "completed" in html
    assert ">4<" in html
    assert ">7<" in html
    assert 'data-label="失敗步驟"' in html
    assert 'data-label="失敗工具"' in html
    assert 'data-sort="1"' in html
    assert 'data-sort="2"' in html
    assert "1m 35s" in html
    assert 'data-type="num"' in html
    assert 'data-sort="95.4"' in html
    assert "點選欄位標題可排序" in html
    assert "sortable" in html
    assert '預設依時間由新到舊' in html
    assert 'isTimeColumn' in html
    assert 'class="delete-run"' in html
    assert 'class="bug-run"' in html
    assert 'class="select-run"' in html
    assert 'class="select-all"' in html
    assert 'class="bulk-bug"' in html
    assert 'class="bulk-delete"' in html
    assert "勾選多筆後可批次回報或刪除" in html
    assert "按住 Shift 可連續選取" in html
    assert "selectRunRange" in html
    assert 'data-run-id="task_20260721_130000_000010"' in html
    assert "/api/runs/" in html
    assert 'postRunAction(runId, "bug")' in html
    assert 'postRunAction(runId, "delete")' in html


def test_write_runs_index_uses_run_log_script_name_when_report_missing(tmp_path: Path) -> None:
    run_root = tmp_path / "task_20260721_140000_000011"
    run_root.mkdir()
    (run_root / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (run_root / "run.log").write_text(
        "[2026-07-21T14:00:00+00:00] [app_main_hub] Queue starting coordinator for demo_script.txt\n",
        encoding="utf-8",
    )

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert "demo_script.txt" in html
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(UTC[+-]\d{2}:\d{2}\)", html)


def test_write_runs_index_prefers_queue_log_over_poisoned_report(tmp_path: Path) -> None:
    """Race-poisoned report.json must not rename the first queue item in 執行報告."""
    run_root = tmp_path / "開啟神網_3_20261103_072813_376513"
    run_root.mkdir()
    (run_root / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (run_root / "run.log").write_text(
        "[ts] [app_main_hub] Queue starting coordinator for 開啟神網_3\n",
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "version": 1,
                "run_id": run_root.name,
                "script_name": "電腦資產_2",
                "script_path": str(tmp_path / "電腦資產_2"),
                "session_end_reason": "completed",
                "summary": {},
                "steps": [],
                "tool_results": [],
            }
        ),
        encoding="utf-8",
    )

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert "開啟神網_3" in html
    assert "電腦資產_2" not in html


def test_write_runs_index_empty_when_no_reports(tmp_path: Path) -> None:
    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert "尚無報告" in html
    assert "共 0 筆報告" in html
    assert "執行報告" in html
    assert "錄製紀錄" in html
    assert "尚無錄製" in html


def test_write_recording_html_bakes_focus_rect_into_screenshot(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_focus_rect"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "screenshots").mkdir()
    (run_root / "analysis").mkdir()
    shot = run_root / "screenshots" / "event_001.jpeg"
    end_shot = run_root / "screenshots" / "event_001_end.jpeg"
    # Paint a distinct pixel so we can tell the original was copied then annotated.
    Image.new("RGB", (64, 48), color=(10, 20, 30)).save(shot, format="JPEG")
    Image.new("RGB", (64, 48), color=(10, 20, 30)).save(end_shot, format="JPEG")
    next_shot = _make_jpeg(run_root / "screenshots" / "event_002.jpeg")
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "text_input",
                "cursor_xy": [20, 18],
                "monitor_offset": [0, 0],
                "end_monitor_offset": [0, 0],
                "focus_rect": [8, 6, 40, 28],
                "window_snapshot_debug": {
                    "signals_before": {"foreground_rect": [2, 2, 60, 44]},
                    "signals_after": {"foreground_rect": [2, 2, 60, 44]},
                },
                "screenshot_path": str(shot),
                "end_screenshot_path": str(end_shot),
                "text": "office",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "events" / "event_002.json").write_text(
        json.dumps(
            {
                "index": 2,
                "timestamp_utc": "2026-07-21T04:00:01+00:00",
                "kind": "click",
                "cursor_xy": [10, 20],
                "screenshot_path": str(next_shot),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps({"event_index": 1, "instruction": "輸入「office」"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_002.json").write_text(
        json.dumps({"event_index": 2, "instruction": "點擊「確定」"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            }
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    first_group = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]
    assert "focus_rect_debug/" in first_group
    assert "focus-rect-overlay" not in html
    assert "Focus rect" in first_group
    assert "Foreground rect" in first_group
    # Typing after prefers the next event's before-shot (baked under focus_rect_debug/).
    assert "event_002_" in first_group
    assert "event_001_end_" not in first_group
    debug_dir = run_root / "focus_rect_debug"
    annotated = list(debug_dir.glob("*.png"))
    assert len(annotated) >= 1
    saw_magenta = False
    saw_cyan = False
    for path in annotated:
        pixels = imread_bgr(path)
        assert pixels is not None
        if tuple(int(v) for v in pixels[6, 8]) == (255, 0, 255):
            saw_magenta = True
        if tuple(int(v) for v in pixels[2, 2]) == (0, 255, 255):
            saw_cyan = True
    assert saw_magenta
    assert saw_cyan


def test_write_recording_html_bakes_target_and_landmark_overlays(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "recording_target_landmarks"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "screenshots").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "yolo_ocr").mkdir()
    shot = run_root / "screenshots" / "event_001.jpeg"
    Image.new("RGB", (120, 80), color=(10, 20, 30)).save(shot, format="JPEG")
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "cursor_xy": [40, 40],
                "monitor_offset": [0, 0],
                "screenshot_path": str(shot),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "將滑鼠移到輸入欄（在「A1」文字的右邊），並點擊滑鼠一下。",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "local_cursor": [40, 40],
                "candidates": [
                    {
                        "bbox": [30, 30, 40, 20],
                        "center": [50, 40],
                        "class_name": "input",
                        "text": None,
                        "icons": None,
                    },
                    {
                        "bbox": [5, 30, 18, 16],
                        "center": [14, 38],
                        "class_name": "text",
                        "text": "A1",
                        "icons": None,
                    },
                    {
                        "bbox": [80, 30, 30, 18],
                        "center": [95, 39],
                        "class_name": "input",
                        "text": None,
                        "icons": None,
                    },
                ],
                "detection_count": 3,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert "focus_rect_debug/" in html
    assert "Target rect" in html
    assert "Same-class peers" in html
    assert "Landmarks" in html
    assert "「A1」文字" in html
    annotated = list((run_root / "focus_rect_debug").glob("*.png"))
    assert annotated
    saw_green = False
    saw_yellow = False
    saw_orange = False
    for path in annotated:
        pixels = imread_bgr(path)
        assert pixels is not None
        if tuple(int(v) for v in pixels[30, 30]) == (0, 220, 0):
            saw_green = True
        if tuple(int(v) for v in pixels[30, 80]) == (0, 215, 255):
            saw_yellow = True
        if tuple(int(v) for v in pixels[30, 5]) == (0, 140, 255):
            saw_orange = True
    assert saw_green
    assert saw_yellow
    assert saw_orange


def test_write_session_html_bakes_live_focus_rect_after_from_hand_csv(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs" / "live_focus_20260721_040000_000001"
    (run_root / "eye").mkdir(parents=True)
    eye = run_root / "eye" / "after.png"
    Image.new("RGB", (128, 64), color=(40, 50, 60)).save(eye)
    with (run_root / "hand.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "action",
                "args",
                "ok",
                "screenshot_name",
                "screenshot_before_path",
                "screenshot_after_path",
                "message",
                "focus_rect_after",
                "foreground_rect_after",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-07-21T04:00:01+00:00",
                "action": "click",
                "args": "{}",
                "ok": "true",
                "screenshot_name": str(eye),
                "screenshot_before_path": str(eye),
                "screenshot_after_path": str(eye),
                "message": "executed",
                "focus_rect_after": "[8,6,40,28]",
                "foreground_rect_after": "[4,4,120,56]",
            }
        )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "tool_results": [
                    {
                        "timestamp_utc": "2026-07-21T04:00:01+00:00",
                        "transcript_counter": 0,
                        "script_step_index": 0,
                    }
                ],
                "steps": [
                    {
                        "transcript_counter": 0,
                        "script_step_index": 0,
                        "goal": "點擊輸入框",
                        "status": "ok",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "steps").mkdir()
    (run_root / "steps" / step_artifact_name(0, 0)).write_text(
        json.dumps(
            {
                "messages": [],
                "step_timing": {
                    "goal": "點擊輸入框",
                    "status": "ok",
                    "step_index": 0,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    assert "focus_rect_debug/" in html
    annotated = list((run_root / "focus_rect_debug").glob("*.png"))
    assert annotated
    saw_magenta = False
    saw_cyan = False
    for path in annotated:
        pixels = imread_bgr(path)
        assert pixels is not None
        if tuple(int(v) for v in pixels[6, 8]) == (255, 0, 255):
            saw_magenta = True
        if tuple(int(v) for v in pixels[4, 4]) == (0, 255, 255):
            saw_cyan = True
    assert saw_magenta
    assert saw_cyan


def test_write_session_html_bakes_target_bbox_from_move_mouse_args(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs" / "live_target_20260721_040000_000001"
    (run_root / "eye").mkdir(parents=True)
    eye = run_root / "eye" / "before.png"
    Image.new("RGB", (160, 90), color=(30, 40, 50)).save(eye)
    args = {
        "instruction": "輸入欄",
        "nearby_objects": ["在「A1」文字的右邊"],
        "target_bbox": {"x": 40, "y": 20, "w": 50, "h": 24},
        "peer_bboxes": [{"x": 100, "y": 20, "w": 40, "h": 24}],
        "landmarks": [
            {
                "label": "「A1」文字",
                "side": "right",
                "rect": [10, 22, 30, 38],
            }
        ],
        "x": 65,
        "y": 32,
    }
    with (run_root / "hand.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "action",
                "args",
                "ok",
                "screenshot_name",
                "screenshot_before_path",
                "screenshot_after_path",
                "message",
                "focus_rect_after",
                "foreground_rect_after",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-07-21T04:00:01+00:00",
                "action": "move_mouse",
                "args": repr(args),
                "ok": "true",
                "screenshot_name": str(eye),
                "screenshot_before_path": str(eye),
                "screenshot_after_path": str(eye),
                "message": "executed",
                "focus_rect_after": "",
                "foreground_rect_after": "",
            }
        )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "tool_results": [
                    {
                        "timestamp_utc": "2026-07-21T04:00:01+00:00",
                        "transcript_counter": 0,
                        "script_step_index": 0,
                    }
                ],
                "steps": [
                    {
                        "transcript_counter": 0,
                        "script_step_index": 0,
                        "goal": "點擊輸入欄",
                        "status": "ok",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "steps").mkdir()
    (run_root / "steps" / step_artifact_name(0, 0)).write_text(
        json.dumps(
            {
                "messages": [],
                "step_timing": {
                    "goal": "點擊輸入欄",
                    "status": "ok",
                    "step_index": 0,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    assert "focus_rect_debug/" in html
    annotated = list((run_root / "focus_rect_debug").glob("*.png"))
    assert annotated
    saw_green = False
    saw_peer_cyan = False
    saw_landmark_orange = False
    saw_cursor_magenta = False
    for path in annotated:
        pixels = imread_bgr(path)
        assert pixels is not None
        if tuple(int(v) for v in pixels[20, 40]) == (0, 220, 0):
            saw_green = True
        # Peer overlay BGR (0, 215, 255).
        if tuple(int(v) for v in pixels[20, 100]) == (0, 215, 255):
            saw_peer_cyan = True
        # Landmark overlay BGR (0, 140, 255).
        if tuple(int(v) for v in pixels[22, 10]) == (0, 140, 255):
            saw_landmark_orange = True
        # Cursor marker uses focus magenta when drawn without focus rect.
        if tuple(int(v) for v in pixels[32, 65]) == (255, 0, 255):
            saw_cursor_magenta = True
    assert saw_green
    assert saw_peer_cyan
    assert saw_landmark_orange
    assert saw_cursor_magenta


def test_write_session_html_does_not_bake_recording_overlays_onto_live_shots(
    tmp_path: Path,
) -> None:
    recordings = tmp_path / "recordings"
    recording = recordings / "script_focus"
    recording.mkdir(parents=True)
    (recording / "events").mkdir()
    (recording / "screenshots").mkdir()
    (recording / "analysis").mkdir()
    baseline = recording / "screenshots" / "event_001.jpeg"
    Image.new("RGB", (64, 48), color=(10, 20, 30)).save(baseline, format="JPEG")
    (recording / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "cursor_xy": [20, 18],
                "monitor_offset": [0, 0],
                "focus_rect": [8, 6, 40, 28],
                "screenshot_path": str(baseline),
                "end_screenshot_path": str(baseline),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "將滑鼠移到輸入欄，並點擊滑鼠一下。",
                "use_expected_outcome": False,
                "vision": {
                    "candidate_text": (
                        "[index 0] class=輸入欄(Input) center=[32,24] w=40 h=20"
                    )
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "session.json").write_text(
        json.dumps(
            {
                "run_id": recording.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )

    run_root = tmp_path / "runs" / "script_focus_20260721_040000_000001"
    (run_root / "eye").mkdir(parents=True)
    eye = run_root / "eye" / "live.png"
    # Full-desktop-style width so a wrong recording bake would use screen coords.
    Image.new("RGB", (128, 48), color=(40, 50, 60)).save(eye)
    with (run_root / "hand.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "action",
                "args",
                "ok",
                "message",
                "screenshot_before_path",
                "screenshot_after_path",
                "focus_rect_after",
                "foreground_rect_after",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-07-21T04:00:01+00:00",
                "action": "move_mouse",
                # No live target_bbox: previously fell back to recording geometry.
                "args": repr({"instruction": "輸入欄", "x": 105, "y": 20}),
                "ok": "true",
                "message": "executed",
                "screenshot_before_path": str(eye),
                "screenshot_after_path": str(eye),
                "focus_rect_after": "",
                "foreground_rect_after": "",
            }
        )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "script_path": str(recording),
                "script_name": recording.name,
                "tool_results": [
                    {
                        "timestamp_utc": "2026-07-21T04:00:01+00:00",
                        "transcript_counter": 0,
                        "script_step_index": 0,
                    }
                ],
                "steps": [
                    {
                        "transcript_counter": 0,
                        "script_step_index": 0,
                        "goal": "將滑鼠移到輸入欄，並點擊滑鼠一下。",
                        "status": "ok",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "steps").mkdir()
    (run_root / "steps" / step_artifact_name(0, 0)).write_text(
        json.dumps(
            {
                "messages": [],
                "step_timing": {
                    "goal": "將滑鼠移到輸入欄，並點擊滑鼠一下。",
                    "status": "ok",
                    "step_index": 0,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    assert "eye/live.png" in html or "live.png" in html
    annotated = list((run_root / "focus_rect_debug").glob("*.png"))
    # Without live overlay metadata, live shots must stay plain (no recording bake).
    assert not annotated
    for path in (run_root / "eye").glob("*.png"):
        pixels = imread_bgr(path)
        assert pixels is not None
        # Recording focus_rect corner must not appear on the live eye shot.
        assert tuple(int(v) for v in pixels[6, 8]) != (255, 0, 255)
        # Recording input candidate bbox must not be painted green on live shots.
        assert tuple(int(v) for v in pixels[14, 12]) != (0, 220, 0)


def test_write_recording_html_renders_events_and_instructions(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000001"
    _write_recording_fixture(run_root)

    path = write_recording_html_from_run(run_root)
    html = path.read_text(encoding="utf-8")

    assert path == recording_html_path(run_root)
    assert "點擊「搜尋」按鈕" in html
    assert 'class="copy-instruction"' in html
    assert 'class="delete-instruction"' in html
    assert 'class="collapse-instruction"' in html
    assert 'class="select-step"' in html
    assert 'class="select-all-steps"' in html
    assert 'class="verify-all-steps"' in html
    assert 'class="bulk-delete-steps"' in html
    assert "刪除選取" in html
    assert "全選" in html
    assert "全部驗證" in html
    assert "/verifications" in html
    assert "initStepSelection" in html
    assert "/events/delete" in html
    assert 'data-instruction="點擊「搜尋」按鈕"' in html
    assert "button.copy-instruction" in html
    assert "button.delete-instruction" in html
    assert "button.collapse-instruction" in html
    assert 'class="copy-all-instructions"' in html
    assert "複製全部指令" in html
    assert 'class="rename-recording"' in html
    assert "重新命名" in html
    assert "instructionCopyText" in html
    assert "# expected_outcome: " in html
    assert 'data-expected-outcome="' not in html
    assert "刪除" in html
    assert "新增步驟" in html
    assert 'class="add-recording-step"' in html
    assert 'class="add-instruction"' in html
    assert 'class="add-wait-instruction"' in html
    assert 'data-after-event-index="1"' in html
    assert 'data-duration-seconds="3"' in html
    assert 'id="add-step-dialog"' in html
    assert 'value="condition"' in html
    assert "條件" in html
    assert 'id="event-1"' in html
    assert 'class="step-instruction-input"' in html
    assert "/api/runs/" in html
    assert "/delete" in html
    assert "點擊" in html
    assert "screenshots/event_001.jpeg" in html
    assert "動作前截圖" in html
    assert "動作後截圖" in html
    assert 'href="../index.html#recordings"' in html
    assert 'class="delete-page"' in html
    assert 'data-kind-label="錄製"' in html
    assert 'data-index-href="../index.html#recordings"' in html
    assert "button.delete-page" in html
    assert 'class="rebuild-page"' in html
    assert "重新產生報告" in html
    assert "button.rebuild-page" in html
    assert html.index('class="rebuild-page"') < html.index('class="delete-page"')
    assert "/rebuild" in html
    assert 'class="instruction-summary-top"' in html
    assert 'class="instruction-summary-main"' in html
    assert 'class="instruction-summary-actions"' in html
    assert html.index('class="instruction-summary-top"') < html.index(
        'class="instruction-summary-text"'
    )
    assert html.index('class="select-step"') < html.index('class="instruction-title"')
    assert html.index('class="instruction-badges"') < html.index(
        'class="instruction-title"'
    )
    assert html.index('class="instruction-summary-text"') < html.index(
        'class="instruction-number"'
    )
    assert html.index('class="instruction-number"') < html.index(
        'class="instruction-title"'
    )
    assert "游標" in html


def test_recording_step_summary_shows_start_and_end_times(tmp_path: Path) -> None:
    from src.common.session_html import _timestamp_clock

    run_root = tmp_path / "recording_times"
    (run_root / "events").mkdir(parents=True)
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-12-03T03:15:44.156615+00:00",
                "kind": "drag",
            }
        ),
        encoding="utf-8",
    )
    (run_root / "events" / "event_002.json").write_text(
        json.dumps(
            {
                "index": 2,
                "timestamp_utc": "2026-12-03T03:15:51.425000+00:00",
                "kind": "click",
            }
        ),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "started_at_utc": "2026-12-03T03:14:27+00:00",
                "stopped_at_utc": "2026-12-03T03:16:10.500000+00:00",
                "event_count": 2,
            }
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    first = (
        f"{_timestamp_clock('2026-12-03T03:15:44.156615+00:00')} → "
        f"{_timestamp_clock('2026-12-03T03:15:51.425000+00:00')}"
    )
    last = (
        f"{_timestamp_clock('2026-12-03T03:15:51.425000+00:00')} → "
        f"{_timestamp_clock('2026-12-03T03:16:10.500000+00:00')}"
    )
    assert first in html
    assert last in html
    assert "結束為下一步的開始時間" in html
    assert "結束為錄製停止時間" in html
    top = html.index('class="instruction-summary-top"')
    badge = html.index('class="badge neutral step-time"')
    title = html.index('class="instruction-title"')
    assert top < badge < title


def _playback_frames(html: str) -> list[dict]:
    match = re.search(
        r'<script type="application/json" id="recording-playback-frames">(.*?)</script>',
        html,
    )
    assert match is not None
    return json.loads(match.group(1))


def test_write_recording_html_playback_frames(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000050"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "screenshots").mkdir()
    (run_root / "analysis").mkdir()
    shot1 = _make_jpeg(run_root / "screenshots" / "event_001.jpeg")
    final_after = _make_jpeg(run_root / "screenshots" / "final_after.jpeg")
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:01+00:00",
                "kind": "click",
                "cursor_xy": [10, 20],
                "screenshot_path": str(shot1),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "events" / "event_002.json").write_text(
        json.dumps(
            {
                "index": 2,
                "timestamp_utc": "2026-07-21T04:00:02+00:00",
                "kind": "click",
                "cursor_xy": [30, 40],
                "screenshot_path": str(run_root / "screenshots" / "missing.jpeg"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps({"event_index": 1, "instruction": "點擊「搜尋」按鈕"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
                "final_after_screenshot": "screenshots/final_after.jpeg",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert 'data-tab="playback"' in html
    assert ">播放</button>" in html
    assert 'id="playback-image"' in html
    assert ">上一步</button>" in html
    assert ">前往步驟</button>" in html
    frames = _playback_frames(html)
    assert frames == [
        {
            "src": "screenshots/event_001.jpeg",
            "label": "點擊「搜尋」按鈕",
            "anchor": "event-1",
            "step": 1,
        },
        {
            "src": "screenshots/final_after.jpeg",
            "label": "完成",
            "anchor": "",
            "step": None,
        },
    ]
    assert "missing.jpeg" not in html.split('id="recording-playback-frames"', 1)[1].split(
        "</script>", 1
    )[0]
    assert final_after.is_file()

    same_root = tmp_path / "recording_20260721_120000_000051"
    same_root.mkdir()
    (same_root / "events").mkdir()
    (same_root / "screenshots").mkdir()
    same_shot = _make_jpeg(same_root / "screenshots" / "event_001.jpeg")
    (same_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:01+00:00",
                "kind": "click",
                "screenshot_path": str(same_shot),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (same_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": same_root.name,
                "events": ["events/event_001.json"],
                "final_after_screenshot": str(same_shot),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    same_frames = _playback_frames(
        write_recording_html_from_run(same_root).read_text(encoding="utf-8")
    )
    assert len(same_frames) == 1
    assert same_frames[0]["label"] == "點擊"
    assert same_frames[0]["src"] == "screenshots/event_001.jpeg"


def test_write_recording_html_uses_next_event_screenshot_as_after(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000040"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "screenshots").mkdir()
    shot1 = _make_jpeg(run_root / "screenshots" / "event_001.jpeg")
    shot2 = _make_jpeg(run_root / "screenshots" / "event_002.jpeg")
    for index, shot in ((1, shot1), (2, shot2)):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T04:00:0{index}+00:00",
                    "kind": "click",
                    "cursor_xy": [10, 20],
                    "screenshot_path": str(shot),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis").mkdir()
    for index, instruction in ((1, "點擊「搜尋」"), (2, "點擊「確定」")):
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps({"event_index": index, "instruction": instruction}, ensure_ascii=False),
            encoding="utf-8",
        )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    first_group = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]
    second_group = html.split('data-event-index="2"', 1)[1].split("</details>", 1)[0]

    assert first_group.index("screenshots/event_001.jpeg") < first_group.index(
        "screenshots/event_002.jpeg"
    )
    assert 'alt="動作前截圖"' in first_group
    assert 'alt="動作後截圖"' in first_group
    assert 'src="screenshots/event_001.jpeg"' in first_group
    assert 'src="screenshots/event_002.jpeg"' in first_group
    assert 'src="screenshots/event_002.jpeg"' in second_group
    assert "無螢幕截圖" in second_group
    assert 'src="screenshots/event_001.jpeg"' not in second_group


def test_write_recording_html_uses_final_after_for_last_step(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000042"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "screenshots").mkdir()
    shot1 = _make_jpeg(run_root / "screenshots" / "event_001.jpeg")
    shot2 = _make_jpeg(run_root / "screenshots" / "event_002.jpeg")
    final_after = _make_jpeg(run_root / "screenshots" / "final_after.jpeg")
    for index, shot in ((1, shot1), (2, shot2)):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T04:00:0{index}+00:00",
                    "kind": "click",
                    "cursor_xy": [10, 20],
                    "screenshot_path": str(shot),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
                "final_after_screenshot": "screenshots/final_after.jpeg",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis").mkdir()
    for index, instruction in ((1, "點擊「搜尋」"), (2, "點擊「確定」")):
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps({"event_index": index, "instruction": instruction}, ensure_ascii=False),
            encoding="utf-8",
        )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    second_group = html.split('data-event-index="2"', 1)[1].split("</details>", 1)[0]
    first_group = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]

    assert second_group.index("screenshots/event_002.jpeg") < second_group.index(
        "screenshots/final_after.jpeg"
    )
    assert 'src="screenshots/final_after.jpeg"' in second_group
    assert "無螢幕截圖" not in second_group
    assert 'src="screenshots/final_after.jpeg"' not in first_group
    assert final_after.is_file()
    run_root = tmp_path / "recording_20260721_120000_000041"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "screenshots").mkdir()
    shot1 = _make_jpeg(run_root / "screenshots" / "event_001.jpeg")
    shot2 = _make_jpeg(run_root / "screenshots" / "event_002.jpeg")
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "cursor_xy": [10, 20],
                "screenshot_path": str(shot1),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "events" / "event_002.json").write_text(
        json.dumps(
            {
                "index": 2,
                "timestamp_utc": "2026-07-21T04:00:03.250000+00:00",
                "kind": "click",
                "cursor_xy": [30, 40],
                "screenshot_path": str(shot2),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps({"event_index": 1, "instruction": "點擊「搜尋」"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_002.json").write_text(
        json.dumps(
            {
                "event_index": 2,
                "instruction": "點擊「確定」",
                "elapsed_since_previous_seconds": 3.25,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    first_group = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]
    second_group = html.split('data-event-index="2"', 1)[1].split("</details>", 1)[0]

    assert 'class="add-wait-instruction"' in first_group
    assert 'data-after-event-index="1"' in first_group
    assert 'data-duration-seconds="4"' in first_group
    assert "在此步驟後加入等待 4 秒" in first_group
    assert "<dt>等待</dt>" in first_group
    assert "4 秒" in first_group
    assert 'class="add-wait-instruction"' in second_group
    assert 'data-after-event-index="2"' in second_group
    assert 'data-duration-seconds="3"' in second_group
    assert "在此步驟後加入等待 3 秒" in second_group
    assert "加入等待" in first_group
    assert "button.add-wait-instruction" in html
    assert "確定在此步驟後加入等待" in html


def test_write_recording_html_chains_typing_after_to_next_before(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000042"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "screenshots").mkdir()
    before = _make_jpeg(run_root / "screenshots" / "event_001.jpeg")
    shared_after = _make_jpeg(run_root / "screenshots" / "event_002.jpeg")
    _make_jpeg(run_root / "screenshots" / "event_001_end.jpeg")
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:01+00:00",
                "kind": "text_input",
                "text": "office",
                "screenshot_path": str(before),
                "end_screenshot_path": str(shared_after),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "events" / "event_002.json").write_text(
        json.dumps(
            {
                "index": 2,
                "timestamp_utc": "2026-07-21T04:00:02+00:00",
                "kind": "click",
                "cursor_xy": [10, 20],
                "screenshot_path": str(shared_after),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis").mkdir()
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps({"event_index": 1, "instruction": "輸入「office」"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_002.json").write_text(
        json.dumps({"event_index": 2, "instruction": "點擊「確定」"}, ensure_ascii=False),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    first_group = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]

    assert 'src="screenshots/event_001.jpeg"' in first_group
    assert 'src="screenshots/event_002.jpeg"' in first_group
    assert 'src="screenshots/event_001_end.jpeg"' not in first_group
    assert first_group.index("screenshots/event_001.jpeg") < first_group.index(
        "screenshots/event_002.jpeg"
    )


def test_write_recording_html_resolves_foreign_absolute_screenshot_paths(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000041"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "screenshots").mkdir()
    shot1 = _make_jpeg(run_root / "screenshots" / "event_001.jpeg")
    shot2 = _make_jpeg(run_root / "screenshots" / "event_002.jpeg")
    foreign1 = Path(r"C:\OtherMachine\runs\recording_x\screenshots\event_001.jpeg")
    foreign2 = Path(r"C:\OtherMachine\runs\recording_x\screenshots\event_002.jpeg")
    for index, foreign in ((1, foreign1), (2, foreign2)):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T04:00:0{index}+00:00",
                    "kind": "click",
                    "cursor_xy": [10, 20],
                    "screenshot_path": str(foreign),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    first_group = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]

    assert shot1.exists() and shot2.exists()
    assert 'src="screenshots/event_001.jpeg"' in first_group
    assert 'src="screenshots/event_002.jpeg"' in first_group
    assert "OtherMachine" not in html


def test_write_recording_html_badge_uses_click_count(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000031"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "click_count": 5,
                "cursor_xy": [10, 20],
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 1,
                "events": ["events/event_001.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis").mkdir()
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "將滑鼠移到「向右滾動箭頭」圖示，並連按5下。",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'data-kind="click"' in html
    assert '<span class="badge neutral">連按5下</span>' in html
    assert "將滑鼠移到「向右滾動箭頭」圖示，並連按5下。" in html


def test_write_recording_html_copy_includes_expected_outcome(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000030"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「搜尋」按鈕",
                "expected_outcome": '對話框顯示 "搜尋"',
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'data-instruction="點擊「搜尋」按鈕"' in html
    assert 'data-expected-outcome="對話框顯示 &quot;搜尋&quot;"' in html
    assert 'data-use-expected-outcome="1"' in html
    assert 'class="instruction-expected"' in html
    assert "預期結果：對話框顯示" in html
    assert 'class="instruction-summary-text"' in html
    assert "預期結果" in html
    assert 'class="expected-outcome-input"' in html
    assert 'class="apply-expected-outcome"' in html
    assert 'class="verify-step"' in html
    assert 'class="use-expected-outcome"' in html
    assert 'class="skip-on-fail"' in html
    assert 'class="continue-only-on-fail"' in html
    assert "失敗可跳過" in html
    assert "失敗才繼續" in html
    assert "function applyStepFailPolicy" in html
    assert "對話框顯示" in html
    assert "function instructionCopyText" in html
    assert "# expected_outcome: " in html
    assert "function applyExpectedOutcome" in html
    assert "function applyVerificationToggle" in html
    assert "instruction-expected" in html


def test_write_recording_html_shows_yolo_ocr_twin(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000032"
    _write_recording_fixture(run_root)
    primary = "（UIA）將滑鼠移到「輸入欄」，並點擊滑鼠一下。"
    twin = "（YOLO+OCR）將滑鼠移到「下載」文字，並點擊滑鼠一下。"
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": primary,
                "yolo_ocr_fallback": {
                    "instruction": twin,
                    "tool_calls": [],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert f'class="instruction-title">{primary}</span>' in html
    assert 'class="instruction-yolo-twin"' in html
    assert f"YOLO+OCR 備援：{twin}" in html
    assert f"<dt>YOLO+OCR 備援</dt><dd>{twin}</dd>" in html


def test_write_session_html_shows_yolo_ocr_twin(tmp_path: Path) -> None:
    recordings = tmp_path / "recordings"
    recording = recordings / "twin_rec"
    primary = "（UIA）將滑鼠移到「輸入欄」，並點擊滑鼠一下。"
    twin = "（YOLO+OCR）將滑鼠移到「下載」文字，並點擊滑鼠一下。"
    _write_playback_recording(recording, [primary])
    (recording / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": primary,
                "use_expected_outcome": False,
                "yolo_ocr_fallback": {
                    "instruction": twin,
                    "tool_calls": [],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    run_root = tmp_path / "runs" / "twin_session"
    after = _make_png(run_root / "eye" / "after.png")
    _write_step(
        run_root,
        transcript_counter=0,
        script_step_index=0,
        goal=primary,
        started_at="2026-06-11T06:00:00+00:00",
        finished_at="2026-06-11T06:00:01+00:00",
    )
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-06-11T06:00:00+00:00",
                "action": "click",
                "args": {"instruction": "輸入欄"},
                "ok": True,
                "screenshot_name": "",
                "screenshot_before_path": "",
                "screenshot_after_path": str(after),
                "message": "executed",
            }
        ],
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "script_path": str(recording),
                "script_name": recording.name,
                "tool_results": [
                    {
                        "timestamp_utc": "2026-06-11T06:00:00+00:00",
                        "transcript_counter": 0,
                        "script_step_index": 0,
                    }
                ],
                "steps": [
                    {
                        "transcript_counter": 0,
                        "script_step_index": 0,
                        "goal": primary,
                        "status": "ok",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    assert f'class="instruction-title">{primary}</span>' in html
    assert 'class="instruction-yolo-twin"' in html
    assert f"YOLO+OCR 備援：{twin}" in html


def test_write_recording_html_renders_window_verify_conditions(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000031"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「全選」文字",
                "expected_outcome": "選單已關閉",
                "use_expected_outcome": True,
                "window_verify": {
                    "disappeared": [
                        {
                            "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
                            "title": "快顯主機",
                            "process_name": "explorer.exe",
                        }
                    ],
                    "click_window": {
                        "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
                        "title": "快顯主機",
                        "process_name": "explorer.exe",
                    },
                    "control_state": "unselected",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'class="verify-conditions"' in html
    assert "驗證條件" in html
    assert "視窗消失" in html
    assert "快顯主機" in html
    assert "點擊視窗" in html
    assert "控制項狀態" not in html
    assert "unselected" not in html
    assert "畫面預期結果" in html
    assert "選單已關閉" in html
    assert 'class="use-verify-condition"' in html
    assert 'data-verify-key="disappeared" data-verify-index="0" checked' in html
    assert 'data-verify-key="click_window" checked' in html
    assert 'data-verify-key="expected_outcome" checked' in html
    assert "function applyVerifyConditions" in html


def test_write_recording_html_renders_unchecked_verify_conditions(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000031b"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「全選」文字",
                "expected_outcome": "選單已關閉",
                "use_expected_outcome": False,
                "window_verify": {
                    "disappeared": [
                        {
                            "class_name": "Popup",
                            "title": "快顯主機",
                            "process_name": "explorer.exe",
                        },
                        {
                            "class_name": "CabinetWClass",
                            "title": "檔案總管",
                            "process_name": "explorer.exe",
                        },
                    ],
                    "click_window": {
                        "class_name": "CabinetWClass",
                        "title": "檔案總管",
                        "process_name": "explorer.exe",
                    },
                },
                "window_verify_disabled": ["disappeared:0", "click_window"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'data-verify-key="disappeared" data-verify-index="0">' in html
    assert 'data-verify-key="disappeared" data-verify-index="1" checked' in html
    assert 'data-verify-key="click_window">' in html
    assert 'data-verify-key="expected_outcome">' in html
    assert "快顯主機" in html
    assert "檔案總管" in html
    assert "選單已關閉" in html


def test_write_recording_html_renders_empty_verify_conditions(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000032"
    _write_recording_fixture(run_root)

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'class="verify-conditions"' in html
    assert "無視窗／訊號驗證條件" in html


def test_write_recording_html_shows_click_window_from_tool_calls(
    tmp_path: Path,
) -> None:
    from src.common.session_html import window_verify_check_rows

    run_root = tmp_path / "recording_20260721_120000_000032cw"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「全選」文字",
                "window_verify": {
                    "foreground": {
                        "class_name": "WinForms",
                        "title": "神網7",
                        "process_name": "WM7Ldr.exe",
                    }
                },
                "tool_calls": [
                    {
                        "name": "move_mouse",
                        "arguments": {
                            "instruction": "「全選」文字",
                            "click_window": {
                                "class_name": "WinForms",
                                "title": "神網7",
                                "process_name": "WM7Ldr.exe",
                            },
                        },
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rows = window_verify_check_rows(
        json.loads((run_root / "analysis" / "event_001.json").read_text(encoding="utf-8"))
    )
    assert any(key == "click_window" and enabled for key, _i, _l, _v, enabled in rows)

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert "點擊視窗" in html
    assert 'data-verify-key="click_window" checked' in html
    assert 'data-verify-key="foreground" checked' in html


def test_window_verify_check_rows_omits_click_window_without_tool_or_verify() -> None:
    from src.common.session_html import window_verify_check_rows

    rows = window_verify_check_rows(
        {
            "window_verify": {
                "foreground": {
                    "class_name": "WinForms",
                    "title": "神網7",
                    "process_name": "WM7Ldr.exe",
                }
            },
            "tool_calls": [{"name": "click", "arguments": {"button": "left"}}],
        }
    )
    assert all(key != "click_window" for key, *_rest in rows)


def test_write_recording_html_renders_ready_verify_condition(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000032r"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "輸入「123456」",
                "use_expected_outcome": False,
                "window_verify": {
                    "ready": {
                        "caret": {
                            "class_name": "EXCEL7",
                            "process_name": "EXCEL.EXE",
                        },
                        "focused": {"name": "D2"},
                    }
                },
                "tool_calls": [
                    {
                        "name": "type_text",
                        "arguments": {
                            "text": "123456",
                            "instruction": "輸入「123456」",
                        },
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert "輸入前就緒" in html
    assert 'data-verify-key="ready" checked' in html
    assert "插入點（輸入前）" in html
    assert "EXCEL7 / EXCEL.EXE" in html
    assert "焦點（輸入前）" in html
    assert "name=&#x27;D2&#x27;" in html


def test_write_recording_html_renders_scroll_and_combo_verify_conditions(
    tmp_path: Path,
) -> None:
    from src.common.session_html import window_verify_check_rows

    run_root = tmp_path / "recording_20260721_120000_000032sc"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊下拉選項並捲動",
                "use_expected_outcome": False,
                "window_verify": {
                    "scroll": {"vertical": 43.5, "horizontal": 12.0},
                    "combo_value": "非隨插即用驅動程式",
                },
                "window_verify_disabled": ["scroll"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    rows = window_verify_check_rows(analysis)
    by_key = {key: (label, value, enabled) for key, _i, label, value, enabled in rows}
    assert by_key["scroll"] == ("捲動位置", "垂直 43.5% / 水平 12.0%", False)
    assert by_key["combo_value"] == (
        "下拉選單值",
        "非隨插即用驅動程式",
        True,
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert "捲動位置" in html
    assert "垂直 43.5% / 水平 12.0%" in html
    assert 'data-verify-key="scroll">' in html
    assert "下拉選單值" in html
    assert "非隨插即用驅動程式" in html
    assert 'data-verify-key="combo_value" checked' in html


def test_write_recording_html_renders_absolute_scroll_without_percent(
    tmp_path: Path,
) -> None:
    from src.common.session_html import window_verify_check_rows

    run_root = tmp_path / "recording_20260721_120000_000032scabs"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "（UIA）從滾動條的值1563處拖到值424處",
                "use_expected_outcome": False,
                "window_verify": {
                    "scroll": {"horizontal": 424.0},
                    "scroll_source": "value_pattern",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    rows = window_verify_check_rows(analysis)
    by_key = {key: (label, value, enabled) for key, _i, label, value, enabled in rows}
    assert by_key["scroll"] == ("捲動位置", "水平 424.0", True)

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert "水平 424.0" in html
    assert "水平 424.0%" not in html
    assert 'data-verify-key="scroll" checked' in html


def test_write_recording_html_renders_cached_tool_calls(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000033"
    _write_recording_fixture(run_root)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "將滑鼠移到「搜尋」文字，並點擊滑鼠一下。",
                "tool_calls": [
                    {
                        "name": "move_mouse",
                        "arguments": {
                            "instruction": "「搜尋」文字",
                            "nearby_objects": ["在「開始」文字的右側"],
                            "click_window": {
                                "hwnd": 123,
                                "title": "工作列",
                                "process_name": "explorer.exe",
                            },
                        },
                    },
                    {
                        "name": "click",
                        "arguments": {
                            "button": "left",
                            "clicks": 1,
                            "instruction": "將滑鼠移到「搜尋」文字，並點擊滑鼠一下。",
                        },
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'class="cached-tool-calls"' in html
    assert "快取工具呼叫" in html
    assert "工具×2" in html
    assert 'class="cached-tool-call-name">1. move_mouse</span>' in html
    assert 'class="cached-tool-call-name">2. click</span>' in html
    assert "「搜尋」文字" in html
    assert "nearby_objects[0]" in html
    assert "click_window.title" in html
    assert "工作列" in html
    assert "button" in html
    assert "left" in html


def test_write_recording_html_renders_empty_cached_tool_calls(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000034"
    _write_recording_fixture(run_root)

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'class="cached-tool-calls"' in html
    assert "尚無快取工具呼叫" in html
    assert "工具×" not in html


def test_write_recording_html_verification_checkbox_defaults_from_analysis(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "recording_20260721_120000_000031"
    _write_recording_fixture(run_root)
    (run_root / "events").mkdir(parents=True, exist_ok=True)
    (run_root / "analysis").mkdir(parents=True, exist_ok=True)
    for index, enabled in ((1, False), (2, True)):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T12:00:0{index}+00:00",
                    "kind": "click",
                    "screenshot_path": f"screenshots/event_{index:03d}.jpeg",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "event_index": index,
                    "instruction": f"步驟 {index}",
                    "use_expected_outcome": enabled,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    session["events"] = ["events/event_001.json", "events/event_002.json"]
    session["event_count"] = 2
    (run_root / "session.json").write_text(
        json.dumps(session, ensure_ascii=False), encoding="utf-8"
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    # First step unchecked, last step checked.
    first = html.split('id="event-1"', 1)[1].split('id="event-2"', 1)[0]
    second = html.split('id="event-2"', 1)[1]
    assert 'class="use-expected-outcome"' in first
    assert "checked" not in first.split("verify-step", 1)[1].split("</label>", 1)[0]
    assert "checked" in second.split("verify-step", 1)[1].split("</label>", 1)[0]


def test_write_recording_html_renders_landmark_multiselect(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000020"
    _write_recording_fixture(run_root)
    instruction = (
        "將滑鼠移到「搜尋」文字（在「已選取 2 個項目」文字的左下方），並點擊滑鼠一下。"
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {"event_index": 1, "instruction": instruction},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr").mkdir(exist_ok=True)
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "candidates": [
                    {
                        "bbox": [40, 40, 20, 20],
                        "center": [50, 50],
                        "class_name": "text",
                        "text": "搜尋",
                    },
                    {
                        "bbox": [10, 90, 80, 14],
                        "center": [50, 97],
                        "class_name": "text",
                        "text": "已選取 2 個項目",
                    },
                    {
                        "bbox": [90, 90, 50, 14],
                        "center": [115, 97],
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
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert "目標與地標" in html
    assert "點擊目標" in html
    assert 'class="landmarks-groups"' in html
    assert 'class="landmarks-side-groups"' in html
    assert 'data-side-group="' in html
    assert '<details class="landmarks-side-group"' in html
    assert "landmarks-side-group\" open" not in html
    assert "landmarks-side-group' open" not in html
    assert "<summary>" in html
    assert 'class="landmarks-side-count' in html
    assert 'data-primary-index="0"' in html
    assert 'data-primary-index="1"' in html
    assert 'class="apply-landmarks"' in html
    assert "Ctrl+Enter" in html
    assert "syncLandmarksDirty" in html
    assert 'data-label="「已選取 2 個項目」文字"' in html
    assert 'data-label="「45 個項目」文字"' in html
    assert 'data-label="「Chrome」圖示"' in html
    assert 'data-label="「已選取 2 個項目」文字"' in html
    assert "checked" in html
    assert "套用</button>" in html
    assert "/api/runs/" in html
    assert 'class="rerun-yolo-ocr"' in html
    assert "YOLO/OCR 未偵測到目標" not in html


def test_write_recording_html_renders_char_target_checkbox(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000044"
    _write_recording_fixture(run_root)
    instruction = "將滑鼠移到「搜尋」文字，並點擊滑鼠一下。"
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {"event_index": 1, "instruction": instruction, "use_char_target": False},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr").mkdir(exist_ok=True)
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "candidates": [
                    {
                        "bbox": [40, 40, 20, 20],
                        "center": [50, 50],
                        "class_name": "text",
                        "text": "搜尋",
                        "clicked_char": "搜",
                        "clicked_char_index": 0,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert "點擊字元" in html
    assert 'class="use-char-target"' in html
    assert 'class="apply-char-target"' in html
    assert "指定點擊字元：「搜尋」的「搜」字上" in html
    assert "/char_target" in html
    assert 'class="use-char-target" checked' not in html


def test_write_recording_html_checks_char_target_when_enabled(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000045"
    _write_recording_fixture(run_root)
    instruction = "將滑鼠移到「搜尋」的「搜」字上，並點擊滑鼠一下。"
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {"event_index": 1, "instruction": instruction, "use_char_target": True},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr").mkdir(exist_ok=True)
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "candidates": [
                    {
                        "bbox": [40, 40, 20, 20],
                        "center": [50, 50],
                        "class_name": "text",
                        "text": "搜尋",
                        "clicked_char": "搜",
                        "clicked_char_index": 0,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert 'class="use-char-target" checked' in html


def test_write_recording_html_infers_char_target_from_legacy_instruction(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "recording_20260721_120000_000046"
    _write_recording_fixture(run_root)
    instruction = "將滑鼠移到「搜尋」的「搜」字上，並點擊滑鼠一下。"
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps({"event_index": 1, "instruction": instruction}, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr").mkdir(exist_ok=True)
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "candidates": [
                    {
                        "bbox": [40, 40, 20, 20],
                        "center": [50, 50],
                        "class_name": "text",
                        "text": "搜尋",
                        "clicked_char": "搜",
                        "clicked_char_index": 0,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert 'class="use-char-target" checked' in html


def test_write_recording_html_shows_yolo_retry_when_failed(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000021"
    _write_recording_fixture(run_root)
    (run_root / "yolo_ocr").mkdir(exist_ok=True)
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "candidates": [],
                "detection_count": 0,
                "yolo_error": "Triton infer timed out after 20s",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert 'class="rerun-yolo-ocr"' in html
    assert "vision-retry failed" in html
    assert "YOLO/OCR 未偵測到目標" in html or "timed out" in html
    assert "/events/" in html and "/yolo_ocr" in html


def test_write_recording_html_shows_pick_target_when_cursor_missing(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "recording_20260721_120000_000050"
    _write_recording_fixture(run_root)
    event_path = run_root / "events" / "event_001.json"
    event = json.loads(event_path.read_text(encoding="utf-8"))
    event["cursor_xy"] = None
    event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
    (run_root / "yolo_ocr").mkdir(exist_ok=True)
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "cursor_xy": None,
                "local_cursor": None,
                "candidates": [
                    {
                        "bbox": [10, 10, 20, 20],
                        "center": [20, 20],
                        "class_name": "text",
                        "text": "搜尋",
                    },
                    {
                        "bbox": [40, 40, 30, 14],
                        "center": [55, 47],
                        "class_name": "text",
                        "text": "確定",
                    },
                ],
                "detection_count": 2,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert 'class="pick-target"' in html
    assert "選取點擊目標" in html
    assert 'class="apply-pick-target"' in html
    assert 'class="pick-target-filter"' in html
    assert "/pick_target" in html
    assert "「搜尋」文字" in html or "搜尋" in html
    assert "「確定」文字" in html or "確定" in html
    assert "請選取點擊目標" in html
    assert 'class="landmarks"' not in html


def test_write_recording_html_escapes_markup(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000002"
    _write_recording_fixture(run_root, with_analysis=False)
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "text_input",
                "text": "<script>alert(1)</script>",
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis").mkdir(exist_ok=True)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {"event_index": 1, "instruction": "輸入「<b>hi</b>」"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert "<script>alert(1)</script>" not in html
    assert 'value="&lt;b&gt;hi&lt;/b&gt;"' in html
    assert "輸入「&lt;b&gt;hi&lt;/b&gt;」" in html
    assert 'class="rerun-yolo-ocr"' not in html
    assert 'data-instruction="輸入「&lt;b&gt;hi&lt;/b&gt;」"' in html
    assert 'class="typed-text-input"' in html
    assert 'class="apply-typed-text"' in html
    assert "/events/" in html
    assert "/text" in html


def test_write_recording_html_renders_typed_text_editor_from_event(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000003"
    _write_recording_fixture(run_root, with_analysis=False)
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "text_input",
                "text": "hello world",
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'class="typed-text"' in html
    assert 'value="hello world"' in html
    assert "typed-text-choice" in html
    assert "鍵盤：hello world" in html
    assert "套用</button>" in html
    assert "<dt>文字</dt>" not in html


def test_write_recording_html_shows_ocr_and_recorded_text_choices(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_20260721_120000_000043"
    _write_recording_fixture(run_root, with_analysis=False)
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "text_input",
                "text": "ooffice",
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis").mkdir(exist_ok=True)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "輸入「ooffice」",
                "text_resolution": {
                    "recorded_text": "ooffice",
                    "ocr_text": "搜尋",
                    "ocr_options": ["什麼是套利?", "搜尋"],
                    "resolved_text": "ooffice",
                    "source": "recorded",
                    "reason": "prefer recorded text; after-screenshot OCR available as alternate",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")

    assert 'value="ooffice"' in html
    assert 'class="typed-text-choice selected"' in html
    assert 'data-selected-source="recorded"' in html
    assert "OCR：什麼是套利?" in html
    assert "OCR：搜尋" in html
    assert "鍵盤：ooffice" in html
    assert 'data-text="什麼是套利?"' in html
    assert 'data-text="搜尋"' in html
    assert "choice_text" in html
    assert "selectTypedTextChoice" in html
    assert "updateTypedTextChoiceLabel" in html


def test_typed_text_candidates_default_to_recorded_when_available() -> None:
    event = {"kind": "text_input", "text": "ooffice"}
    analysis = {
        "text_resolution": {
            "recorded_text": "ooffice",
            "ocr_text": "office",
            "resolved_text": "ooffice",
            "source": "recorded",
        }
    }
    recorded, ocr_options, active, active_source = _typed_text_candidates(
        event,
        analysis,
        "輸入「ooffice」",
    )
    assert recorded == "ooffice"
    assert ocr_options == ["office"]
    assert active == "ooffice"
    assert active_source == "recorded"


def test_typed_text_candidates_respect_llm_resolved_ocr() -> None:
    event = {"kind": "text_input", "text": "winwinmaster7"}
    analysis = {
        "text_resolution": {
            "recorded_text": "winwinmaster7",
            "ocr_text": "winmaster7",
            "ocr_options": ["winmaster7"],
            "resolved_text": "winmaster7",
            "source": "llm",
        }
    }
    recorded, ocr_options, active, active_source = _typed_text_candidates(
        event,
        analysis,
        "輸入「winmaster7」",
    )
    assert recorded == "winwinmaster7"
    assert ocr_options == ["winmaster7"]
    assert active == "winmaster7"
    assert active_source == "ocr"


def test_typed_text_candidates_respect_zhuyin_resolved() -> None:
    event = {"kind": "text_input", "text": "1234567rup wu0 "}
    analysis = {
        "text_resolution": {
            "recorded_text": "1234567rup wu0 ",
            "ocr_text": "1234567合天",
            "ocr_options": ["1234567合天"],
            "resolved_text": "1234567今天",
            "source": "zhuyin",
            "zhuyin_text": "1234567今天",
        }
    }
    recorded, ocr_options, active, active_source = _typed_text_candidates(
        event,
        analysis,
        "輸入「1234567今天」",
    )
    assert recorded == "1234567rup wu0"
    assert active == "1234567今天"
    assert active_source == "custom"


def test_write_runs_index_lists_recordings_in_recordings_tab(tmp_path: Path) -> None:
    task = tmp_path / "task_20260721_100000_000001"
    task.mkdir()
    (task / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (task / "report.json").write_text(
        json.dumps({"script_name": "demo.txt", "started_at_utc": "2026-07-21T10:00:00+00:00"}),
        encoding="utf-8",
    )

    recording = tmp_path / "recording_20260721_110000_000002"
    _write_recording_fixture(recording)
    write_recording_html_from_run(recording)

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert 'data-tab="runs"' in html
    assert 'data-tab="smart"' in html
    assert 'data-tab="recordings"' in html
    assert ">智能模式<" in html
    assert 'href="task_20260721_100000_000001/session_steps.html"' in html
    assert 'href="recording_20260721_110000_000002/recording_steps.html"' in html
    assert "demo.txt" in html
    assert "recording_20260721_110000_000002" in html
    assert 'data-label="已分析"' in html
    assert 'data-label="事件"' in html


def test_write_runs_index_lists_sibling_recordings_folder(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    recordings_root = tmp_path / "recordings"
    runs_root.mkdir()
    recordings_root.mkdir()

    recording = recordings_root / "recording_20260721_120000_000003"
    _write_recording_fixture(recording)
    write_recording_html_from_run(recording, update_index=False)

    html = write_runs_index_html(
        runs_root, recordings_root=recordings_root
    ).read_text(encoding="utf-8")
    assert 'href="../recordings/recording_20260721_120000_000003/recording_steps.html"' in html
    assert "recording_20260721_120000_000003" in html


def test_recording_page_links_primary_runs_index_when_dirs_are_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_root = tmp_path / "runs"
    recordings_root = tmp_path / "recordings"
    runs_root.mkdir()
    recordings_root.mkdir()
    monkeypatch.setattr(settings_module, "resolve_runs_dir", lambda *_, **__: runs_root.resolve())
    monkeypatch.setattr(
        settings_module, "resolve_recordings_dir", lambda *_, **__: recordings_root.resolve()
    )

    recording = recordings_root / "recording_20260721_120000_000004"
    _write_recording_fixture(recording)

    html = write_recording_html_from_run(recording, update_index=False).read_text(
        encoding="utf-8"
    )

    assert 'href="../../runs/index.html#recordings"' in html


def test_recordings_dir_index_redirects_to_primary_runs_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs_root = tmp_path / "runs"
    recordings_root = tmp_path / "recordings"
    runs_root.mkdir()
    recordings_root.mkdir()
    monkeypatch.setattr(settings_module, "resolve_runs_dir", lambda *_, **__: runs_root.resolve())
    monkeypatch.setattr(
        settings_module, "resolve_recordings_dir", lambda *_, **__: recordings_root.resolve()
    )

    html = write_runs_index_html(recordings_root).read_text(encoding="utf-8")

    assert 'url=../runs/index.html#recordings' in html
    assert 'data-tab="runs"' not in html


def test_write_runs_index_lists_renamed_recording_without_prefix(tmp_path: Path) -> None:
    recording = tmp_path / "開啟神網"
    _write_recording_fixture(recording)
    write_recording_html_from_run(recording)

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")
    assert "開啟神網" in html
    assert 'href="%E9%96%8B%E5%95%9F%E7%A5%9E%E7%B6%B2/recording_steps.html"' in html or (
        "recording_steps.html" in html and "開啟神網" in html
    )
    # Must not appear as a normal execution report.
    runs_panel_start = html.index('id="tab-runs"')
    smart_panel_start = html.index('id="tab-smart"')
    runs_panel = html[runs_panel_start:smart_panel_start]
    assert "開啟神網" not in runs_panel


def test_write_runs_index_lists_smart_runs_in_smart_tab(tmp_path: Path) -> None:
    task = tmp_path / "task_20260721_100000_000001"
    task.mkdir()
    (task / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (task / "report.json").write_text(
        json.dumps({"script_name": "demo.txt", "started_at_utc": "2026-07-21T10:00:00+00:00"}),
        encoding="utf-8",
    )

    smart = tmp_path / "smart_20260721_120000_000003"
    smart.mkdir()
    (smart / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (smart / "report.json").write_text(
        json.dumps(
            {
                "run_mode": "smart",
                "script_name": "open_outlook.txt",
                "script_path": str(tmp_path / "open_outlook.txt"),
                "smart_goal": "打開 Outlook 並讀取最新郵件",
                "started_at_utc": "2026-07-21T12:00:00+00:00",
                "session_end_reason": "completed",
                "summary": {
                    "step_count": 2,
                    "tool_call_count": 3,
                    "failed_step_count": 0,
                    "failed_tool_count": 0,
                    "total_duration_seconds": 42.5,
                    "smart_cycle_count": 2,
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert 'data-tab="smart"' in html
    assert 'id="tab-smart"' in html
    assert 'href="smart_20260721_120000_000003/session_steps.html"' in html
    assert "open_outlook.txt" in html
    assert "打開 Outlook 並讀取最新郵件" not in html
    assert "demo.txt" in html
    assert ">目標<" in html

    runs_panel_start = html.index('id="tab-runs"')
    smart_panel_start = html.index('id="tab-smart"')
    recordings_panel_start = html.index('id="tab-recordings"')
    runs_panel = html[runs_panel_start:smart_panel_start]
    smart_panel = html[smart_panel_start:recordings_panel_start]
    assert 'href="task_20260721_100000_000001/session_steps.html"' in runs_panel
    assert 'href="smart_20260721_120000_000003/session_steps.html"' not in runs_panel
    assert 'href="smart_20260721_120000_000003/session_steps.html"' in smart_panel
    assert 'href="task_20260721_100000_000001/session_steps.html"' not in smart_panel
    assert "smart: true" in html


def test_write_runs_index_skips_recording_backfill_when_disabled(tmp_path: Path) -> None:
    recording = tmp_path / "recording_20260721_120000_000011"
    _write_recording_fixture(recording, with_html=False)

    html = write_runs_index_html(tmp_path, backfill=False).read_text(encoding="utf-8")

    assert not (recording / "recording_steps.html").is_file()
    # Incomplete folders still appear so the index can delete them.
    assert "recording_20260721_120000_000011" in html
    assert 'href="recording_20260721_120000_000011/recording_steps.html"' not in html
    assert "未完成" in html


def test_write_session_html_from_run_skips_recording_backfill(tmp_path: Path) -> None:
    """Post-run session HTML must refresh the index without repairing recordings."""
    recording = tmp_path / "recording_20260721_120000_000014"
    _write_recording_fixture(recording, with_html=False)
    assert not (recording / "recording_steps.html").is_file()

    run_root = tmp_path / "task_20260721_130000_000001"
    before = _make_png(run_root / "eye" / "before.png")
    after = _make_png(run_root / "eye" / "after.png")
    _write_hand_csv(
        run_root,
        [
            {
                "timestamp": "2026-07-21T05:00:00+00:00",
                "action": "click",
                "args": {"button": "left"},
                "ok": True,
                "screenshot_name": str(before),
                "screenshot_before_path": str(before),
                "screenshot_after_path": str(after),
                "message": "executed",
            },
        ],
    )
    (run_root / "report.json").write_text(
        json.dumps({"script_name": "task.txt", "session_end_reason": "completed"}),
        encoding="utf-8",
    )

    path = write_session_html_from_run(run_root)

    assert path.is_file()
    assert not (recording / "recording_steps.html").is_file()
    index_html = runs_index_html_path(tmp_path).read_text(encoding="utf-8")
    assert 'href="task_20260721_130000_000001/session_steps.html"' in index_html
    assert "recording_20260721_120000_000014" in index_html
    assert 'href="recording_20260721_120000_000014/recording_steps.html"' not in index_html


def test_write_runs_index_lists_aborted_recording_shell_for_delete(tmp_path: Path) -> None:
    """Folders created by start() but never finalized still appear for deletion."""
    orphan = tmp_path / "recording_20260721_120000_000099"
    orphan.mkdir()
    (orphan / "events").mkdir()
    (orphan / "screenshots").mkdir()
    (orphan / "yolo_ocr").mkdir()
    (orphan / "record.log").write_text("recording started\n", encoding="utf-8")

    html = write_runs_index_html(tmp_path, backfill=False).read_text(encoding="utf-8")

    assert "recording_20260721_120000_000099" in html
    assert 'data-run-id="recording_20260721_120000_000099"' in html
    assert "未完成" in html
    assert 'href="recording_20260721_120000_000099/recording_steps.html"' not in html
    assert 'class="delete-run" data-run-id="recording_20260721_120000_000099"' in html


def test_write_runs_index_backfills_missing_recording_html(tmp_path: Path) -> None:
    recording = tmp_path / "recording_20260721_120000_000010"
    _write_recording_fixture(recording, with_html=False)

    assert not (recording / "recording_steps.html").is_file()

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert (recording / "recording_steps.html").is_file()
    assert 'href="recording_20260721_120000_000010/recording_steps.html"' in html
    assert "點擊「搜尋」按鈕" in (recording / "recording_steps.html").read_text(encoding="utf-8")


def test_write_runs_index_keeps_current_recording_html(tmp_path: Path) -> None:
    recording = tmp_path / "recording_20260721_120000_000012"
    _write_recording_fixture(recording, with_html=False)
    html_path = recording / "recording_steps.html"
    html_path.write_text("<html>current</html>", encoding="utf-8")

    write_runs_index_html(tmp_path)

    assert html_path.read_text(encoding="utf-8") == "<html>current</html>"


def test_write_runs_index_refreshes_recording_html_when_events_are_newer(tmp_path: Path) -> None:
    recording = tmp_path / "recording_20260721_120000_000013"
    _write_recording_fixture(recording, with_html=False)
    html_path = recording / "recording_steps.html"
    html_path.write_text("<html>stale</html>", encoding="utf-8")
    event_path = recording / "events" / "event_001.json"
    event_path.write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "text_input",
                "text": "hello",
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    import os

    stamp = html_path.stat().st_mtime + 2.0
    os.utime(event_path, (stamp, stamp))

    write_runs_index_html(tmp_path)

    html = html_path.read_text(encoding="utf-8")
    assert "stale" not in html
    assert 'class="typed-text-input"' in html
    assert 'value="hello"' in html


def test_write_runs_index_excludes_recording_from_runs_tab(tmp_path: Path) -> None:
    recording = tmp_path / "recording_20260721_130000_000011"
    _write_recording_fixture(recording)
    (recording / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    write_recording_html_from_run(recording)

    html = write_runs_index_html(tmp_path).read_text(encoding="utf-8")

    assert 'href="recording_20260721_130000_000011/recording_steps.html"' in html
    assert 'href="recording_20260721_130000_000011/session_steps.html"' not in html


def test_write_recording_html_follows_session_order_for_display_numbers(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "recording_20260721_140000_000050"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    for index, instruction in ((1, "第一步"), (2, "第二步")):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T04:00:0{index}+00:00",
                    "kind": "click",
                    "cursor_xy": [10, 20],
                    "screenshot_path": "",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps({"event_index": index, "instruction": instruction}, ensure_ascii=False),
            encoding="utf-8",
        )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
                "event_count": 2,
                "events": ["events/event_002.json", "events/event_001.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    pos_two = html.index('data-event-index="2"')
    pos_one = html.index('data-event-index="1"')
    assert pos_two < pos_one

    group_two = html.split('data-event-index="2"', 1)[1].split("</details>", 1)[0]
    group_one = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]
    assert '<span class="instruction-number">1.</span>' in group_two
    assert '<span class="instruction-number">2.</span>' in group_one
    assert "第二步" in group_two
    assert "第一步" in group_one
    assert 'class="add-recording-step"' in html
    assert 'id="add-step-dialog"' in html
    assert "自訂指令" in html


def test_write_session_html_includes_time_profile_tab(tmp_path: Path) -> None:
    run_root = tmp_path / "task_profile_tab"
    run_root.mkdir()
    steps_dir = run_root / "steps"
    steps_dir.mkdir()
    (steps_dir / step_artifact_name(0, 0)).write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "timestamp_utc": "2026-06-11T06:00:00+00:00",
                        "content": "observe",
                    },
                    {
                        "role": "assistant",
                        "timestamp_utc": "2026-06-11T06:00:04+00:00",
                        "content": "done",
                    },
                ],
                "verification": [
                    {
                        "role": "user",
                        "timestamp_utc": "2026-06-11T06:00:06+00:00",
                        "content": "verify",
                    },
                    {
                        "role": "assistant",
                        "timestamp_utc": "2026-06-11T06:00:09+00:00",
                        "content": "{}",
                    },
                ],
                "step_timing": {
                    "started_at_utc": "2026-06-11T06:00:00+00:00",
                    "finished_at_utc": "2026-06-11T06:00:10+00:00",
                    "duration_seconds": 10.0,
                    "status": "completed",
                    "step_index": 0,
                    "goal": "開啟記事本",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (steps_dir / step_artifact_name(1, 1)).write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "timestamp_utc": "2026-06-11T06:00:14+00:00",
                        "content": "observe",
                    },
                    {
                        "role": "assistant",
                        "timestamp_utc": "2026-06-11T06:00:16+00:00",
                        "content": "done",
                    },
                ],
                "step_timing": {
                    "started_at_utc": "2026-06-11T06:00:14+00:00",
                    "finished_at_utc": "2026-06-11T06:00:18+00:00",
                    "duration_seconds": 4.0,
                    "status": "completed",
                    "step_index": 1,
                    "goal": "輸入文字",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    yolo_dir = run_root / "yolo_ocr"
    yolo_dir.mkdir()
    (yolo_dir / "shot.json").write_text(
        json.dumps(
            {
                "yolo_elapsed_ms": 1500.0,
                "ocr_elapsed_ms": 500.0,
            }
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    assert 'data-tab="steps"' in html
    assert 'data-tab="profile"' in html
    assert 'data-tab="playback"' in html
    assert ">播放</button>" in html
    assert "時間分析" in html
    assert "類別總覽" in html
    assert "執行 LLM" in html
    assert "驗證 LLM" in html
    assert "等待" in html
    assert "步驟間隙" in html
    assert "步驟間隙合計" in html
    assert "步驟間隙 1 → 2" in html
    assert "4.00s" in html  # finished 06:00:10 → started 06:00:14
    assert "YOLO（yolo_ocr）" in html
    assert "OCR（yolo_ocr）" in html
    assert "verify_llm_inference" in html
    assert "id=\"tab-profile\"" in html
    assert "move_mouse 與 drag 工具列會展開" in html
    assert "步驟間隙" in html and "finished_at" in html


def test_write_session_html_renders_move_mouse_timing_details(tmp_path: Path) -> None:
    run_root = tmp_path / "task_move_mouse_profile_details"
    run_root.mkdir()
    steps_dir = run_root / "steps"
    steps_dir.mkdir()
    (steps_dir / step_artifact_name(0, 0)).write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "timestamp_utc": "2026-06-11T06:00:00+00:00",
                        "content": "decide",
                        "images": ["a.png"],
                    },
                    {
                        "role": "assistant",
                        "timestamp_utc": "2026-06-11T06:00:01+00:00",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "move_mouse",
                                    "arguments": {"instruction": "目標"},
                                }
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "timestamp_utc": "2026-06-11T06:00:05+00:00",
                        "content": json.dumps(
                            {
                                "action": "move_mouse",
                                "ok": True,
                                "args": {
                                    "timing": {
                                        "total_s": 3.5,
                                        "ocr_roi": [20, 30, 400, 300],
                                        "ocr_roi_pad": 16,
                                        "phases": [
                                            {
                                                "name": "yolo",
                                                "seconds": 1.0,
                                                "ocr_roi": [20, 30, 400, 300],
                                                "ocr_roi_pad": 16,
                                            },
                                            {
                                                "name": "line_refine",
                                                "seconds": 0.15,
                                                "ocr_roi": [20, 30, 400, 300],
                                                "ocr_roi_pad": 16,
                                            },
                                            {
                                                "name": "ocr",
                                                "seconds": 2.0,
                                                "ocr_roi": [20, 30, 400, 300],
                                                "ocr_roi_pad": 16,
                                                "ocr_reused": 12,
                                                "ocr_fresh": 3,
                                            },
                                        ],
                                    }
                                },
                            }
                        ),
                    },
                ],
                "step_timing": {
                    "started_at_utc": "2026-06-11T06:00:00+00:00",
                    "finished_at_utc": "2026-06-11T06:00:06+00:00",
                    "duration_seconds": 6.0,
                    "status": "completed",
                    "step_index": 0,
                    "goal": "移到目標",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    assert "move_mouse_yolo" in html
    assert "move_mouse_line_refine" in html
    assert "move_mouse_ocr" in html
    assert "YOLO detect" in html
    assert "Input line refine" in html
    assert "time-profile-detail" in html
    assert "ROI xywh=(20, 30, 400, 300)" in html
    assert "roi-meta" in html
    assert "pad=16" in html
    assert "skipped 12" in html
    assert "read 3" in html
    assert "Input line refine" in html and "ROI xywh=(20, 30, 400, 300)" in html


def test_write_session_html_renders_drag_timing_details(tmp_path: Path) -> None:
    run_root = tmp_path / "task_drag_profile_details"
    run_root.mkdir()
    steps_dir = run_root / "steps"
    steps_dir.mkdir()
    (steps_dir / step_artifact_name(0, 0)).write_text(
        json.dumps(
            {
                "messages": [
                    {
                        "role": "user",
                        "timestamp_utc": "2026-06-11T06:00:00+00:00",
                        "content": "decide",
                        "images": ["a.png"],
                    },
                    {
                        "role": "assistant",
                        "timestamp_utc": "2026-06-11T06:00:01+00:00",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "drag",
                                    "arguments": {
                                        "start_instruction": "檔案",
                                        "destination_instruction": "資料夾",
                                    },
                                }
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "timestamp_utc": "2026-06-11T06:00:05+00:00",
                        "content": json.dumps(
                            {
                                "action": "drag",
                                "ok": True,
                                "args": {
                                    "start_target": {
                                        "timing": {
                                            "total_s": 1.2,
                                            "phases": [
                                                {
                                                    "name": "yolo",
                                                    "seconds": 1.0,
                                                    "ocr_roi": [8, 9, 10, 11],
                                                    "ocr_roi_pad": 16,
                                                }
                                            ],
                                        }
                                    },
                                    "destination_target": {
                                        "timing": {
                                            "total_s": 2.4,
                                            "phases": [
                                                {"name": "llm_pick", "seconds": 2.0}
                                            ],
                                        }
                                    },
                                },
                            }
                        ),
                    },
                ],
                "step_timing": {
                    "started_at_utc": "2026-06-11T06:00:00+00:00",
                    "finished_at_utc": "2026-06-11T06:00:06+00:00",
                    "duration_seconds": 6.0,
                    "status": "completed",
                    "step_index": 0,
                    "goal": "拖曳檔案",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    html = write_session_html_from_run(run_root).read_text(encoding="utf-8")
    assert "drag_start_yolo" in html
    assert "drag_destination_llm_pick" in html
    assert "起點 · YOLO detect" in html
    assert "終點 · LLM target pick" in html
    assert "time-profile-detail" in html
    assert "ROI xywh=(8, 9, 10, 11)" in html


def test_write_recording_html_includes_time_profile_tab(tmp_path: Path) -> None:
    run_root = tmp_path / "recording_profile_tab"
    _write_recording_fixture(run_root, with_analysis=True)
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「搜尋」按鈕",
                "elapsed_since_previous_seconds": 2.5,
                "time_profile": [
                    {
                        "kind": "vision",
                        "label": "Vision prep",
                        "duration_seconds": 1.25,
                        "vision_path": "yolo_ocr",
                        "findall_s": 0.312,
                    },
                    {
                        "kind": "instruction",
                        "label": "Instruction build",
                        "duration_seconds": 0.8,
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "run_id": run_root.name,
                "recorded": 1,
                "processed": 1,
                "cached": 1,
                "skipped": 0,
                "cancelled": False,
                "errors": [],
                "instructions": ["點擊「搜尋」按鈕"],
                "analysis_timing": {
                    "started_at_utc": "2026-07-21T04:02:00+00:00",
                    "finished_at_utc": "2026-07-21T04:02:05+00:00",
                    "duration_seconds": 5.0,
                    "phases": [
                        {
                            "kind": "vision",
                            "label": "Vision (UIA / YOLO+OCR)",
                            "duration_seconds": 3.0,
                        },
                        {
                            "kind": "instruction",
                            "label": "Instruction build",
                            "duration_seconds": 1.5,
                        },
                    ],
                    "summary": {
                        "total_seconds": 5.0,
                        "vision_seconds": 3.0,
                        "instruction_seconds": 1.5,
                    },
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr").mkdir(exist_ok=True)
    (run_root / "yolo_ocr" / "event_001.json").write_text(
        json.dumps({"yolo_s": 0.4, "ocr_s": 0.9}, ensure_ascii=False),
        encoding="utf-8",
    )

    html = write_recording_html_from_run(run_root).read_text(encoding="utf-8")
    assert 'data-tab="steps"' in html
    assert 'data-tab="profile"' in html
    assert "時間分析" in html
    assert "分析過程時間" in html
    assert "錄製時間軸" in html
    assert "各事件時間" in html
    assert "各事件分析耗時" in html
    assert '<th class="num">等待</th>' in html
    assert '<th class="num">FindAll</th>' in html
    assert '<th class="num">視覺</th>' in html
    assert "平均等待" in html
    assert "等待合計" in html
    assert "FindAll 合計 (錄製)" in html
    assert "0.31s" in html
    assert "2.50s" in html
    assert "1.25s" in html
    assert "0.80s" in html
    assert "分析總長" in html
    assert "與上一事件的間隔" in html
    assert "recording-toolbar" in html
    assert 'id="tab-steps"' in html

    first_group = html.split('data-event-index="1"', 1)[1].split("</details>", 1)[0]
    assert "<dt>Settle</dt>" not in first_group


def test_replay_step_records_the_path_that_succeeded(tmp_path: Path) -> None:
    from src.common.session_html import _render_instruction_group_html

    ocr_html = _render_instruction_group_html(
        run_root=tmp_path,
        goal="（UIA）將滑鼠移到「文件 (已釘選)」文字",
        operations=[
            {
                "operation_number": 1,
                "action": "move_mouse",
                "ok": True,
                "message": "executed",
                "timestamp": None,
                "before": None,
                "after": None,
                "args": {
                    "instruction": "（UIA）「文件 (已釘選)」文字",
                    "anchor_instruction": "（YOLO+OCR）「文件」文字",
                    "timing": {"vision_path": "yolo_ocr"},
                },
            }
        ],
        step_number=2,
    )
    assert "回放 YOLO+OCR" in ocr_html
    assert "<dt>路徑</dt><dd>YOLO+OCR</dd>" in ocr_html

    uia_html = _render_instruction_group_html(
        run_root=tmp_path,
        goal="（UIA）將滑鼠移到「檔案總管 - 已釘選」按鈕",
        operations=[
            {
                "operation_number": 1,
                "action": "move_mouse",
                "ok": True,
                "message": "executed",
                "timestamp": None,
                "before": None,
                "after": None,
                "args": {
                    "instruction": "（UIA）「檔案總管 - 已釘選」按鈕",
                    "timing": {"vision_path": "uia", "uia_first_hit": True},
                },
            }
        ],
        step_number=1,
    )
    assert "回放 UIA" in uia_html
    assert "回放 YOLO+OCR" not in uia_html
    assert "<dt>路徑</dt><dd>UIA</dd>" in uia_html

    sub_html = _render_instruction_group_html(
        run_root=tmp_path,
        goal="（UIA）將滑鼠移到「檔案」文字",
        operations=[
            {
                "operation_number": 1,
                "action": "move_mouse",
                "ok": True,
                "message": "executed",
                "timestamp": None,
                "before": None,
                "after": None,
                "args": {
                    "instruction": "（UIA）「檔案」文字",
                    "timing": {
                        "vision_path": "uia_yolo_subtarget",
                        "uia_first_hit": True,
                    },
                },
            }
        ],
        step_number=1,
    )
    assert "回放 UIA" in sub_html
    assert "回放 YOLO+OCR" not in sub_html


def test_replay_step_summary_shows_vision_path_reason(tmp_path: Path) -> None:
    from src.common.session_html import _render_instruction_group_html

    recording = tmp_path / "recording"
    (recording / "yolo_ocr").mkdir(parents=True)
    (recording / "yolo_ocr" / "event_011.json").write_text(
        json.dumps(
            {
                "vision_path": "yolo_ocr",
                "vision_path_reason": "UIA 地標無法唯一鎖定目標",
                "candidates": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "yolo_ocr" / "event_012.json").write_text(
        json.dumps({"vision_path": "uia", "candidates": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    (recording / "yolo_ocr" / "event_012_end.json").write_text(
        json.dumps(
            {
                "vision_path": "uia",
                "vision_path_reason": "重播修復改為 UIA",
                "candidates": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    click_html = _render_instruction_group_html(
        run_root=tmp_path,
        goal="將滑鼠移到「文件」文字",
        operations=[],
        step_number=1,
        recording_target={
            "recording": recording,
            "event": {"index": 11, "kind": "click"},
            "analysis": {"instruction": "將滑鼠移到「文件」文字"},
        },
    )
    assert "YOLO+OCR：UIA 地標無法唯一鎖定目標" in click_html
    drag_html = _render_instruction_group_html(
        run_root=tmp_path,
        goal="從「甲」拖到「乙」",
        operations=[],
        step_number=2,
        recording_target={
            "recording": recording,
            "event": {"index": 12, "kind": "drag"},
            "analysis": {"instruction": "從「甲」拖到「乙」"},
        },
    )
    assert "起點 UIA" in drag_html
    assert "終點 UIA：重播修復改為 UIA" in drag_html
    plain = _render_instruction_group_html(
        run_root=tmp_path,
        goal="將滑鼠移到「文件」文字",
        operations=[],
        step_number=3,
        recording_target={
            "recording": recording,
            "event": {"index": 99, "kind": "click"},
        },
    )
    assert "YOLO+OCR" not in plain
    assert "UIA：" not in plain


def test_recording_steps_summary_shows_vision_path_reason(tmp_path: Path) -> None:
    from src.common.session_html import _render_recording_event_html

    recording = tmp_path / "recording"
    (recording / "yolo_ocr").mkdir(parents=True)
    (recording / "events").mkdir()
    (recording / "yolo_ocr" / "event_011.json").write_text(
        json.dumps(
            {
                "vision_path": "yolo_ocr",
                "vision_path_reason": "點擊處沒有可用的 UIA 文字",
                "candidates": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "yolo_ocr" / "event_012.json").write_text(
        json.dumps(
            {"vision_path": "yolo_ocr", "vision_path_reason": "沒有 UIA 快照", "candidates": []},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (recording / "yolo_ocr" / "event_012_end.json").write_text(
        json.dumps({"vision_path": "uia", "candidates": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    click_html = _render_recording_event_html(
        run_root=recording,
        event={
            "index": 11,
            "timestamp_utc": "t",
            "kind": "click",
            "button": "left",
        },
    )
    assert "YOLO+OCR：點擊處沒有可用的 UIA 文字" in click_html
    drag_html = _render_recording_event_html(
        run_root=recording,
        event={
            "index": 12,
            "timestamp_utc": "t",
            "kind": "drag",
        },
    )
    assert "起點 YOLO+OCR：沒有 UIA 快照" in drag_html
    assert "終點 UIA" in drag_html
