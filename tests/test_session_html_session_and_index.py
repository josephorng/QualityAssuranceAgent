"""Session HTML tests: session step pages and the runs index."""

from __future__ import annotations

import json
import re
from pathlib import Path


from src.common.run_state import step_artifact_name
from src.common.session_html import (
    runs_index_html_path,
    session_html_path,
    write_runs_index_html,
    write_session_html_from_run,
)
from session_html_support import (
    _make_jpeg,
    _make_png,
    _playback_frames,
    _verify_condition_row,
    _write_hand_csv,
    _write_playback_recording,
    _write_step,
)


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
