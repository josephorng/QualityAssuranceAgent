"""Runs report server tests: editing, adding, and replay-overlay changes to recording events."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.common.runs_report_server import (
    RunsReportServer,
    add_recording_event,
    apply_recording_event_expected_outcome,
    apply_recording_event_instruction,
    apply_recording_event_step_fail_policy,
    apply_recording_event_text,
    apply_recording_event_verify_conditions,
    apply_recording_verifications,
    delete_recording_event,
    pick_recording_event_target,
    rebuild_recording_html_report,
    rename_recording_folder,
    rerun_recording_event_yolo_ocr,
    resolve_deletable_run_folder,
)
from src.common.script_helper import collect_recording_script_text
from runs_report_server_support import (
    _make_recording_landmark_run,
    _make_recording_text_input_run,
    _make_recording_two_event_run,
)


def test_apply_recording_event_text_persists_and_rebuilds(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_text_input_run(runs_root, "recording_text_edit")

    result = apply_recording_event_text(
        runs_root,
        "recording_text_edit",
        1,
        text="  正確文字  ",
    )

    assert result == {
        "text": "正確文字",
        "instruction": "輸入「正確文字」",
        "source": None,
    }
    event = json.loads(
        (runs_root / "recording_text_edit" / "events" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert event["text"] == "正確文字"
    analysis = json.loads(
        (runs_root / "recording_text_edit" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["instruction"] == "輸入「正確文字」"
    assert analysis["text_resolution"]["resolved_text"] == "正確文字"
    assert analysis["text_resolution"]["source"] == "user"
    assert analysis["text_resolution"]["recorded_text"] == "wrng"
    report = json.loads(
        (runs_root / "recording_text_edit" / "report.json").read_text(encoding="utf-8")
    )
    assert report["instructions"] == ["輸入「正確文字」"]
    html = (runs_root / "recording_text_edit" / "recording_steps.html").read_text(
        encoding="utf-8"
    )
    assert 'value="正確文字"' in html
    assert "輸入「正確文字」" in html


def test_apply_recording_event_text_updates_selected_ocr_choice(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_text_input_run(runs_root, "recording_text_ocr_edit")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["text_resolution"]["ocr_text"] = "wrong ocr"
    analysis["text_resolution"]["ocr_options"] = ["wrong ocr", "搜尋"]
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False),
        encoding="utf-8",
    )

    result = apply_recording_event_text(
        runs_root,
        "recording_text_ocr_edit",
        1,
        text="正確文字",
        source="ocr",
        choice_text="wrong ocr",
    )

    assert result["source"] == "ocr"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert analysis["text_resolution"]["ocr_text"] == "正確文字"
    assert analysis["text_resolution"]["ocr_options"] == ["正確文字", "搜尋"]
    assert analysis["text_resolution"]["recorded_text"] == "wrng"
    assert analysis["text_resolution"]["resolved_text"] == "正確文字"
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "OCR：正確文字" in html
    assert "鍵盤：wrng" in html
    assert 'data-selected-source="ocr"' in html


def test_apply_recording_event_text_updates_selected_recorded_choice(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_text_input_run(runs_root, "recording_text_kb_edit")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["text_resolution"]["source"] = "recorded"
    analysis["text_resolution"]["resolved_text"] = "wrng"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False),
        encoding="utf-8",
    )

    result = apply_recording_event_text(
        runs_root,
        "recording_text_kb_edit",
        1,
        text="fixed typed",
        source="recorded",
    )

    assert result["source"] == "recorded"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert analysis["text_resolution"]["recorded_text"] == "fixed typed"
    assert analysis["text_resolution"]["resolved_text"] == "fixed typed"
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "鍵盤：fixed typed" in html
    assert 'data-selected-source="recorded"' in html


def test_apply_recording_event_text_rejects_non_text_input(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_click_no_text")

    with pytest.raises(ValueError, match="typed-text"):
        apply_recording_event_text(
            runs_root,
            "recording_click_no_text",
            1,
            text="nope",
        )


def test_apply_recording_event_text_rejects_empty(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_text_input_run(runs_root, "recording_text_empty")

    with pytest.raises(ValueError, match="empty"):
        apply_recording_event_text(
            runs_root,
            "recording_text_empty",
            1,
            text="   ",
        )


def test_runs_report_server_text_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_text_input_run(runs_root, "recording_http_text")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps({"text": "fixed value"}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_text/events/1/text",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["text"] == "fixed value"
        assert payload["instruction"] == "輸入「fixed value」"
        assert payload.get("source") is None
    finally:
        server.stop()


def test_runs_report_server_text_endpoint_with_source(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_text_input_run(runs_root, "recording_http_text_source")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["text_resolution"]["ocr_text"] = "wrong ocr"
    analysis_path.write_text(
        json.dumps(analysis, ensure_ascii=False),
        encoding="utf-8",
    )

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps(
            {"text": "fixed value", "source": "ocr", "choice_text": "wrong ocr"},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_text_source/events/1/text",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["source"] == "ocr"
        analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
        assert analysis["text_resolution"]["ocr_text"] == "fixed value"
    finally:
        server.stop()


def test_apply_recording_event_step_fail_policy_persists_and_rejects_both(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_fail_policy")

    skip = apply_recording_event_step_fail_policy(
        runs_root,
        "recording_fail_policy",
        1,
        skip_on_fail=True,
        continue_only_on_fail=False,
    )
    assert skip == {"skip_on_fail": True, "continue_only_on_fail": False}
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["skip_on_fail"] is True
    assert analysis["continue_only_on_fail"] is False
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'class="skip-on-fail"' in html
    assert "失敗可跳過" in html
    assert "失敗才繼續" in html

    cont = apply_recording_event_step_fail_policy(
        runs_root,
        "recording_fail_policy",
        1,
        skip_on_fail=False,
        continue_only_on_fail=True,
    )
    assert cont == {"skip_on_fail": False, "continue_only_on_fail": True}
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["skip_on_fail"] is False
    assert analysis["continue_only_on_fail"] is True

    with pytest.raises(ValueError, match="mutually exclusive"):
        apply_recording_event_step_fail_policy(
            runs_root,
            "recording_fail_policy",
            1,
            skip_on_fail=True,
            continue_only_on_fail=True,
        )


def test_apply_recording_event_expected_outcome_persists_and_rebuilds(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_outcome_edit")

    result = apply_recording_event_expected_outcome(
        runs_root,
        "recording_outcome_edit",
        1,
        expected_outcome="  對話框已開啟  ",
    )

    assert result == {"expected_outcome": "對話框已開啟", "use_expected_outcome": True}
    analysis = json.loads(
        (runs_root / "recording_outcome_edit" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["expected_outcome"] == "對話框已開啟"
    report = json.loads(
        (runs_root / "recording_outcome_edit" / "report.json").read_text(encoding="utf-8")
    )
    assert report["expected_outcomes"] == ["對話框已開啟"]
    html = (runs_root / "recording_outcome_edit" / "recording_steps.html").read_text(
        encoding="utf-8"
    )
    assert 'class="expected-outcome-input"' in html
    assert "對話框已開啟" in html
    assert 'data-expected-outcome="對話框已開啟"' in html


def test_apply_recording_event_verify_conditions_persists_unchecked(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_verify_toggle")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "disappeared": [
            {"title": "快顯主機", "class_name": "Popup", "process_name": "explorer.exe"},
            {"title": "檔案總管", "class_name": "CabinetWClass", "process_name": "explorer.exe"},
        ],
        "clipboard": "copied",
    }
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_toggle",
        1,
        disabled=["disappeared:0", "clipboard"],
    )

    assert result == {"disabled": ["clipboard", "disappeared:0"]}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["window_verify_disabled"] == ["clipboard", "disappeared:0"]
    assert len(saved["window_verify"]["disappeared"]) == 2
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'data-verify-key="disappeared" data-verify-index="0">' in html
    assert 'data-verify-key="disappeared" data-verify-index="1" checked' in html
    assert 'data-verify-key="clipboard">' in html

    cleared = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_toggle",
        1,
        disabled=[],
    )
    assert cleared == {"disabled": []}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert "window_verify_disabled" not in saved
    with pytest.raises(ValueError):
        apply_recording_event_verify_conditions(
            runs_root,
            "recording_verify_toggle",
            1,
            disabled=["disappeared"],
        )


def test_apply_recording_event_verify_conditions_toggles_scroll_and_combo(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_verify_scroll_combo")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "scroll": 28.0,
        "combo_value": "非隨插即用驅動程式",
    }
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_scroll_combo",
        1,
        disabled=["combo_value"],
    )

    assert result == {"disabled": ["combo_value"]}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["window_verify_disabled"] == ["combo_value"]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "捲動位置" in html
    assert "28.0%" in html
    assert 'data-verify-key="scroll" checked' in html
    assert "下拉選單值" in html
    assert "非隨插即用驅動程式" in html
    assert 'data-verify-key="combo_value">' in html


def test_apply_recording_event_verify_conditions_allows_tool_args_click_window(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_verify_click_window")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "foreground": {
            "title": "神網7",
            "class_name": "WinForms",
            "process_name": "WM7Ldr.exe",
        }
    }
    analysis["tool_calls"] = [
        {
            "name": "move_mouse",
            "arguments": {
                "instruction": "「確定」文字",
                "click_window": {
                    "title": "神網7",
                    "class_name": "WinForms",
                    "process_name": "WM7Ldr.exe",
                },
            },
        }
    ]
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = apply_recording_event_verify_conditions(
        runs_root,
        "recording_verify_click_window",
        1,
        disabled=["click_window"],
    )

    assert result == {"disabled": ["click_window"]}
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["window_verify_disabled"] == ["click_window"]
    assert "click_window" not in saved["window_verify"]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'data-verify-key="click_window">' in html
    assert 'data-verify-key="foreground" checked' in html


def test_apply_recording_verifications_toggles_every_step(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = runs_root / "recording_verify_all"
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    for index, enabled in ((1, True), (2, False)):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T12:00:0{index}+00:00",
                    "kind": "click",
                    "screenshot_path": "",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        analysis: dict = {
            "event_index": index,
            "instruction": f"步驟 {index}",
            "expected_outcome": f"結果 {index}",
            "use_expected_outcome": enabled,
            "window_verify": {
                "disappeared": [
                    {
                        "title": "快顯",
                        "class_name": "Popup",
                        "process_name": "explorer.exe",
                    }
                ],
                "clipboard": "copied",
            },
        }
        if index == 2:
            analysis["window_verify_disabled"] = ["clipboard"]
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps(analysis, ensure_ascii=False),
            encoding="utf-8",
        )
    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": "recording_verify_all",
                "event_count": 2,
                "events": ["events/event_001.json", "events/event_002.json"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "instructions": ["步驟 1", "步驟 2"],
                "expected_outcomes": ["結果 1", None],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    result = apply_recording_verifications(
        runs_root,
        "recording_verify_all",
        enabled=False,
    )

    assert result == {"enabled": False, "updated": 2}
    for index in (1, 2):
        saved = json.loads(
            (run_root / "analysis" / f"event_{index:03d}.json").read_text(encoding="utf-8")
        )
        assert saved["use_expected_outcome"] is False
        assert saved["expected_outcome"] == f"結果 {index}"
        assert saved["window_verify_disabled"] == ["clipboard", "disappeared:0"]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["expected_outcomes"] == [None, None]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert 'class="verify-all-steps"' in html
    for event_id in ("event-1", "event-2"):
        section = html.split(f'id="{event_id}"', 1)[1].split('id="event-', 1)[0]
        assert 'class="use-expected-outcome"' in section
        assert 'class="use-expected-outcome" checked' not in section
        assert 'data-verify-key="clipboard" checked' not in section
        assert 'data-verify-key="disappeared" data-verify-index="0" checked' not in section
        assert 'data-verify-key="expected_outcome" checked' not in section

    turned_on = apply_recording_verifications(
        runs_root,
        "recording_verify_all",
        enabled=True,
    )
    assert turned_on == {"enabled": True, "updated": 2}
    saved = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert saved["use_expected_outcome"] is True
    assert saved["expected_outcome"] == "結果 1"
    assert "window_verify_disabled" not in saved
    with pytest.raises(ValueError):
        apply_recording_verifications(
            runs_root,
            "recording_verify_all",
            enabled="no",
        )


def test_apply_recording_event_expected_outcome_clears_when_empty(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_outcome_clear")

    result = apply_recording_event_expected_outcome(
        runs_root,
        "recording_outcome_clear",
        1,
        expected_outcome="   ",
    )

    assert result == {"expected_outcome": None, "use_expected_outcome": False}
    analysis = json.loads(
        (runs_root / "recording_outcome_clear" / "analysis" / "event_001.json").read_text(
            encoding="utf-8"
        )
    )
    assert analysis["expected_outcome"] is None
    report = json.loads(
        (runs_root / "recording_outcome_clear" / "report.json").read_text(encoding="utf-8")
    )
    assert report["expected_outcomes"] == [None]


def test_runs_report_server_expected_outcome_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_http_outcome")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps(
            {"expected_outcome": "畫面已更新"},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_outcome/events/1/expected_outcome",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["expected_outcome"] == "畫面已更新"
    finally:
        server.stop()


def test_add_recording_event_appends_wait_text_and_manual(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_append")

    wait_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="wait",
        duration_seconds=3,
    )
    assert wait_result["event_index"] == 3
    assert wait_result["remaining"] == 3
    assert wait_result["instruction"] == "等待 3 秒"

    text_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="text_input",
        text="  hello  ",
    )
    assert text_result["event_index"] == 4
    assert text_result["instruction"] == "輸入「hello」"

    manual_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="manual",
        instruction="確認視窗已開啟",
        expected_outcome="  對話框出現  ",
    )
    assert manual_result["event_index"] == 5
    assert manual_result["instruction"] == "確認視窗已開啟"

    condition_result = add_recording_event(
        runs_root,
        "recording_add_append",
        kind="condition",
        text="「取代目的地中的檔案」文字",
        presence="has",
        then_action="點擊「取代目的地中的檔案」文字",
    )
    assert condition_result["event_index"] == 6
    assert (
        condition_result["instruction"]
        == "如果畫面上有「取代目的地中的檔案」文字，則點擊「取代目的地中的檔案」文字"
    )

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["event_count"] == 6
    assert session["events"] == [
        "events/event_001.json",
        "events/event_002.json",
        "events/event_003.json",
        "events/event_004.json",
        "events/event_005.json",
        "events/event_006.json",
    ]

    wait_event = json.loads((run_root / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert wait_event["kind"] == "wait"
    assert wait_event["duration_seconds"] == 3.0
    wait_analysis = json.loads(
        (run_root / "analysis" / "event_003.json").read_text(encoding="utf-8")
    )
    assert wait_analysis["instruction"] == "等待 3 秒"

    text_event = json.loads((run_root / "events" / "event_004.json").read_text(encoding="utf-8"))
    assert text_event["kind"] == "text_input"
    assert text_event["text"] == "hello"

    manual_analysis = json.loads(
        (run_root / "analysis" / "event_005.json").read_text(encoding="utf-8")
    )
    assert manual_analysis["expected_outcome"] == "對話框出現"

    condition_event = json.loads(
        (run_root / "events" / "event_006.json").read_text(encoding="utf-8")
    )
    assert condition_event["kind"] == "condition"
    assert condition_event["text"] == "「取代目的地中的檔案」文字"
    assert condition_event["presence"] == "has"
    assert condition_event["then_action"] == "點擊「取代目的地中的檔案」文字"

    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == [
        "點擊「搜尋」按鈕",
        "點擊「確定」按鈕",
        "等待 3 秒",
        "輸入「hello」",
        "確認視窗已開啟",
        "如果畫面上有「取代目的地中的檔案」文字，則點擊「取代目的地中的檔案」文字",
    ]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "等待 3 秒" in html
    assert "輸入「hello」" in html
    assert "確認視窗已開啟" in html
    assert "如果畫面上有「取代目的地中的檔案」文字，則點擊「取代目的地中的檔案」文字" in html
    assert "條件" in html
    assert 'value="condition"' in html
    assert 'id="add-step-dialog"' in html
    assert (run_root / "screenshots" / "event_003.jpeg").is_file()


def test_add_recording_event_condition_missing_without_then(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_condition")

    result = add_recording_event(
        runs_root,
        "recording_add_condition",
        kind="condition",
        text="「載入中」文字",
        presence="missing",
    )
    assert result["instruction"] == "如果畫面上沒有「載入中」文字"

    event = json.loads((run_root / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert event["kind"] == "condition"
    assert event["presence"] == "missing"
    assert "then_action" not in event

    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "如果畫面上沒有「載入中」文字" in html
    assert "畫面上沒有" in html
    assert 'data-kind="condition"' in html


def test_add_recording_event_inserts_between_without_renumbering(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_insert")

    result = add_recording_event(
        runs_root,
        "recording_add_insert",
        kind="wait",
        after_event_index=1,
        duration_seconds=2,
    )
    assert result["event_index"] == 3

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["events"] == [
        "events/event_001.json",
        "events/event_003.json",
        "events/event_002.json",
    ]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == [
        "點擊「搜尋」按鈕",
        "等待 2 秒",
        "點擊「確定」按鈕",
    ]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    first = html.split('data-event-index="1"', 1)[1]
    wait_at = first.index('data-event-index="3"')
    second_at = first.index('data-event-index="2"')
    assert wait_at < second_at
    number_after_wait = first[wait_at:].split('instruction-number">', 1)[1][:2]
    assert number_after_wait == "2."
    assert '<span class="instruction-number">1.</span>' in html
    assert 'id="event-3"' in html


def test_add_recording_event_wait_clears_virtual_wait_instruction(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_wait_clear")
    analysis_path = run_root / "analysis" / "event_002.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["wait_instruction"] = "等待 11 秒"
    analysis["elapsed_since_previous_seconds"] = 10.25
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")

    result = add_recording_event(
        runs_root,
        "recording_add_wait_clear",
        kind="wait",
        after_event_index=1,
        duration_seconds=11,
    )
    assert result["instruction"] == "等待 11 秒"

    cleared = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert "wait_instruction" not in cleared
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == [
        "點擊「搜尋」按鈕",
        "等待 11 秒",
        "點擊「確定」按鈕",
    ]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert html.count('data-kind="wait"') == 1
    wait_group = html.split('data-kind="wait"', 1)[1].split("</details>", 1)[0]
    assert "等待 11 秒" in wait_group
    assert 'data-instruction="等待 11 秒"' in wait_group


def test_delete_recording_event_preserves_custom_session_order(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_then_delete")
    add_recording_event(
        runs_root,
        "recording_add_then_delete",
        kind="manual",
        after_event_index=1,
        instruction="中間步驟",
    )

    result = delete_recording_event(runs_root, "recording_add_then_delete", 1)
    assert result["remaining"] == 2

    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    assert session["events"] == ["events/event_003.json", "events/event_002.json"]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"] == ["中間步驟", "點擊「確定」按鈕"]


def test_add_recording_event_rejects_unknown_kind_and_empty_instruction(
    tmp_path: Path,
) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_two_event_run(runs_root, "recording_add_reject")

    with pytest.raises(ValueError, match="unknown kind"):
        add_recording_event(
            runs_root,
            "recording_add_reject",
            kind="drag",
            instruction="nope",
        )
    with pytest.raises(ValueError, match="instruction is empty"):
        add_recording_event(
            runs_root,
            "recording_add_reject",
            kind="click",
            instruction="   ",
        )
    with pytest.raises(ValueError, match="instruction is empty"):
        add_recording_event(
            runs_root,
            "recording_add_reject",
            kind="manual",
        )


def test_apply_recording_event_instruction_persists(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_edit_instruction")
    # Seed an old cache entry for the previous instruction text.
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": "點擊「搜尋」按鈕",
                "tool_calls": [
                    {
                        "name": "move_mouse",
                        "arguments": {"instruction": "點擊「搜尋」按鈕"},
                    },
                    {
                        "name": "click",
                        "arguments": {
                            "button": "left",
                            "clicks": 1,
                            "instruction": "點擊「搜尋」按鈕",
                        },
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    from src.recorder.compile_tool_calls import rebuild_recording_instruction_tool_cache

    rebuild_recording_instruction_tool_cache(run_root)

    result = apply_recording_event_instruction(
        runs_root,
        "recording_edit_instruction",
        1,
        instruction="  點擊「新目標」  ",
    )
    assert result == {
        "instruction": "點擊「新目標」",
        "use_char_target": False,
    }
    analysis = json.loads((run_root / "analysis" / "event_001.json").read_text(encoding="utf-8"))
    assert analysis["instruction"] == "點擊「新目標」"
    assert [c["name"] for c in analysis["tool_calls"]] == ["move_mouse", "click"]
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    assert report["instructions"][0] == "點擊「新目標」"
    cache = json.loads((run_root / "instruction_tool_cache.json").read_text(encoding="utf-8"))
    assert "點擊「搜尋」按鈕" not in cache["entries"]
    assert "點擊「新目標」" in cache["entries"]
    assert cache["entries"]["點擊「新目標」"]["tool_calls"] == analysis["tool_calls"]


def test_runs_report_server_add_event_endpoint(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_http_add")

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps(
            {
                "kind": "wait",
                "after_event_index": 1,
                "duration_seconds": 4,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_add/events/add",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["event_index"] == 3
        assert payload["instruction"] == "等待 4 秒"
        session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
        assert session["events"] == [
            "events/event_001.json",
            "events/event_003.json",
            "events/event_002.json",
        ]

        bad = urllib.request.Request(
            f"{base}/api/runs/recording_http_add/events/add",
            method="POST",
            data=json.dumps({"kind": "nope"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.stop()


def test_apply_instruction_updates_collected_script_text(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_script_apply")
    result = apply_recording_event_instruction(
        runs_root,
        "recording_script_apply",
        1,
        instruction="點擊「新目標」",
    )
    assert result["instruction"] == "點擊「新目標」"
    script = collect_recording_script_text(run_root)
    assert "等待 2 秒" not in script
    assert "點擊「新目標」" in script
    assert "# expected_outcome: 搜尋結果已顯示" in script
    assert not (run_root / "script.txt").exists()


def test_rename_recording_folder_moves_and_rejects_illegal(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_to_rename")
    (run_root / "recording_steps.html").write_text("<html></html>", encoding="utf-8")

    result = rename_recording_folder(runs_root, "recording_to_rename", "開啟神網")
    assert result == {"old_id": "recording_to_rename", "new_id": "開啟神網"}
    assert not (runs_root / "recording_to_rename").exists()
    assert (runs_root / "開啟神網" / "session.json").is_file()
    assert (runs_root / "開啟神網" / "recording_steps.html").is_file()

    with pytest.raises(ValueError, match="invalid"):
        rename_recording_folder(runs_root, "開啟神網", "bad/name")
    with pytest.raises(ValueError, match="already exists"):
        _make_recording_landmark_run(runs_root, "other")
        rename_recording_folder(runs_root, "開啟神網", "other")


def test_rebuild_recording_html_report_rewrites_page(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_rebuild_html")
    stale = run_root / "recording_steps.html"
    stale.write_text("<html>stale</html>", encoding="utf-8")

    result = rebuild_recording_html_report(runs_root, "recording_rebuild_html")
    assert result == {"html": "recording_steps.html"}
    html = stale.read_text(encoding="utf-8")
    assert "stale" not in html
    assert 'class="rebuild-page"' in html
    assert "重新產生報告" in html
    assert 'class="delete-page"' in html
    assert html.index('class="rebuild-page"') < html.index('class="delete-page"')

    with pytest.raises(ValueError, match="run folder not found"):
        rebuild_recording_html_report(runs_root, "missing_recording")
    report_only = runs_root / "task_session_only"
    report_only.mkdir(parents=True)
    (report_only / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="not a recording"):
        rebuild_recording_html_report(runs_root, "task_session_only")


def test_resolve_deletable_run_folder_accepts_unicode(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "錄製 測試")
    target = resolve_deletable_run_folder(runs_root, "錄製 測試")
    assert target.name == "錄製 測試"


def test_add_recording_event_click_copies_monitor_offset(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_add_click_offset")
    event_path = run_root / "events" / "event_002.json"
    event = json.loads(event_path.read_text(encoding="utf-8"))
    event["monitor_index"] = 1
    event["monitor_offset"] = [1920, 0]
    event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")

    result = add_recording_event(
        runs_root,
        "recording_add_click_offset",
        kind="click",
        instruction="點擊「下一步」",
        after_event_index=2,
    )
    assert result["event_index"] == 3
    added = json.loads((run_root / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert added["kind"] == "click"
    assert added["cursor_xy"] is None
    assert added["monitor_index"] == 1
    assert added["monitor_offset"] == [1920, 0]


def test_rerun_recording_event_yolo_ocr_null_cursor_needs_pick(
    tmp_path: Path, monkeypatch
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_yolo_null_cursor")
    event_path = run_root / "events" / "event_001.json"
    event = json.loads(event_path.read_text(encoding="utf-8"))
    event["cursor_xy"] = None
    event["monitor_offset"] = [100, 200]
    event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
    original_instruction = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )["instruction"]

    def fake_yolo(event_obj, *, run_dir, persist_debug=True):
        payload = {
            "event_index": event_obj.index,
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
            "candidate_text": "搜尋 / 確定",
            "detection_count": 2,
        }
        (run_dir / "yolo_ocr").mkdir(exist_ok=True)
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "used_vision": True,
            "candidates": payload["candidates"],
            "detection_count": 2,
            "candidate_text": "搜尋 / 確定",
        }

    monkeypatch.setattr(
        "src.common.runs_report_server.event_targets.run_pointer_event_yolo_ocr",
        fake_yolo,
    )

    result = rerun_recording_event_yolo_ocr(
        runs_root, "recording_yolo_null_cursor", 1
    )
    assert result["needs_pick_target"] is True
    assert result["candidate_count"] == 2
    assert result["instruction"] == original_instruction
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["instruction"] == original_instruction


def test_pick_recording_event_target_sets_cursor_and_rebuilds(
    tmp_path: Path, monkeypatch
) -> None:
    runs_root = tmp_path / "runs"
    run_root = _make_recording_landmark_run(runs_root, "recording_pick_target")
    event_path = run_root / "events" / "event_001.json"
    event = json.loads(event_path.read_text(encoding="utf-8"))
    event["cursor_xy"] = None
    event["monitor_offset"] = [1000, 100]
    event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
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
                        "bbox": [80, 90, 40, 16],
                        "center": [100, 98],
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

    def fake_yolo(event_obj, *, run_dir, persist_debug=True):
        assert event_obj.cursor_xy == (1100, 198)
        payload = {
            "event_index": event_obj.index,
            "cursor_xy": list(event_obj.cursor_xy),
            "local_cursor": [100, 98],
            "candidates": [
                {
                    "bbox": [80, 90, 40, 16],
                    "center": [100, 98],
                    "class_name": "text",
                    "text": "確定",
                },
                {
                    "bbox": [10, 10, 20, 20],
                    "center": [20, 20],
                    "class_name": "text",
                    "text": "搜尋",
                },
            ],
            "candidate_text": "[index 0] text=確定\n[index 1] text=搜尋",
            "detection_count": 2,
        }
        (run_dir / "yolo_ocr" / "event_001.json").write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "used_vision": True,
            "candidates": payload["candidates"],
            "detection_count": 2,
            "candidate_text": payload["candidate_text"],
            "local_cursor": (100, 98),
        }

    monkeypatch.setattr(
        "src.common.runs_report_server.event_targets.run_pointer_event_yolo_ocr",
        fake_yolo,
    )

    result = pick_recording_event_target(
        runs_root,
        "recording_pick_target",
        1,
        primary_index=1,
    )
    assert result["cursor_xy"] == [1100, 198]
    assert "確定" in result["instruction"]

    saved = json.loads(event_path.read_text(encoding="utf-8"))
    assert saved["cursor_xy"] == [1100, 198]
    analysis = json.loads(
        (run_root / "analysis" / "event_001.json").read_text(encoding="utf-8")
    )
    assert analysis["instruction"] == result["instruction"]
    html = (run_root / "recording_steps.html").read_text(encoding="utf-8")
    assert "確定" in html
    assert 'class="pick-target"' not in html


def test_runs_report_server_pick_target_endpoint(tmp_path: Path, monkeypatch) -> None:
    runs_root = tmp_path / "runs"
    _make_recording_landmark_run(runs_root, "recording_http_pick")

    monkeypatch.setattr(
        "src.common.runs_report_server.http_handler.pick_recording_event_target",
        lambda *args, **kwargs: {
            "instruction": "將滑鼠移到「確定」文字，並點擊滑鼠一下。",
            "cursor_xy": [50, 60],
            "primary_index": 0,
            "candidate_count": 2,
        },
    )

    server = RunsReportServer(runs_root)
    try:
        base = server.start()
        body = json.dumps({"primary_index": 1}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/recording_http_pick/events/1/pick_target",
            method="POST",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
            assert response.status == 200
        assert payload["ok"] is True
        assert payload["cursor_xy"] == [50, 60]
        assert "確定" in payload["instruction"]
    finally:
        server.stop()


def test_replay_overlay_save_persists_instruction_and_verify_checks(tmp_path: Path) -> None:
    from app_main_hub import MainHub
    from src.common.session_html import window_verify_check_rows

    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_overlay_edit")
    analysis_path = run_root / "analysis" / "event_001.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    analysis["window_verify"] = {
        "disappeared": [
            {"title": "快顯主機", "class_name": "Popup", "process_name": "explorer.exe"},
        ],
        "clipboard": "copied",
    }
    analysis["window_verify_disabled"] = ["clipboard"]
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")
    rows = window_verify_check_rows(analysis)
    assert rows[0][0] == "disappeared"
    assert rows[0][1] == 0
    assert rows[0][2] == "視窗消失"
    assert "快顯主機" in rows[0][3]
    assert "<" not in rows[0][3]
    assert rows[0][4] is True
    assert ("clipboard", None, "剪貼簿", "copied", False) in rows

    hub = MainHub.__new__(MainHub)
    hub._persist_replay_step_edit(
        run_root,
        1,
        instruction="點擊「新目標」",
        disabled=["disappeared:0"],
        skip_on_fail=True,
        continue_only_on_fail=False,
    )

    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["instruction"] == "點擊「新目標」"
    assert saved["window_verify_disabled"] == ["disappeared:0"]
    assert saved["skip_on_fail"] is True
    assert saved["continue_only_on_fail"] is False

    hub._persist_replay_step_edit(
        run_root,
        1,
        instruction="點擊「新目標」",
        disabled=["disappeared:0"],
        skip_on_fail=False,
        continue_only_on_fail=True,
    )
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["skip_on_fail"] is False
    assert saved["continue_only_on_fail"] is True

    with pytest.raises(ValueError, match="empty"):
        hub._persist_replay_step_edit(
            run_root,
            1,
            instruction="   ",
            disabled=["disappeared:0"],
        )
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["instruction"] == "點擊「新目標」"

    with pytest.raises(ValueError, match="mutually exclusive"):
        hub._persist_replay_step_edit(
            run_root,
            1,
            instruction="點擊「新目標」",
            disabled=["disappeared:0"],
            skip_on_fail=True,
            continue_only_on_fail=True,
        )


def test_replay_overlay_delete_drops_unstarted_step_and_keeps_finished(
    tmp_path: Path,
) -> None:
    from app_main_hub import MainHub
    from src.common.run_control import (
        peek_pending_step_jump,
        request_step_jump,
        reset_run_control,
        set_step_busy,
        step_is_busy,
    )

    set_step_busy(True)
    assert step_is_busy() is True
    reset_run_control()
    assert step_is_busy() is False

    runs_root = tmp_path / "runs"
    run_root = _make_recording_two_event_run(runs_root, "recording_overlay_delete")
    hub = MainHub.__new__(MainHub)
    hub._active_recording_dir = run_root
    hub._replay_step_instructions = ["first", "second"]
    hub._replay_event_indices = [1, 2]
    hub._replay_nav_index = 1
    hub._replay_nav_held = False
    hub._replay_step_errors = {0: "kept"}
    hub._replay_overlay = None
    hub._replay_run_index = 0
    hub._pending_replay_delete = None
    hub._status = type("Status", (), {"configure": lambda *args, **kwargs: None})()

    hub._finish_replay_step_delete(2, 1, keep_in_session=False)

    assert not (run_root / "events" / "event_002.json").is_file()
    assert not (run_root / "analysis" / "event_002.json").is_file()
    assert hub._replay_step_instructions == ["first"]
    assert hub._replay_event_indices == [1]
    assert hub._replay_nav_index == 0
    assert hub._replay_step_errors == {0: "kept"}

    hub._replay_step_instructions = ["first", "second"]
    hub._replay_event_indices = [1, 2]
    hub._replay_run_index = 1
    hub._finish_replay_step_delete(1, 0, keep_in_session=True)

    assert not (run_root / "events" / "event_001.json").is_file()
    assert hub._replay_step_instructions == ["first", "second"]

    request_step_jump(2)
    hub._replay_step_instructions = ["a", "b", "c"]
    hub._replay_event_indices = [1, 2, 3]
    hub._replay_nav_index = 2
    hub._replay_nav_held = True
    hub._replay_step_errors = {}
    hub._drop_replay_step_from_overlay(0)

    assert peek_pending_step_jump() == 1
    assert hub._replay_step_instructions == ["b", "c"]
    assert hub._replay_nav_index == 1
    reset_run_control()
