"""Session HTML tests: recording page tool calls, typed text candidates, and step summaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common import settings as settings_module
from src.common.run_state import step_artifact_name
from src.common.session_html import (
    _typed_text_candidates,
    runs_index_html_path,
    write_recording_html_from_run,
    write_runs_index_html,
    write_session_html_from_run,
)
from session_html_support import (
    _make_png,
    _write_hand_csv,
    _write_recording_fixture,
)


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
