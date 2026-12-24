"""Session HTML tests: recording page screenshots, overlays, and verify conditions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from src.common.io_utils import imread_bgr
from src.common.run_state import step_artifact_name
from src.common.session_html import (
    recording_html_path,
    write_recording_html_from_run,
    write_session_html_from_run,
)
from session_html_support import (
    _make_jpeg,
    _make_png,
    _playback_frames,
    _write_hand_csv,
    _write_playback_recording,
    _write_recording_fixture,
    _write_step,
)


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
