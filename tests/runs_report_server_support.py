"""Shared helpers and fixtures for the runs_report_server tests."""

from __future__ import annotations

import json
from pathlib import Path




def _make_report_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "session_steps.html").write_text("<html></html>", encoding="utf-8")
    (run_root / "report.json").write_text(
        json.dumps({"script_name": f"{name}.txt", "session_end_reason": "completed"}),
        encoding="utf-8",
    )
    (run_root / "note.txt").write_text("bug payload", encoding="utf-8")
    return run_root


def _make_recording_landmark_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "yolo_ocr").mkdir()
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "click",
                "cursor_xy": [10, 20],
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    instruction = (
        "將滑鼠移到「搜尋」文字（在「已選取 2 個項目」文字的左下方），並點擊滑鼠一下。"
    )
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": instruction,
                "wait_instruction": "等待 2 秒",
                "expected_outcome": "搜尋結果已顯示",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "recorded": 1,
                "instructions": ["等待 2 秒", instruction],
                "expected_outcomes": [None, "搜尋結果已顯示"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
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
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "session.json").write_text(
        json.dumps({"run_id": name, "event_count": 1}),
        encoding="utf-8",
    )
    return run_root


def _add_clicked_char(run_root: Path, *, char: str = "搜", index: int = 0) -> None:
    yolo_path = run_root / "yolo_ocr" / "event_001.json"
    payload = json.loads(yolo_path.read_text(encoding="utf-8"))
    payload["candidates"][0]["clicked_char"] = char
    payload["candidates"][0]["clicked_char_index"] = index
    yolo_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _make_recording_two_event_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "screenshots").mkdir()
    (run_root / "yolo_ocr").mkdir()

    shot1 = run_root / "screenshots" / "event_001.jpeg"
    shot2 = run_root / "screenshots" / "event_002.jpeg"
    shot1.write_bytes(b"\xff\xd8\xff\xd9")
    shot2.write_bytes(b"\xff\xd8\xff\xd9")

    for index, instruction in (
        (1, "點擊「搜尋」按鈕"),
        (2, "點擊「確定」按鈕"),
    ):
        (run_root / "events" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {
                    "index": index,
                    "timestamp_utc": f"2026-07-21T04:00:0{index}+00:00",
                    "kind": "click",
                    "cursor_xy": [10, 20],
                    "screenshot_path": str(run_root / "screenshots" / f"event_{index:03d}.jpeg"),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_root / "analysis" / f"event_{index:03d}.json").write_text(
            json.dumps(
                {"event_index": index, "instruction": instruction},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (run_root / "yolo_ocr" / f"event_{index:03d}.json").write_text(
            json.dumps({"event_index": index, "candidates": []}, ensure_ascii=False),
            encoding="utf-8",
        )

    (run_root / "session.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "started_at_utc": "2026-07-21T04:00:00+00:00",
                "stopped_at_utc": "2026-07-21T04:01:00+00:00",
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
                "run_id": name,
                "recorded": 2,
                "processed": 2,
                "cached": 2,
                "instructions": ["點擊「搜尋」按鈕", "點擊「確定」按鈕"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return run_root


def _make_recording_three_event_run(runs_root: Path, name: str) -> Path:
    run_root = _make_recording_two_event_run(runs_root, name)
    shot3 = run_root / "screenshots" / "event_003.jpeg"
    shot3.write_bytes(b"\xff\xd8\xff\xd9")
    (run_root / "events" / "event_003.json").write_text(
        json.dumps(
            {
                "index": 3,
                "timestamp_utc": "2026-07-21T04:00:03+00:00",
                "kind": "click",
                "cursor_xy": [30, 40],
                "screenshot_path": str(shot3),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "analysis" / "event_003.json").write_text(
        json.dumps(
            {"event_index": 3, "instruction": "點擊「取消」按鈕"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "yolo_ocr" / "event_003.json").write_text(
        json.dumps({"event_index": 3, "candidates": []}, ensure_ascii=False),
        encoding="utf-8",
    )
    session = json.loads((run_root / "session.json").read_text(encoding="utf-8"))
    session["event_count"] = 3
    session["events"] = [
        "events/event_001.json",
        "events/event_002.json",
        "events/event_003.json",
    ]
    (run_root / "session.json").write_text(
        json.dumps(session, ensure_ascii=False),
        encoding="utf-8",
    )
    report = json.loads((run_root / "report.json").read_text(encoding="utf-8"))
    report["recorded"] = 3
    report["processed"] = 3
    report["cached"] = 3
    report["instructions"] = [
        "點擊「搜尋」按鈕",
        "點擊「確定」按鈕",
        "點擊「取消」按鈕",
    ]
    (run_root / "report.json").write_text(
        json.dumps(report, ensure_ascii=False),
        encoding="utf-8",
    )
    return run_root


def _set_analysis_verification(
    run_root: Path,
    event_index: int,
    *,
    expected_outcome: str | None,
    use_expected_outcome: bool,
    window_verify: dict,
    window_verify_disabled: list[str] | None = None,
) -> None:
    path = run_root / "analysis" / f"event_{event_index:03d}.json"
    analysis = json.loads(path.read_text(encoding="utf-8"))
    if expected_outcome is None:
        analysis.pop("expected_outcome", None)
    else:
        analysis["expected_outcome"] = expected_outcome
    analysis["use_expected_outcome"] = use_expected_outcome
    analysis["window_verify"] = window_verify
    if window_verify_disabled:
        analysis["window_verify_disabled"] = window_verify_disabled
    else:
        analysis.pop("window_verify_disabled", None)
    analysis.pop("settle_after_seconds", None)
    path.write_text(json.dumps(analysis, ensure_ascii=False), encoding="utf-8")


def _set_event_window_snapshot(
    run_root: Path,
    event_index: int,
    *,
    windows_before: list[dict],
    windows_after: list[dict],
    signals_before: dict | None = None,
    signals_after: dict | None = None,
    signal_kind: str = "click",
) -> None:
    path = run_root / "events" / f"event_{event_index:03d}.json"
    event = json.loads(path.read_text(encoding="utf-8"))
    debug: dict = {
        "windows_before": windows_before,
        "windows_after": windows_after,
        "signal_kind": signal_kind,
    }
    if signals_before is not None:
        debug["signals_before"] = signals_before
    if signals_after is not None:
        debug["signals_after"] = signals_after
    event["window_snapshot_debug"] = debug
    path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")


def _sample_dialog_window(
    *,
    hwnd: int = 42,
    title: str = "登入系統",
    class_name: str = "WindowsForms10.Window.8.app.0.x",
    process_name: str = "WM7Ldr.exe",
) -> dict:
    return {
        "hwnd": hwnd,
        "title": title,
        "pid": 1,
        "left": 10,
        "top": 10,
        "width": 200,
        "height": 100,
        "is_minimized": False,
        "is_maximized": False,
        "class_name": class_name,
        "process_name": process_name,
    }


def _make_recording_text_input_run(runs_root: Path, name: str) -> Path:
    run_root = runs_root / name
    run_root.mkdir(parents=True)
    (run_root / "events").mkdir()
    (run_root / "analysis").mkdir()
    (run_root / "events" / "event_001.json").write_text(
        json.dumps(
            {
                "index": 1,
                "timestamp_utc": "2026-07-21T04:00:00+00:00",
                "kind": "text_input",
                "text": "wrong ocr",
                "screenshot_path": "",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    instruction = "輸入「wrong ocr」"
    (run_root / "analysis" / "event_001.json").write_text(
        json.dumps(
            {
                "event_index": 1,
                "instruction": instruction,
                "wait_instruction": "等待 2 秒",
                "text_resolution": {
                    "recorded_text": "wrng",
                    "resolved_text": "wrong ocr",
                    "source": "ocr",
                    "reason": "vision-first OCR",
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_root / "report.json").write_text(
        json.dumps(
            {
                "run_id": name,
                "recorded": 1,
                "instructions": ["等待 2 秒", instruction],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return run_root
