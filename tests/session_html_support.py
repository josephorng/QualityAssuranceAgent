"""Shared helpers and fixtures for the session_html tests."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from PIL import Image

from src.common.run_state import step_artifact_name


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


def _verify_condition_row(html: str, key: str, index: int | None = None) -> str:
    needle = f'data-verify-key="{key}"'
    if index is not None:
        needle += f' data-verify-index="{index}"'
    key_at = html.find(needle)
    assert key_at >= 0
    start = html.rfind('<li class="verify-condition-row', 0, key_at)
    end = html.find("</li>", key_at)
    return html[start:end]


def _playback_frames(html: str) -> list[dict]:
    match = re.search(
        r'<script type="application/json" id="recording-playback-frames">(.*?)</script>',
        html,
    )
    assert match is not None
    return json.loads(match.group(1))
