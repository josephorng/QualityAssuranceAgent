"""Shared helpers and fixtures for the recorder_analyze tests."""

from __future__ import annotations

import json
from pathlib import Path


from src.recorder.models import RecordedEvent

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
