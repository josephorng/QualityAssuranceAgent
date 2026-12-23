"""Tests for mid-recording vision fingerprint cache and prefetch worker."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cua_mcp.select_mouse_target import _detection_from_bbox
from cua_mcp.yolo_onnx import YOLO_CLASS_TEXT
from src.recorder.models import RecordedEvent
from src.recorder.orchestrator import prepare_event_vision
from src.recorder.vision_context import (
    build_vision_context,
    try_rebuild_vision_from_cache,
    vision_source_fingerprint,
)
from src.recorder.vision_prefetch import VisionPrefetchWorker
from package_patch import patch_package


def _parallel_safe_drag_fakes(start_detections, end_detections):
    start_img = np.zeros((100, 100, 3), dtype=np.uint8)
    end_img = np.full((100, 100, 3), 1, dtype=np.uint8)

    def fake_imread(path):
        name = Path(path).name.lower()
        return end_img if "end" in name else start_img

    def fake_build(bgr, **_kwargs):
        return end_detections if int(bgr[0, 0, 0]) == 1 else start_detections

    return fake_imread, fake_build


def _click_event(tmp_path: Path, *, index: int = 1) -> RecordedEvent:
    shot = tmp_path / "screenshots" / f"event_{index:03d}.jpeg"
    shot.parent.mkdir(parents=True, exist_ok=True)
    shot.write_bytes(b"not-a-real-jpeg")
    return RecordedEvent(
        index=index,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(110, 210),
        monitor_offset=(100, 200),
        screenshot_path=str(shot),
    )


def test_vision_source_fingerprint_stable_and_sensitive(tmp_path: Path) -> None:
    event = _click_event(tmp_path)
    first = vision_source_fingerprint(event)
    assert first == vision_source_fingerprint(event)
    assert first != vision_source_fingerprint(replace(event, kind="double_click"))
    assert first != vision_source_fingerprint(replace(event, text="x"))
    assert first != vision_source_fingerprint(
        replace(event, end_screenshot_path=str(tmp_path / "other.jpeg"))
    )
    # Late-patched click focus_rect must not change the fingerprint.
    assert first == vision_source_fingerprint(
        replace(event, focus_rect=(10, 20, 30, 40))
    )

    typing = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="text_input",
        text="abc",
        cursor_xy=(50, 60),
        screenshot_path=str(tmp_path / "type.jpeg"),
        focus_rect=(1, 2, 3, 4),
        ocr_clip_rect=(1, 2, 10, 20),
    )
    typing_fp = vision_source_fingerprint(typing)
    assert typing_fp != vision_source_fingerprint(
        replace(typing, focus_rect=(9, 9, 9, 9))
    )
    assert typing_fp != vision_source_fingerprint(
        replace(typing, ocr_clip_rect=(0, 0, 5, 5))
    )


@pytest.mark.asyncio
async def test_try_rebuild_vision_from_cache_survives_late_focus_rect(
    tmp_path: Path,
) -> None:
    """Settle-patched focus_rect must not bust a successful click prefetch cache."""
    (tmp_path / "yolo_ocr").mkdir()
    event = _click_event(tmp_path)
    fake_detections = [
        _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="儲存"),
    ]
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=fake_detections,
    ) as detect:
        await build_vision_context(event, run_dir=tmp_path, persist_debug=True)
        assert detect.call_count == 1

    patched = replace(event, focus_rect=(209, 78, 316, 102))
    with patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=AssertionError("should not call Triton"),
    ):
        rebuilt = try_rebuild_vision_from_cache(patched, tmp_path)

    assert rebuilt is not None
    assert rebuilt["used_vision"] is True
    assert len(rebuilt["candidates"]) >= 1


@pytest.mark.asyncio
async def test_try_rebuild_vision_from_cache_round_trip_skips_triton(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    event = _click_event(tmp_path)
    fake_detections = [
        _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="儲存"),
    ]
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=fake_detections,
    ) as detect:
        vision = await build_vision_context(event, run_dir=tmp_path, persist_debug=True)
        assert detect.call_count == 1

    payload = json.loads((tmp_path / "yolo_ocr" / "event_001.json").read_text(encoding="utf-8"))
    assert payload["source_fingerprint"] == vision_source_fingerprint(event)

    with patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=AssertionError("should not call Triton"),
    ):
        rebuilt = try_rebuild_vision_from_cache(event, tmp_path)

    assert rebuilt is not None
    assert rebuilt["used_vision"] is True
    assert rebuilt["vision_path"] == "yolo_ocr"
    assert rebuilt["vision_path_reason"] == "沒有可用的 EFP"
    assert rebuilt["candidate_text"] == vision["candidate_text"]
    assert len(rebuilt["candidates"]) == len(vision["candidates"])
    assert rebuilt["field_context"] == vision["field_context"]


@pytest.mark.asyncio
async def test_cache_rebuild_keeps_stored_vision_prefix(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    event = _click_event(tmp_path)
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[
            _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="儲存"),
        ],
    ):
        await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    payload_path = tmp_path / "yolo_ocr" / "event_001.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["vision_path"] = "uia"
    payload.pop("vision_path_reason", None)
    payload_path.write_text(json.dumps(payload), encoding="utf-8")

    from src.recorder.analyze import rebuild_pointer_instruction

    rebuilt = try_rebuild_vision_from_cache(event, tmp_path)
    assert rebuilt is not None
    assert rebuilt["vision_path"] == "uia"
    instruction = rebuild_pointer_instruction(event, rebuilt, include_nearby=False)
    assert instruction is not None
    assert instruction.startswith("（UIA）")


@pytest.mark.asyncio
async def test_try_rebuild_vision_from_cache_misses_stale_fingerprint(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    event = _click_event(tmp_path)
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[
            _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="儲存"),
        ],
    ):
        await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    stale = replace(event, kind="double_click", click_count=2)
    assert try_rebuild_vision_from_cache(stale, tmp_path) is None


@pytest.mark.asyncio
async def test_try_rebuild_drag_vision_from_cache(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    start_shot = tmp_path / "event_start.jpeg"
    end_shot = tmp_path / "event_end.jpeg"
    start_shot.write_bytes(b"x")
    end_shot.write_bytes(b"y")
    event = RecordedEvent(
        index=3,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(110, 210),
        end_xy=(310, 210),
        monitor_offset=(100, 200),
        end_monitor_offset=(100, 200),
        screenshot_path=str(start_shot),
        end_screenshot_path=str(end_shot),
    )
    start_detections = [
        _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="音量"),
    ]
    end_detections = [
        _detection_from_bbox((200, 8, 40, 10), YOLO_CLASS_TEXT, text="100%"),
    ]
    fake_imread, fake_build = _parallel_safe_drag_fakes(start_detections, end_detections)
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        side_effect=fake_imread,
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=fake_build,
    ):
        original = await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    with patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=AssertionError("should not call Triton"),
    ):
        rebuilt = try_rebuild_vision_from_cache(event, tmp_path)

    assert rebuilt is not None
    assert rebuilt["vision_path"] == "yolo_ocr"
    assert rebuilt["destination"]["vision_path"] == "yolo_ocr"
    assert rebuilt["candidate_text"] == original["candidate_text"]
    assert rebuilt["destination"]["candidate_text"] == original["destination"]["candidate_text"]

    end_path = tmp_path / "yolo_ocr" / "event_003_end.json"
    end_payload = json.loads(end_path.read_text(encoding="utf-8"))
    end_payload["vision_path"] = "uia"
    end_payload.pop("vision_path_reason", None)
    end_path.write_text(json.dumps(end_payload), encoding="utf-8")
    mixed = try_rebuild_vision_from_cache(event, tmp_path)
    assert mixed is not None
    assert mixed["vision_path"] == "yolo_ocr"
    assert mixed["destination"]["vision_path"] == "uia"
    from src.recorder.analyze import rebuild_pointer_instruction

    instruction = rebuild_pointer_instruction(
        event, mixed, mixed["destination"], include_nearby=False
    )
    assert instruction is not None
    assert instruction.startswith("（YOLO+OCR）")


@pytest.mark.asyncio
async def test_prepare_event_vision_uses_cache_hit(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    event = _click_event(tmp_path)
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[
            _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="開啟"),
        ],
    ):
        await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    logs: list[str] = []
    with patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=AssertionError("should not call Triton"),
    ), patch(
        "src.recorder.orchestrator.build_vision_context",
        side_effect=AssertionError("should not rebuild vision"),
    ):
        prepared = await prepare_event_vision(
            event,
            run_dir=tmp_path,
            log_info=logs.append,
        )

    assert prepared.vision["used_vision"] is True
    assert any("vision cache hit" in line for line in logs)


@pytest.mark.asyncio
async def test_prepare_event_vision_recomputes_on_stale_cache(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    event = _click_event(tmp_path)
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[
            _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="開啟"),
        ],
    ):
        await build_vision_context(event, run_dir=tmp_path, persist_debug=True)

    stale = replace(event, kind="double_click", click_count=2)
    detect_calls = {"n": 0}

    def _detect(_bgr, **_kwargs):
        detect_calls["n"] += 1
        return [
            _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="開啟"),
        ]

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        side_effect=_detect,
    ):
        prepared = await prepare_event_vision(
            stale,
            run_dir=tmp_path,
            log_info=lambda _t: None,
        )

    assert detect_calls["n"] == 1
    assert prepared.vision["used_vision"] is True


def test_vision_prefetch_worker_writes_yolo_ocr(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    event = _click_event(tmp_path)
    worker = VisionPrefetchWorker()
    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[
            _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="預取"),
        ],
    ):
        worker.start(tmp_path)
        worker.enqueue(event)
        worker.drain_and_stop(timeout=30.0)

    out = tmp_path / "yolo_ocr" / "event_001.json"
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["source_fingerprint"] == vision_source_fingerprint(event)
    assert payload["candidates"]


def test_vision_prefetch_drain_reports_progress(tmp_path: Path) -> None:
    (tmp_path / "yolo_ocr").mkdir()
    events = [_click_event(tmp_path, index=i) for i in range(1, 4)]
    worker = VisionPrefetchWorker()
    progress: list[tuple[int, int]] = []

    def on_progress(current: int, total: int) -> None:
        progress.append((current, total))

    with patch_package(
        "src.recorder.vision_context.imread_bgr",
        return_value=np.zeros((100, 100, 3), dtype=np.uint8),
    ), patch_package(
        "src.recorder.vision_context._detect_mouse_targets_from_bgr",
        return_value=[
            _detection_from_bbox((8, 8, 10, 10), YOLO_CLASS_TEXT, text="預取"),
        ],
    ):
        worker.start(tmp_path)
        for event in events:
            worker.enqueue(event)
        worker.drain_and_stop(timeout=30.0, on_progress=on_progress)

    assert progress[0] == (0, 3)
    assert progress[-1] == (3, 3)


def test_vision_prefetch_drain_empty_queue_reports_zero_total(tmp_path: Path) -> None:
    worker = VisionPrefetchWorker()
    progress: list[tuple[int, int]] = []

    def on_progress(current: int, total: int) -> None:
        progress.append((current, total))

    worker.start(tmp_path)
    worker.drain_and_stop(timeout=5.0, on_progress=on_progress)
    assert progress == [(0, 0)]


def test_vision_prefetch_runs_events_in_parallel(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import time

    (tmp_path / "yolo_ocr").mkdir()
    events = [_click_event(tmp_path, index=i) for i in range(1, 5)]
    worker = VisionPrefetchWorker(max_workers=4)
    monkeypatch.setenv("RECORDING_VISION_WORKERS", "4")

    active = 0
    max_active = 0
    lock = threading.Lock()

    async def slow_prepare(event, **_kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        with lock:
            active -= 1
        from src.recorder.orchestrator import _PreparedEvent

        return _PreparedEvent(
            event=event,
            event_for_llm=event,
            vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
            text_resolution=None,
        )

    started = time.perf_counter()
    with patch(
        "src.recorder.vision_prefetch.prepare_event_vision",
        new=slow_prepare,
    ):
        worker.start(tmp_path)
        for event in events:
            worker.enqueue(event)
        worker.drain_and_stop(timeout=30.0)
    elapsed = time.perf_counter() - started

    assert max_active >= 2
    assert elapsed < 0.20


def test_vision_prefetch_coalesces_queued_scrolls(tmp_path: Path) -> None:
    """A later scroll drops not-yet-started prior scroll jobs (wheel-burst safety)."""
    import asyncio
    import time

    (tmp_path / "yolo_ocr").mkdir()
    worker = VisionPrefetchWorker(max_workers=1)
    started_indexes: list[int] = []
    lock = threading.Lock()
    first_started = threading.Event()

    async def gated_prepare(event, **_kwargs):
        with lock:
            started_indexes.append(event.index)
        if event.index == 1:
            first_started.set()
            await asyncio.sleep(0.15)
        from src.recorder.orchestrator import _PreparedEvent

        return _PreparedEvent(
            event=event,
            event_for_llm=event,
            vision={"used_vision": False, "candidate_text": "", "local_cursor": None},
            text_resolution=None,
        )

    scrolls = [
        replace(_click_event(tmp_path, index=i), kind="scroll") for i in range(1, 5)
    ]
    with patch(
        "src.recorder.vision_prefetch.prepare_event_vision",
        new=gated_prepare,
    ):
        worker.start(tmp_path)
        worker.enqueue(scrolls[0])
        assert first_started.wait(timeout=2.0)
        for event in scrolls[1:]:
            worker.enqueue(event)
            time.sleep(0.01)
        worker.drain_and_stop(timeout=30.0)

    # First scroll runs; queued 2/3 are cancelled when 4 arrives; 4 runs after.
    assert started_indexes[0] == 1
    assert 4 in started_indexes
    assert 2 not in started_indexes
    assert 3 not in started_indexes
