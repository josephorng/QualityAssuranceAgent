"""Recorder capture tests: typing during gestures, ready signals, missed typing, and scroll debug."""

from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path
from unittest.mock import patch

from src.recorder.capture import (
    RecordingSession,
    _DOUBLE_CLICK_INTERVAL_S,
    _HOLD_THRESHOLD_S,
    _LL_HOOKPROC,
    _WH_MOUSE_LL,
    _probe_low_level_hook,
)
from src.recorder.window_snapshot import ClickWindowInfo, WindowInfo, window_verify_from_debug
from package_patch import patch_package_global
from package_patch import patch_package
from recorder_capture_support import (
    _browser_page_signals,
    _default_capture_window_patches,
    _focused_signals,
    _hydrated_event_debug,
    _left_click,
    _mock_screenshot,
    _patch_drag_emit_screenshot_helpers,
)


def test_type_during_left_press_keeps_gesture_index_before_text(tmp_path) -> None:
    """Index reserved at mouse-down so typing during the press sorts after it."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            session._on_key_press(KeyCode.from_char("n"))
            session._on_key_press(KeyCode.from_char("b"))
            session._on_key_press(KeyCode.from_char("a"))
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 240, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 2
    gesture = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    text = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert gesture["kind"] == "hold"
    assert gesture["index"] == 1
    assert text["kind"] == "text_input"
    assert text["index"] == 2
    assert text["text"] == "nba"


def test_short_left_press_still_records_click(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(0.05)
            session._on_mouse_click(120, 240, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw.get("duration_seconds") is None


def test_left_hold_with_drag_still_records_drag(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(200, 200, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "drag"


def test_right_hold_records_hold_event(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(300, 400, Button.right, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(300, 400, Button.right, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw["button"] == "right"
    assert raw["duration_seconds"] >= _HOLD_THRESHOLD_S


def test_ctrl_hold_records_modifiers(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key
            from pynput.mouse import Button

            session._on_key_press(Key.ctrl_l)
            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 240, Button.left, False)
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw["modifiers"] == ["ctrl"]


def test_begin_stop_and_finalize_stop_write_session(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("x"))
        finally:
            assert session.is_active()
            hinted = session.begin_stop()
            assert hinted == run_dir
            assert not session.is_active()
            assert session.is_finalizing()
            finalized = session.finalize_stop()

    assert finalized == run_dir
    assert not session.is_finalizing()
    assert (run_dir / "session.json").is_file()
    assert session.event_count() == 1


def test_escape_cancel_callback_skips_key_press_event(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    cancelled: list[bool] = []

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session.set_on_escape_cancel(lambda: cancelled.append(True))
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(Key.esc)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert cancelled == [True]
    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "a"
    assert not (run_dir / "events" / "event_002.json").is_file()


def test_finalize_stop_invokes_on_after_screenshot_before_session_write(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    seen: list[str] = []

    def on_after() -> None:
        seen.append("after_shot")
        assert not (run_dir / "session.json").is_file()

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.capture_final_after_screenshot",
        return_value=str(tmp_path / "final_after.jpeg"),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("x"))
        finally:
            session.begin_stop()
            session.finalize_stop(on_after_screenshot=on_after)

    assert seen == ["after_shot"]
    assert (run_dir / "session.json").is_file()


def test_continue_recording_appends_into_existing_folder(tmp_path) -> None:
    existing = tmp_path / "opened_recording"
    (existing / "events").mkdir(parents=True)
    (existing / "screenshots").mkdir()
    (existing / "yolo_ocr").mkdir()
    seed = {
        "index": 1,
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "kind": "click",
        "cursor_xy": [10, 10],
        "screenshot_path": "screenshots/event_001.jpeg",
    }
    (existing / "events" / "event_001.json").write_text(
        json.dumps(seed),
        encoding="utf-8",
    )
    (existing / "session.json").write_text(
        json.dumps(
            {
                "run_id": "opened_recording",
                "started_at_utc": "2026-01-01T00:00:00+00:00",
                "stopped_at_utc": "2026-01-01T00:01:00+00:00",
                "event_count": 1,
                "events": ["events/event_001.json"],
            }
        ),
        encoding="utf-8",
    )

    session = RecordingSession(runs_root=tmp_path / "unused_root")

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.capture_final_after_screenshot",
        return_value=None,
    ):
        run_dir = session.start(existing_run_dir=existing)
        try:
            assert run_dir == existing
            _left_click(session, 50, 60)
        finally:
            session.stop()

    assert session.event_count() == 1
    assert (existing / "events" / "event_002.json").is_file()
    raw = json.loads((existing / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert raw["index"] == 2
    assert raw["kind"] == "click"
    manifest = json.loads((existing / "session.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "opened_recording"
    assert manifest["started_at_utc"] == "2026-01-01T00:00:00+00:00"
    assert manifest["event_count"] == 2
    assert manifest["events"] == [
        "events/event_001.json",
        "events/event_002.json",
    ]


def test_capture_final_after_screenshot_uses_all_screens(tmp_path: Path) -> None:
    from src.recorder.capture import capture_final_after_screenshot
    from src.recorder.models import RecordedEvent

    run_dir = tmp_path / "rec"
    (run_dir / "screenshots").mkdir(parents=True)
    captured: list[Path] = []

    def _fake_all_screens(dest: Path) -> None:
        captured.append(Path(dest))
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(b"all-monitors")

    with patch_package(
        "src.recorder.capture.capture_all_screens_to_file",
        side_effect=_fake_all_screens,
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=AssertionError("single-monitor capture must not be used"),
    ):
        path = capture_final_after_screenshot(
            run_dir,
            [
                RecordedEvent(
                    index=1,
                    timestamp_utc="2026-01-01T00:00:00+00:00",
                    kind="click",
                    cursor_xy=(100, 200),
                )
            ],
        )

    assert path is not None
    assert Path(path).name == "final_after.jpeg"
    assert Path(path).read_bytes() == b"all-monitors"
    assert captured == [run_dir / "screenshots" / "final_after.jpeg"]


def test_resolve_window_change_records_failure_reasons() -> None:
    from src.recorder.capture import RecordingSession, _QueuedEvent

    session = RecordingSession(runs_root=Path("."))
    empty = _QueuedEvent(
        kind="click",
        cursor_xy=(1, 1),
        event_index=1,
        timestamp_utc="t",
    )
    change, title, debug = session._resolve_window_change(empty)
    assert change is None and title is None
    assert debug == {"resolve_failed": "missing_before_cache"}
    assert window_verify_from_debug(debug) == {}

    before = (
        WindowInfo(
            hwnd=1,
            title="Editor",
            pid=1,
            left=0,
            top=0,
            width=100,
            height=100,
            is_minimized=False,
            is_maximized=False,
        ),
    )
    item = _QueuedEvent(
        kind="click",
        cursor_xy=(1, 1),
        event_index=1,
        timestamp_utc="t",
        windows_before=before,
        signals_before={"foreground": {"class_name": "XLMAIN"}},
    )
    with patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=RuntimeError("enum failed"),
    ), patch_package(
        "src.recorder.capture.settle_delay_for_click",
        return_value=0.0,
    ):
        change, title, debug = session._resolve_window_change(item)
    assert change is None and title is None
    assert debug is not None
    assert debug["resolve_failed"] == "snapshot_error"
    assert "RuntimeError" in debug["resolve_failed_detail"]
    assert window_verify_from_debug(debug) == {}

    def _timed_out_reader():
        timed_out = {"value": True}

        def reader(_kind, _xy):
            return {}

        return reader, timed_out

    after_gone = (
        WindowInfo(
            hwnd=2,
            title="Other",
            pid=2,
            left=0,
            top=0,
            width=100,
            height=100,
            is_minimized=False,
            is_maximized=False,
        ),
    )
    with patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        return_value=list(after_gone),
    ), patch_package(
        "src.recorder.capture.settle_delay_for_click",
        return_value=0.0,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        return_value={"foreground": {"class_name": "Other", "title": "Other"}},
    ), patch.object(
        session,
        "_uia_reader_or_timeout",
        side_effect=_timed_out_reader,
    ):
        change, title, debug = session._resolve_window_change(item)
    assert debug is not None
    assert debug.get("uia_timed_out") is True
    assert "resolve_failed" not in debug
    assert debug["windows_before"][0]["title"] == "Editor"
    assert debug["windows_after"][0]["title"] == "Other"
    assert debug["signals_after"]["foreground"]["title"] == "Other"
    verify = window_verify_from_debug(debug)
    assert any(
        isinstance(item, dict) and item.get("title") == "Editor"
        for item in verify.get("disappeared", [])
    )


def test_merge_scroll_into_signals_accepts_float_range_value() -> None:
    from src.recorder.capture import (
        _merge_idle_efp_scroll_into_signals,
        _merge_scroll_into_signals,
        _normalize_scroll_axes,
        _signals_have_scroll,
    )

    assert _normalize_scroll_axes(470.0) == {"vertical": 470.0}
    assert _normalize_scroll_axes({"horizontal": 12.5}) == {"horizontal": 12.5}
    merged = _merge_scroll_into_signals(
        {"foreground": {"title": "App"}},
        890.0,
        scroll_source="range_value",
    )
    assert merged is not None
    assert merged["scroll"] == {"vertical": 890.0}
    assert merged["scroll_source"] == "range_value"
    assert _signals_have_scroll(merged)
    assert not _signals_have_scroll({"foreground": {"title": "App"}})
    idle_merged = _merge_idle_efp_scroll_into_signals(
        {"foreground": {"title": "App"}},
        {
            "name": "Position",
            "scroll": {"vertical": 8.0},
            "scroll_source": "value_pattern",
        },
    )
    assert idle_merged is not None
    assert idle_merged["scroll"] == {"vertical": 8.0}
    assert idle_merged["scroll_source"] == "value_pattern"


def test_drag_emit_merges_scroll_into_signals_before(tmp_path, monkeypatch) -> None:
    """When press signals lack scroll, emit falls back to a press-pin sample."""
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    session = RecordingSession(runs_root=tmp_path)
    captured: list[object] = []
    sample_calls: list[tuple[int, int]] = []

    def _fake_persist(item: object) -> None:
        captured.append(item)

    def _fake_read_scroll_sample(*, cursor_xy=None, **_k):
        if cursor_xy is not None:
            sample_calls.append((int(cursor_xy[0]), int(cursor_xy[1])))
        return {
            "scroll": {"vertical": 470.0},
            "scroll_source": "range_value",
        }

    monkeypatch.setattr(session, "_persist_queued_event", _fake_persist)
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        _fake_read_scroll_sample,
    )
    _patch_drag_emit_screenshot_helpers(monkeypatch)

    with session._lock:
        session._run_dir = tmp_path
        session._left_press_seq = 1
        session._left_press_captures[1] = (None, None)
        session._left_press_signals[1] = {"foreground": {"title": "App"}}
        session._left_press_click_windows[1] = None
        session._left_press_efp[1] = {
            "name": "Position",
            "control_type": "thumb",
        }

    session._worker_emit_left_gesture(
        _DeferredCaptureJob(
            action="emit_left_gesture",
            kind="drag",
            cursor_xy=(1744, 477),
            end_xy=(1741, 619),
            event_index=1,
            timestamp_utc="t",
            press_seq=1,
        )
    )

    assert sample_calls == [(1744, 477)]
    assert len(captured) == 1
    item = captured[0]
    assert getattr(item, "signals_before", None) is not None
    assert item.signals_before["scroll"] == {"vertical": 470.0}
    assert item.signals_before["scroll_source"] == "range_value"


def test_drag_emit_keeps_latched_scroll_before(tmp_path, monkeypatch) -> None:
    """Emit must not overwrite a press-time idle-EFP scroll with a post-drag read."""
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    session = RecordingSession(runs_root=tmp_path)
    captured: list[object] = []
    sample_calls: list[tuple[int, int]] = []

    def _fake_persist(item: object) -> None:
        captured.append(item)

    def _fake_read_scroll_sample(*, cursor_xy=None, **_k):
        if cursor_xy is not None:
            sample_calls.append((int(cursor_xy[0]), int(cursor_xy[1])))
        return {
            "scroll": {"vertical": 1.0},
            "scroll_source": "value_pattern",
        }

    monkeypatch.setattr(session, "_persist_queued_event", _fake_persist)
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        _fake_read_scroll_sample,
    )
    _patch_drag_emit_screenshot_helpers(monkeypatch)

    with session._lock:
        session._run_dir = tmp_path
        session._left_press_seq = 1
        session._left_press_captures[1] = (None, None)
        session._left_press_signals[1] = {
            "foreground": {"title": "App"},
            "scroll": {"vertical": 8.0},
            "scroll_source": "value_pattern",
        }
        session._left_press_click_windows[1] = None
        session._left_press_efp[1] = {
            "name": "Position",
            "control_type": "thumb",
        }

    session._worker_emit_left_gesture(
        _DeferredCaptureJob(
            action="emit_left_gesture",
            kind="drag",
            cursor_xy=(1746, 273),
            end_xy=(1745, 162),
            event_index=1,
            timestamp_utc="t",
            press_seq=1,
        )
    )

    assert sample_calls == []
    assert len(captured) == 1
    item = captured[0]
    assert item.signals_before["scroll"] == {"vertical": 8.0}
    assert item.signals_before["scroll_source"] == "value_pattern"


def test_left_press_latches_idle_efp_scroll_into_signals_before(
    tmp_path, monkeypatch
) -> None:
    """Near-press idle EFP scroll is copied into press signals after prior after-seal."""
    from src.recorder.capture import RecordingSession

    session = RecordingSession(runs_root=tmp_path)
    sealed: list[dict[str, Any] | None] = []

    def _fake_seal(
        _windows: object,
        signals: dict[str, Any] | None,
    ) -> None:
        sealed.append(dict(signals) if isinstance(signals, dict) else None)

    monkeypatch.setattr(session, "_seal_open_after_cache", _fake_seal)
    monkeypatch.setattr(session, "_click_window_payload_at", lambda *_a, **_k: None)
    monkeypatch.setattr(session, "_latch_settle_frame", lambda *_a, **_k: (None, None))
    monkeypatch.setattr(session, "_enqueue", lambda *_a, **_k: None)
    monkeypatch.setattr(session, "_capture_pending_drag_end_screens", lambda: None)

    with session._lock:
        session._run_dir = tmp_path
        session._last_settle_signals = {"foreground": {"title": "App"}}
        session._idle_efp_cursor_xy = (1746, 273)
        session._idle_efp_payload = {
            "name": "Position",
            "value": "",
            "control_type": "thumb",
            "bbox": [1737, 232, 15, 139],
            "scroll": {"vertical": 8.0},
            "scroll_source": "value_pattern",
            "scroll_label": "V8",
        }

    session._capture_pending_left_press(tmp_path, 1746, 273)

    assert sealed == [{"foreground": {"title": "App"}}]
    press_signals = session._left_press_signals[1]
    assert press_signals is not None
    assert press_signals["scroll"] == {"vertical": 8.0}
    assert press_signals["scroll_source"] == "value_pattern"
    assert "scroll_label" not in press_signals
    assert session._pending_signals_before == press_signals
    idle = session._left_press_efp_idle[1]
    assert idle is not None
    assert idle["scroll"] == {"vertical": 8.0}


def test_resolve_window_change_sealed_click_resamples_missing_combo() -> None:
    """Sealed click after (next-before settle) re-samples combo_value at press pin."""
    from src.recorder.capture import RecordingSession, _QueuedEvent
    from src.recorder.verify_signals import signal_verify_fields

    session = RecordingSession(runs_root=Path("."))
    before = (
        WindowInfo(
            hwnd=1,
            title="App",
            pid=1,
            left=0,
            top=0,
            width=100,
            height=100,
            is_minimized=False,
            is_maximized=False,
        ),
    )
    signals_before = {
        "point_window": {
            "class_name": "ComboLBox",
            "title": "",
            "process_name": "WM7Ldr.exe",
        },
        "combo_value": "Old",
    }
    item = _QueuedEvent(
        kind="click",
        cursor_xy=(424, 245),
        event_index=2,
        timestamp_utc="t",
        windows_before=before,
        signals_before=signals_before,
        window_after_sealed=True,
        windows_after=before,
        signals_after={"foreground": {"title": "App"}},
        click_window=ClickWindowInfo(
            hwnd=2,
            title="",
            process_name="WM7Ldr.exe",
            left=290,
            top=94,
            width=268,
            height=338,
            is_maximized=False,
            class_name="ComboLBox",
        ),
    )

    with patch_package(
        "src.recorder.capture.read_combo_sample",
        return_value={"combo_value": "音訊輸出與輸入", "combo_name": "Device"},
    ):
        _change, _title, debug = session._resolve_window_change(item)

    assert debug is not None
    assert debug["signals_after"]["combo_value"] == "音訊輸出與輸入"
    fields = signal_verify_fields(
        debug["signals_before"],
        debug["signals_after"],
        kind="click",
    )
    assert fields.get("combo_value") == "音訊輸出與輸入"


def test_resolve_window_change_drag_retries_scroll_after_uia_timeout() -> None:
    """Timed-out window-step UIA still recovers scroll via read_scroll_sample."""
    from src.recorder.capture import RecordingSession, _QueuedEvent

    session = RecordingSession(runs_root=Path("."))
    before = (
        WindowInfo(
            hwnd=1,
            title="App",
            pid=1,
            left=0,
            top=0,
            width=100,
            height=100,
            is_minimized=False,
            is_maximized=False,
        ),
    )
    item = _QueuedEvent(
        kind="drag",
        cursor_xy=(1743, 646),
        end_xy=(1761, 536),
        event_index=2,
        timestamp_utc="t",
        windows_before=before,
        signals_before={"foreground": {"title": "App"}},
    )

    def _timed_out_reader():
        timed_out = {"value": True}

        def reader(_kind, _xy):
            return {}

        return reader, timed_out

    with patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        return_value=list(before),
    ), patch_package(
        "src.recorder.capture.settle_delay_for_click",
        return_value=0.0,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        return_value={"foreground": {"title": "App"}},
    ), patch_package(
        "src.recorder.capture.read_scroll_sample",
        return_value={
            "scroll": {"vertical": 22.0},
            "scroll_source": "scroll_pattern",
        },
    ), patch_package(
        "src.recorder.capture.canonicalize_scroll_percents",
        side_effect=lambda **kwargs: kwargs.get("scroll"),
    ), patch.object(
        session,
        "_uia_reader_or_timeout",
        side_effect=_timed_out_reader,
    ):
        _change, _title, debug = session._resolve_window_change(item)

    assert debug is not None
    assert debug.get("uia_timed_out") is True
    assert debug["signals_after"]["scroll"] == {"vertical": 22.0}
    assert debug["signals_after"]["scroll_source"] == "scroll_pattern"


def test_window_step_persists_resolve_failed_when_before_cache_missing(tmp_path) -> None:
    from src.recorder.capture import RecordingSession, _QueuedEvent

    session = RecordingSession(runs_root=tmp_path)
    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            session._persist_queued_event(
                _QueuedEvent(
                    kind="click",
                    cursor_xy=(10, 10),
                    event_index=1,
                    timestamp_utc="2026-01-01T00:00:00+00:00",
                    screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
                    monitor_index=1,
                    monitor_offset=(0, 0),
                    windows_before=None,
                    signals_before=None,
                )
            )
            session._join_window_step_threads()
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["window_snapshot_debug"] == {"resolve_failed": "missing_before_cache"}
    assert window_verify_from_debug(raw["window_snapshot_debug"]) == {}


def test_text_input_defers_on_event_until_window_step_patches_uia(tmp_path) -> None:
    """Vision prefetch must see signals_after.focused.value, so notify after patch."""
    from src.recorder.capture import RecordingSession, _QueuedEvent

    notified: list = []
    session = RecordingSession(runs_root=tmp_path)
    session.set_on_event(lambda event: notified.append(event))
    signals_after = {"focused": {"name": "搜尋方塊", "value": "今天"}}

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            session._persist_queued_event(
                _QueuedEvent(
                    kind="text_input",
                    cursor_xy=(10, 10),
                    event_index=1,
                    timestamp_utc="2026-01-01T00:00:00+00:00",
                    text="jt",
                    screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
                    monitor_index=1,
                    monitor_offset=(0, 0),
                    signals_before={"focused": {"name": "搜尋方塊", "value": ""}},
                    window_after_sealed=True,
                    signals_after=signals_after,
                )
            )
            assert notified == [], "text_input must not notify before window-step patch"
            session._join_window_step_threads()
            session._flush_pending_text_notifies()
        finally:
            session.stop()

    assert len(notified) == 1
    debug = notified[0].window_snapshot_debug
    assert isinstance(debug, dict)
    assert debug["signals_after"]["focused"]["value"] == "今天"


def test_click_notifies_on_event_before_window_step_joins(tmp_path) -> None:
    """Non-typing events keep the fast vision path (notify at persist)."""
    from src.recorder.capture import RecordingSession, _QueuedEvent

    notified: list = []
    session = RecordingSession(runs_root=tmp_path)
    session.set_on_event(lambda event: notified.append(event))

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            session._persist_queued_event(
                _QueuedEvent(
                    kind="click",
                    cursor_xy=(10, 10),
                    event_index=1,
                    timestamp_utc="2026-01-01T00:00:00+00:00",
                    screenshot_path=str(run_dir / "screenshots" / "event_001.jpeg"),
                    monitor_index=1,
                    monitor_offset=(0, 0),
                    windows_before=None,
                    signals_before=None,
                )
            )
            assert len(notified) == 1
            assert notified[0].kind == "click"
            session._join_window_step_threads()
        finally:
            session.stop()


def test_missed_typing_from_uia_delta_helpers() -> None:
    from src.recorder.capture import _missed_typing_from_uia_delta

    before = _focused_signals("帳號|Textbox|txt_ID", "")
    after = _focused_signals("帳號|Textbox|txt_ID", "claude")
    text, reason = _missed_typing_from_uia_delta(before, after)
    assert text == "claude"
    assert reason is None

    masked = _focused_signals("密碼|Textbox|txt_Password", "••••••")
    text, reason = _missed_typing_from_uia_delta(
        _focused_signals("密碼|Textbox|txt_Password", ""),
        masked,
    )
    assert text is None
    assert reason == "masked"

    empty = _focused_signals("密碼|Textbox|txt_Password", "")
    text, reason = _missed_typing_from_uia_delta(
        _focused_signals("密碼|Textbox|txt_Password", "x"),
        empty,
    )
    assert text is None
    assert reason == "empty"


def test_missed_typing_ignores_browser_page_navigation() -> None:
    """A link click changes the page URL; that is navigation, not missed typing."""
    from src.recorder.capture import _missed_typing_from_uia_delta

    title = "天氣 - Google 搜尋"
    before = _browser_page_signals(title, "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3")
    after = _browser_page_signals(
        title,
        "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&tbm=nws",
    )
    assert _missed_typing_from_uia_delta(before, after) == (None, None)

    # Older signals have no control_type; the name/URL/title pattern still applies.
    legacy_before = _browser_page_signals(
        title, "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3", control_type=""
    )
    legacy_after = _browser_page_signals(
        title,
        "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&tbm=nws",
        control_type="",
    )
    assert _missed_typing_from_uia_delta(legacy_before, legacy_after) == (None, None)

    # Focus moved from a text field to the page while the caret handle stayed the same.
    field = _focused_signals("搜尋", "天氣", hwnd=100)
    field["foreground"] = {"title": f"{title} - Google Chrome"}
    page = _browser_page_signals(title, "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3")
    page["caret"] = {"hwnd": 100, "rect": [0, 0, 0, 10]}
    assert _missed_typing_from_uia_delta(field, page) == (None, None)


def test_missed_typing_recovers_url_typed_into_edit_named_like_page() -> None:
    """control_type=edit overrides the page-name pattern: this is typing, not navigation."""
    from src.recorder.capture import _missed_typing_from_uia_delta

    title = "天氣 - Google 搜尋"
    before = _browser_page_signals(title, "https://example.com/", control_type="edit")
    after = _browser_page_signals(title, "https://example.com/abc", control_type="edit")
    assert _missed_typing_from_uia_delta(before, after) == ("abc", None)


def test_missed_typing_recovers_text_typed_into_document_editor() -> None:
    """Rich-text editors also report Document; their value is typed text, not a page URL."""
    from src.recorder.capture import _missed_typing_from_uia_delta

    plain_before = {
        "foreground": {"title": "notes.txt - Notepad"},
        "focused": {"name": "notes.txt", "value": "hello", "control_type": "document"},
    }
    plain_after = {
        "foreground": {"title": "notes.txt - Notepad"},
        "focused": {"name": "notes.txt", "value": "hello!", "control_type": "document"},
    }
    assert _missed_typing_from_uia_delta(plain_before, plain_after) == ("!", None)

    url_before = {
        "foreground": {"title": "Draft - WordPad"},
        "focused": {"name": "Rich Text Editor", "value": "", "control_type": "document"},
    }
    url_after = {
        "foreground": {"title": "Draft - WordPad"},
        "focused": {
            "name": "Rich Text Editor",
            "value": "https://example.com",
            "control_type": "document",
        },
    }
    assert _missed_typing_from_uia_delta(url_before, url_after) == (
        "https://example.com",
        None,
    )


def test_uia_focused_value_reports_control_type() -> None:
    """The focused signal carries the UIA control type the guard needs."""
    from src.recorder.verify_signals import uia_patterns as verify_signals
    from src.recorder.uia_probe import _UIA_DOCUMENT_CONTROL_TYPE_ID

    with patch.object(
        verify_signals, "_uia_current_bstr", return_value="天氣 - Google 搜尋"
    ), patch.object(
        verify_signals,
        "_uia_value_pattern_current",
        return_value="https://www.google.com/search?q=x",
    ), patch.object(
        verify_signals,
        "_uia_control_type_id",
        return_value=_UIA_DOCUMENT_CONTROL_TYPE_ID,
    ):
        focused = verify_signals._uia_focused_value(object())

    assert focused == {
        "name": "天氣 - Google 搜尋",
        "value": "https://www.google.com/search?q=x",
        "control_type": "document",
    }


def test_missed_typing_still_recovers_address_bar_text() -> None:
    """Typing a URL into the omnibox is real input and must still be recovered."""
    from src.recorder.capture import _missed_typing_from_uia_delta

    before = {
        "foreground": {"title": "天氣 - Google 搜尋 - Google Chrome"},
        "focused": {"name": "網址與搜尋列", "value": "https://www.google.com/"},
    }
    after = {
        "foreground": {"title": "天氣 - Google 搜尋 - Google Chrome"},
        "focused": {"name": "網址與搜尋列", "value": "https://example.com/"},
    }
    assert _missed_typing_from_uia_delta(before, after) == ("https://example.com/", None)


def test_uia_ignores_link_navigation_between_clicks(tmp_path) -> None:
    """Clicking a link navigates the page; the recorder must not emit a text_input."""
    session = RecordingSession(runs_root=tmp_path)
    restarts: list[str] = []

    def _track_restart(*_args, reason: str = "", **_kwargs) -> None:
        restarts.append(reason)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch.object(
        RecordingSession,
        "_restart_keyboard_listener",
        side_effect=_track_restart,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._last_settle_signals = _browser_page_signals(
                "天氣 - Google 搜尋",
                "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3",
            )
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()

            # Clicking the "新聞" tab navigates the page. No keys were pressed.
            session._last_settle_signals = _browser_page_signals(
                "天氣 - Google 搜尋",
                "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&tbm=nws",
            )
            session._on_mouse_click(100, 140, Button.left, True)
            session._on_mouse_click(100, 140, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
        finally:
            session.stop()

    kinds = []
    for idx in range(1, session.event_count() + 1):
        raw = json.loads(
            (run_dir / "events" / f"event_{idx:03d}.json").read_text(encoding="utf-8")
        )
        kinds.append(raw["kind"])
    assert kinds == ["click", "click"]
    assert "uia_focus_value_miss" not in restarts


def test_uia_recovers_missed_typing_between_clicks(tmp_path) -> None:
    """Dead WH_KEYBOARD_LL: synthesize text_input from focused value growth."""
    session = RecordingSession(runs_root=tmp_path)
    restarts: list[str] = []

    def _track_restart(*_args, reason: str = "", **_kwargs) -> None:
        restarts.append(reason)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch.object(
        RecordingSession,
        "_restart_keyboard_listener",
        side_effect=_track_restart,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._last_settle_signals = _focused_signals("帳號|Textbox|txt_ID", "")
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()

            # Typing happened in the UI but the keyboard hook delivered nothing.
            session._last_settle_signals = _focused_signals(
                "帳號|Textbox|txt_ID", "claude"
            )
            session._on_mouse_click(100, 140, Button.left, True)
            session._on_mouse_click(100, 140, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
        finally:
            session.stop()

    assert session.event_count() == 3
    click1 = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    text = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    click2 = json.loads((run_dir / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert click1["kind"] == "click"
    assert text["kind"] == "text_input"
    assert text["text"] == "claude"
    assert click2["kind"] == "click"
    assert "uia_focus_value_miss" in restarts


def test_list_item_pick_value_is_not_recovered_as_typing(tmp_path) -> None:
    """A dropdown pick rewrites the combobox text; that is not a missed keystroke."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch.object(RecordingSession, "_restart_keyboard_listener"):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._last_settle_signals = _focused_signals(
                "保管人|ComboBox|txt_PC_Custodian", "USER_2"
            )
            session._idle_efp_payload = {
                "control_type": "list_item",
                "name": "粉塵老大",
                "bbox": [90, 90, 40, 20],
            }
            session._idle_efp_cursor_xy = (100, 100)
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()

            session._last_settle_signals = _focused_signals(
                "保管人|ComboBox|txt_PC_Custodian", "粉塵老大"
            )
            session._on_mouse_click(100, 140, Button.left, True)
            session._on_mouse_click(100, 140, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
        finally:
            session.stop()

    kinds = [
        json.loads(p.read_text(encoding="utf-8"))["kind"]
        for p in sorted((run_dir / "events").glob("event_*.json"))
    ]
    assert kinds == ["click", "click"]


def test_combo_value_after_focus_move_is_not_recovered_as_typing(tmp_path) -> None:
    """Popup gestures move focus to the combobox; its old value is not typed text.

    Baseline caret hwnd matches (same edit host) but the focused field changes
    from a textbox to the combobox, whose pre-pick value then looks like a
    missed-typing delta at the list_item pick emit.
    """
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch.object(RecordingSession, "_restart_keyboard_listener"):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._last_settle_signals = _focused_signals(
                "電腦名稱|Textbox|txt_PC_PCName", ""
            )
            session._on_mouse_click(100, 140, Button.left, True)
            session._on_mouse_click(100, 140, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()

            session._last_settle_signals = _focused_signals(
                "保管人|ComboBox|txt_PC_Custodian", "Lannie"
            )
            session._idle_efp_payload = {
                "control_type": "list_item",
                "name": "小太陽91",
                "bbox": [90, 90, 40, 20],
            }
            session._idle_efp_cursor_xy = (100, 100)
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()

            session._on_mouse_click(100, 140, Button.left, True)
            session._on_mouse_click(100, 140, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
        finally:
            session.stop()

    kinds = [
        json.loads(p.read_text(encoding="utf-8"))["kind"]
        for p in sorted((run_dir / "events").glob("event_*.json"))
    ]
    assert kinds == ["click", "click", "click"]


def test_recovered_missed_typing_keeps_settle_ready_focused(tmp_path) -> None:
    """UIA miss recovery must not adopt the following click's live focused button."""
    session = RecordingSession(runs_root=tmp_path)
    field = {
        "focused": {
            "name": "保管人|ComboBox|txt_PC_Custodian",
            "value": "RE貝卡",
            "control_type": "input",
        },
        "caret": {
            "hwnd": 100,
            "rect": [260, 208, 261, 220],
            "class_name": "WindowsForms10.EDIT.app.0.141b42a_r6_ad1",
            "process_name": "WM7Ldr.exe",
        },
        "foreground": {
            "class_name": "WindowsForms10.Window.8.app.0.141b42a_r6_ad1",
            "title": "編輯電腦資產",
            "process_name": "WM7Ldr.exe",
        },
    }
    cancel_live = {
        "focused": {"name": "取消", "value": "", "control_type": "button"},
        "foreground": dict(field["foreground"]),
        "caret": dict(field["caret"]),
    }

    def _live_cancel(*_args, **_kwargs) -> dict:
        return dict(cancel_live)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_live_cancel,
    ), patch.object(
        RecordingSession,
        "_restart_keyboard_listener",
        return_value=None,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._last_settle_signals = _focused_signals(
                "保管人|ComboBox|txt_PC_Custodian", "Lannie"
            )
            session._last_settle_signals["caret"] = dict(field["caret"])
            session._last_settle_signals["foreground"] = dict(field["foreground"])
            session._on_mouse_click(243, 295, Button.left, True)
            session._on_mouse_click(243, 295, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()

            session._last_settle_signals = dict(field)
            session._on_mouse_click(1718, 186, Button.left, True)
            session._on_mouse_click(1718, 186, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
        finally:
            session.stop()

    text_raw, text_debug = _hydrated_event_debug(run_dir, 2)
    assert text_raw["kind"] == "text_input"
    assert text_raw["text"] == "RE貝卡"
    assert text_debug["signals_before"]["focused"]["name"] == (
        "保管人|ComboBox|txt_PC_Custodian"
    )
    ready = window_verify_from_debug(text_debug, typed_text="RE貝卡").get("ready")
    assert isinstance(ready, dict)
    assert ready.get("focused") == {"name": "保管人|ComboBox|txt_PC_Custodian"}


def test_uia_miss_password_skips_text_but_restarts_keyboard(tmp_path) -> None:
    """Masked password UIA values are unrecoverable; still restart the hook."""
    session = RecordingSession(runs_root=tmp_path)
    restarts: list[str] = []

    def _track_restart(*_args, reason: str = "", **_kwargs) -> None:
        restarts.append(reason)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch.object(
        RecordingSession,
        "_restart_keyboard_listener",
        side_effect=_track_restart,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._last_settle_signals = _focused_signals(
                "密碼|Textbox|txt_Password", ""
            )
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()

            session._last_settle_signals = _focused_signals(
                "密碼|Textbox|txt_Password", "••••••"
            )
            session._on_mouse_click(100, 140, Button.left, True)
            session._on_mouse_click(100, 140, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
        finally:
            session.stop()

    kinds = []
    for idx in range(1, session.event_count() + 1):
        raw = json.loads(
            (run_dir / "events" / f"event_{idx:03d}.json").read_text(encoding="utf-8")
        )
        kinds.append(raw["kind"])
    assert "text_input" not in kinds
    assert kinds == ["click", "click"]
    assert "uia_focus_value_miss" in restarts
    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "key_hook_miss_password_unrecoverable" in log_text


def test_probe_low_level_hook_tolerates_foreign_hookproc_argtypes() -> None:
    """pynput binds SetWindowsHookExW.argtypes to its own HOOKPROC class.

    Probing with a different WINFUNCTYPE must not raise
    ``expected WinFunctionType instance instead of WinFunctionType``.
    """
    import os

    if os.name != "nt":
        return

    # pynput's HOOKPROC signature (different ctypes aliases → different type).
    wintypes = ctypes.wintypes
    foreign_hookproc = ctypes.WINFUNCTYPE(
        wintypes.LPARAM, ctypes.c_int32, wintypes.WPARAM, wintypes.LPARAM
    )
    assert foreign_hookproc is not _LL_HOOKPROC

    installed: list[object] = []

    class _SetHook:
        argtypes = (
            ctypes.c_int,
            foreign_hookproc,
            ctypes.c_void_p,
            ctypes.c_uint,
        )
        restype = ctypes.c_void_p

        def __call__(self, hook_id, proc, hmod, thread_id):
            # Mimic ctypes type-check against the *current* argtypes binding.
            expected = self.argtypes[1] if self.argtypes else None
            if expected is not None and not isinstance(proc, expected):
                raise TypeError(
                    "argument 2: TypeError: expected WinFunctionType instance "
                    "instead of WinFunctionType"
                )
            installed.append((hook_id, proc, hmod, thread_id))
            return 0x1234

    stub = _SetHook()

    def fake_unhook(_hook):
        return True

    with patch.object(ctypes.windll.user32, "SetWindowsHookExW", stub), patch.object(
        ctypes.windll.user32, "UnhookWindowsHookEx", fake_unhook
    ):
        ok, err = _probe_low_level_hook(_WH_MOUSE_LL)

    assert ok is True
    assert err is None
    assert installed and installed[0][0] == _WH_MOUSE_LL
    # Probe must restore the foreign argtypes it found on entry.
    assert stub.argtypes[1] is foreign_hookproc


def test_merge_typing_ready_signals_focused_only_preserves_settle_caret() -> None:
    """Type-start refresh updates focused name but never overlays caret."""
    settle_caret = {
        "class_name": "Edit",
        "process_name": "app.exe",
        "hwnd": 1,
        "rect": [10, 10, 11, 30],
    }
    existing = {
        "foreground": {
            "class_name": "App",
            "title": "App",
            "process_name": "app.exe",
        },
        "caret": settle_caret,
        "focused": {"name": "OldField", "value": ""},
    }
    live = {
        "focused": {"name": "K14", "value": ""},
        "caret": {
            "class_name": "EXCEL6",
            "process_name": "EXCEL.EXE",
            "hwnd": 99,
            "rect": [20, 20, 21, 40],
        },
    }
    merged = RecordingSession._merge_typing_ready_signals(existing, live)
    assert merged["focused"] == {"name": "K14", "value": ""}
    assert merged["caret"] == settle_caret
    assert merged["foreground"] == existing["foreground"]


def test_merge_typing_ready_signals_ignores_live_caret_alone() -> None:
    existing = {
        "focused": {"name": "Field", "value": "x"},
        "caret": {
            "class_name": "Edit",
            "process_name": "app.exe",
            "hwnd": 1,
        },
    }
    live = {
        "caret": {
            "class_name": "EXCEL6",
            "process_name": "EXCEL.EXE",
            "hwnd": 2,
        },
    }
    merged = RecordingSession._merge_typing_ready_signals(existing, live)
    assert merged["focused"] == existing["focused"]
    assert merged["caret"] == existing["caret"]

    from_empty = RecordingSession._merge_typing_ready_signals(None, live)
    assert "caret" not in from_empty
    assert from_empty == {}


def test_merge_typing_ready_signals_accepts_live_focused_when_missing() -> None:
    existing = {"clipboard": "clip"}
    live = {"focused": {"name": "Search", "value": ""}}
    merged = RecordingSession._merge_typing_ready_signals(existing, live)
    assert merged["focused"] == {"name": "Search", "value": ""}
    assert merged["clipboard"] == "clip"


def test_merge_typing_ready_signals_replaces_named_prior_with_empty_live_name() -> None:
    """Click→type onto an unnamed WinForms edit must drop the prior AccName."""
    existing = {"focused": {"name": "模組名稱", "value": "123"}}
    live = {"focused": {"name": "", "value": "456"}}
    merged = RecordingSession._merge_typing_ready_signals(existing, live)
    assert merged["focused"] == {"name": "", "value": "456"}

    same_name = RecordingSession._merge_typing_ready_signals(
        {"focused": {"name": "模組名稱", "value": ""}},
        {"focused": {"name": "模組名稱", "value": "123"}},
    )
    assert same_name["focused"] == {"name": "模組名稱", "value": ""}



def test_press_latch_ignores_read_from_before_previous_release(
    tmp_path, monkeypatch
) -> None:
    """The bar moved during the previous drag; reads older than its release are stale."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    now = _time.time()
    # Read taken at the previous press (pre-drag), then the drag released.
    verify_signals._scroll_obs.append(
        (now - 6.0, (1743, 165), {"vertical": 3.0}, "value_pattern", None)
    )
    with session._lock:
        session._left_release_walls.append(now - 3.0)
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: {"scroll": {"vertical": 7.0}, "scroll_source": "value_pattern"},
    )
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "scroll": {"vertical": 3.0},
        "scroll_source": "value_pattern",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Vertical scrollbar",
                "bbox": [1736, 90, 17, 314],
            }
        ],
    }
    with session._lock:
        session._left_press_seq = 2
        session._left_press_signals[2] = {"scroll": {"vertical": 3.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1746, 205),
            press_seq=2,
            action_monotonic=_time.monotonic(),
        ),
        efp,
    )
    assert session._left_press_signals[2]["scroll"] == {"vertical": 7.0}
    assert out is not None and out["scroll"] == {"vertical": 7.0}
    verify_signals._scroll_obs.clear()


def test_chain_fills_missing_scroll_before_from_previous_after(tmp_path) -> None:
    """A press during a UIA backlog starts where the previous gesture ended."""
    from src.common.io_utils import read_json
    from src.recorder.capture import RecordingSession
    from src.recorder.models import (
        RecordedEvent,
        event_json_path,
        hydrate_window_snapshot_debug,
        write_event_json,
    )

    session = RecordingSession(runs_root=tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "events").mkdir(parents=True)
    thumb = {"control_type": "thumb", "name": "Position"}
    events = []
    for idx, before, after in (
        (3, {"vertical": 5.0}, {"vertical": 7.0}),
        (4, {}, {"vertical": 2.0}),
    ):
        ev = RecordedEvent(
            index=idx,
            timestamp_utc="2026-12-03T02:00:00+00:00",
            kind="drag",
            cursor_xy=(1744, 255),
            end_xy=(1744, 292),
            element_from_point=thumb,
        )
        raw = ev.to_dict()
        raw["window_snapshot_debug"] = {
            "signals_before": {"scroll": before} if before else {"foreground": {}},
            "signals_after": {"scroll": after, "scroll_source": "value_pattern"},
        }
        write_event_json(run_dir, raw)
        events.append(ev)
    session._chain_missing_scroll_before(run_dir, events)
    out = read_json(event_json_path(run_dir, 4), None)
    debug = hydrate_window_snapshot_debug(run_dir, 4, out["window_snapshot_debug"])
    assert debug["signals_before"]["scroll"] == {"vertical": 7.0}
    out3 = read_json(event_json_path(run_dir, 3), None)
    debug3 = hydrate_window_snapshot_debug(run_dir, 3, out3["window_snapshot_debug"])
    assert debug3["signals_before"]["scroll"] == {"vertical": 5.0}


def test_scroll_gesture_debug_flags_only_scrollbar_click_and_hold() -> None:
    from types import SimpleNamespace

    from src.recorder.capture import _scroll_gesture_debug

    track_efp = {
        "name": "Page down",
        "control_type": "button",
        "parents": [
            {"name": "Vertical", "control_type": "scrollbar", "bbox": [0, 0, 17, 400]}
        ],
    }
    for kind in ("click", "hold"):
        event = SimpleNamespace(
            kind=kind,
            element_from_point=track_efp,
            cursor_xy=(5, 5),
            end_xy=None,
            signals_before=None,
        )
        flags = _scroll_gesture_debug(event)
        assert flags["scroll_gesture"] is True
        assert flags["scroll_gesture_axes"] == ["vertical"]

    button = SimpleNamespace(
        kind="click",
        element_from_point={"name": "OK", "control_type": "button", "parents": []},
        cursor_xy=(5, 5),
        end_xy=None,
        signals_before=None,
    )
    assert _scroll_gesture_debug(button) == {}
    drag = SimpleNamespace(
        kind="drag",
        element_from_point=track_efp,
        cursor_xy=(5, 5),
        end_xy=(5, 50),
        signals_before=None,
    )
    assert _scroll_gesture_debug(drag) == {}
