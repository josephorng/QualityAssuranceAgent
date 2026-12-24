"""Recorder capture tests: pending text edits, scroll gestures, and scroll re-reads."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

from src.recorder.capture import (
    RecordingSession,
    _DOUBLE_CLICK_INTERVAL_S,
    _apply_next_before_to_debug,
)
from src.recorder.focus_point import TypingFocus
from src.recorder.window_snapshot import ClickWindowInfo, WindowInfo, window_verify_from_debug
from package_patch import patch_package_global
from package_patch import patch_package
from recorder_capture_support import (
    _default_capture_window_patches,
    _hydrated_event_debug,
    _is_event_screenshot,
    _left_click,
    _login_and_logo_windows,
    _mock_screenshot,
    _run_slow_refresh,
)


def test_left_arrow_and_delete_edit_pending_text_input(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            for ch in "abc":
                session._on_key_press(KeyCode.from_char(ch))
            session._on_key_press(Key.left)
            session._on_key_press(Key.left)
            session._on_key_press(Key.delete)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "ac"


def test_left_arrow_then_type_inserts_at_caret(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(KeyCode.from_char("b"))
            session._on_key_press(Key.left)
            session._on_key_press(KeyCode.from_char("X"))
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "aXb"


def test_home_and_end_edit_pending_text_input(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            for ch in "abc":
                session._on_key_press(KeyCode.from_char(ch))
            session._on_key_press(Key.home)
            session._on_key_press(KeyCode.from_char("X"))
            session._on_key_press(Key.end)
            session._on_key_press(KeyCode.from_char("Y"))
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "XabcY"


def test_backspace_without_typing_records_key_press(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key

            session._on_key_press(Key.backspace)
            session._on_key_press(Key.left)
            session._on_key_press(Key.home)
            session._on_key_press(Key.end)
        finally:
            session.stop()

    assert session.event_count() == 4
    keys = []
    for i in range(1, 5):
        raw = json.loads((run_dir / "events" / f"event_{i:03d}.json").read_text(encoding="utf-8"))
        assert raw["kind"] == "key_press"
        keys.append(raw["key"])
    assert keys == ["backspace", "left", "home", "end"]


def test_lock_keys_are_not_recorded(tmp_path) -> None:
    """Caps/Num/Scroll Lock are often injected by remote/VM sync; skip as steps."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(Key.caps_lock)
            session._on_key_press(Key.num_lock)
            session._on_key_press(Key.scroll_lock)
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(Key.tab)
        finally:
            session.stop()

    assert session.event_count() == 2
    text_event = json.loads(
        (run_dir / "events" / "event_001.json").read_text(encoding="utf-8")
    )
    tab_event = json.loads(
        (run_dir / "events" / "event_002.json").read_text(encoding="utf-8")
    )
    assert text_event["kind"] == "text_input"
    assert text_event["text"] == "a"
    assert tab_event["kind"] == "key_press"
    assert tab_event["key"] == "tab"


def test_delete_all_pending_chars_emits_no_text_input(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(KeyCode.from_char("b"))
            session._on_key_press(Key.backspace)
            session._on_key_press(Key.backspace)
        finally:
            session.stop()

    assert session.event_count() == 0
    assert not run_dir.exists()
    assert session.run_dir() is None


def test_stop_without_steps_discards_new_recording_folder(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        assert run_dir.is_dir()
        try:
            pass
        finally:
            finalized = session.stop()

    assert finalized is None
    assert not run_dir.exists()
    assert session.event_count() == 0
    assert session.run_dir() is None
    assert list(tmp_path.iterdir()) == []


def test_continue_recording_stop_without_new_steps_keeps_folder(tmp_path) -> None:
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
    ):
        run_dir = session.start(existing_run_dir=existing)
        try:
            pass
        finally:
            finalized = session.stop()

    assert finalized == existing
    assert run_dir == existing
    assert existing.is_dir()
    assert (existing / "session.json").is_file()
    assert (existing / "events" / "event_001.json").is_file()


def test_mouse_click_inside_ignore_rect_is_skipped(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    hub_rect = (0, 0, 500, 500)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start(ignore_rect=hub_rect)
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            time.sleep(0.5)
            _left_click(session, 900, 900)
        finally:
            session.stop()

    assert session.event_count() == 1
    assert (run_dir / "events" / "event_001.json").is_file()


def test_left_click_uses_press_time_screenshot(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    captures: list[str] = []

    def _track_capture(x: int, y: int, dest) -> tuple[str, int, tuple[int, int]]:
        captures.append(str(dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake")
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track_capture,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            _left_click(session, 400, 400)
        finally:
            session.stop()

    assert session.event_count() == 1
    assert any(Path(name).name.startswith("_pending_capture_") for name in captures)
    assert (run_dir / "screenshots" / "event_001.jpeg").is_file()


def test_text_input_end_shares_next_before_same_monitor(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    end_live_grabs: list[tuple[int, int]] = []

    def _track(x: int, y: int, dest):
        name = Path(dest).name
        if name.endswith("_end.jpeg"):
            end_live_grabs.append((x, y))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake")
        return str(dest), 1, (1920, -1)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(2416, 240), rect=(1920, 0, 3840, 1080)),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture._monitor_at_point",
        return_value=(1, 1920, -1, 1920, 1080),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("a"))
            _left_click(session, 2500, 500)
        finally:
            session.stop()

    assert session.event_count() == 2
    text_raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    click_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert click_raw["kind"] == "click"
    assert text_raw["end_screenshot_path"].endswith("event_002.jpeg")
    assert text_raw["end_monitor_offset"] == [1920, -1]
    assert text_raw["cursor_xy"] == [2416, 240]
    assert not (run_dir / "screenshots" / "event_001_end.jpeg").is_file()
    assert end_live_grabs == []


def test_text_input_cross_monitor_end_uses_typing_settle_cache(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    def _track(x: int, y: int, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"live")
        mon = 2 if int(x) >= 1920 else 1
        offset = (1920, 0) if mon == 2 else (0, 0)
        return str(dest), mon, offset

    def _mon_at_point(x: int, y: int):
        if int(x) >= 1920:
            return (2, 1920, 0, 1920, 1080)
        return (1, 0, 0, 1920, 1080)

    def _mon_fields(self, x: int, y: int):
        mon, left, top, _, _ = _mon_at_point(x, y)
        return mon, (left, top)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(100, 100), rect=(50, 50, 150, 150)),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture._monitor_at_point",
        side_effect=_mon_at_point,
    ), patch.object(
        RecordingSession,
        "_monitor_fields_at_point",
        _mon_fields,
    ), patch.object(
        RecordingSession,
        "_monitor_index_for_point",
        lambda self, x, y: _mon_at_point(x, y)[0],
    ), patch.object(
        RecordingSession,
        "_refresh_pre_click_monitors",
        lambda self: None,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode
            from src.recorder.capture import _RawBeforeShot

            session._pre_click_monitors = (
                (1, 0, 0, 1920, 1080),
                (2, 1920, 0, 1920, 1080),
            )
            # Stop the live before-shot loop so it cannot overwrite seeded frames.
            session._stop_before_shot_loop()
            session._install_raw_before_shot(
                _RawBeforeShot(
                    frame_id=11,
                    rgb=bytes([1, 2, 3] * 4),
                    size=(2, 2),
                    monitor_index=1,
                    monitor_offset=(0, 0),
                )
            )
            session._install_raw_before_shot(
                _RawBeforeShot(
                    frame_id=12,
                    rgb=bytes([9, 8, 7] * 4),
                    size=(2, 2),
                    monitor_index=2,
                    monitor_offset=(1920, 0),
                )
            )
            session._on_key_press(KeyCode.from_char("a"))
            session.wait_for_deferred_work()
            _left_click(session, 2100, 500)
        finally:
            session.stop()

    text_raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    click_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert click_raw["kind"] == "click"
    assert click_raw["monitor_index"] == 2
    assert text_raw["end_screenshot_path"].endswith("event_001_end.jpeg")
    assert text_raw["end_monitor_index"] == 1
    assert text_raw["end_monitor_offset"] == [0, 0]
    end = run_dir / "screenshots" / "event_001_end.jpeg"
    assert end.is_file()
    # Encoded from typing-monitor settle RGB, not the click monitor live grab.
    assert end.read_bytes() != b"live"


def test_text_input_stores_before_on_first_key_and_after_on_flush(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    dests: list[str] = []

    def _track(x: int, y: int, dest):
        dests.append(Path(dest).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake")
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode
            from src.recorder.capture import _RawBeforeShot

            session._install_raw_before_shot(
                _RawBeforeShot(
                    frame_id=1,
                    rgb=bytes([40, 50, 60] * 4),
                    size=(2, 2),
                    monitor_index=1,
                    monitor_offset=(0, 0),
                )
            )
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(KeyCode.from_char("b"))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    event_dests = [name for name in dests if _is_event_screenshot(name)]
    assert event_dests[0] == "event_001.jpeg"
    assert "event_001_end.jpeg" not in dests  # settle encode, not live mss
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["text"] == "ab"
    assert raw["screenshot_path"].endswith("event_001.jpeg")
    assert raw["end_screenshot_path"].endswith("event_001_end.jpeg")
    assert (run_dir / "screenshots" / "event_001_end.jpeg").is_file()


def test_click_then_type_refreshes_stale_ready_focused(tmp_path) -> None:
    """Live type-start UIA replaces settle-cache focused after a focus click.

    Slow settle UIA can still name the previous field when typing begins; ready
    must use the live focused control so replay does not demand the old field.
    """
    session = RecordingSession(runs_root=tmp_path)
    account = {
        "foreground": {
            "class_name": "WindowsForms10.Window.8.app.0.141b42a_r8_ad1",
            "title": "登入系統",
            "process_name": "WM7Ldr.exe",
        },
        "focused": {"name": "帳號|Textbox|txt_ID", "value": "joseph"},
        "caret": {
            "hwnd": 100,
            "rect": [0, 0, 1, 10],
            "class_name": "WindowsForms10.EDIT.app.0.141b42a_r8_ad1",
            "process_name": "WM7Ldr.exe",
        },
    }
    password_live = {
        "focused": {"name": "密碼|Textbox|txt_Password", "value": ""},
        "caret": {
            "hwnd": 200,
            "rect": [0, 40, 1, 50],
            "class_name": "WindowsForms10.EDIT.app.0.141b42a_r8_ad1",
            "process_name": "WM7Ldr.exe",
        },
    }

    def _live_type_signals(*_args, **_kwargs) -> dict:
        return dict(password_live)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_live_type_signals,
    ), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 900, "y": 444})(),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            assert session._settle_windows_ready.wait(2.0)
            with session._lock:
                session._last_settle_signals = dict(account)
                session._last_settle_windows = ()

            _left_click(session, 900, 444)
            # Stale settle still names 帳號 after the password-field click.
            with session._lock:
                session._last_settle_signals = dict(account)
            session._on_key_press(KeyCode.from_char("x"))
            session.wait_for_deferred_work()
            session._join_window_step_threads()
        finally:
            session.stop()

    click_raw, click_debug = _hydrated_event_debug(run_dir, 1)
    text_raw, text_debug = _hydrated_event_debug(run_dir, 2)
    assert click_raw["kind"] == "click"
    assert text_raw["kind"] == "text_input"
    assert text_raw["text"] == "x"
    assert text_debug["signals_before"]["focused"]["name"] == (
        "密碼|Textbox|txt_Password"
    )
    assert click_debug["signals_after"]["focused"]["name"] == (
        "密碼|Textbox|txt_Password"
    )
    text_verify = window_verify_from_debug(text_debug, typed_text="x")
    ready = text_verify.get("ready")
    assert isinstance(ready, dict)
    assert ready.get("focused") == {"name": "密碼|Textbox|txt_Password"}


def test_text_flushed_by_click_does_not_inherit_click_windows(tmp_path) -> None:
    """Typing flushed by the next click keeps the pre-click window sample.

    The click is already delivered when the text window step would otherwise
    enumerate windows, so a live after-read records the click's close/open on
    the typing step.
    """
    session = RecordingSession(runs_root=tmp_path)
    login, logo = _login_and_logo_windows()
    live_is_logo = {"value": False}

    def _snapshot() -> list[WindowInfo]:
        return [logo] if live_is_logo["value"] else [login]

    def _signals(*_args, kind=None, **_kwargs) -> dict:
        # Type-burst begin refreshes focused/caret live; keep password focus so
        # this test still isolates window inheritance (not ready.focused).
        if kind == "text_input":
            return {
                "focused": {"name": "密碼|Textbox|txt_Password", "value": ""},
            }
        return {
            "foreground": {
                "class_name": logo.class_name,
                "title": logo.title,
                "process_name": logo.process_name,
            },
            "focused": {"name": "WinMaster7 Console", "value": ""},
        }

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_signals,
    ), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 900, "y": 400})(),
    ):
        run_dir = session.start()
        acquired = False
        try:
            assert session._settle_windows_ready.wait(2.0)
            acquired = session._window_refresh_lock.acquire(timeout=2.0)
            assert acquired
            session._last_settle_signals = {
                "foreground": {
                    "class_name": login.class_name,
                    "title": login.title,
                    "process_name": login.process_name,
                },
                "focused": {"name": "密碼|Textbox|txt_Password", "value": ""},
            }
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("a"))
            live_is_logo["value"] = True
            _left_click(session, 900, 400)
        finally:
            if acquired:
                session._window_refresh_lock.release()
            session.stop()

    text_raw, text_debug = _hydrated_event_debug(run_dir, 1)
    click_raw, click_debug = _hydrated_event_debug(run_dir, 2)
    assert text_raw["kind"] == "text_input"
    assert click_raw["kind"] == "click"
    text_after = text_debug["windows_after"]
    click_after = click_debug["windows_after"]
    assert text_after[0]["title"] == "登入系統"
    assert click_after[0]["title"] == "wmcLogo"
    assert text_debug["signals_after"]["focused"]["name"] == (
        "密碼|Textbox|txt_Password"
    )
    text_verify = window_verify_from_debug(text_debug)
    assert "appeared" not in text_verify
    assert "disappeared" not in text_verify
    assert "focused" not in text_verify
    click_verify = window_verify_from_debug(click_debug)
    assert "disappeared" not in click_verify
    assert "appeared" not in click_verify


def test_gesture_sealed_text_after_not_stolen_by_later_press(tmp_path) -> None:
    """Type → click → type → click must not overwrite the first text after-cache.

    A following click seals typing to the click before-cache. If that sealed text
    then reclaims after-ownership, the next press's ``_seal_open_after_cache``
    steals the first text's ``signals_after`` (e.g. password focus) and fabricates
    a false ``window_verify.focused``.

    Gate the first flush worker so the second typing burst can clear the click
    after-owner before the sealed text would reclaim it (the production race).
    """
    session = RecordingSession(runs_root=tmp_path)
    account_before = {
        "foreground": {
            "class_name": "WindowsForms10.Window.8.app.0.141b42a_r8_ad1",
            "title": "登入系統",
            "process_name": "WM7Ldr.exe",
        },
        "focused": {"name": "帳號|Textbox|txt_ID", "value": "joseph"},
    }
    password_settle = {
        "foreground": {
            "class_name": "WindowsForms10.Window.8.app.0.141b42a_r8_ad1",
            "title": "登入系統",
            "process_name": "WM7Ldr.exe",
        },
        "focused": {"name": "密碼|Textbox|txt_Password", "value": ""},
    }
    flush_entered = threading.Event()
    flush_gate = threading.Event()
    flush_count = {"n": 0}
    original_flush = session._worker_flush_text_input

    def _gated_flush(job):
        flush_count["n"] += 1
        if flush_count["n"] == 1:
            flush_entered.set()
            assert flush_gate.wait(2.0)
        return original_flush(job)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 900, "y": 400})(),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode
            from pynput.mouse import Button

            assert session._settle_windows_ready.wait(2.0)
            with session._lock:
                session._last_settle_signals = dict(account_before)
                session._last_settle_windows = ()

            session._worker_flush_text_input = _gated_flush  # type: ignore[method-assign]
            for ch in "joseph":
                session._on_key_press(KeyCode.from_char(ch))
            # Password click flushes username typing with account_before as after.
            _left_click(session, 956, 444)
            assert flush_entered.wait(2.0)
            # Second typing seals the click owner while the first flush is gated.
            for ch in "secret":
                session._on_key_press(KeyCode.from_char(ch))
            flush_gate.set()
            # Let the gated flush reclaim after-ownership (the buggy path) before
            # the next press can seal that owner with a later settle snapshot.
            time.sleep(0.2)
            with session._lock:
                session._last_settle_signals = dict(password_settle)
                session._last_settle_windows = ()
            session._on_mouse_click(923, 486, Button.left, True)
            session._on_mouse_click(923, 486, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
            session._join_window_step_threads()
        finally:
            flush_gate.set()
            session.stop()

    text_a_raw, text_a_debug = _hydrated_event_debug(run_dir, 1)
    assert text_a_raw["kind"] == "text_input"
    assert text_a_raw["text"] == "joseph"
    assert text_a_debug["signals_after"]["focused"] == {
        "name": "帳號|Textbox|txt_ID",
        "value": "joseph",
    }
    text_a_verify = window_verify_from_debug(text_a_debug)
    focused = text_a_verify.get("focused")
    if isinstance(focused, dict):
        assert focused.get("name") != "密碼|Textbox|txt_Password"


def test_text_after_cache_matches_click_press_when_cache_refreshes(tmp_path) -> None:
    """A refresh between press and release must not split the shared sample."""
    session = RecordingSession(runs_root=tmp_path)
    shell = WindowInfo(
        hwnd=2,
        title="Transient Shell",
        pid=11,
        left=0,
        top=0,
        width=400,
        height=400,
        is_minimized=False,
        is_maximized=False,
        class_name="ApplicationManager_DesktopShellWindow",
        process_name="explorer.exe",
    )
    search = WindowInfo(
        hwnd=1,
        title="搜尋",
        pid=10,
        left=800,
        top=800,
        width=100,
        height=100,
        is_minimized=False,
        is_maximized=False,
        class_name="Windows.UI.Core.CoreWindow",
        process_name="SearchHost.exe",
    )

    def _snapshot() -> list[WindowInfo]:
        return [search]

    def _signals(*_args, **_kwargs) -> dict:
        return {
            "foreground": {
                "class_name": search.class_name,
                "title": search.title,
                "process_name": search.process_name,
            },
            "point_window": {
                "class_name": search.class_name,
                "title": search.title,
                "process_name": search.process_name,
            },
        }

    def _click_window(_x: int, _y: int) -> ClickWindowInfo:
        return ClickWindowInfo(
            hwnd=search.hwnd,
            title="點擊目標",
            process_name=search.process_name,
            left=search.left,
            top=search.top,
            width=search.width,
            height=search.height,
            is_maximized=False,
            class_name=search.class_name,
        )

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_signals,
    ), patch_package(
        "src.recorder.capture.resolve_click_window",
        side_effect=_click_window,
    ):
        run_dir = session.start()
        acquired = False
        try:
            assert session._settle_windows_ready.wait(2.0)
            acquired = session._window_refresh_lock.acquire(timeout=2.0)
            assert acquired
            session._last_settle_windows = (shell,)
            session._last_settle_signals = {
                "foreground": {
                    "class_name": shell.class_name,
                    "title": shell.title,
                    "process_name": shell.process_name,
                }
            }
            from pynput.keyboard import KeyCode
            from pynput.mouse import Button

            session._on_key_press(KeyCode.from_char("a"))
            session._on_mouse_click(100, 100, Button.left, True)
            session._last_settle_windows = (search,)
            session._last_settle_signals = {
                "foreground": {
                    "class_name": search.class_name,
                    "title": search.title,
                    "process_name": search.process_name,
                },
                "point_window": {
                    "class_name": search.class_name,
                    "title": search.title,
                    "process_name": search.process_name,
                },
            }
            session._on_mouse_click(100, 100, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            if acquired:
                session._window_refresh_lock.release()
            session.stop()

    text_raw, text_debug = _hydrated_event_debug(run_dir, 1)
    click_raw, click_debug = _hydrated_event_debug(run_dir, 2)
    assert text_raw["kind"] == "text_input"
    assert click_raw["kind"] == "click"
    assert text_debug["windows_after"][0]["title"] == "Transient Shell"
    assert click_debug["windows_before"][0]["title"] == "Transient Shell"
    assert text_debug["signals_after"]["foreground"] == click_debug["signals_before"]["foreground"]
    assert text_debug["signals_after"]["foreground"]["process_name"] == "explorer.exe"
    assert "point_window" not in text_debug["signals_after"]
    assert click_debug["signals_before"]["point_window"]["title"] == "點擊目標"


def test_click_after_cache_comes_from_next_gesture_before_cache(tmp_path) -> None:
    """The 0.25s sample stays window_change. The after-cache is the next gesture."""
    session = RecordingSession(runs_root=tmp_path)
    search = WindowInfo(
        hwnd=1,
        title="搜尋",
        pid=10,
        left=800,
        top=800,
        width=100,
        height=100,
        is_minimized=False,
        is_maximized=False,
        class_name="Windows.UI.Core.CoreWindow",
        process_name="SearchHost.exe",
    )
    transient = WindowInfo(
        hwnd=2,
        title="Transient Shell",
        pid=11,
        left=0,
        top=0,
        width=400,
        height=400,
        is_minimized=False,
        is_maximized=False,
        class_name="ApplicationManager_DesktopShellWindow",
        process_name="explorer.exe",
    )
    copilot = WindowInfo(
        hwnd=3,
        title="Microsoft 365 Copilot",
        pid=12,
        left=100,
        top=100,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
        class_name="Microsoft 365 Copilot Host",
        process_name="M365Copilot.exe",
    )
    final_live = WindowInfo(
        hwnd=4,
        title="Final Live",
        pid=13,
        left=0,
        top=0,
        width=200,
        height=200,
        is_minimized=False,
        is_maximized=False,
        class_name="OpusApp",
        process_name="WINWORD.EXE",
    )
    live_windows = {"value": [transient]}

    def _snapshot() -> list[WindowInfo]:
        return list(live_windows["value"])

    def _signals(*_args, **_kwargs) -> dict:
        return {
            "foreground": {
                "class_name": transient.class_name,
                "title": transient.title,
                "process_name": transient.process_name,
            },
            "point_window": {
                "class_name": search.class_name,
                "title": search.title,
                "process_name": search.process_name,
            },
        }

    def _click_window(_x: int, _y: int) -> ClickWindowInfo:
        return ClickWindowInfo(
            hwnd=search.hwnd,
            title=search.title,
            process_name=search.process_name,
            left=search.left,
            top=search.top,
            width=search.width,
            height=search.height,
            is_maximized=False,
            class_name=search.class_name,
        )

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_signals,
    ), patch_package(
        "src.recorder.capture.resolve_click_window",
        side_effect=_click_window,
    ):
        run_dir = session.start()
        acquired = False
        try:
            assert session._settle_windows_ready.wait(2.0)
            acquired = session._window_refresh_lock.acquire(timeout=2.0)
            assert acquired
            session._last_settle_windows = (search,)
            session._last_settle_signals = {
                "foreground": {
                    "class_name": search.class_name,
                    "title": search.title,
                    "process_name": search.process_name,
                }
            }
            _left_click(session, 100, 100)
            deadline = time.monotonic() + 3.0
            first_path = run_dir / "events" / "event_001.json"
            while time.monotonic() < deadline:
                if first_path.is_file():
                    pending = json.loads(first_path.read_text(encoding="utf-8"))
                    if isinstance(pending.get("window_snapshot_debug"), dict):
                        break
                time.sleep(0.02)
            else:
                raise AssertionError("first click window sample was not written")
            session._last_settle_windows = (copilot,)
            session._last_settle_signals = {
                "foreground": {
                    "class_name": copilot.class_name,
                    "title": copilot.title,
                    "process_name": copilot.process_name,
                }
            }
            live_windows["value"] = [final_live]
            _left_click(session, 120, 120)
        finally:
            if acquired:
                session._window_refresh_lock.release()
            session.stop()

    first, first_debug = _hydrated_event_debug(run_dir, 1)
    second, second_debug = _hydrated_event_debug(run_dir, 2)
    assert first["window_change"]["action"] == "opened"
    assert first["window_change"]["title"] == "Transient Shell"
    assert first_debug["windows_after"][0]["title"] == "Microsoft 365 Copilot"
    assert first_debug["signals_after"]["foreground"] == {
        "class_name": copilot.class_name,
        "title": copilot.title,
        "process_name": copilot.process_name,
    }
    assert first_debug["signals_after"]["point_window"]["title"] == "搜尋"
    verify = window_verify_from_debug(first_debug)
    verify_text = json.dumps(verify)
    assert "M365Copilot.exe" in verify_text
    assert "explorer.exe" not in verify_text
    assert "ApplicationManager_DesktopShellWindow" not in verify_text
    assert second_debug["windows_after"][0]["title"] == "Final Live"
    assert second_debug["signals_after"]["foreground"]["title"] == "Transient Shell"


def test_apply_next_before_preserves_scroll_when_seal_lacks_it() -> None:
    """Stop/next seal must not wipe UIA scroll when the seal sample is fast-only."""
    debug = {
        "signals_after": {
            "scroll": {"vertical": 95.0},
            "point_window": {"title": "Explorer"},
            "foreground": {"title": "old"},
        }
    }
    _apply_next_before_to_debug(
        debug,
        None,
        {"foreground": {"title": "new"}},
    )
    assert debug["signals_after"]["scroll"] == {"vertical": 95.0}
    assert debug["signals_after"]["point_window"]["title"] == "Explorer"
    assert debug["signals_after"]["foreground"]["title"] == "new"


def test_reread_event_scroll_skips_other_axis_and_uses_release(monkeypatch) -> None:
    """Press on the empty groove must not keep the other bar's axis."""
    from src.recorder.capture import _reread_event_scroll
    from src.recorder.models import RecordedEvent

    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(1746, 153),
        end_xy=(1746, 267),
        element_from_point={
            "scroll": {"vertical": 0.0},
            "parents": [
                {
                    "control_type": "scrollbar",
                    "name": "Vertical scrollbar",
                    "bbox": [1736, 90, 17, 314],
                }
            ],
        },
    )
    seen: list[tuple[int, int]] = []

    def _read(*, cursor_xy):
        point = (int(cursor_xy[0]), int(cursor_xy[1]))
        seen.append(point)
        if point == (1746, 153):
            return {
                "scroll": {"horizontal": 0.0},
                "scroll_source": "value_pattern",
            }
        if point == (1746, 267):
            return {
                "scroll": {"vertical": 56.0},
                "scroll_source": "scroll_pattern",
            }
        return {}

    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", _read)
    sample, point = _reread_event_scroll(event)
    assert sample["scroll"] == {"vertical": 56.0}
    assert sample["scroll_source"] == "scroll_pattern"
    assert point == (1746, 267)
    assert seen == [(1746, 153), (1746, 267)]


def test_press_on_groove_button_latches_pressed_bar_scroll(tmp_path, monkeypatch) -> None:
    """Idle EFP missed; settle cache holds another bar. Press must read its own bar."""
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    session = RecordingSession(runs_root=tmp_path)
    efp = {
        "name": "Page left",
        "value": "",
        "control_type": "button",
        "bbox": [424, 405, 439, 15],
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: {
            "scroll": {"horizontal": 1178.0},
            "scroll_source": "value_pattern",
        },
    )
    with session._lock:
        session._left_press_seq = 2
        session._left_press_signals[2] = {
            "foreground": {"title": "App"},
            "scroll": {"vertical": 5.0},
            "scroll_source": "value_pattern",
        }
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(627, 410),
            press_seq=2,
        ),
        efp,
    )
    held = session._left_press_signals[2]
    assert held["scroll"] == {"horizontal": 1178.0}
    assert held["scroll_source"] == "value_pattern"
    assert held["foreground"]["title"] == "App"
    assert out is not None and out["scroll"] == {"horizontal": 1178.0}


def test_reread_uses_completed_reads_when_uia_is_backlogged(monkeypatch) -> None:
    """A read that finished near the release point is the after-sample."""
    import time as _time
    from datetime import datetime, timezone

    from src.recorder import verify_signals
    from src.recorder.capture import _reread_event_scroll
    from src.recorder.models import RecordedEvent

    verify_signals._scroll_obs.clear()
    press = _time.time() - 5.0
    event = RecordedEvent(
        index=2,
        timestamp_utc=datetime.fromtimestamp(press, timezone.utc).isoformat(),
        kind="drag",
        cursor_xy=(523, 417),
        end_xy=(1034, 414),
    )
    # Before the press, and a read at the thumb after release.
    verify_signals._scroll_obs.append(
        (press - 1.0, (523, 417), {"horizontal": 1310.0}, "value_pattern", None)
    )
    verify_signals._scroll_obs.append(
        (press + 2.0, (1034, 414), {"horizontal": 113.0}, "value_pattern", None)
    )
    calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: calls.append(1) or {},
    )
    sample, point = _reread_event_scroll(event)
    assert sample["scroll"] == {"horizontal": 113.0}
    assert sample["scroll_source"] == "value_pattern"
    assert point == (1034, 414)
    assert calls == []
    # The press path must not wait on UIA when nothing completed.
    verify_signals._scroll_obs.clear()
    sample, point = _reread_event_scroll(event, allow_uia=False)
    assert sample == {} and point is None
    assert calls == []


def test_after_read_bounded_by_next_press_before_next_step_is_recorded(
    tmp_path,
) -> None:
    """Step 5's after must not be step 6's result when step 6 is not recorded yet."""
    import time as _time
    from datetime import datetime, timezone

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _reread_event_scroll
    from src.recorder.models import RecordedEvent

    verify_signals._scroll_obs.clear()
    now = _time.time()
    five = RecordedEvent(
        index=5,
        timestamp_utc=datetime.fromtimestamp(now - 10.0, timezone.utc).isoformat(),
        kind="drag",
        cursor_xy=(1238, 415),
        end_xy=(1325, 394),
        element_from_point={"scroll": {"horizontal": 1835.0}},
    )
    session = RecordingSession(runs_root=tmp_path)
    with session._lock:
        # The hook can handle a press ~0.3 s after the event's own timestamp.
        session._left_press_walls.extend([now - 9.7, now - 1.0])
    # Sampled just before the next press, and a later read of the next drag.
    verify_signals.note_scroll_observation(
        (1238, 415), {"horizontal": 2091.0}, "value_pattern", at=now - 1.05
    )
    verify_signals.note_scroll_observation(
        (1184, 414), {"horizontal": 2336.0}, "value_pattern", at=now + 5.0
    )
    limits = session._after_read_limits(five, 5)
    assert limits["next_event"] is None
    assert abs(limits["not_after"] - (now - 1.0)) < 1e-6
    sample, _point = _reread_event_scroll(five, allow_uia=False, **limits)
    assert sample["scroll"] == {"horizontal": 2091.0}
    verify_signals._scroll_obs.clear()


def test_stop_fills_missing_scroll_after_of_last_drag(tmp_path, monkeypatch) -> None:
    """Backlogged UIA left the last drag without an end value; fill it at stop."""
    from src.common.io_utils import read_json
    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession
    from src.recorder.models import RecordedEvent
    from src.recorder.models import event_json_path, write_event_json

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    run_dir = tmp_path / "run"
    (run_dir / "events").mkdir(parents=True)
    event = RecordedEvent(
        index=5,
        timestamp_utc="2026-12-02T09:23:38+00:00",
        kind="drag",
        cursor_xy=(1286, 413),
        end_xy=(1436, 416),
        element_from_point={
            "control_type": "thumb",
            "name": "Position",
            "scroll": {"horizontal": 1978.0},
        },
    )
    raw = event.to_dict()
    raw["window_snapshot_debug"] = {
        "signals_before": {"scroll": {"horizontal": 1978.0}},
        "signals_after": {"foreground": {}},
    }
    write_event_json(run_dir, raw)
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: {
            "scroll": {"horizontal": 2422.0},
            "scroll_source": "value_pattern",
        },
    )
    session._fill_missing_last_scroll_after(run_dir, event)
    from src.recorder.models import hydrate_window_snapshot_debug

    out = read_json(event_json_path(run_dir, 5), None)
    after = hydrate_window_snapshot_debug(
        run_dir, 5, out["window_snapshot_debug"]
    )["signals_after"]
    assert after["scroll"] == {"horizontal": 2422.0}
    assert after["scroll_source"] == "value_pattern"
    verify_signals._scroll_obs.clear()


def test_slow_refresh_drops_scroll_read_under_an_earlier_pointer(
    tmp_path, monkeypatch
) -> None:
    """The resize handle's value must not become the chat-panel press's before."""
    session = RecordingSession(runs_root=tmp_path)
    with session._lock:
        session._last_settle_signals = {
            "foreground": {"title": "Chrome"},
            "scroll": {"vertical": 0.0},
            "scroll_source": "range_value",
            "scroll_host": {"class_name": "SidePanelResizeArea"},
        }
    settle = _run_slow_refresh(session, {"focused": {"name": "doc"}}, monkeypatch)
    assert "scroll" not in settle
    assert "scroll_source" not in settle
    assert "scroll_host" not in settle
    assert settle["foreground"] == {"title": "Chrome"}
    assert settle["focused"] == {"name": "doc"}


def test_slow_refresh_replaces_scroll_with_new_read(tmp_path, monkeypatch) -> None:
    session = RecordingSession(runs_root=tmp_path)
    with session._lock:
        session._last_settle_signals = {
            "scroll": {"vertical": 0.0},
            "scroll_source": "range_value",
            "scroll_host": {"class_name": "SidePanelResizeArea"},
        }
    settle = _run_slow_refresh(
        session,
        {
            "scroll": {"vertical": 47.2},
            "scroll_source": "scroll_pattern",
            "scroll_host": {"class_name": "chat-history"},
        },
        monkeypatch,
    )
    assert settle["scroll"] == {"vertical": 47.2}
    assert settle["scroll_source"] == "scroll_pattern"
    assert settle["scroll_host"] == {"class_name": "chat-history"}


def test_reread_uses_recorded_scroll_host_before_point_walk(monkeypatch) -> None:
    """Chrome side-panel drag: press pixel may miss; recorded host still reads."""
    from src.recorder import verify_signals
    from src.recorder.capture import _reread_event_scroll
    from src.recorder.models import RecordedEvent

    verify_signals._scroll_obs.clear()
    host = {
        "control_type": "group",
        "class_name": "chat-history",
        "sibling_index": 0,
        "axes": ["vertical", "horizontal"],
        "source": "scroll_pattern",
        "rel_bbox": [660, 229, 1257, 660],
        "window": {"class_name": "Chrome_WidgetWin_1", "process_name": "chrome.exe"},
        "chain": [
            {
                "control_type": "document",
                "automation_id": "RootWebArea",
                "name": "Gemini Chrome",
            }
        ],
        "chain_complete": False,
    }
    event = RecordedEvent(
        index=2,
        timestamp_utc="2026-12-17T09:33:21.905243+00:00",
        kind="drag",
        cursor_xy=(3820, 413),
        end_xy=(3810, 354),
        # Content-area group under the press, not a UIA scrollbar thumb.
        element_from_point={
            "control_type": "group",
            "bbox": [2572, 220, 1257, 660],
            "parents": [
                {
                    "control_type": "document",
                    "name": "Gemini Chrome",
                    "automation_id": "RootWebArea",
                    "bbox": [2572, 157, 1257, 862],
                }
            ],
        },
        window_snapshot_debug={
            "signals_before": {
                "scroll": {"vertical": 47.2, "horizontal": 0.0},
                "scroll_source": "scroll_pattern",
                "scroll_host": host,
            }
        },
    )
    seen: list[dict[str, object]] = []

    def _read(*, cursor_xy=None, scroll_host=None, **_k):
        seen.append({"cursor_xy": cursor_xy, "scroll_host": scroll_host})
        if scroll_host is not None:
            return {
                "scroll": {"vertical": 13.8, "horizontal": 0.0},
                "scroll_source": "scroll_pattern",
                "scroll_host": scroll_host,
            }
        # Point walk alone would miss (overlay / wrong sibling).
        return {}

    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", _read)
    sample, point = _reread_event_scroll(event)
    assert sample["scroll"] == {"vertical": 13.8, "horizontal": 0.0}
    assert sample["scroll_source"] == "scroll_pattern"
    assert sample["scroll_host"]["class_name"] == "chat-history"
    assert point == (3820, 413)
    assert seen and seen[0]["scroll_host"] is not None
    assert seen[0]["scroll_host"]["class_name"] == "chat-history"
    # Host answered; no point-only fallback.
    assert all(call["scroll_host"] is not None for call in seen)
    verify_signals._scroll_obs.clear()


def test_reread_falls_back_to_point_when_scroll_host_misses(monkeypatch) -> None:
    """Host resolve can fail; press/release point walk is still tried."""
    from src.recorder import verify_signals
    from src.recorder.capture import _reread_event_scroll
    from src.recorder.models import RecordedEvent

    verify_signals._scroll_obs.clear()
    event = RecordedEvent(
        index=2,
        timestamp_utc="2026-12-17T09:33:21.905243+00:00",
        kind="drag",
        cursor_xy=(1746, 153),
        end_xy=(1746, 267),
        element_from_point={
            "scroll": {"vertical": 0.0},
            "parents": [
                {
                    "control_type": "scrollbar",
                    "name": "Vertical scrollbar",
                    "bbox": [1736, 90, 17, 314],
                }
            ],
        },
        window_snapshot_debug={
            "signals_before": {
                "scroll": {"vertical": 0.0},
                "scroll_source": "scroll_pattern",
                "scroll_host": {
                    "control_type": "group",
                    "class_name": "gone",
                    "sibling_index": 0,
                    "axes": ["vertical"],
                    "source": "scroll_pattern",
                    "window": {
                        "class_name": "Chrome_WidgetWin_1",
                        "process_name": "chrome.exe",
                    },
                },
            }
        },
    )
    seen_hosts: list[object] = []

    def _read(*, cursor_xy=None, scroll_host=None, **_k):
        seen_hosts.append(scroll_host)
        if scroll_host is not None:
            return {}
        if cursor_xy == (1746, 267):
            return {
                "scroll": {"vertical": 56.0},
                "scroll_source": "scroll_pattern",
            }
        return {}

    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", _read)
    sample, point = _reread_event_scroll(event)
    assert sample["scroll"] == {"vertical": 56.0}
    assert point == (1746, 267)
    assert seen_hosts[0] is not None
    assert None in seen_hosts
    verify_signals._scroll_obs.clear()


def test_reread_empty_without_uia_keeps_before_host_out_of_sample(
    monkeypatch,
) -> None:
    """When allow_uia is false and no observation exists, return empty."""
    from src.recorder import verify_signals
    from src.recorder.capture import _reread_event_scroll
    from src.recorder.models import RecordedEvent

    verify_signals._scroll_obs.clear()
    event = RecordedEvent(
        index=2,
        timestamp_utc="2026-12-17T09:33:21.905243+00:00",
        kind="drag",
        cursor_xy=(3820, 413),
        end_xy=(3810, 354),
        window_snapshot_debug={
            "signals_before": {
                "scroll": {"vertical": 47.2},
                "scroll_source": "scroll_pattern",
                "scroll_host": {
                    "control_type": "group",
                    "class_name": "chat-history",
                    "sibling_index": 0,
                    "axes": ["vertical"],
                    "source": "scroll_pattern",
                    "window": {
                        "class_name": "Chrome_WidgetWin_1",
                        "process_name": "chrome.exe",
                    },
                },
            }
        },
    )
    calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: calls.append(1) or {},
    )
    sample, point = _reread_event_scroll(event, allow_uia=False)
    assert sample == {} and point is None
    assert calls == []
    verify_signals._scroll_obs.clear()


def test_click_seal_drops_next_gesture_scroll(tmp_path) -> None:
    """A click that opened a dialog must not inherit the next press's bar."""
    from src.recorder.capture import RecordingSession
    from src.recorder.models import RecordedEvent

    session = RecordingSession(runs_root=tmp_path)
    click = RecordedEvent(
        index=8,
        timestamp_utc="2026-12-02T07:59:00+00:00",
        kind="click",
        cursor_xy=(416, 582),
        element_from_point={"name": "瀏覽", "control_type": "button"},
    )
    with session._lock:
        session._events.append(click)
        session._after_owner_index = 8
    session._seal_open_after_cache(
        None,
        {"scroll": {"vertical": 73.0}, "scroll_source": "range_value", "foreground": {}},
    )
    seal = session._after_seals[8]
    assert "scroll" not in seal[1] and "scroll_source" not in seal[1]


def test_reread_ignores_reads_after_next_gesture_and_uses_its_press_scroll(
    monkeypatch,
) -> None:
    """A read from the next drag's result must not become this drag's end."""
    import time as _time
    from datetime import datetime, timezone

    from src.recorder import verify_signals
    from src.recorder.capture import _reread_event_scroll
    from src.recorder.models import RecordedEvent

    def _iso(t: float) -> str:
        return datetime.fromtimestamp(t, timezone.utc).isoformat()

    verify_signals._scroll_obs.clear()
    now = _time.time()
    first = RecordedEvent(
        index=3,
        timestamp_utc=_iso(now - 20.0),
        kind="drag",
        cursor_xy=(1101, 410),
        end_xy=(961, 427),
        element_from_point={"scroll": {"horizontal": 1426.0}},
    )
    nxt = RecordedEvent(
        index=4,
        timestamp_utc=_iso(now - 10.0),
        kind="drag",
        cursor_xy=(960, 409),
        end_xy=(853, 413),
        element_from_point={
            "scroll": {"horizontal": 1005.0},
            "scroll_source": "value_pattern",
        },
    )
    # Completed only after the next drag finished (UIA backlog).
    verify_signals._scroll_obs.append(
        (now - 5.0, (962, 420), {"horizontal": 686.0}, "value_pattern", None)
    )
    calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: calls.append(1) or {},
    )
    sample, _point = _reread_event_scroll(first, next_event=nxt)
    assert sample["scroll"] == {"horizontal": 1005.0}
    assert sample["scroll_source"] == "value_pattern"
    assert calls == []
    # Without a later gesture the newest read still wins.
    sample, _point = _reread_event_scroll(first, allow_uia=False)
    assert sample["scroll"] == {"horizontal": 686.0}
    verify_signals._scroll_obs.clear()
