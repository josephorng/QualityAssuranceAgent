"""Recorder capture tests: drags, key and hotkey events, text input, and IME."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

from src.recorder.capture import (
    RecordingSession,
    _DOUBLE_CLICK_INTERVAL_S,
    _HOLD_THRESHOLD_S,
    _IME_COMMIT_SETTLE_S,
)
from src.recorder.focus_point import TypingFocus
from src.recorder.window_snapshot import ClickWindowInfo
from package_patch import patch_package
from recorder_capture_support import (
    _HookKey,
    _default_capture_window_patches,
    _hydrated_event_debug,
    _is_event_screenshot,
    _left_click,
    _mock_screenshot,
    _press_hardware,
)


def test_left_drag_records_single_drag_event(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(200, 200, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "drag"
    assert raw["cursor_xy"] == [100, 100]
    assert raw["end_xy"] == [200, 200]
    assert raw["button"] == "left"
    assert raw["end_screenshot_path"].endswith("event_001_end.jpeg")


def test_drag_records_press_and_release_click_windows(tmp_path) -> None:
    from src.recorder.window_snapshot import ClickWindowInfo

    def _window_at(x: int, y: int) -> ClickWindowInfo:
        title = "start" if (x, y) == (100, 100) else "end"
        hwnd = 11 if title == "start" else 22
        left = 40 if title == "start" else 1920
        return ClickWindowInfo(
            hwnd=hwnd,
            title=title,
            process_name="explorer.exe",
            left=left,
            top=10,
            width=800,
            height=600,
            is_maximized=False,
        )

    session = RecordingSession(runs_root=tmp_path)
    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.resolve_click_window",
        side_effect=_window_at,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(200, 200, Button.left, False)
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "drag"
    assert raw["click_window"]["title"] == "start"
    assert raw["click_window"]["rect"] == [40, 10, 800, 600]
    assert raw["end_click_window"]["title"] == "end"
    assert raw["end_click_window"]["rect"] == [1920, 10, 800, 600]


def test_small_move_still_records_click(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(400, 400, Button.left, True)
            session._on_mouse_move(402, 401)
            session._on_mouse_click(403, 402, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw["cursor_xy"] == [400, 400]


def test_drag_returning_near_start_records_click(tmp_path) -> None:
    """Interim movement arms drag, but release near press → click."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(2698, 278, Button.left, True)
            session._on_mouse_move(2720, 300)  # beyond threshold → arms drag
            session._on_mouse_click(2697, 278, Button.left, False)  # release ~1px away
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw["cursor_xy"] == [2698, 278]
    assert raw.get("end_xy") is None


def test_left_up_inside_ignore_rect_still_releases_tracked_press(tmp_path) -> None:
    """Down outside ignore + up inside must not leave a sticky press → false drag."""
    session = RecordingSession(runs_root=tmp_path)
    ignore = (500, 500, 200, 200)  # covers (550, 550)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start(ignore_rect=ignore)
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            # Release lands inside ignore rect — must still clear the press.
            session._on_mouse_click(550, 550, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            # Far move after release must not become a drag.
            session._on_mouse_move(100, 400)
            _left_click(session, 100, 400)
        finally:
            session.stop()

    assert session.event_count() == 2
    first = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    second = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert first["kind"] == "click"
    assert first["cursor_xy"] == [100, 100]
    assert second["kind"] == "click"
    assert second["cursor_xy"] == [100, 400]


def test_os_reconcile_missed_left_up_emits_click_not_drag(tmp_path) -> None:
    """If OS says left is up while we track a press, synthesize up at press point."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._os_mouse_button_down",
        return_value=False,
    ), patch_package(
        "src.recorder.capture._STICKY_PRESS_OS_TRUST_AFTER_S",
        0.0,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(61, 107, Button.left, True)
            # Missed up: move far with OS reporting button up → click at press.
            session._on_mouse_move(82, 374)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            # Real second click on the flyout pick.
            _left_click(session, 82, 374)
        finally:
            session.stop()

    assert session.event_count() == 2
    first = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    second = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert first["kind"] == "click"
    assert first["cursor_xy"] == [61, 107]
    assert first.get("end_xy") is None
    assert second["kind"] == "click"
    assert second["cursor_xy"] == [82, 374]


def test_os_reconcile_missed_left_up_never_becomes_hold(tmp_path) -> None:
    """Synthesized ups measure sticky duration, not a real hold — always click."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._os_mouse_button_down",
        return_value=False,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_move(120, 241)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw.get("duration_seconds") is None


def test_key_reconciles_sticky_left_press_as_click_before_text(tmp_path) -> None:
    """Missed up + typing: OS-up reconcile on first key emits click, then text."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._os_mouse_button_down",
        return_value=False,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            # No mouse-up delivered; first key recovers the sticky press.
            session._on_key_press(KeyCode.from_char("n"))
            session._on_key_press(KeyCode.from_char("b"))
            session._on_key_press(KeyCode.from_char("a"))
        finally:
            session.stop()

    assert session.event_count() == 2
    gesture = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    text = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert gesture["kind"] == "click"
    assert gesture["index"] == 1
    assert text["kind"] == "text_input"
    assert text["index"] == 2
    assert text["text"] == "nba"


def test_os_reconcile_keeps_real_drag_when_button_still_down(tmp_path) -> None:
    """OS still down + far move + far release → drag (unchanged)."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._os_mouse_button_down",
        return_value=True,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(200, 200, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "drag"
    assert raw["cursor_xy"] == [100, 100]
    assert raw["end_xy"] == [200, 200]


def test_keyboard_events_not_filtered_by_ignore_rect(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    hub_rect = (0, 0, 2000, 1200)

    with _default_capture_window_patches(), patch("pyautogui.position", return_value=type("P", (), {"x": 100, "y": 100})()), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start(ignore_rect=hub_rect)
        try:
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("a"))
        finally:
            session.stop()

    assert session.event_count() == 1
    assert (run_dir / "events" / "event_001.json").is_file()


def test_event_timestamp_is_captured_before_worker_persistence(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    captured_items = []

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        session.start()
        try:
            with patch.object(session, "_enqueue", side_effect=captured_items.append), patch_package(
                "src.recorder.capture.utc_now_iso",
                return_value="2026-07-30T03:00:03.125000+00:00",
            ):
                from pynput.mouse import Button

                session._on_mouse_click(900, 700, Button.right, True)
                session._on_mouse_click(900, 700, Button.right, False)
        finally:
            session.stop()

    clicks = [item for item in captured_items if getattr(item, "kind", None) == "right_click"]
    assert len(clicks) == 1
    assert clicks[0].timestamp_utc == "2026-07-30T03:00:03.125000+00:00"
    assert clicks[0].kind == "right_click"


def test_typing_burst_coalesced_into_one_event(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    before_dests: list[str] = []
    immediate_captures: list[tuple[int, tuple[int, int]]] = []

    def track_point(x: int, y: int, dest):
        before_dests.append(Path(dest).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake")
        return str(dest), 1, (0, 0)

    def track_immediate(run_dir, index, cursor_xy, dest=None):
        immediate_captures.append((index, cursor_xy))
        path = dest if dest is not None else run_dir / "screenshots" / f"event_{index:03d}.jpeg"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"fake")
        return str(path), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=track_point,
    ), patch.object(
        RecordingSession,
        "_capture_immediate_screenshot",
        side_effect=track_immediate,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode
            from src.recorder.capture import _RawBeforeShot

            # Seed typing-monitor settle so stop can encode OCR end without a live grab.
            session._install_raw_before_shot(
                _RawBeforeShot(
                    frame_id=1,
                    rgb=bytes([10, 20, 30] * 4),
                    size=(2, 2),
                    monitor_index=1,
                    monitor_offset=(0, 0),
                )
            )
            for ch in "chrome":
                session._on_key_press(KeyCode.from_char(ch))
            session.wait_for_deferred_work()
            event_dests = [name for name in before_dests if _is_event_screenshot(name)]
            assert event_dests[0] == "event_001.jpeg"
            assert immediate_captures == []
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    assert immediate_captures == []
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "chrome"
    assert raw["screenshot_path"].endswith("event_001.jpeg")
    assert raw["end_screenshot_path"].endswith("event_001_end.jpeg")
    assert (run_dir / "screenshots" / "event_001_end.jpeg").is_file()


def test_numpad_vk_keys_recorded_as_text_input(tmp_path) -> None:
    """Num Lock digits often arrive as vk-only KeyCodes with char=None."""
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
            from pynput.keyboard import KeyCode

            # VK_NUMPAD1..3 and VK_DECIMAL
            for vk in (97, 98, 99, 110):
                session._on_key_press(KeyCode.from_vk(vk))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "123."


def test_numpad_arrow_scans_record_digits_when_numlock_on(tmp_path) -> None:
    """Numpad 2/4/6/8 share scan codes with the arrows. The extended bit tells them apart."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._numlock_on",
        return_value=True,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(KeyCode.from_char("1"))
            # vk is the arrow twin; scan is the non-extended numpad key.
            for vk, scan, key in (
                (40, 80, Key.down),
                (37, 75, Key.left),
                (39, 77, Key.right),
                (38, 72, Key.up),
            ):
                _press_hardware(session, key, vk=vk, scan=scan)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "12468"


def test_numpad_scan_stays_arrow_when_numlock_off(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._numlock_on",
        return_value=False,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key

            _press_hardware(session, Key.down, vk=40, scan=80)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "key_press"
    assert raw["key"] == "down"


def test_extended_arrow_scan_stays_arrow_when_numlock_on(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._numlock_on",
        return_value=True,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key

            _press_hardware(session, Key.down, vk=40, scan=80, flags=0x01)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "key_press"
    assert raw["key"] == "down"


def test_vk_packet_scan_is_not_a_numpad_digit(tmp_path) -> None:
    """VK_PACKET stores a UTF-16 character in scanCode. 80 is 'P', not numpad 2."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._numlock_on",
        return_value=True,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            _press_hardware(session, KeyCode.from_char("P"), vk=0xE7, scan=80)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "P"


def test_key_up_does_not_consume_following_numpad_press(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._numlock_on",
        return_value=True,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key

            session._on_win32_key_filter(0x0101, _HookKey(40, 80, 0))
            session._on_key_press(Key.down)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "key_press"
    assert raw["key"] == "down"


def test_alt_numpad_hotkey_uses_digit_token(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._numlock_on",
        return_value=True,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key

            session._on_key_press(Key.alt_l)
            _press_hardware(session, Key.down, vk=40, scan=80, message=0x0104)
            session._on_key_release(Key.alt_l)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hotkey"
    assert raw["keys"] == ["alt", "2"]


def test_ctrl_letter_hotkey_uses_letter_not_control_char(tmp_path) -> None:
    """Windows pynput reports Ctrl+A as char='\\x01'; store 'a' instead."""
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

            session._on_key_press(Key.ctrl_l)
            # Real Windows listener shape: vk=A with control-char payload.
            session._on_key_press(KeyCode(vk=65, char="\x01"))
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hotkey"
    assert raw["keys"] == ["ctrl", "a"]


def test_ctrl_c_hotkey_from_control_char_only(tmp_path) -> None:
    """Even without vk, ASCII control chars map back to the letter."""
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

            session._on_key_press(Key.ctrl_l)
            session._on_key_press(KeyCode.from_char("\x03"))
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hotkey"
    assert raw["keys"] == ["ctrl", "c"]


def test_shift_letter_records_as_text_input(tmp_path) -> None:
    """Shift+letter is uppercase typing, not a Shift+A hotkey."""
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

            session._on_key_press(Key.shift_l)
            session._on_key_press(KeyCode(vk=65, char="A"))
            session._on_key_press(KeyCode(vk=66, char="B"))
            session._on_key_release(Key.shift_l)
            session._on_key_press(KeyCode.from_char("c"))
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "ABc"


def test_shift_symbol_records_as_text_input(tmp_path) -> None:
    """Shift+1 → '!' should coalesce into text_input."""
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

            session._on_key_press(Key.shift)
            session._on_key_press(KeyCode(vk=49, char="!"))
            session._on_key_release(Key.shift)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "!"


def test_shift_tab_still_hotkey(tmp_path) -> None:
    """Shift+Tab is a chord, not typing."""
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

            session._on_key_press(Key.shift_r)
            session._on_key_press(Key.tab)
            session._on_key_release(Key.shift_r)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hotkey"
    assert raw["keys"] == ["shift", "tab"]


def test_ctrl_shift_letter_still_hotkey(tmp_path) -> None:
    """Ctrl+Shift+S remains a hotkey even though Shift is held."""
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

            session._on_key_press(Key.ctrl_l)
            session._on_key_press(Key.shift_l)
            session._on_key_press(KeyCode(vk=83, char="S"))
            session._on_key_release(Key.shift_l)
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hotkey"
    assert raw["keys"] == ["ctrl", "shift", "S"]


def test_ctrl_shift_r_recording_toggle_is_not_recorded(tmp_path) -> None:
    """Ctrl+Shift+R is the global recording toggle and must not become a step."""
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

            session._on_key_press(Key.ctrl_l)
            session._on_key_press(Key.shift_l)
            session._on_key_press(KeyCode.from_char("r"))
            session._on_key_release(Key.shift_l)
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 0
    assert not (run_dir / "events" / "event_001.json").is_file()


def test_mouse_click_inside_any_ignore_rect_is_skipped(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    rects = [(0, 0, 100, 100), (800, 800, 100, 100)]

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start(ignore_rect_provider=lambda: rects)
        try:
            from pynput.mouse import Button

            session._on_mouse_click(50, 50, Button.left, True)
            time.sleep(0.5)
            session._on_mouse_click(850, 850, Button.left, True)
            time.sleep(0.5)
            _left_click(session, 400, 400)
        finally:
            session.stop()

    assert session.event_count() == 1
    assert (run_dir / "events" / "event_001.json").is_file()


def test_ctrl_v_with_text_records_as_text_input(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_clipboard_text",
        return_value="hello world",
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(Key.ctrl_l)
            session._on_key_press(KeyCode(vk=86, char="\x16"))
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "hello world"


def test_ctrl_v_reads_clipboard_off_the_hook_thread(tmp_path) -> None:
    """pyperclip.paste must not run on the thread that handles the key."""
    import threading

    session = RecordingSession(runs_root=tmp_path)
    hook_thread_id = threading.get_ident()
    paste_on_hook = {"count": 0}
    release = threading.Event()

    def _blocked_paste() -> str:
        if threading.get_ident() == hook_thread_id:
            paste_on_hook["count"] += 1
        release.wait(2.0)
        return "X"

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_clipboard_text",
        side_effect=_blocked_paste,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            started = time.monotonic()
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(Key.ctrl_l)
            session._on_key_press(KeyCode(vk=86, char="\x16"))
            session._on_key_release(Key.ctrl_l)
            session._on_key_press(KeyCode.from_char("b"))
            elapsed = time.monotonic() - started
            assert paste_on_hook["count"] == 0
            assert elapsed < 0.5
            release.set()
        finally:
            release.set()
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "aXb"


def test_ctrl_v_empty_clipboard_stays_hotkey(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_clipboard_text",
        return_value="",
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(Key.ctrl_l)
            session._on_key_press(KeyCode(vk=86, char="\x16"))
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hotkey"
    assert raw["keys"] == ["ctrl", "v"]


def test_ctrl_v_clipboard_read_failure_stays_hotkey(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch(
        "pyperclip.paste",
        side_effect=RuntimeError("clipboard locked"),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(Key.ctrl_l)
            session._on_key_press(KeyCode(vk=86, char="\x16"))
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hotkey"
    assert raw["keys"] == ["ctrl", "v"]


def test_ctrl_shift_v_with_text_records_as_text_input(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_clipboard_text",
        return_value="plain text",
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(Key.ctrl_l)
            session._on_key_press(Key.shift_l)
            session._on_key_press(KeyCode(vk=86, char="V"))
            session._on_key_release(Key.shift_l)
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "plain text"


def test_paste_coalesces_with_prior_typing(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_clipboard_text",
        return_value=" world",
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(KeyCode.from_char("h"))
            session._on_key_press(KeyCode.from_char("i"))
            session._on_key_press(Key.ctrl_l)
            session._on_key_press(KeyCode(vk=86, char="\x16"))
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "hi world"


def test_slow_typing_stays_one_event_until_other_operation(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch("pyautogui.position", return_value=type("P", (), {"x": 100, "y": 100})()), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("c"))
            time.sleep(0.7)
            session._on_key_press(KeyCode.from_char("h"))
            time.sleep(0.7)
            session._on_key_press(KeyCode.from_char("r"))
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["text"] == "chr"


def test_functional_key_flushes_text_then_records_key(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch("pyautogui.position", return_value=type("P", (), {"x": 100, "y": 100})()), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            for ch in "go":
                session._on_key_press(KeyCode.from_char(ch))
            session._on_key_press(Key.enter)
        finally:
            session.stop()

    assert session.event_count() == 2
    text_event = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    enter_event = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_event["kind"] == "text_input"
    assert text_event["text"] == "go"
    assert enter_event["kind"] == "key_press"
    assert enter_event["key"] == "enter"


def test_keyboard_hook_defers_screenshot_and_uia_off_thread(tmp_path) -> None:
    """Enter must not run mss/UIA on the hook callback thread (hook timeout risk)."""
    import threading

    session = RecordingSession(runs_root=tmp_path)
    press_thread_id = threading.get_ident()
    sync_hook_work = {"count": 0}

    def _track_shot(*_args, **_kwargs):
        if threading.get_ident() == press_thread_id:
            sync_hook_work["count"] += 1
        return _mock_screenshot(*_args, **_kwargs)

    def _track_focus(**_kwargs):
        if threading.get_ident() == press_thread_id:
            sync_hook_work["count"] += 1
        return TypingFocus(point=(100, 100), rect=None)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track_shot,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        side_effect=_track_focus,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            for ch in "ab":
                session._on_key_press(KeyCode.from_char(ch))
            session._on_key_press(Key.enter)

            assert sync_hook_work["count"] == 0
            session.wait_for_deferred_work()
        finally:
            session.stop()

    assert session.event_count() == 2
    text_event = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    enter_event = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_event["text"] == "ab"
    assert enter_event["key"] == "enter"


def test_mouse_hook_defers_screenshot_off_thread(tmp_path) -> None:
    """Left click must not run mss or EnumWindows on the hook callback thread."""
    import threading

    session = RecordingSession(runs_root=tmp_path)
    click_thread_id = threading.get_ident()
    sync_shot_on_hook = {"count": 0}
    sync_windows_on_hook = {"count": 0}

    def _track_shot(*_args, **_kwargs):
        if threading.get_ident() == click_thread_id:
            sync_shot_on_hook["count"] += 1
        return _mock_screenshot(*_args, **_kwargs)

    def _track_windows():
        if threading.get_ident() == click_thread_id:
            sync_windows_on_hook["count"] += 1
        return []

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track_shot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_track_windows,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            windows_before_click = sync_windows_on_hook["count"]
            session._on_mouse_click(120, 240, Button.left, True)
            session._on_mouse_click(120, 240, Button.left, False)
            assert sync_shot_on_hook["count"] == 0
            assert sync_windows_on_hook["count"] == windows_before_click
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw["cursor_xy"] == [120, 240]


def test_backspace_edits_pending_text_input(tmp_path) -> None:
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
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "a"


def test_key_presses_are_logged_to_record_log(tmp_path) -> None:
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

            session._on_key_press(KeyCode.from_char("o"))
            session._on_key_press(KeyCode.from_char("f"))
            session._on_key_press(Key.backspace)
            session._on_key_press(KeyCode.from_char("f"))
        finally:
            session.stop()

    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "action=type" in log_text
    assert "typed='o'" in log_text
    assert "pending_text='of'" in log_text
    assert "ime=en" in log_text
    backspace_lines = [
        line for line in log_text.splitlines() if "action=edit_backspace" in line
    ]
    assert backspace_lines
    assert "pending_text='o'" in backspace_lines[0]


def test_ime_zh_to_en_wipes_pending_text(tmp_path) -> None:
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0804, chinese_mode=True, conversion=1, opened=True)
    en = ImeInputState(lang_id=0x0804, chinese_mode=False, conversion=0, opened=True)
    calls = {"n": 0}

    def fake_ime() -> ImeInputState:
        calls["n"] += 1
        # First three Latin keys while composing in 中; then switch to 英.
        return zh if calls["n"] <= 3 else en

    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        side_effect=fake_ime,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("o"))
            session._on_key_press(KeyCode.from_char("f"))
            session._on_key_press(KeyCode.from_char("f"))
            # 中→英: wipe composition Latin keys, then type English "office".
            for ch in "office":
                session._on_key_press(KeyCode.from_char(ch))
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "office"
    assert raw.get("ime") == {"chinese": False, "lang_id": 0x0804}
    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "action=ime_zh_to_en_wipe" in log_text
    assert "wiped='off'" in log_text
    assert "kept=''" in log_text


def test_ime_zh_to_en_keeps_digits_wipes_latin_composition(tmp_path) -> None:
    """Digits committed under 中 survive the wipe; Latin composition does not."""
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0404, chinese_mode=True, conversion=1, opened=True)
    en = ImeInputState(lang_id=0x0404, chinese_mode=False, conversion=0, opened=True)
    calls = {"n": 0}

    def fake_ime() -> ImeInputState:
        calls["n"] += 1
        # 1,2,3,j while composing in 中; then switch to 英 for "joseph".
        return zh if calls["n"] <= 4 else en

    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        side_effect=fake_ime,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            for ch in "123j":
                session._on_key_press(KeyCode.from_char(ch))
            for ch in "joseph":
                session._on_key_press(KeyCode.from_char(ch))
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "123joseph"
    assert raw.get("ime") == {"chinese": False, "lang_id": 0x0404}
    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "action=ime_zh_to_en_wipe" in log_text
    assert "wiped='j'" in log_text
    assert "kept='123'" in log_text


def test_ime_zh_to_en_keeps_shift_typed_letters(tmp_path) -> None:
    """Shift+J is a committed literal capital; only unshifted composition is wiped."""
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0404, chinese_mode=True, conversion=1, opened=True)
    en = ImeInputState(lang_id=0x0404, chinese_mode=False, conversion=0, opened=True)
    calls = {"n": 0}

    def fake_ime() -> ImeInputState:
        calls["n"] += 1
        # Calls: shift down(1), J(2), shift up(3), o(4), shift down(5) stay in 中;
        # the final shift up (6) toggles to 英 for "oseph".
        return zh if calls["n"] <= 5 else en

    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        side_effect=fake_ime,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(Key.shift)
            session._on_key_press(KeyCode.from_char("J"))
            session._on_key_release(Key.shift)
            session._on_key_press(KeyCode.from_char("o"))
            session._on_key_press(Key.shift)
            session._on_key_release(Key.shift)
            for ch in "oseph":
                session._on_key_press(KeyCode.from_char(ch))
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "Joseph"
    assert raw.get("ime") == {"chinese": False, "lang_id": 0x0404}
    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "action=ime_zh_to_en_wipe" in log_text
    assert "wiped='o'" in log_text
    assert "kept='J'" in log_text


def test_chinese_ime_enter_flushes_text_without_key_step(tmp_path) -> None:
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0804, chinese_mode=True, conversion=1, opened=True)

    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        return_value=zh,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        return_value={"focused": {"name": "搜尋", "value": "你好"}},
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            for ch in "nihao":
                session._on_key_press(KeyCode.from_char(ch))
            session._on_key_press(Key.enter)
            time.sleep(_IME_COMMIT_SETTLE_S + 0.15)
            session.wait_for_deferred_work()
            session._join_window_step_threads()
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "nihao"
    assert raw.get("ime") == {"chinese": True, "lang_id": 0x0804}
    assert not (run_dir / "events" / "event_002.json").is_file()
    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "action=ime_commit_enter" in log_text
    assert "ime=zh" in log_text


def test_chinese_ime_enter_after_digits_records_key_press(tmp_path) -> None:
    """Digits under zh are not composition; Enter must remain a key_press step."""
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0404, chinese_mode=True, conversion=1, opened=True)
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        return_value=zh,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            for ch in "1234567":
                session._on_key_press(KeyCode.from_char(ch))
            session._on_key_press(Key.enter)
            session.wait_for_deferred_work()
            session._join_window_step_threads()
        finally:
            session.stop()

    assert session.event_count() == 2
    text_raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    enter_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert text_raw["text"] == "1234567"
    assert text_raw.get("ime") == {"chinese": True, "lang_id": 0x0404}
    assert enter_raw["kind"] == "key_press"
    assert enter_raw["key"] == "enter"
    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "action=key_press" in log_text
    assert "token='enter'" in log_text
    assert "action=ime_commit_enter" not in log_text


def test_chinese_ime_bare_enter_records_key_press(tmp_path) -> None:
    """Empty pending under zh is not composition; bare Enter is a real key step."""
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0404, chinese_mode=True, conversion=1, opened=True)
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        return_value=zh,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key

            session._on_key_press(Key.enter)
            session.wait_for_deferred_work()
            session._join_window_step_threads()
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "key_press"
    assert raw["key"] == "enter"
    log_text = (run_dir / "record.log").read_text(encoding="utf-8")
    assert "action=key_press" in log_text
    assert "action=ime_commit_enter" not in log_text


def test_english_ime_persists_chinese_false_on_text_input(tmp_path) -> None:
    from src.recorder.ime_state import ImeInputState

    en = ImeInputState(lang_id=0x0409, chinese_mode=False, conversion=None, opened=None)
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        return_value=en,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            for ch in "123456":
                session._on_key_press(KeyCode.from_char(ch))
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "text_input"
    assert raw["text"] == "123456"
    assert raw.get("ime") == {"chinese": False, "lang_id": 0x0409}


def test_chinese_ime_enter_live_samples_signals_after_not_settle_cache(
    tmp_path,
) -> None:
    """Delayed IME Enter seals a timely live sample, not mid-composition cache."""
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0804, chinese_mode=True, conversion=1, opened=True)
    composition = {"focused": {"name": "搜尋方塊", "value": "金ㄊㄧㄢ"}}
    committed = {"focused": {"name": "搜尋方塊", "value": "今天"}}

    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        return_value=zh,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        return_value=committed,
    ) as live_signals:
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            with session._lock:
                session._last_settle_signals = dict(composition)
            for ch in "rupwu0":
                session._on_key_press(KeyCode.from_char(ch))
            # Let begin_text_input copy the composition settle cache into meta.
            time.sleep(0.05)
            session._on_key_press(Key.enter)
            time.sleep(_IME_COMMIT_SETTLE_S + 0.15)
            session.wait_for_deferred_work()
            session._join_window_step_threads()
        finally:
            session.stop()

    live_signals.assert_called()
    raw, debug = _hydrated_event_debug(run_dir, 1)
    assert raw["kind"] == "text_input"
    assert isinstance(raw["window_snapshot_debug"]["signals_after"], str)
    assert debug["signals_before"]["focused"]["value"] == "金ㄊㄧㄢ"
    assert debug["signals_after"]["focused"]["value"] == "今天"


def test_chinese_ime_enter_click_cancels_delay_and_seals_click_before(
    tmp_path,
) -> None:
    """A following click flushes typing with the click before-cache, not a late sample."""
    from src.recorder.ime_state import ImeInputState

    zh = ImeInputState(lang_id=0x0804, chinese_mode=True, conversion=1, opened=True)
    click_before = {
        "foreground": {"title": "Excel", "class_name": "XLMAIN", "process_name": "EXCEL.EXE"},
        "focused": {"name": "資料編輯列", "value": "123456"},
    }
    late_save_as = {
        "foreground": {"title": "另存新檔", "class_name": "#32770", "process_name": "EXCEL.EXE"},
        "focused": {"name": "檔案名稱:", "value": "活頁簿1.xlsx"},
    }

    session = RecordingSession(runs_root=tmp_path)

    def _signals(*_args, kind=None, **_kwargs) -> dict:
        # Type-burst begin refreshes focused live; keep the edit-bar sample so
        # this test still checks click-seal vs late Save-As after-read.
        if kind == "text_input":
            return dict(click_before)
        return dict(late_save_as)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        return_value=zh,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_signals,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode
            from pynput.mouse import Button

            # Seed settle so begin_text / click press both have a before-cache.
            with session._lock:
                session._last_settle_signals = dict(click_before)
                session._last_settle_windows = ()
            for ch in "123456":
                session._on_key_press(KeyCode.from_char(ch))
            session._on_key_press(Key.enter)
            # Before the IME commit timer fires, a click supplies the after-seal.
            with session._lock:
                session._last_settle_signals = dict(click_before)
                session._last_settle_windows = ()
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session.wait_for_deferred_work()
            session._join_window_step_threads()
        finally:
            session.stop()

    raw, debug = _hydrated_event_debug(run_dir, 1)
    assert raw["kind"] == "text_input"
    assert raw["text"] == "123456"
    assert debug["signals_after"]["focused"]["value"] == "123456"
    assert debug["signals_after"]["foreground"]["title"] == "Excel"
