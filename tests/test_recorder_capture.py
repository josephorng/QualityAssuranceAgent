from __future__ import annotations

import ctypes
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from src.recorder.capture import (
    RecordingSession,
    _DOUBLE_CLICK_INTERVAL_S,
    _HOLD_THRESHOLD_S,
    _IME_COMMIT_SETTLE_S,
    _LL_HOOKPROC,
    _WH_MOUSE_LL,
    _apply_next_before_to_debug,
    _finalize_drag_end_screenshot,
    _merge_combo_into_signals,
    _probe_low_level_hook,
)
from src.recorder.focus_point import TypingFocus
from src.recorder.models import hydrate_window_snapshot_debug
from src.recorder.window_snapshot import ClickWindowInfo, WindowInfo, window_verify_from_debug
from package_patch import patch_package_global
from package_patch import patch_package


def _hydrated_event_debug(run_dir: Path, event_index: int) -> tuple[dict, dict]:
    """Load event JSON and reattach peeled ``signals_*`` sidecars for assertions."""
    path = run_dir / "events" / f"event_{event_index:03d}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    debug = hydrate_window_snapshot_debug(
        run_dir,
        int(raw["index"]),
        raw.get("window_snapshot_debug"),
    )
    return raw, debug if isinstance(debug, dict) else {}


@contextmanager
def _default_capture_window_patches():
    class DummyListener:
        running = True

        def __init__(self, **_kwargs) -> None:
            pass

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def is_alive(self) -> bool:
            return True

        def join(self, timeout: float | None = None) -> None:
            return None

    def _fake_resolve_typing_focus(
        *,
        last_click_xy=None,
        mouse_xy=None,
        **_kwargs,
    ):
        from src.recorder.focus_point import TypingFocus

        return TypingFocus(point=last_click_xy or mouse_xy, rect=None)

    from src.recorder.ime_state import ImeInputState

    # Keep capture tests independent of the host IME 中/英 mode.
    _ime_en = ImeInputState(
        lang_id=0x0409, chinese_mode=False, conversion=0, opened=False
    )

    with patch("pynput.mouse.Listener", DummyListener), patch(
        "pynput.keyboard.Listener",
        DummyListener,
    ), patch_package(
        # Avoid host AV/policy hook probes failing unit tests.
        "src.recorder.capture._probe_input_hooks",
        return_value=[],
    ), patch_package("src.recorder.capture.snapshot_top_level_windows", return_value=[]), patch_package(
        "src.recorder.capture.settle_delay_for_click",
        return_value=0.0,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        side_effect=_fake_resolve_typing_focus,
    ), patch_package(
        # Debug focus sampling is separate from typing focus; keep it off by default.
        "src.recorder.capture.sample_focused_element",
        return_value=None,
    ), patch_package(
        "src.recorder.capture.sample_debug_focus_rect",
        return_value=None,
    ), patch_package(
        "src.recorder.capture.capture_slow_signals",
        return_value={},
    ), patch_package(
        "src.recorder.capture.capture_fast_signals",
        return_value={},
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        return_value={},
    ), patch(
        "src.recorder.verify_signals.capture_signals.read_uia_for_kind",
        return_value={},
    ), patch_package(
        # Simulated clicks do not hold the real OS button; keep presses sticky
        # unless a test explicitly patches a missed-up (False).
        "src.recorder.capture._os_mouse_button_down",
        return_value=True,
    ), patch_package(
        "src.recorder.capture.read_ime_input_state",
        return_value=_ime_en,
    ):
        yield


def _is_event_screenshot(name: str) -> bool:
    return not (
        name.startswith("_pre_click_")
        or name.startswith("_settle_")
        or name.startswith("_last_settle")
        or name.startswith("_before_shot")
    )


def _mock_screenshot(*_args, **_kwargs) -> tuple[str, int, tuple[int, int]]:
    dest = _args[2]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"fake")
    return str(dest), 1, (0, 0)


def _left_click(session: RecordingSession, x: int, y: int) -> None:
    from pynput.mouse import Button

    session._on_mouse_click(x, y, Button.left, True)
    session._on_mouse_click(x, y, Button.left, False)
    time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)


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


class _HookKey:
    def __init__(self, vk: int, scan: int, flags: int = 0) -> None:
        self.vkCode = vk
        self.scanCode = scan
        self.flags = flags


def _press_hardware(
    session: RecordingSession,
    key: object,
    *,
    vk: int,
    scan: int,
    flags: int = 0,
    message: int = 0x0100,
) -> None:
    session._on_win32_key_filter(message, _HookKey(vk, scan, flags))
    session._on_key_press(key)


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


def _login_and_logo_windows() -> tuple[WindowInfo, WindowInfo]:
    login = WindowInfo(
        hwnd=2098012,
        title="登入系統",
        pid=3504,
        left=800,
        top=300,
        width=300,
        height=200,
        is_minimized=False,
        is_maximized=False,
        class_name="WindowsForms10.Window.8.app.0.141b42a_r8_ad1",
        process_name="WM7Ldr.exe",
    )
    logo = WindowInfo(
        hwnd=2163548,
        title="wmcLogo",
        pid=3504,
        left=700,
        top=200,
        width=512,
        height=386,
        is_minimized=False,
        is_maximized=False,
        class_name="WindowsForms10.Window.8.app.0.141b42a_r8_ad1",
        process_name="WM7Ldr.exe",
    )
    return login, logo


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


def _run_slow_refresh(session: RecordingSession, slow: dict, monkeypatch) -> dict:
    run_dir = Path("unused")
    with session._lock:
        session._run_dir = run_dir
        session._slow_signal_mono = -1e9
        session._last_pointer_cursor_xy = (3821, 719)
    monkeypatch.setattr(
        "src.recorder.uia_thread.uia_call",
        lambda *_a, **_k: dict(slow),
    )
    session._refresh_slow_verify_signals()
    with session._lock:
        return dict(session._last_settle_signals or {})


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


def test_press_with_failed_efp_latches_completed_read_over_stale_bar(
    tmp_path, monkeypatch
) -> None:
    """Empty press EFP: use the bar read just before the press, not the settle cache."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    now_wall = _time.time()
    verify_signals._scroll_obs.append(
        (now_wall - 0.5, (530, 415), {"horizontal": 1310.0}, "value_pattern", None)
    )
    calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: calls.append(1) or {},
    )
    with session._lock:
        session._left_press_seq = 2
        session._left_press_signals[2] = {
            "foreground": {"title": "App"},
            "scroll": {"vertical": 3.0},
            "scroll_source": "value_pattern",
        }
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(523, 417),
            press_seq=2,
            action_monotonic=_time.monotonic(),
        ),
        {"element_from_point_s": 0.0},
    )
    held = session._left_press_signals[2]
    assert held["scroll"] == {"horizontal": 1310.0}
    assert held["foreground"]["title"] == "App"
    assert out is not None and out["scroll"] == {"horizontal": 1310.0}
    assert calls == []
    verify_signals._scroll_obs.clear()


def test_press_on_thumb_prefers_newer_read_over_same_axis_settle_value(
    tmp_path, monkeypatch
) -> None:
    """Settle cache kept the bar's value from before the previous drag."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    verify_signals._scroll_obs.append(
        (_time.time() - 0.5, (1248, 414), {"horizontal": 1933.0}, "value_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {
            "scroll": {"horizontal": 797.0},
            "scroll_source": "value_pattern",
        }
    session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1268, 414),
            press_seq=3,
            action_monotonic=_time.monotonic(),
        ),
        efp,
    )
    assert session._left_press_signals[3]["scroll"] == {"horizontal": 1933.0}
    verify_signals._scroll_obs.clear()


def test_press_latch_replaces_stale_idle_efp_scroll_with_newer_read(
    tmp_path, monkeypatch
) -> None:
    """Idle EFP read the bar before the previous drag moved it."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    verify_signals._scroll_obs.append(
        (_time.time() - 0.5, (1174, 414), {"horizontal": 1671.0}, "value_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "scroll": {"horizontal": 1378.0},
        "scroll_source": "value_pattern",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {"scroll": {"horizontal": 1378.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1175, 413),
            press_seq=3,
            action_monotonic=_time.monotonic(),
        ),
        efp,
    )
    assert out is not None and out["scroll"] == {"horizontal": 1671.0}
    assert session._left_press_signals[3]["scroll"] == {"horizontal": 1671.0}
    verify_signals._scroll_obs.clear()


def test_press_latch_ignores_read_completed_after_mouse_down(
    tmp_path, monkeypatch
) -> None:
    """A late UIA read may have sampled the thumb mid-drag; use the pre-press one."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    press_mono = _time.monotonic() - 2.0
    press_wall = _time.time() - 2.0
    verify_signals._scroll_obs.append(
        (press_wall - 1.0, (1160, 414), {"horizontal": 1787.0}, "value_pattern", None)
    )
    verify_signals._scroll_obs.append(
        (press_wall + 0.1, (1166, 414), {"horizontal": 2181.0}, "value_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {"scroll": {"horizontal": 1095.0}}
    session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1166, 414),
            press_seq=3,
            action_monotonic=press_mono,
        ),
        efp,
    )
    assert session._left_press_signals[3]["scroll"] == {"horizontal": 1787.0}
    verify_signals._scroll_obs.clear()


def test_press_with_failed_efp_adopts_scrollbar_target_from_completed_read(
    tmp_path, monkeypatch
) -> None:
    """A read near the press found the thumb; the step stays a scrollbar drag."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob
    from src.recorder.uia_probe import (
        efp_payload_is_scrollbar_part,
        efp_scrollbar_parent_bbox_xywh,
    )

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    target = {
        "name": "Position",
        "control_type": "thumb",
        "bbox": [850, 404, 60, 17],
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    verify_signals.note_scroll_observation(
        (860, 411), {"horizontal": 1053.0}, "value_pattern", target
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    with session._lock:
        session._left_press_seq = 5
        session._left_press_signals[5] = {"scroll": {"horizontal": 2002.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(857, 411),
            press_seq=5,
            # Windows time.time() ticks ~15 ms; keep the press clearly later.
            action_monotonic=_time.monotonic() + 0.5,
        ),
        {"element_from_point_s": 0.0},
    )
    assert out is not None
    assert out["scroll"] == {"horizontal": 1053.0}
    assert out["control_type"] == "thumb" and out["name"] == "Position"
    assert out["bbox"] == [850, 404, 60, 17]
    assert efp_payload_is_scrollbar_part(out)
    assert efp_scrollbar_parent_bbox_xywh(out) == (406, 404, 1330, 17)
    verify_signals._scroll_obs.clear()


def test_press_on_groove_with_failed_efp_gets_bar_bbox_to_open_uia_hub(
    tmp_path, monkeypatch
) -> None:
    """Press off the thumb: the read's target has no bbox at the press."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob
    from src.recorder.uia_probe import efp_payload_opens_uia_hub

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    target = {
        "name": "Page left",
        "control_type": "button",
        "bbox": [406, 404, 300, 17],
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    verify_signals.note_scroll_observation(
        (1101, 411), {"horizontal": 1426.0}, "value_pattern", target
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {"scroll": {"horizontal": 5.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1101, 410),
            press_seq=3,
            action_monotonic=_time.monotonic() + 0.5,
        ),
        {"element_from_point_s": 0.0},
    )
    assert out is not None
    assert out["bbox"] == [406, 404, 1330, 17]
    assert efp_payload_opens_uia_hub(out)
    verify_signals._scroll_obs.clear()


def test_press_with_failed_efp_keeps_settle_scroll_without_completed_read(
    tmp_path, monkeypatch
) -> None:
    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: {"scroll": {"horizontal": 1.0}},
    )
    with session._lock:
        session._left_press_seq = 2
        session._left_press_signals[2] = {"scroll": {"vertical": 3.0}}
    session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press", cursor_xy=(523, 417), press_seq=2
        ),
        None,
    )
    assert session._left_press_signals[2]["scroll"] == {"vertical": 3.0}


def test_press_scroll_latch_keeps_matching_axis(tmp_path, monkeypatch) -> None:
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    session = RecordingSession(runs_root=tmp_path)
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "scroll": {"vertical": 7.0},
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Vertical scrollbar",
                "bbox": [1736, 90, 17, 314],
            }
        ],
    }
    calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: calls.append(1) or {},
    )
    with session._lock:
        session._left_press_seq = 1
        session._left_press_signals[1] = {"scroll": {"vertical": 7.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press", cursor_xy=(1745, 172), press_seq=1
        ),
        efp,
    )
    assert out is efp
    assert calls == []
    assert session._left_press_signals[1]["scroll"] == {"vertical": 7.0}


def test_known_axes_from_efp_parent_ignores_stale_before() -> None:
    from src.recorder.capture import _known_scroll_axes_for_event
    from src.recorder.models import RecordedEvent

    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="drag",
        element_from_point={
            "name": "Page left",
            "control_type": "button",
            "parents": [
                {
                    "control_type": "scrollbar",
                    "name": "Horizontal scrollbar",
                    "bbox": [406, 404, 1330, 17],
                }
            ],
        },
    )
    assert set(_known_scroll_axes_for_event(event)) == {"horizontal"}


def test_seal_does_not_adopt_next_bar_when_reread_misses(monkeypatch, tmp_path) -> None:
    from src.recorder.models import RecordedEvent

    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(1746, 153),
        end_xy=(1746, 267),
        element_from_point={"scroll": {"vertical": 20.0}},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_kwargs: {},
    )
    session = RecordingSession(runs_root=tmp_path)
    session._events.append(event)
    session._after_owner_index = 1
    session._run_dir = tmp_path
    session._seal_open_after_cache(
        None,
        {
            "scroll": {"horizontal": 0.0},
            "scroll_source": "value_pattern",
            "foreground": {"title": "next"},
        },
    )
    assert session._window_step_threads
    session._window_step_threads[-1].join(2.0)
    with session._lock:
        seal = session._after_seals.get(1)
    assert seal is not None
    sealed = seal[1]
    assert sealed is not None
    assert "scroll" not in sealed
    assert "scroll_source" not in sealed
    assert sealed["foreground"]["title"] == "next"


def test_late_seal_does_not_overwrite_drag_after_with_next_settle_scroll(
    monkeypatch, tmp_path
) -> None:
    """Seal landed before the drag event existed; its scroll is the next bar's."""
    from src.recorder.capture import _apply_next_before_to_debug
    from src.recorder.models import RecordedEvent

    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    event = RecordedEvent(
        index=3,
        timestamp_utc="2026-12-02T05:00:00+00:00",
        kind="drag",
        cursor_xy=(1179, 412),
        end_xy=(870, 457),
    )
    session._events.append(event)
    session._after_seals[3] = (
        None,
        {"scroll": {"horizontal": 2002.0}, "scroll_source": "value_pattern"},
    )
    debug = {
        "signals_after": {
            "scroll": {"horizontal": 1053.0},
            "scroll_source": "value_pattern",
        }
    }
    with session._lock:
        seal = session._after_seals.pop(3)
    from src.recorder.capture import (
        _needs_scroll_reread,
        _replace_scroll_from_reread,
        _without_scroll_fields,
    )

    assert _needs_scroll_reread(event)
    seal = (
        seal[0],
        _replace_scroll_from_reread(
            _without_scroll_fields(seal[1]), event, allow_uia=False
        ),
    )
    _apply_next_before_to_debug(debug, seal[0], seal[1])
    assert debug["signals_after"]["scroll"] == {"horizontal": 1053.0}
    assert debug["signals_after"]["scroll_source"] == "value_pattern"


def test_merge_combo_into_signals_copies_value_and_name() -> None:
    merged = _merge_combo_into_signals(
        {"foreground": {"title": "App"}},
        {"combo_value": "音訊輸出與輸入", "combo_name": "Device"},
    )
    assert merged["combo_value"] == "音訊輸出與輸入"
    assert merged["combo_name"] == "Device"
    assert merged["foreground"]["title"] == "App"
    assert _merge_combo_into_signals({"a": 1}, {}) == {"a": 1}
    assert _merge_combo_into_signals(None, None) is None


def test_merge_combo_into_signals_strips_under_combolbox() -> None:
    """Next-before ComboLBox hover must not attach combo_value onto the seal."""
    host = {
        "point_window": {"class_name": "ComboLBox", "title": "", "process_name": "app"},
        "combo_value": "HoverPoison",
        "foreground": {"title": "App"},
    }
    merged = _merge_combo_into_signals(
        host,
        {"combo_value": "StillHover", "combo_name": "x"},
    )
    assert merged is not None
    assert "combo_value" not in merged
    assert "combo_name" not in merged
    assert merged["foreground"]["title"] == "App"


def test_apply_next_before_preserves_combo_when_seal_lacks_it() -> None:
    """Next-before settle seal must not wipe combo_value from a live click sample."""
    debug = {
        "signals_after": {
            "combo_value": "音訊輸出與輸入",
            "combo_name": "ist_DeviceClass",
            "point_window": {"class_name": "ComboLBox"},
            "foreground": {"title": "old"},
        }
    }
    _apply_next_before_to_debug(
        debug,
        None,
        {"foreground": {"title": "new"}},
    )
    assert debug["signals_after"]["combo_value"] == "音訊輸出與輸入"
    assert debug["signals_after"]["combo_name"] == "ist_DeviceClass"
    assert debug["signals_after"]["point_window"]["class_name"] == "ComboLBox"
    assert debug["signals_after"]["foreground"]["title"] == "new"


def test_stop_seals_last_drag_rereads_scroll_at_press_pin(tmp_path) -> None:
    """Last drag stop seal re-reads ScrollPercent at press xy, not release xy."""
    session = RecordingSession(runs_root=tmp_path)
    main = WindowInfo(
        hwnd=1,
        title="Folder",
        pid=10,
        left=0,
        top=0,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
        class_name="CabinetWClass",
        process_name="explorer.exe",
    )
    read_points: list[tuple[int, int]] = []

    def _snapshot() -> list[WindowInfo]:
        return [main]

    def _fast_signals(*_args, **_kwargs) -> dict:
        return {
            "foreground": {
                "class_name": main.class_name,
                "title": main.title,
                "process_name": main.process_name,
            }
        }

    def _click_window(_x: int, _y: int) -> ClickWindowInfo:
        return ClickWindowInfo(
            hwnd=main.hwnd,
            title=main.title,
            process_name=main.process_name,
            left=main.left,
            top=main.top,
            width=main.width,
            height=main.height,
            is_maximized=False,
            class_name=main.class_name,
        )

    def _read_scroll(*, cursor_xy=None):
        assert cursor_xy is not None
        read_points.append((int(cursor_xy[0]), int(cursor_xy[1])))
        return {
            "scroll": {"vertical": 95.0},
            "scroll_source": "scroll_pattern",
        }

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch_package(
        "src.recorder.capture.capture_fast_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.resolve_click_window",
        side_effect=_click_window,
    ), patch_package(
        "src.recorder.capture.capture_final_after_screenshot",
        return_value=None,
    ), patch_package(
        "src.recorder.capture.read_scroll_sample",
        side_effect=_read_scroll,
    ), patch_package(
        "src.recorder.capture.canonicalize_scroll_percents",
        side_effect=lambda **kwargs: dict(kwargs.get("scroll") or {}),
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            assert session._settle_windows_ready.wait(2.0)
            session._last_settle_windows = (main,)
            session._last_settle_signals = _fast_signals()
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(200, 719, Button.left, False)
            deadline = time.monotonic() + 3.0
            event_path = run_dir / "events" / "event_001.json"
            while time.monotonic() < deadline:
                if event_path.is_file():
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("drag event was not written")
        finally:
            session.stop()

    _raw, debug = _hydrated_event_debug(run_dir, 1)
    assert debug["signals_after"]["scroll"] == {"vertical": 95.0}
    assert (100, 100) in read_points
    assert (200, 719) not in read_points


def test_stop_seals_last_event_windows_after(tmp_path) -> None:
    """Last gesture keeps the 0.25s after until stop EnumWindows replaces it."""
    session = RecordingSession(runs_root=tmp_path)
    form_class = "WindowsForms10.Window.8.app.0.141b42a_r8_ad1"
    main = WindowInfo(
        hwnd=1,
        title="神網7",
        pid=10,
        left=0,
        top=0,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    dialog = WindowInfo(
        hwnd=2,
        title="編輯電腦資產",
        pid=10,
        left=92,
        top=67,
        width=1734,
        height=746,
        is_minimized=False,
        is_maximized=False,
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    live_windows = {"value": [main, dialog]}

    def _snapshot() -> list[WindowInfo]:
        return list(live_windows["value"])

    def _fast_signals(*_args, **_kwargs) -> dict:
        top = live_windows["value"][0]
        return {
            "foreground": {
                "class_name": top.class_name,
                "title": top.title,
                "process_name": top.process_name,
            }
        }

    def _click_window(_x: int, _y: int) -> ClickWindowInfo:
        return ClickWindowInfo(
            hwnd=dialog.hwnd,
            title=dialog.title,
            process_name=dialog.process_name,
            left=dialog.left,
            top=dialog.top,
            width=dialog.width,
            height=dialog.height,
            is_maximized=False,
            class_name=dialog.class_name,
        )

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch_package(
        "src.recorder.capture.capture_fast_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.resolve_click_window",
        side_effect=_click_window,
    ), patch_package(
        "src.recorder.capture.capture_final_after_screenshot",
        return_value=None,
    ):
        run_dir = session.start()
        acquired = False
        try:
            assert session._settle_windows_ready.wait(2.0)
            acquired = session._window_refresh_lock.acquire(timeout=2.0)
            assert acquired
            session._last_settle_windows = (main, dialog)
            session._last_settle_signals = {
                "foreground": {
                    "class_name": dialog.class_name,
                    "title": dialog.title,
                    "process_name": dialog.process_name,
                }
            }
            _left_click(session, 1706, 192)
            deadline = time.monotonic() + 3.0
            event_path = run_dir / "events" / "event_001.json"
            while time.monotonic() < deadline:
                if event_path.is_file():
                    pending = json.loads(event_path.read_text(encoding="utf-8"))
                    debug = pending.get("window_snapshot_debug")
                    if isinstance(debug, dict) and isinstance(
                        debug.get("windows_after"), list
                    ):
                        titles = [
                            str(w.get("title") or "")
                            for w in debug["windows_after"]
                            if isinstance(w, dict)
                        ]
                        if "編輯電腦資產" in titles:
                            break
                time.sleep(0.02)
            else:
                raise AssertionError("click after sample still listing dialog was not written")
            # Dialog gone by stop; seal replaces the premature 0.25s after.
            live_windows["value"] = [main]
        finally:
            if acquired:
                session._window_refresh_lock.release()
            session.stop()

    _raw, debug = _hydrated_event_debug(run_dir, 1)
    after_titles = [
        str(w.get("title") or "")
        for w in debug.get("windows_after") or []
        if isinstance(w, dict)
    ]
    assert after_titles == ["神網7"]
    assert "編輯電腦資產" not in after_titles
    verify = window_verify_from_debug(debug)
    disappeared = verify.get("disappeared") or []
    assert any(
        isinstance(item, dict) and item.get("title") == "編輯電腦資產"
        for item in disappeared
    )


def test_text_flushed_by_enter_does_not_inherit_key_windows(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    login, logo = _login_and_logo_windows()
    live_is_logo = {"value": False}

    def _snapshot() -> list[WindowInfo]:
        return [logo] if live_is_logo["value"] else [login]

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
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
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(KeyCode.from_char("a"))
            live_is_logo["value"] = True
            session._on_key_press(Key.enter)
        finally:
            if acquired:
                session._window_refresh_lock.release()
            session.stop()

    text_raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    key_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert key_raw["kind"] == "key_press"
    assert text_raw["window_snapshot_debug"]["windows_after"][0]["title"] == "登入系統"
    assert key_raw["window_snapshot_debug"]["windows_after"][0]["title"] == "wmcLogo"


def test_text_input_reuses_pre_type_screenshot_from_prior_click(tmp_path) -> None:
    """After a focusing click, typing before-shot comes from the pre-type frame."""
    session = RecordingSession(runs_root=tmp_path)
    captures: list[tuple[int, int, str]] = []

    def _track(x: int, y: int, dest):
        name = Path(dest).name
        captures.append((x, y, name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Distinct payload so we can prove the typing before-shot is the pre-type file.
        dest.write_bytes(name.encode("utf-8"))
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(555, 666), rect=(500, 600, 700, 720)),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            _left_click(session, 400, 300)
            # Wait for the click worker to finish refresh_pre_type before typing.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if (run_dir / "screenshots" / "_pending_pre_type.jpeg").is_file():
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("pre-type screenshot was not prepared after click")
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(KeyCode.from_char("b"))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    names = [
        name
        for _, _, name in captures
        if _is_event_screenshot(name)
    ]
    assert "_pending_pre_type.jpeg" in names
    # Typing before-shot must reuse the pending file (no live event_002.jpeg grab).
    assert "event_002.jpeg" not in names
    pre_type_points = [(x, y) for x, y, name in captures if name == "_pending_pre_type.jpeg"]
    assert pre_type_points == [(555, 666)]

    text_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert text_raw["text"] == "ab"
    before = Path(text_raw["screenshot_path"])
    assert before.name == "event_002.jpeg"
    assert before.read_bytes() == b"_pending_pre_type.jpeg"
    assert not (run_dir / "screenshots" / "_pending_pre_type.jpeg").exists()


def test_text_input_falls_back_to_live_before_without_pre_type(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    dests: list[str] = []

    def _track(x: int, y: int, dest):
        dests.append(Path(dest).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"live")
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

            session._on_key_press(KeyCode.from_char("x"))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert "_pending_pre_type.jpeg" not in dests
    event_dests = [name for name in dests if _is_event_screenshot(name)]
    assert event_dests[0] == "event_001.jpeg"
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert Path(raw["screenshot_path"]).read_bytes() == b"live"


def test_text_input_discards_pre_type_when_focus_moves(tmp_path) -> None:
    """Enter can leave a pre-type frame on the old UI; typing into a new field must live-capture."""
    session = RecordingSession(runs_root=tmp_path)
    focus_points = iter(
        [
            # Pre-type after click (search bar).
            TypingFocus(point=(160, 900), rect=(50, 880, 300, 920)),
            # Typing first burst still on search.
            TypingFocus(point=(160, 900), rect=(50, 880, 300, 920)),
            # Pre-type immediately after Enter (search still visible).
            TypingFocus(point=(160, 900), rect=(50, 880, 300, 920)),
            # Later typing into login account field (focus moved).
            TypingFocus(point=(917, 410), rect=(890, 400, 1040, 430)),
        ]
    )

    def _track(x: int, y: int, dest):
        name = Path(dest).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(name.encode("utf-8"))
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        side_effect=lambda **_kwargs: next(focus_points),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            _left_click(session, 160, 900)
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(Key.enter)
            session._on_key_press(KeyCode.from_char("j"))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    # event_001 click, event_002 type "a", event_003 Enter, event_004 type "j"
    text_raw = json.loads((run_dir / "events" / "event_004.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert text_raw["text"] == "j"
    before = Path(text_raw["screenshot_path"])
    assert before.name == "event_004.jpeg"
    # Must be a fresh live grab, not the stale post-Enter pre-type frame.
    assert before.read_bytes() == b"event_004.jpeg"
    assert not (run_dir / "screenshots" / "_pending_pre_type.jpeg").exists()


def test_key_press_reuses_settled_pre_key_before_shot(tmp_path) -> None:
    """Tab before-shot must be the settled pre-Tab frame, not a live post-Tab grab."""
    from src.recorder.capture import _PRE_KEY_SETTLE_S

    session = RecordingSession(runs_root=tmp_path)

    def _track(x: int, y: int, dest):
        name = Path(dest).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(name.encode("utf-8"))
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(903, 410), rect=(890, 400, 920, 430)),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            _left_click(session, 903, 410)
            session._on_key_press(KeyCode.from_char("j"))
            # Wait for debounced pre-key settle after typing.
            time.sleep(_PRE_KEY_SETTLE_S + 0.15)
            # Drain settle job before Tab.
            session.wait_for_deferred_work(timeout=2.0)
            session._on_key_press(Key.tab)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    tab_raw = json.loads((run_dir / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert tab_raw["kind"] == "key_press"
    assert tab_raw["key"] == "tab"
    before = Path(tab_raw["screenshot_path"])
    assert before.name == "event_003.jpeg"
    assert before.read_bytes() == b"_pending_pre_key.jpeg"

    text_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    end = Path(text_raw["end_screenshot_path"])
    assert end.name == "event_002_end.jpeg"
    # Typing after-frame should also prefer the pre-Tab settle (not post-Tab live).
    assert end.read_bytes() == b"_pending_pre_key.jpeg"


def test_text_input_uses_focus_point_not_anchor_click(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(555, 666), rect=(500, 600, 700, 720)),
    ) as resolve_mock:
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            _left_click(session, 400, 300)
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(Key.enter)
        finally:
            session.stop()

    text_event = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_event["kind"] == "text_input"
    assert text_event["cursor_xy"] == [555, 666]
    assert text_event["focus_rect"] == [500, 600, 700, 720]
    assert text_event["anchor_click_xy"] is None
    resolve_mock.assert_called()
    assert resolve_mock.call_args.kwargs["last_click_xy"] == (400, 300)


def test_pending_capture_paths_differ_per_press(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    pending_names: list[str] = []

    real_pending = __import__(
        "src.recorder.capture", fromlist=["_pending_capture_path"]
    )._pending_capture_path

    def _track_pending(run_dir, press_seq=None):
        path = real_pending(run_dir, press_seq)
        pending_names.append(path.name)
        return path

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._pending_capture_path",
        side_effect=_track_pending,
    ):
        session.start()
        try:
            _left_click(session, 100, 100)
            _left_click(session, 200, 200)
        finally:
            session.stop()

    assert len(pending_names) >= 2
    assert len(set(pending_names)) >= 2
    assert all(name.startswith("_pending_capture_") for name in pending_names)


def test_pointer_click_persists_debug_focus_rect_after_settle(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    focused = {
        "name": "Search",
        "value": "",
        "bbox": [10, 20, 100, 40],
        "control_type": "edit",
        "automation_id": "SearchBox",
    }
    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.sample_focused_element",
        return_value=focused,
    ), patch_package(
        "src.recorder.capture.sample_debug_focus_rect",
        return_value=(10, 20, 110, 60),
    ):
        run_dir = session.start()
        assert session._settle_windows_ready.wait(2.0)
        try:
            from pynput.mouse import Button

            session._on_mouse_click(400, 300, Button.left, True)
            session._on_mouse_click(400, 300, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session._join_window_step_threads()
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw["focus_rect"] == [10, 20, 110, 60]
    assert raw["focused_element"] == focused


def test_pointer_click_persists_window_change(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    before = (
        WindowInfo(
            hwnd=100,
            title="Google Chrome",
            pid=1,
            left=100,
            top=100,
            width=800,
            height=600,
            is_minimized=False,
            is_maximized=False,
        ),
    )
    after = [
        WindowInfo(
            hwnd=100,
            title="Google Chrome",
            pid=1,
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
            is_maximized=False,
        )
    ]

    pressed = threading.Event()

    def _snapshot_side_effect() -> list[WindowInfo]:
        # Pre-click refreshes keep returning the open window until mouse-down
        # has copied that cache. Later snapshots are the minimized after-state.
        if pressed.is_set():
            return after
        return list(before)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot_side_effect,
    ):
        run_dir = session.start()
        assert session._settle_windows_ready.wait(2.0)
        try:
            from pynput.mouse import Button

            session._on_mouse_click(400, 120, Button.left, True)
            pressed.set()
            session._on_mouse_click(400, 120, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["window_change"] == {
        "action": "minimize",
        "title": "Google Chrome",
        "confidence": "high",
    }
    assert raw["target_window_title"] == "Google Chrome"
    assert raw["window_snapshot_debug"]["windows_before_count"] == 1
    assert raw["window_snapshot_debug"]["target_hwnd"] == 100
    assert raw["window_snapshot_debug"]["detection_path"] == "target"
    assert raw["window_snapshot_debug"]["windows_before"][0]["title"] == "Google Chrome"
    assert raw["window_snapshot_debug"]["windows_after"][0]["is_minimized"] is True


def test_before_shot_grabs_while_context_refresh_blocks(tmp_path) -> None:
    """A stalled window or UI Automation refresh must not block before-shot grabs."""
    from src.recorder.capture import _RawBeforeShot

    session = RecordingSession(runs_root=tmp_path)
    blocked = threading.Event()
    release = threading.Event()
    before_shot_grabs: list[int] = []

    def _slow(*_args, **_kwargs):
        blocked.set()
        assert release.wait(3.0)
        return {}

    def _grab_raw(_self, _sct, monitor_index):
        mon = int(monitor_index)
        before_shot_grabs.append(mon)
        return _RawBeforeShot(
            frame_id=_self._alloc_before_shot_frame_id(),
            rgb=bytes([0, 180, 0]) * (16 * 12),
            size=(16, 12),
            monitor_index=mon,
            monitor_offset=(0, 0),
        )

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 10, "y": 10})(),
    ), patch.object(
        RecordingSession,
        "_grab_raw_before_shot",
        _grab_raw,
    ), patch_package(
        "src.recorder.capture.capture_slow_signals",
        side_effect=_slow,
    ):
        session.start()
        try:
            assert blocked.wait(2.0)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not before_shot_grabs:
                time.sleep(0.05)
            assert before_shot_grabs
        finally:
            release.set()
            session.stop()


def test_recording_accepts_input_before_window_seed(tmp_path) -> None:
    """Hooks start before the first window scan, and an early click keeps that scan."""
    session = RecordingSession(runs_root=tmp_path)
    seed_entered = threading.Event()
    release_seed = threading.Event()
    open_window = WindowInfo(
        hwnd=100,
        title="Google Chrome",
        pid=1,
        left=100,
        top=100,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
    )
    minimized = WindowInfo(
        hwnd=100,
        title="Google Chrome",
        pid=1,
        left=-32000,
        top=-32000,
        width=160,
        height=28,
        is_minimized=True,
        is_maximized=False,
    )

    def _snapshot() -> list[WindowInfo]:
        if not seed_entered.is_set():
            seed_entered.set()
            assert release_seed.wait(2.0)
            return [open_window]
        return [minimized]

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ):
        run_dir = session.start()
        try:
            assert session.is_active()
            assert seed_entered.wait(2.0)
            assert not session._settle_windows_ready.is_set()
            _left_click(session, 400, 120)
            release_seed.set()
            session.wait_for_deferred_work()
        finally:
            release_seed.set()
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["window_snapshot_debug"]["windows_before"][0]["is_minimized"] is False
    assert raw["window_snapshot_debug"]["windows_after"][0]["is_minimized"] is True


def test_finalize_drag_end_screenshot_selects_release_monitor(tmp_path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "screenshots").mkdir()
    pending = {
        1: (str(run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg"), 1, (0, 0)),
        2: (str(run_dir / "screenshots" / "_pending_drag_end_mon2.jpeg"), 2, (1920, 0)),
    }
    for mon, (path, _, _) in pending.items():
        Path(path).write_bytes(f"monitor-{mon}".encode())

    with patch_package(
        "src.recorder.capture._monitor_at_point",
        return_value=(2, 1920, 0, 1920, 1080),
    ):
        end_path, end_mon_idx, end_offset = _finalize_drag_end_screenshot(
            run_dir,
            2,
            (2100, 500),
            pending,
            fallback_mon_idx=1,
            fallback_mon_offset=(0, 0),
        )

    assert end_path.endswith("event_002_end.jpeg")
    assert end_mon_idx == 2
    assert end_offset == (1920, 0)
    assert (run_dir / "screenshots" / "event_002_end.jpeg").read_bytes() == b"monitor-2"
    assert not Path(pending[1][0]).exists()
    assert not Path(pending[2][0]).exists()


def test_drag_prefers_pre_captured_monitor_on_release(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    capture_calls = {"all": 0, "end_point": 0}

    def _mock_capture_all(run_dir):
        capture_calls["all"] += 1
        pending = {
            1: (str(run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg"), 1, (0, 0)),
            2: (str(run_dir / "screenshots" / "_pending_drag_end_mon2.jpeg"), 2, (1920, 0)),
        }
        for mon, (path, _, _) in pending.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(f"monitor-{mon}".encode())
        return pending

    def _mock_capture_point(x, y, dest):
        if str(dest).endswith("_end.jpeg"):
            capture_calls["end_point"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fallback")
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_all_monitors_to_pending",
        side_effect=_mock_capture_all,
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_capture_point,
    ), patch_package(
        "src.recorder.capture._monitor_at_point",
        return_value=(2, 1920, 0, 1920, 1080),
    ), patch_package(
        "src.recorder.capture._release_monitor_index",
        return_value=2,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(2100, 500, Button.left, False)
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "drag"
    assert capture_calls["all"] >= 1
    assert capture_calls["end_point"] == 0
    assert (run_dir / "screenshots" / "event_001_end.jpeg").read_bytes() == b"monitor-2"
    assert raw["end_monitor_index"] == 2
    assert raw["end_monitor_offset"] == [1920, 0]


def test_same_monitor_drag_end_reuses_mouse_down_screenshot(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    capture_calls = {"all": 0}

    def _mock_capture_all(run_dir):
        capture_calls["all"] += 1
        pending = {
            1: (str(run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg"), 1, (0, 0)),
        }
        Path(pending[1][0]).parent.mkdir(parents=True, exist_ok=True)
        Path(pending[1][0]).write_bytes(b"mon1-mousedown-other")
        return pending

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_all_monitors_to_pending",
        side_effect=_mock_capture_all,
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._release_monitor_index",
        return_value=1,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session.wait_for_deferred_work()
            assert capture_calls["all"] == 1
            session._on_mouse_move(150, 150)
            session._on_mouse_move(300, 300)
            session._on_mouse_move(450, 450)
            session._on_mouse_click(500, 500, Button.left, False)
        finally:
            session.stop()

    assert capture_calls["all"] == 1
    press = (run_dir / "screenshots" / "event_001.jpeg").read_bytes()
    end = (run_dir / "screenshots" / "event_001_end.jpeg").read_bytes()
    assert press == b"fake"
    assert end == press
    assert not (run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg").exists()


def test_ctrl_click_records_modifiers(tmp_path) -> None:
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
            _left_click(session, 120, 240)
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw["modifiers"] == ["ctrl"]


def test_shift_double_click_records_modifiers(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key
            from pynput.mouse import Button

            session._on_key_press(Key.shift_l)
            session._on_mouse_click(50, 60, Button.left, True)
            session._on_mouse_click(50, 60, Button.left, False)
            session._on_mouse_click(50, 60, Button.left, True)
            session._on_mouse_click(50, 60, Button.left, False)
            session._on_key_release(Key.shift_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "double_click"
    assert raw["modifiers"] == ["shift"]


def test_quick_second_click_elsewhere_keeps_both_clicks(tmp_path) -> None:
    """Deferred click A must flush when press B arrives before the double-click timer."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            # Second press far away inside the double-click deferral window.
            session._on_mouse_click(500, 400, Button.left, True)
            session._on_mouse_click(500, 400, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    assert session.event_count() == 2
    first = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    second = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert first["kind"] == "click"
    assert first["cursor_xy"] == [100, 100]
    assert second["kind"] == "click"
    assert second["cursor_xy"] == [500, 400]


def test_left_hold_records_hold_event(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 240, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw["button"] == "left"
    assert raw["duration_seconds"] >= _HOLD_THRESHOLD_S


def test_left_hold_with_small_move_keeps_release_point(tmp_path) -> None:
    """A move under the drag threshold stays a hold but keeps where it ended."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            session._on_mouse_move(120, 235)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 235, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw["cursor_xy"] == [120, 240]
    assert raw["end_xy"] == [120, 235]


def test_stationary_left_hold_has_no_release_point(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 240, Button.left, False)
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw.get("end_xy") is None


def test_reread_prefers_observation_matching_before_source(monkeypatch) -> None:
    """The after value must use the same metric as the before value."""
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
        kind="hold",
        cursor_xy=(220, 179),
        end_xy=(220, 172),
        element_from_point={
            "control_type": "thumb",
            "parents": [{"control_type": "scrollbar", "name": "垂直"}],
        },
        window_snapshot_debug={
            "signals_before": {"scroll": {"vertical": 5.0}, "scroll_source": "range_value"}
        },
    )
    # Older read with the before source, then a newer read with another one.
    verify_signals._scroll_obs.append(
        (press + 1.0, (220, 172), {"vertical": 0.0}, "range_value", None)
    )
    verify_signals._scroll_obs.append(
        (press + 2.0, (220, 175), {"vertical": 0.0}, "scroll_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    sample, _point = _reread_event_scroll(event, allow_uia=False)
    assert sample["scroll_source"] == "range_value"
    verify_signals._scroll_obs.clear()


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


def _patch_drag_emit_screenshot_helpers(monkeypatch) -> None:
    patch_package_global(
        monkeypatch,
        "src.recorder.capture._finalize_screenshot",
        lambda *_a, **_k: ("shot.jpeg", 1, (0, 0)),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.capture._finalize_drag_end_screenshot",
        lambda *_a, **_k: ("end.jpeg", 1, (0, 0)),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.capture._release_monitor_index",
        lambda *_a, **_k: 1,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.capture._copy_mouse_down_screenshot_as_drag_end",
        lambda *_a, **_k: ("end.jpeg", 1, (0, 0)),
    )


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


def _focused_signals(name: str, value: str, hwnd: int = 100) -> dict:
    return {
        "focused": {"name": name, "value": value},
        "caret": {"hwnd": hwnd, "rect": [0, 0, 0, 10]},
    }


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


def _browser_page_signals(page_title: str, url: str, control_type: str = "document") -> dict:
    """Chromium-style focus: the page document is focused (name=title, value=URL)."""
    focused = {"name": page_title, "value": url}
    if control_type:
        focused["control_type"] = control_type
    return {
        "foreground": {
            "title": f"{page_title} - Google Chrome",
            "process_name": "chrome.exe",
        },
        "focused": focused,
    }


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
