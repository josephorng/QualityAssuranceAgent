"""Shared helpers and fixtures for the recorder_capture tests."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from src.recorder.capture import (
    RecordingSession,
    _DOUBLE_CLICK_INTERVAL_S,
)
from src.recorder.models import hydrate_window_snapshot_debug
from src.recorder.window_snapshot import WindowInfo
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


def _focused_signals(name: str, value: str, hwnd: int = 100) -> dict:
    return {
        "focused": {"name": name, "value": value},
        "caret": {"hwnd": hwnd, "rect": [0, 0, 0, 10]},
    }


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
