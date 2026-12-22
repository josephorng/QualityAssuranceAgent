from __future__ import annotations

import copy
import ctypes
import os
import queue
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mss
import pyautogui
from pynput import keyboard, mouse

from src.common.io_utils import append_text, read_clipboard_text, read_json, write_json
from cua_mcp.geometry import point_in_rect_xywh
from src.common.run_state import unique_run_folder_name
from src.common.settings import load_settings
from src.eye.capture import capture_all_screens_to_file, resolve_monitor_index
from src.recorder.focus_point import (
    TypingFocus,
    resolve_typing_focus,
    sample_debug_focus_rect,
    sample_focused_element,
)
from src.recorder.uia_probe import sample_uia_ocr_clip_rect
from src.recorder.frame_similarity import last_settle_frame_path
from src.recorder.models import (
    RecordedEvent,
    SessionManifest,
    event_json_path,
    final_after_screenshot_path,
    hydrate_window_snapshot_debug,
    next_recording_event_index,
    recording_event_paths,
    screenshot_path_for_event,
    screenshot_path_for_event_end,
    utc_now_iso,
    write_event_json,
)
from src.recorder.verify_signals import (
    CLICK_KINDS,
    READY_FOCUSED_UNVERIFIED_KEY,
    SCROLL_POSITION_KINDS,
    canonicalize_scroll_percents,
    capture_fast_signals,
    capture_slow_signals,
    capture_step_signals,
    identity_from_click_window,
    latest_scroll_host,
    latest_scroll_observation,
    note_committed_combo_from_signals,
    read_combo_sample,
    read_scroll_percents,
    read_scroll_sample,
    read_uia_fields,
    read_uia_for_kind,
    strip_combo_if_combolbox,
)
from src.recorder.window_snapshot import (
    ClickWindowInfo,
    WindowInfo,
    _windows_debug_list,
    close_click_is_title_bar,
    diff_snapshots_with_debug,
    resolve_click_window,
    settle_delay_for_click,
    snapshot_top_level_windows,
)
from src.recorder.hotkey import is_recording_toggle_hotkey
from src.recorder.ime_state import ImeInputState, read_ime_input_state
from src.recorder.text_choose import is_masked_ocr_text

_DOUBLE_CLICK_INTERVAL_S = 0.35
_DOUBLE_CLICK_MAX_DIST_PX = 8
_DRAG_THRESHOLD_PX = 8
# Distinct from None, which means mouse-up reserved the drag-end slot
# before the mouse-down monitor grab finished.
_DRAG_END_UNCLAIMED = object()
# Must exceed the double-click window so short presses still defer for double-click.
_HOLD_THRESHOLD_S = 0.5
# GetAsyncKeyState lags the low-level mouse hook, so a move delivered right after a
# press (e.g. after a hook stall) can read "button up" while the button is held. Only
# trust an OS "up" reading for a tracked press once the press is at least this old.
_STICKY_PRESS_OS_TRUST_AFTER_S = 0.5
# Pre-type frames are only reused when typing focus is still near the capture point.
# Enter→app launch→type into a new dialog moves focus far away; reuse would keep a
# stale Search/desktop frame as the text_input before-shot.
_PRE_TYPE_FOCUS_MAX_DIST_PX = 48
# After typing pauses, capture a settled frame for the next key_press before-shot.
# LL hooks cannot screenshot before Tab/Enter is delivered; reuse this frame instead.
_PRE_KEY_SETTLE_S = 0.3
# After Chinese IME Enter, wait for composition to commit before sealing
# ``signals_after`` (avoid mid-zhuyin settle cache and late unsealed live samples).
_IME_COMMIT_SETTLE_S = 0.3
# Before-shot loop round-robins each physical monitor and keeps the latest
# raw RGB frame per monitor in memory. A click pins that raw frame; the worker
# JPEG-encodes it only when the frame is adopted.
# Window list and UI Automation refresh interval.
_PRE_CLICK_CONTEXT_INTERVAL_S = 0.5
# Pace before-shot monitor grabs so continuous mss does not saturate CPU.
_BEFORE_SHOT_INTERVAL_S = 0.5
# UI Automation on a closing window can stall. The per-step thread gives up
# after this many seconds, keeps the already-enumerated window list + fast
# signals, and sets ``uia_timed_out`` on ``window_snapshot_debug``.
_WINDOW_UIA_TIMEOUT_S = 1.0
# Stop waits this long for in-flight window-step threads to patch event JSON.
_WINDOW_STEP_JOIN_TIMEOUT_S = 2.0
# Pointer kinds that pulse attach/miss on the UIA status LED when persisted.
_UIA_STATUS_PULSE_KINDS = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "drag",
        "hold",
    }
)
# Idle ElementFromPoint for the recording LED label (never on the mouse hook).
_IDLE_EFP_DEBOUNCE_S = 0.45
# Faster refresh while the LED is already green (cache ready at cursor).
_IDLE_EFP_DEBOUNCE_GREEN_S = 0.15
_IDLE_EFP_LABEL_MAX_CHARS = 48
# Max distance (px) between idle probe xy and press xy to latch idle for EFP.
_IDLE_EFP_PRESS_MAX_DIST_PX = 12
_QUEUE_SENTINEL = object()
_DRAIN_MARKER = object()
_EFP_UNSET = object()


@dataclass(frozen=True)
class _PendingPreTypeShot:
    """Settled UI frame captured before the next text_input or key_press."""

    path: str
    monitor_index: int
    monitor_offset: tuple[int, int]
    focus_xy: tuple[int, int]

    def as_finalize_tuple(self) -> tuple[str, int, tuple[int, int]]:
        return self.path, self.monitor_index, self.monitor_offset


@dataclass(frozen=True)
class _RawBeforeShot:
    """In-memory before-shot from the grab-only loop (encode on adopt)."""

    frame_id: int
    rgb: bytes
    size: tuple[int, int]
    monitor_index: int
    monitor_offset: tuple[int, int]


@dataclass
class _DeferredCaptureJob:
    """Screenshot / UIA work deferred off the low-level input hook threads.

    Windows silently removes ``WH_KEYBOARD_LL`` / ``WH_MOUSE_LL`` hooks when the
    callback takes too long. Keep hook handlers cheap; run capture work here.
    """

    action: str
    # begin_text_input | flush_text_input | keyboard_event | settle_pre_key
    # | pending_left_press | pending_right_press | pending_drag_end
    # | emit_left_gesture | emit_right_gesture | mouse_pointer_event
    # | seed_settle_windows | read_clipboard_paste | idle_efp
    # | append_record_log | restart_keyboard_listener
    # idle_efp: ElementFromPoint LED label (no FindAll warm)
    meta: dict[str, Any] | None = None
    pending_pre_type: _PendingPreTypeShot | None = None
    pending_pre_key: _PendingPreTypeShot | None = None
    last_click_xy: tuple[int, int] | None = None
    mouse_xy: tuple[int, int] | None = None
    flush_chars: list[str] | None = None
    flush_meta: dict[str, Any] | None = None
    shared_end_index: int | None = None
    shared_end_monitor: int | None = None
    shared_end_offset: tuple[int, int] | None = None
    kind: str | None = None
    cursor_xy: tuple[int, int] | None = None
    end_xy: tuple[int, int] | None = None
    event_index: int | None = None
    timestamp_utc: str | None = None
    key: str | None = None
    keys: list[str] | None = None
    text: str | None = None
    button: str | None = None
    modifiers: list[str] | None = None
    scroll_delta: int | None = None
    duration_seconds: float | None = None
    press_seq: int | None = None
    text_event_index: int | None = None
    # Newest before-shot raw frame finished before this hook. Pinned until adopt.
    settle_frame: _RawBeforeShot | None = None
    # Hook-safe latch diagnosis (no I/O); worker writes it to record.log on adopt.
    settle_latch_note: str | None = None
    windows_before: tuple[WindowInfo, ...] | None = None
    click_window: ClickWindowInfo | None = None
    # Drag release window under end_xy (screen coords); localized at persist.
    end_click_window: ClickWindowInfo | None = None
    signals_before: dict[str, Any] | None = None
    refresh_pre_type: bool = False
    # time.monotonic() when the gesture happened, for the window-settle sleep.
    action_monotonic: float | None = None
    # Text flushed by a later gesture: after-sample is the settle cache from
    # before that gesture, not a live read taken after it has changed the UI.
    window_after_sealed: bool = False
    sealed_windows_after: tuple[WindowInfo, ...] | None = None
    sealed_signals_after: dict[str, Any] | None = None


def _pre_type_focus_still_valid(
    pending_focus: tuple[int, int] | None,
    current_focus: tuple[int, int] | None,
    *,
    max_dist_px: float = _PRE_TYPE_FOCUS_MAX_DIST_PX,
) -> bool:
    """Return True when the pre-type frame still matches the live typing focus."""
    if pending_focus is None or current_focus is None:
        return False
    dx = int(pending_focus[0]) - int(current_focus[0])
    dy = int(pending_focus[1]) - int(current_focus[1])
    return (dx * dx + dy * dy) <= int(max_dist_px * max_dist_px)


_LISTENER_STARTUP_TIMEOUT_S = 2.0
_SPECIAL_KEYS = frozenset(
    {
        keyboard.Key.enter,
        keyboard.Key.tab,
        keyboard.Key.backspace,
        keyboard.Key.delete,
        keyboard.Key.esc,
        keyboard.Key.up,
        keyboard.Key.down,
        keyboard.Key.left,
        keyboard.Key.right,
        keyboard.Key.home,
        keyboard.Key.end,
        keyboard.Key.page_up,
        keyboard.Key.page_down,
        keyboard.Key.insert,
        keyboard.Key.f1,
        keyboard.Key.f2,
        keyboard.Key.f3,
        keyboard.Key.f4,
        keyboard.Key.f5,
        keyboard.Key.f6,
        keyboard.Key.f7,
        keyboard.Key.f8,
        keyboard.Key.f9,
        keyboard.Key.f10,
        keyboard.Key.f11,
        keyboard.Key.f12,
    }
)
# Lock toggles only affect subsequent typing / LED state. Remote desktop and
# VM tools often inject them to sync lock state; they are not useful replay steps
# because typed text is already captured as the resulting characters.
_LOCK_KEYS = frozenset(
    {
        keyboard.Key.caps_lock,
        keyboard.Key.num_lock,
        keyboard.Key.scroll_lock,
    }
)
_HOTKEY_SUPPRESS_KEYS = frozenset(
    {
        keyboard.Key.ctrl,
        keyboard.Key.ctrl_l,
        keyboard.Key.ctrl_r,
        keyboard.Key.shift,
        keyboard.Key.shift_l,
        keyboard.Key.shift_r,
        keyboard.KeyCode.from_char("r"),
        keyboard.KeyCode.from_char("R"),
    }
)

# Windows VK codes for the numeric keypad (Num Lock on). pynput often
# delivers these as KeyCode(vk=…) with char=None, so map them explicitly.
_NUMPAD_VK_TO_CHAR: dict[int, str] = {
    96: "0",
    97: "1",
    98: "2",
    99: "3",
    100: "4",
    101: "5",
    102: "6",
    103: "7",
    104: "8",
    105: "9",
    106: "*",
    107: "+",
    109: "-",
    110: ".",
    111: "/",
}
# Set-1 scan codes for the numpad cluster. Dedicated arrows share these
# scans but set LLKHF_EXTENDED; the numpad key does not.
_NUMPAD_SCAN_TO_CHAR: dict[int, str] = {
    71: "7",
    72: "8",
    73: "9",
    75: "4",
    76: "5",
    77: "6",
    79: "1",
    80: "2",
    81: "3",
    82: "0",
    83: ".",
}
# Navigation virtual keys that share a scan code with a numpad key, plus the
# numpad digit/decimal virtual keys themselves.
_NUMPAD_OR_NAV_VKS = frozenset(
    {
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        45,
        46,
        96,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
        104,
        105,
        110,
    }
)
_VK_NUMLOCK = 0x90
_VK_PACKET = 0xE7
_LLKHF_EXTENDED = 0x01
_WM_KEYDOWN = 0x0100
_WM_SYSKEYDOWN = 0x0104
# Windows VK_A..VK_Z
_VK_A = 65
_VK_Z = 90

IgnoreRect = tuple[int, int, int, int]
# Provider may return one rect, several rects (hub + stop overlay), or None.
IgnoreRectProvider = Callable[[], IgnoreRect | list[IgnoreRect] | None]


@dataclass(frozen=True)
class _QueuedEvent:
    kind: str
    cursor_xy: tuple[int, int] | None
    event_index: int
    timestamp_utc: str
    screenshot_path: str = ""
    monitor_index: int | None = None
    monitor_offset: tuple[int, int] | None = None
    button: str | None = None
    modifiers: list[str] | None = None
    key: str | None = None
    keys: list[str] | None = None
    text: str | None = None
    scroll_delta: int | None = None
    duration_seconds: float | None = None
    anchor_click_xy: tuple[int, int] | None = None
    focus_rect: tuple[int, int, int, int] | None = None
    ocr_clip_rect: tuple[int, int, int, int] | None = None
    end_xy: tuple[int, int] | None = None
    end_screenshot_path: str = ""
    end_monitor_index: int | None = None
    end_monitor_offset: tuple[int, int] | None = None
    windows_before: tuple[WindowInfo, ...] | None = None
    # Press-time ClickWindowInfo (screen coords); localized at persist.
    click_window: ClickWindowInfo | None = None
    # Drag release ClickWindowInfo under end_xy (screen coords); localized at persist.
    end_click_window: ClickWindowInfo | None = None
    # Press-time UIA snapshot (screen xyxy). None when the walk did not run.
    uia_snapshot: dict[str, Any] | None = None
    # Drag-release UIA snapshot.
    end_uia_snapshot: dict[str, Any] | None = None
    # Feasibility: ElementFromPoint Name/Value at press cursor.
    element_from_point: dict[str, Any] | None = None
    # Light/UIA sample copied from the pre-click cache at input time.
    signals_before: dict[str, Any] | None = None
    # time.monotonic() when the gesture happened. The window-step thread sleeps
    # only the remainder of the settle delay from this instant.
    action_monotonic: float | None = None
    # Text flushed by the next gesture. The after list is the pre-gesture cache.
    window_after_sealed: bool = False
    windows_after: tuple[WindowInfo, ...] | None = None
    signals_after: dict[str, Any] | None = None
    # Typing-burst IME summary persisted on text_input events.
    ime: dict[str, Any] | None = None


def _pending_capture_path(run_dir: Path, press_seq: int | None = None) -> Path:
    if press_seq is None:
        return run_dir / "screenshots" / "_pending_capture.jpeg"
    return run_dir / "screenshots" / f"_pending_capture_{int(press_seq)}.jpeg"


def _pending_right_capture_path(run_dir: Path, press_seq: int | None = None) -> Path:
    if press_seq is None:
        return run_dir / "screenshots" / "_pending_right_capture.jpeg"
    return run_dir / "screenshots" / f"_pending_right_capture_{int(press_seq)}.jpeg"


def _pending_pre_type_capture_path(run_dir: Path) -> Path:
    return run_dir / "screenshots" / "_pending_pre_type.jpeg"


def _pending_pre_key_capture_path(run_dir: Path) -> Path:
    return run_dir / "screenshots" / "_pending_pre_key.jpeg"


def _pending_drag_end_capture_path(run_dir: Path, monitor_index: int) -> Path:
    return run_dir / "screenshots" / f"_pending_drag_end_mon{monitor_index}.jpeg"


def _capture_all_monitors_to_pending(
    run_dir: Path,
) -> dict[int, tuple[str, int, tuple[int, int]]]:
    """Capture every physical monitor at mouse-down, before a drag ghost exists."""
    captures: dict[int, tuple[str, int, tuple[int, int]]] = {}
    with mss.mss() as sct:
        for raw_idx in range(1, len(sct.monitors)):
            mon_idx = resolve_monitor_index(sct, raw_idx)
            monitor = sct.monitors[mon_idx]
            dest = _pending_drag_end_capture_path(run_dir, mon_idx)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shot = sct.grab(monitor)
            from PIL import Image

            img = Image.frombytes("RGB", shot.size, shot.rgb)
            img.save(dest, format="JPEG")
            captures[mon_idx] = (
                str(dest),
                mon_idx,
                (int(monitor["left"]), int(monitor["top"])),
            )
    return captures


def _discard_pending_drag_end_capture_files(
    captures: dict[int, tuple[str, int, tuple[int, int]]] | None,
) -> None:
    if not captures:
        return
    for path, _, _ in captures.values():
        pending = Path(path)
        try:
            if pending.is_file():
                pending.unlink()
        except OSError:
            pass


def _finalize_drag_end_screenshot(
    run_dir: Path,
    index: int,
    end_xy: tuple[int, int],
    pending_captures: dict[int, tuple[str, int, tuple[int, int]]] | None,
    *,
    fallback_mon_idx: int,
    fallback_mon_offset: tuple[int, int],
) -> tuple[str, int, tuple[int, int]]:
    """Pick the mouse-down monitor at ``end_xy`` and save it as ``event_{index}_end``.

    Used when the release is on a different monitor from the press shot.
    Same-monitor drops copy the press screenshot instead.
    """
    end_dest = screenshot_path_for_event_end(run_dir, index)
    if not pending_captures:
        try:
            return _capture_screenshot_at_point(end_xy[0], end_xy[1], end_dest)
        except Exception:
            return str(end_dest), fallback_mon_idx, fallback_mon_offset

    raw_idx, _, _, _, _ = _monitor_at_point(end_xy[0], end_xy[1])
    with mss.mss() as sct:
        end_mon_idx = resolve_monitor_index(sct, raw_idx)

    entry = pending_captures.get(end_mon_idx)
    if entry is None:
        try:
            return _capture_screenshot_at_point(end_xy[0], end_xy[1], end_dest)
        except Exception:
            return str(end_dest), fallback_mon_idx, fallback_mon_offset

    src = Path(entry[0])
    end_dest.parent.mkdir(parents=True, exist_ok=True)
    if end_dest.is_file():
        end_dest.unlink()
    if src.is_file():
        src.replace(end_dest)
    else:
        try:
            return _capture_screenshot_at_point(end_xy[0], end_xy[1], end_dest)
        except Exception:
            return str(end_dest), fallback_mon_idx, fallback_mon_offset

    for mon_idx, (path, _, _) in pending_captures.items():
        if mon_idx == end_mon_idx:
            continue
        pending = Path(path)
        if pending.is_file():
            pending.unlink()

    return str(end_dest), entry[1], entry[2]


def _release_monitor_index(end_xy: tuple[int, int]) -> int | None:
    """Resolved mss monitor index under the drag release point."""
    try:
        raw_idx, _, _, _, _ = _monitor_at_point(end_xy[0], end_xy[1])
    except Exception:
        return None
    try:
        with mss.mss() as sct:
            return int(resolve_monitor_index(sct, raw_idx))
    except Exception:
        return int(raw_idx)


def _copy_mouse_down_screenshot_as_drag_end(
    run_dir: Path,
    index: int,
    press_shot_path: str,
    press_mon_idx: int,
    press_mon_offset: tuple[int, int],
) -> tuple[str, int, tuple[int, int]]:
    """Use the mouse-down press frame as the drag end shot (same pixels)."""
    end_dest = screenshot_path_for_event_end(run_dir, index)
    src = Path(press_shot_path)
    end_dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file() and src.resolve() != end_dest.resolve():
        try:
            if end_dest.is_file():
                end_dest.unlink()
        except OSError:
            pass
        import shutil

        shutil.copy2(src, end_dest)
    return str(end_dest), press_mon_idx, press_mon_offset


def _finalize_screenshot(
    run_dir: Path,
    index: int,
    cursor_xy: tuple[int, int],
    pending: tuple[str, int, tuple[int, int]] | None,
) -> tuple[str, int, tuple[int, int]]:
    """Move a pre-captured pending screenshot or capture now into ``event_{index}``."""
    dest = screenshot_path_for_event(run_dir, index)
    if pending is not None:
        src = Path(pending[0])
        if src.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file():
                dest.unlink()
            src.replace(dest)
            return str(dest), pending[1], pending[2]
    try:
        return _capture_screenshot_at_point(cursor_xy[0], cursor_xy[1], dest)
    except Exception:
        return str(dest), 0, (0, 0)


def _monitor_at_point(x: int, y: int) -> tuple[int, int, int, int, int]:
    """Return monitor index, left, top, width, height for a desktop point."""
    with mss.mss() as sct:
        for idx in range(1, len(sct.monitors)):
            mon = sct.monitors[idx]
            left = int(mon["left"])
            top = int(mon["top"])
            width = int(mon["width"])
            height = int(mon["height"])
            if left <= x < left + width and top <= y < top + height:
                return idx, left, top, width, height
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        return (
            1 if len(sct.monitors) > 1 else 0,
            int(mon["left"]),
            int(mon["top"]),
            int(mon["width"]),
            int(mon["height"]),
        )


def _capture_screenshot_at_point(x: int, y: int, dest: Path) -> tuple[str, int, tuple[int, int]]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx, left, top, width, height = _monitor_at_point(x, y)
    with mss.mss() as sct:
        mon_idx = resolve_monitor_index(sct, idx)
        monitor = sct.monitors[mon_idx]
        shot = sct.grab(monitor)
        from PIL import Image

        img = Image.frombytes("RGB", shot.size, shot.rgb)
        img.save(dest, format="JPEG")
        return str(dest), mon_idx, (int(monitor["left"]), int(monitor["top"]))


def capture_final_after_screenshot(
    run_dir: Path,
    events: list[RecordedEvent],
) -> str | None:
    """Capture settled UI after the last action (before the hub window is restored).

    Always grabs the full virtual desktop (all monitors) so playback verification
    matches Eye's multi-monitor live frame. ``events`` is unused (kept for
    call-site compatibility). Returns the saved path, or ``None`` when capture fails.
    """
    _ = events
    dest = final_after_screenshot_path(run_dir)
    try:
        capture_all_screens_to_file(dest)
        return str(dest)
    except Exception:
        return None


_VK_LBUTTON = 0x01


def _normalize_button(button: mouse.Button) -> str:
    if button == mouse.Button.right:
        return "right"
    if button == mouse.Button.middle:
        return "middle"
    return "left"


def _os_mouse_button_down(vk: int) -> bool | None:
    """Return whether the OS currently reports ``vk`` as down.

    ``None`` means unavailable (non-Windows or query failed) — callers must
    trust pynput and must not synthesize a release.
    """
    if os.name != "nt":
        return None
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return None


def _ascii_control_to_letter(ch: str) -> str | None:
    """Map Ctrl+letter ASCII control codes (SOH..SUB) back to a..z.

    On Windows, pynput reports Ctrl+A as char='\\x01', Ctrl+C as '\\x03', etc.
    """
    if len(ch) != 1:
        return None
    code = ord(ch)
    if 1 <= code <= 26:
        return chr(ord("a") + code - 1)
    return None


def _vk_to_letter(vk: int) -> str | None:
    if _VK_A <= vk <= _VK_Z:
        return chr(ord("a") + (vk - _VK_A))
    return None


@dataclass(frozen=True)
class _HardwareKeySample:
    """One key-down as delivered by the low-level hook, before pynput translation."""

    vk: int
    scan: int
    extended: bool


def _numlock_on() -> bool:
    """Return whether NumLock is toggled on.

    ``GetKeyState``'s low bit is the toggle state. ``GetAsyncKeyState`` only
    reports whether the key is currently held down.
    """
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.user32.GetKeyState(_VK_NUMLOCK) & 1)
    except Exception:
        return False


def _numpad_char_from_hardware(sample: _HardwareKeySample | None) -> str | None:
    """Return a numpad digit when the hardware key is the numpad cluster.

    A dedicated arrow uses the same scan code with the extended bit set, and
    NumLock off makes the numpad key itself that arrow. ``VK_PACKET`` carries
    a UTF-16 character in ``scanCode``, so it is excluded by the virtual-key set.
    """
    if sample is None or sample.extended or sample.vk == _VK_PACKET:
        return None
    if sample.vk not in _NUMPAD_OR_NAV_VKS:
        return None
    if not _numlock_on():
        return None
    return _NUMPAD_SCAN_TO_CHAR.get(sample.scan)


def _key_char(key: keyboard.Key | keyboard.KeyCode) -> str | None:
    """Return the typed character for a key, including numpad / Ctrl VK fallbacks."""
    if not isinstance(key, keyboard.KeyCode):
        return None
    if key.char:
        if key.char.isprintable():
            return key.char
        # Ctrl+letter arrives as a non-printable control character on Windows.
        letter = _ascii_control_to_letter(key.char)
        if letter:
            return letter
    if key.vk is not None:
        vk = int(key.vk)
        numpad = _NUMPAD_VK_TO_CHAR.get(vk)
        if numpad:
            return numpad
        letter = _vk_to_letter(vk)
        if letter:
            return letter
    return None


def _key_token(key: keyboard.Key | keyboard.KeyCode) -> str | None:
    if isinstance(key, keyboard.KeyCode):
        ch = _key_char(key)
        if ch:
            return ch
        if key.vk is not None:
            return f"vk_{key.vk}"
        return None
    name = str(key).replace("Key.", "")
    return name


class _LiteralChar(str):
    """A pending-text char typed with Shift (e.g. ``J``).

    Under a Chinese IME, Shift+letter is committed to the app as a literal
    capital, not IME composition, so a zh→en switch must not wipe it. Behaves
    exactly like a normal one-character ``str`` everywhere else.
    """

    __slots__ = ()


def _modifier_name(key: keyboard.Key | keyboard.KeyCode) -> str | None:
    if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r):
        return "ctrl"
    if key in (keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_gr):
        return "alt"
    if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
        return "shift"
    if key in (keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r):
        return "win"
    return None


_MODIFIER_TOKEN_ORDER = ("ctrl", "alt", "shift", "win")


def _ordered_modifiers(mods: set[str] | list[str]) -> list[str] | None:
    present = set(mods)
    ordered = [name for name in _MODIFIER_TOKEN_ORDER if name in present]
    extras = sorted(name for name in present if name not in _MODIFIER_TOKEN_ORDER)
    result = ordered + extras
    return result or None


def _safe_clipboard_text() -> str | None:
    """Best-effort read of the current clipboard as text."""
    return read_clipboard_text()


def _is_paste_hotkey(mods: list[str], token: str) -> bool:
    return "ctrl" in mods and token.lower() == "v"


def _point_in_rect(x: int, y: int, rect: tuple[int, int, int, int] | None) -> bool:
    if rect is None:
        return False
    return point_in_rect_xywh(x, y, rect)


def _normalize_ignore_rects(
    value: IgnoreRect | list[IgnoreRect] | None,
) -> list[IgnoreRect]:
    if value is None:
        return []
    if isinstance(value, list):
        return [rect for rect in value if rect is not None]
    return [value]


def _point_in_any_rect(x: int, y: int, rects: list[IgnoreRect]) -> bool:
    return any(_point_in_rect(x, y, rect) for rect in rects)


def _windows_is_admin() -> bool | None:
    if os.name != "nt":
        return None
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return None


def _format_windows_error(code: int) -> str:
    if code == 0:
        return "unknown error"
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_unicode_buffer(512)
    chars = kernel32.FormatMessageW(0x00001000, None, code, 0, buf, len(buf), None)
    if chars:
        return buf.value.strip()
    return f"Win32 error {code}"


# Windows low-level hook ids (winuser.h).
_WH_KEYBOARD_LL = 13
_WH_MOUSE_LL = 14
_KEYBOARD_RESTART_COOLDOWN_S = 2.0

# Stable HOOKPROC class for probe installs. pynput binds SetWindowsHookExW.argtypes
# to *its* WINFUNCTYPE subclass; a one-off WINFUNCTYPE() here is rejected as
# "expected WinFunctionType instance instead of WinFunctionType".
_LL_HOOKPROC = ctypes.WINFUNCTYPE(
    ctypes.c_long, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p
)


def _probe_low_level_hook(hook_id: int = _WH_MOUSE_LL) -> tuple[bool, int | None]:
    """Install and remove a low-level hook to detect hook blocking.

    ``hook_id`` is ``WH_MOUSE_LL`` (14) or ``WH_KEYBOARD_LL`` (13).
    """
    if os.name != "nt":
        return True, None
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    hook_proc = _LL_HOOKPROC(lambda *_args: 0)
    set_hook = user32.SetWindowsHookExW
    prev_argtypes = getattr(set_hook, "argtypes", None)
    prev_restype = getattr(set_hook, "restype", None)
    try:
        # Temporarily own argtypes so our HOOKPROC instance type-checks even
        # after pynput has bound SetWindowsHookExW to a different HOOKPROC.
        set_hook.argtypes = (
            ctypes.c_int,
            _LL_HOOKPROC,
            ctypes.c_void_p,
            ctypes.c_uint,
        )
        set_hook.restype = ctypes.c_void_p
        hook = set_hook(int(hook_id), hook_proc, None, 0)
    finally:
        set_hook.argtypes = prev_argtypes
        set_hook.restype = prev_restype
    if not hook:
        return False, int(kernel32.GetLastError())
    user32.UnhookWindowsHookEx(hook)
    return True, None


def _focused_signals_snapshot(
    signals: dict[str, Any] | None,
) -> tuple[str, str, int | None]:
    """Return ``(focused_name, focused_value, caret_hwnd)`` from a signals dict."""
    if not isinstance(signals, dict):
        return "", "", None
    focused = signals.get("focused")
    name = ""
    value = ""
    if isinstance(focused, dict):
        name = str(focused.get("name") or "").strip()
        value = str(focused.get("value") or "")
    caret = signals.get("caret")
    hwnd: int | None = None
    if isinstance(caret, dict) and caret.get("hwnd") is not None:
        try:
            hwnd = int(caret["hwnd"])
        except (TypeError, ValueError):
            hwnd = None
    return name, value, hwnd


def _looks_like_url(value: str) -> bool:
    """True for ``scheme://...`` strings such as a browser page URL."""
    scheme, sep, _rest = value.strip().partition("://")
    return bool(sep) and scheme.isascii() and scheme.isalpha()


def _focused_is_browser_page_document(signals: dict[str, Any] | None) -> bool:
    """True when UIA focus is the browser's top-level page document.

    Chromium exposes the page as a ``Document`` control whose ``name`` is the
    page title and whose ``value`` is the page URL. That URL changes on
    navigation (link clicks, pagination, history), never from keyboard input,
    so a change there must not be recovered as typed text.

    ``Document`` alone is not enough: rich-text editors also report it, and
    their value is typed text. So when ``control_type`` is present it must be
    ``document``, and the name/URL/title pattern must match too. Without
    ``control_type`` (older signals), the pattern alone decides.
    """
    if not isinstance(signals, dict):
        return False
    name, value, _hwnd = _focused_signals_snapshot(signals)
    if not name or not _looks_like_url(value):
        return False
    foreground = signals.get("foreground")
    title = ""
    if isinstance(foreground, dict):
        title = str(foreground.get("title") or "").strip()
    # Window title is "<page title> - Google Chrome" (or another browser suffix).
    if not title or not (title == name or title.startswith(f"{name} - ")):
        return False
    focused = signals.get("focused")
    control_type = ""
    if isinstance(focused, dict):
        control_type = str(focused.get("control_type") or "").strip()
    return control_type in ("", "document")


def _typing_focus_from_settle_caret(before: Any) -> TypingFocus | None:
    """Caret focus from the pre-recovery settle sample, if the rect is usable."""
    if not isinstance(before, dict):
        return None
    caret = before.get("caret")
    if not isinstance(caret, dict):
        return None
    raw = caret.get("rect")
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        left, top, right, bottom = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    except (TypeError, ValueError):
        return None
    if right <= left or bottom <= top:
        return None
    return TypingFocus(
        point=((left + right) // 2, (top + bottom) // 2),
        rect=(left, top, right, bottom),
    )


def _missed_typing_from_uia_delta(
    baseline: dict[str, Any] | None,
    sealed_signals: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Derive missed typed text from a UIA focused-value delta.

    Returns ``(recovered_text, skip_reason)``:
    - ``(text, None)`` when recoverable typed text was found
    - ``(None, reason)`` when a miss was detected but text is unrecoverable
      (empty/masked password-style values)
    - ``(None, None)`` when there is no evidence of missed typing
    """
    if not isinstance(baseline, dict) or not isinstance(sealed_signals, dict):
        return None, None
    old_name, old_value, old_hwnd = _focused_signals_snapshot(baseline)
    new_name, new_value, new_hwnd = _focused_signals_snapshot(sealed_signals)
    same_name = bool(old_name and new_name and old_name == new_name)
    same_hwnd = old_hwnd is not None and new_hwnd is not None and old_hwnd == new_hwnd
    if not (same_name or same_hwnd):
        return None, None
    if new_value == old_value:
        return None, None
    if _focused_is_browser_page_document(sealed_signals):
        # Link clicks and in-page navigation change the page URL; not typed text.
        return None, None
    if is_masked_ocr_text(new_value):
        return None, "masked"
    if not str(new_value).strip():
        # Password / protected fields often expose empty UIA values after typing.
        return None, "empty"
    if old_value and new_value.startswith(old_value):
        typed = new_value[len(old_value) :]
    else:
        typed = new_value
    typed = str(typed)
    if not typed:
        return None, None
    return typed, None


def _listener_thread_error(
    listener: mouse.Listener | keyboard.Listener,
    *,
    timeout_s: float = 0.05,
) -> str | None:
    try:
        listener.join(timeout=timeout_s)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def _diagnose_listener_startup(
    label: str,
    listener: mouse.Listener | keyboard.Listener,
    *,
    timeout_s: float = _LISTENER_STARTUP_TIMEOUT_S,
) -> str | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not listener.is_alive():
            detail = _listener_thread_error(listener)
            if detail:
                return f"{label} listener 執行緒已結束 ({detail})"
            return f"{label} listener 執行緒已結束"
        if listener.running:
            detail = _listener_thread_error(listener)
            if detail:
                return f"{label} listener 啟動失敗 ({detail})"
            return None
        time.sleep(0.05)

    if not listener.is_alive():
        detail = _listener_thread_error(listener)
        if detail:
            return f"{label} listener 執行緒已結束 ({detail})"
        return f"{label} listener 執行緒已結束"
    if not listener.running:
        return f"{label} listener 未進入 running 狀態 (等待 {timeout_s:.1f}s 逾時)"
    return None


def _build_input_listener_error(issues: list[str]) -> str:
    lines = ["無法啟動全域輸入監聽。"]
    lines.extend(issues)

    if os.name == "nt":
        admin = _windows_is_admin()
        if admin is not None:
            lines.append(f"目前程序管理員權限：{'是' if admin else '否'}")

    lines.append(
        "可能原因：防毒軟體封鎖 keyboard/mouse hook、公司安全政策、或 listener 執行緒異常退出。"
    )
    if os.name == "nt" and _windows_is_admin() is False:
        lines.append("若僅在操作「以系統管理員執行」的程式時失敗，可嘗試以系統管理員身分執行此程式。")
    return "\n".join(lines)


def _probe_input_hooks() -> list[str]:
    """Probe WH_MOUSE_LL and WH_KEYBOARD_LL; return human-readable failure lines."""
    if os.name != "nt":
        return []
    issues: list[str] = []
    for hook_id, label in (
        (_WH_MOUSE_LL, "滑鼠 WH_MOUSE_LL"),
        (_WH_KEYBOARD_LL, "鍵盤 WH_KEYBOARD_LL"),
    ):
        ok, err_code = _probe_low_level_hook(hook_id)
        if ok:
            continue
        detail = (
            _format_windows_error(err_code)
            if err_code is not None
            else "unknown error"
        )
        issues.append(f"{label} 探測失敗：{detail}")
    return issues


def _wait_for_input_listeners(
    mouse_listener: mouse.Listener,
    keyboard_listener: keyboard.Listener,
) -> list[str]:
    issues: list[str] = []
    for label, listener in (("滑鼠", mouse_listener), ("鍵盤", keyboard_listener)):
        issue = _diagnose_listener_startup(label, listener)
        if issue:
            issues.append(issue)
    # pynput may report running=True even when SetWindowsHookEx failed; probe
    # both low-level hook ids independently and treat failures as startup errors.
    issues.extend(_probe_input_hooks())
    return issues


def _window_resolve_failure_debug(
    reason: str,
    *,
    detail: str | None = None,
) -> dict[str, Any]:
    """Minimal ``window_snapshot_debug`` when the window-step cannot finish."""
    payload: dict[str, Any] = {"resolve_failed": str(reason)}
    if detail:
        payload["resolve_failed_detail"] = str(detail)[:500]
    return payload


def _apply_next_before_to_debug(
    debug: dict[str, Any],
    windows: tuple[WindowInfo, ...] | None,
    signals: dict[str, Any] | None,
) -> None:
    """Replace the after-cache with the next gesture's before-cache.

    ``point_window`` stays from this gesture's own after sample so
    ``click_window`` still names the window that received this click.
    ``scroll`` / ``combo_value`` are kept from the settled after when the seal
    sample has none (stop/settle seals may omit those UIA fields).
    ``opener_combo`` is this gesture's own popup-opener re-read and always stays.
    """
    if windows is not None:
        debug["windows_after"] = _windows_debug_list(list(windows))
        debug["windows_after_count"] = len(windows)
    if signals is None:
        return
    merged = dict(signals)
    merged.pop("point_window", None)
    existing = debug.get("signals_after")
    if isinstance(existing, dict):
        if "point_window" in existing:
            merged["point_window"] = existing["point_window"]
        if "scroll" not in merged and "scroll" in existing:
            merged["scroll"] = existing["scroll"]
            if "scroll_source" not in merged and "scroll_source" in existing:
                merged["scroll_source"] = existing["scroll_source"]
            if "scroll_host" not in merged and "scroll_host" in existing:
                merged["scroll_host"] = existing["scroll_host"]
        if "combo_value" not in merged and "combo_value" in existing:
            merged["combo_value"] = existing["combo_value"]
        if "combo_name" not in merged and "combo_name" in existing:
            merged["combo_name"] = existing["combo_name"]
        if "opener_combo" in existing:
            merged["opener_combo"] = existing["opener_combo"]
        if "opener_date" in existing:
            merged["opener_date"] = existing["opener_date"]
    debug["signals_after"] = merged


def _xy_pair(value: Any) -> tuple[int, int] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and value[0] is not None
        and value[1] is not None
    ):
        return int(value[0]), int(value[1])
    return None


def _without_scroll_fields(signals: dict[str, Any] | None) -> dict[str, Any] | None:
    """Drop ``scroll`` so a later gesture's bar cannot become this step's after."""
    if not isinstance(signals, dict):
        return signals
    if (
        "scroll" not in signals
        and "scroll_source" not in signals
        and "scroll_host" not in signals
    ):
        return signals
    out = dict(signals)
    out.pop("scroll", None)
    out.pop("scroll_source", None)
    out.pop("scroll_host", None)
    return out


def _press_pin_xy_for_control_state(event: RecordedEvent | None) -> tuple[int, int] | None:
    """Press point of a click/hold whose control/expand state is asserted."""
    if event is None or event.kind not in (CLICK_KINDS | {"hold"}):
        return None
    cursor = event.cursor_xy
    if (
        isinstance(cursor, (list, tuple))
        and len(cursor) >= 2
        and cursor[0] is not None
        and cursor[1] is not None
    ):
        return int(cursor[0]), int(cursor[1])
    return None


def _control_state_at_press_pin(
    signals: dict[str, Any] | None,
    pin: tuple[int, int],
) -> dict[str, Any] | None:
    """Replace ``control_state`` / ``expand_state`` with a read at ``pin``.

    The next gesture's before-cache is read under the next pointer, so its
    states belong to whatever element the pointer rests on there.
    """
    out = dict(signals) if isinstance(signals, dict) else {}
    out.pop("control_state", None)
    out.pop("expand_state", None)
    try:
        sample = read_uia_fields(
            cursor_xy=pin,
            want_control=True,
            want_focused=False,
            want_scroll=False,
        )
    except Exception:
        sample = {}
    if isinstance(sample, dict):
        for key in ("control_state", "expand_state"):
            value = sample.get(key)
            if isinstance(value, str) and value:
                out[key] = value
    return out or None


def _known_scroll_axes_for_event(event: Any) -> dict[str, float]:
    """Axis keys sampled on the dragged bar (press EFP, else signals_before)."""
    efp = getattr(event, "element_from_point", None)
    if isinstance(efp, dict):
        axes = _normalize_scroll_axes(efp.get("scroll"))
        if axes:
            return axes
        # The press can land on a groove button ("Page left") with no scroll
        # in the payload. Its scrollbar parent still names the axis; do not
        # fall back to a stale ``signals_before`` from another bar.
        axis = _efp_scroll_axis(efp)
        if axis is not None:
            return {axis: 0.0}
    signals = getattr(event, "signals_before", None)
    if isinstance(signals, dict):
        return _normalize_scroll_axes(signals.get("scroll"))
    return {}


def _efp_scroll_axis(efp: dict[str, Any] | None) -> str | None:
    """Axis of the scrollbar under a press EFP (parent Name, else bbox shape)."""
    if not isinstance(efp, dict):
        return None
    parents = efp.get("parents")
    if not isinstance(parents, list):
        return None
    for parent in parents:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "") != "scrollbar":
            continue
        name = str(parent.get("name") or "").casefold()
        if "vertical" in name:
            return "vertical"
        if "horizontal" in name:
            return "horizontal"
        bbox = parent.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                width, height = int(bbox[2]), int(bbox[3])
            except (TypeError, ValueError):
                continue
            if width > 0 and height > 0:
                return "vertical" if height >= width else "horizontal"
    return None


def _scrollbar_center_from_efp(
    efp: dict[str, Any] | None,
    axes: dict[str, float],
) -> tuple[int, int] | None:
    """Center of the press-time scrollbar bbox, preferring the known axis."""
    if not isinstance(efp, dict):
        return None
    parents = efp.get("parents")
    if not isinstance(parents, list):
        return None
    preferred: tuple[int, int] | None = None
    fallback: tuple[int, int] | None = None
    for parent in parents:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "") != "scrollbar":
            continue
        bbox = parent.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        x, y, width, height = (
            int(bbox[0]),
            int(bbox[1]),
            int(bbox[2]),
            int(bbox[3]),
        )
        if width <= 0 or height <= 0:
            continue
        center = (x + width // 2, y + height // 2)
        name = str(parent.get("name") or "").casefold()
        if "vertical" in axes and "vertical" in name:
            return center
        if "horizontal" in axes and "horizontal" in name:
            return center
        if preferred is None and (
            ("vertical" in axes and height >= width)
            or ("horizontal" in axes and width > height)
        ):
            preferred = center
        if fallback is None:
            fallback = center
    return preferred or fallback


def _event_targets_scrollbar(event: Any) -> bool:
    """True when press ElementFromPoint landed on a scrollbar or its thumb."""
    efp = getattr(event, "element_from_point", None)
    if not isinstance(efp, dict):
        return False
    if str(efp.get("control_type") or "") in {"thumb", "scrollbar"}:
        return True
    parents = efp.get("parents")
    if not isinstance(parents, list):
        return False
    return any(
        isinstance(parent, dict) and str(parent.get("control_type") or "") == "scrollbar"
        for parent in parents
    )


def _needs_scroll_reread(event: Any) -> bool:
    """Drag/wheel, or a click/hold whose press hit the bar (track jump, short thumb drag)."""
    kind = getattr(event, "kind", None)
    if kind in SCROLL_POSITION_KINDS:
        return True
    return (kind in CLICK_KINDS or kind == "hold") and _event_targets_scrollbar(event)


def _scroll_gesture_debug(event: Any) -> dict[str, Any]:
    """Debug keys marking a click/hold whose press hit a scrollbar part.

    The verify builder only sees signals and ``kind``, so it cannot tell a
    scrollbar press from any other click. Wheel ``scroll`` and ``drag`` already
    assert scroll position and are not flagged.
    """
    kind = getattr(event, "kind", None)
    if not (kind in CLICK_KINDS or kind == "hold"):
        return {}
    if not _event_targets_scrollbar(event):
        return {}
    return {
        "scroll_gesture": True,
        "scroll_gesture_axes": sorted(_known_scroll_axes_for_event(event)),
    }


def _scroll_reread_points(event: Any) -> list[tuple[int, int]]:
    """Points that can still hit the dragged bar after the thumb moves.

    Press first (release often leaves the track). Then release, where the
    thumb rests on a completed drag. Then the press-time bar center, for a
    groove hit when neither endpoint is on the thumb.
    """
    if not _needs_scroll_reread(event):
        return []
    points: list[tuple[int, int]] = []
    press = _xy_pair(getattr(event, "cursor_xy", None))
    if press is not None:
        points.append(press)
    release = _xy_pair(getattr(event, "end_xy", None))
    if release is not None and release not in points:
        points.append(release)
    center = _scrollbar_center_from_efp(
        getattr(event, "element_from_point", None)
        if isinstance(getattr(event, "element_from_point", None), dict)
        else None,
        _known_scroll_axes_for_event(event),
    )
    if center is not None and center not in points:
        points.append(center)
    return points


def _signals_scroll_matches_event(
    signals: dict[str, Any] | None,
    event: Any,
) -> bool:
    """True when ``signals`` carries scroll on the bar this gesture dragged."""
    have = _normalize_scroll_axes(
        signals.get("scroll") if isinstance(signals, dict) else None
    )
    if not have:
        return False
    known = _known_scroll_axes_for_event(event)
    if not known:
        return True
    return bool(set(known) & set(have))


def _event_press_epoch(event: Any) -> float | None:
    """Wall-clock press time of ``event`` (its ``timestamp_utc``)."""
    raw = getattr(event, "timestamp_utc", None)
    if not isinstance(raw, str) or not raw:
        return None
    try:
        from datetime import datetime

        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return None


def _efp_known_scroll_axes(event: Any) -> set[str]:
    """Axes named by the press ElementFromPoint itself (not the settle cache)."""
    efp = getattr(event, "element_from_point", None)
    if not isinstance(efp, dict):
        return set()
    axes = _normalize_scroll_axes(efp.get("scroll"))
    if axes:
        return set(axes)
    axis = _efp_scroll_axis(efp)
    return {axis} if axis else set()


_SCROLL_REREAD_MAX_UIA_POINTS = 2


def _event_before_scroll_source(event: Any) -> str | None:
    """``scroll_source`` of this gesture's before sample, when it carries scroll."""
    candidates: list[Any] = [getattr(event, "signals_before", None)]
    debug = getattr(event, "window_snapshot_debug", None)
    if isinstance(debug, dict):
        candidates.append(debug.get("signals_before"))
    for signals in candidates:
        if not isinstance(signals, dict) or "scroll" not in signals:
            continue
        source = signals.get("scroll_source")
        if isinstance(source, str) and source.strip():
            return source.strip()
    return None


def _event_before_scroll_host(event: Any) -> dict[str, Any] | None:
    """``scroll_host`` of this gesture's before sample, when present."""
    from src.recorder.scroll_host import normalize_scroll_host

    candidates: list[Any] = [getattr(event, "signals_before", None)]
    debug = getattr(event, "window_snapshot_debug", None)
    if isinstance(debug, dict):
        candidates.append(debug.get("signals_before"))
    for signals in candidates:
        if not isinstance(signals, dict):
            continue
        host = normalize_scroll_host(signals.get("scroll_host"))
        if host is not None:
            return host
    return None


def _scroll_reread_sample_accepted(
    sample: dict[str, Any] | None,
    event: Any,
) -> bool:
    """True when ``sample`` names an axis that belongs to this gesture's bar."""
    if not isinstance(sample, dict):
        return False
    axes = _normalize_scroll_axes(sample.get("scroll"))
    if not axes:
        return False
    # Only the press target itself says which bar was dragged; the settle
    # cache's axis can belong to whatever the pointer hovered earlier.
    efp_axes = _efp_known_scroll_axes(event)
    return not (efp_axes and not (efp_axes & set(axes)))


def _reread_event_scroll(
    event: Any,
    *,
    allow_uia: bool = True,
    next_event: Any = None,
    not_after: float | None = None,
) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """Read this gesture's bar. Skip samples that only name another axis.

    Completed reads near the press/release points come first: they cost no
    UIA call, and the shared UIA queue can be backlogged for seconds. Only
    then ask UIA again (``allow_uia``): the recorded ``scroll_host`` from
    ``signals_before`` first (same resolve path as replay), then at most two
    press/release points.

    With ``next_event`` (a later recorded gesture), only reads from before its
    press count, and no live UIA call is made: the bar may already have moved.
    If no such read exists, the next gesture's press-time scroll on the same
    axis is this gesture's end value.

    Returns ``(sample, point)``. An empty sample means keep any scroll the
    step already stored, rather than a later gesture's bar.
    """
    from src.recorder.verify_signals import _log_scroll_host

    points = _scroll_reread_points(event)
    next_press = _event_press_epoch(next_event) if next_event is not None else None
    if next_press is not None:
        not_after = next_press if not_after is None else min(not_after, next_press)
    if not_after is not None:
        allow_uia = False
    before_source = _event_before_scroll_source(event)
    before_host = _event_before_scroll_host(event)
    observed = latest_scroll_observation(
        points,
        not_before=_event_press_epoch(event),
        not_after=not_after,
        axes=_efp_known_scroll_axes(event) or None,
        # Same metric as the before value, so the pair is comparable.
        prefer_source=before_source if isinstance(before_source, str) else None,
    )
    if observed is None and not_after is not None:
        next_efp = getattr(next_event, "element_from_point", None)
        next_axes = _normalize_scroll_axes(
            next_efp.get("scroll") if isinstance(next_efp, dict) else None
        )
        wanted = _efp_known_scroll_axes(event)
        if next_axes and (not wanted or wanted & set(next_axes)):
            next_source = next_efp.get("scroll_source")
            observed = (
                {a: v for a, v in next_axes.items() if not wanted or a in wanted},
                next_source if isinstance(next_source, str) else None,
                None,
                None,
            )
    if observed is not None:
        obs_axes, obs_source, obs_xy, _obs_target = observed
        sample: dict[str, Any] = {"scroll": obs_axes}
        if obs_source:
            sample["scroll_source"] = obs_source
        obs_host = latest_scroll_host(
            [obs_xy] if obs_xy is not None else points,
            not_before=_event_press_epoch(event),
            not_after=not_after,
            axes=set(obs_axes),
        )
        if obs_host is not None:
            sample["scroll_host"] = obs_host
        elif before_host is not None:
            sample["scroll_host"] = before_host
        return sample, obs_xy
    if not allow_uia:
        _log_scroll_host(
            "scroll after reread empty: no completed observation near "
            f"press/release; allow_uia=False host="
            f"{'yes' if before_host else 'no'} points={points!r}"
        )
        return {}, None
    # Prefer the recorded host: after a content-area / Chrome side-panel drag
    # the press pixel can land on an overlay or a non-scrollable sibling, while
    # the host chain still resolves the same scrollable element as before.
    if before_host is not None:
        host_point = points[0] if points else None
        try:
            sample = read_scroll_sample(
                cursor_xy=host_point,
                scroll_host=before_host,
            )
        except Exception:
            sample = {}
        if _scroll_reread_sample_accepted(sample, event):
            if "scroll_host" not in sample:
                sample = dict(sample)
                sample["scroll_host"] = before_host
            axes = _normalize_scroll_axes(sample.get("scroll"))
            _log_scroll_host(
                f"scroll after reread via host axes={sorted(axes)}"
            )
            return sample, host_point
        _log_scroll_host(
            "scroll after reread host miss; falling back to point walk"
        )
    points = points[:_SCROLL_REREAD_MAX_UIA_POINTS]
    for point in points:
        try:
            sample = read_scroll_sample(cursor_xy=point)
        except Exception:
            sample = {}
        if not _scroll_reread_sample_accepted(sample, event):
            continue
        return sample, point
    _log_scroll_host(
        "scroll after reread empty: host="
        f"{'yes' if before_host else 'no'} points={points!r}"
    )
    return {}, None

def _replace_scroll_from_reread(
    signals: dict[str, Any] | None,
    event: Any,
    *,
    allow_uia: bool = True,
    next_event: Any = None,
    not_after: float | None = None,
) -> dict[str, Any] | None:
    """Attach a same-bar reread. ``signals`` should already lack foreign scroll."""
    sample, point = _reread_event_scroll(
        event, allow_uia=allow_uia, next_event=next_event, not_after=not_after
    )
    source = sample.get("scroll_source") if isinstance(sample, dict) else None
    host = sample.get("scroll_host") if isinstance(sample, dict) else None
    merged = _merge_scroll_into_signals(
        signals,
        sample.get("scroll") if isinstance(sample, dict) else None,
        scroll_source=str(source) if isinstance(source, str) else None,
        scroll_host=host if isinstance(host, dict) else None,
    )
    if (
        point is not None
        and isinstance(merged, dict)
        and "scroll" in merged
    ):
        merged = _canonicalize_signals_scroll(merged, cursor_xy=point) or merged
    return merged


def _click_pin_xy_for_event(event: RecordedEvent) -> tuple[int, int] | None:
    """Press point for combo-owned click re-sample on seal/stop."""
    if event.kind not in CLICK_KINDS:
        return None
    cursor = event.cursor_xy
    if (
        isinstance(cursor, (list, tuple))
        and len(cursor) >= 2
        and cursor[0] is not None
        and cursor[1] is not None
    ):
        return int(cursor[0]), int(cursor[1])
    return None


def _merge_combo_into_signals(
    signals: dict[str, Any] | None,
    sample: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Attach ``combo_value`` / ``combo_name`` from a combo sample onto signals.

    Never keeps combo fields when ``point_window`` is an open ComboLBox.
    """
    from src.recorder.verify_signals import point_window_is_combolbox

    host = strip_combo_if_combolbox(signals) if isinstance(signals, dict) else signals
    if point_window_is_combolbox(host if isinstance(host, dict) else None):
        return host
    if not isinstance(sample, dict):
        return host
    value = sample.get("combo_value")
    name = sample.get("combo_name")
    if not isinstance(value, str) and not (
        isinstance(name, str) and name.strip()
    ):
        return host
    out = dict(host) if isinstance(host, dict) else {}
    if isinstance(value, str):
        out["combo_value"] = value
    if isinstance(name, str) and name.strip():
        out["combo_name"] = name
    out = strip_combo_if_combolbox(out) or out
    note_committed_combo_from_signals(out)
    return out


def _normalize_scroll_axes(scroll: Any) -> dict[str, float]:
    """Normalize a scroll sample to ``{vertical|horizontal: float}``.

    Accepts an axis dict or a legacy bare number (mapped to ``vertical``).
    """
    if isinstance(scroll, dict):
        out: dict[str, float] = {}
        for axis in ("vertical", "horizontal"):
            raw = scroll.get(axis)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                out[axis] = float(raw)
        return out
    if isinstance(scroll, (int, float)) and not isinstance(scroll, bool):
        return {"vertical": float(scroll)}
    return {}


def _merge_scroll_into_signals(
    signals: dict[str, Any] | None,
    scroll: Any,
    *,
    scroll_source: str | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Attach non-empty axis values onto a fast/seal signal sample.

    ``scroll`` may be an axis dict or a legacy float/int RangeValue sample.
    ``scroll_host`` is the element that supplied it (identity + parent chain).
    """
    axes = _normalize_scroll_axes(scroll)
    if not axes:
        return signals
    out = dict(signals) if isinstance(signals, dict) else {}
    out["scroll"] = axes
    if isinstance(scroll_source, str) and scroll_source.strip():
        out["scroll_source"] = scroll_source.strip()
    if isinstance(scroll_host, dict) and scroll_host:
        out["scroll_host"] = dict(scroll_host)
    else:
        out.pop("scroll_host", None)
    return out


def _signals_have_scroll(signals: dict[str, Any] | None) -> bool:
    """True when ``signals`` already carries a usable scroll before/after sample."""
    if not isinstance(signals, dict):
        return False
    return bool(_normalize_scroll_axes(signals.get("scroll")))


def _merge_idle_efp_scroll_into_signals(
    signals: dict[str, Any] | None,
    idle: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Copy idle-EFP ``scroll`` / ``scroll_source`` into press signals (hook-safe)."""
    if not isinstance(idle, dict):
        return signals
    source = idle.get("scroll_source")
    return _merge_scroll_into_signals(
        signals,
        idle.get("scroll"),
        scroll_source=str(source) if isinstance(source, str) else None,
    )


def _canonicalize_signals_scroll(
    signals: dict[str, Any] | None,
    *,
    cursor_xy: tuple[int, int] | None,
) -> dict[str, Any] | None:
    """Replace scroll with the discrete SetScrollPercent readback when present.

    RangeValue-sourced raw Values are left unchanged (no percent canonicalize).
    """
    if not isinstance(signals, dict) or "scroll" not in signals:
        return signals
    source = signals.get("scroll_source")
    source_s = str(source).strip() if isinstance(source, str) else None
    landed = canonicalize_scroll_percents(
        cursor_xy=cursor_xy,
        scroll=signals.get("scroll") if isinstance(signals.get("scroll"), dict) else None,
        scroll_source=source_s,
    )
    if not landed:
        return signals
    out = dict(signals)
    out["scroll"] = landed
    return out


class RecordingSession:
    """Capture desktop input events with per-event screenshots."""

    def __init__(self, runs_root: Path | None = None) -> None:
        settings = load_settings()
        self._runs_root = Path(runs_root or settings.recordings_dir)
        self._lock = threading.Lock()
        self._accepting_input = False
        self._run_dir: Path | None = None
        self._run_id: str | None = None
        self._events: list[RecordedEvent] = []
        self._next_index = 1
        self._started_at: str | None = None
        self._ignore_rect_provider: IgnoreRectProvider | None = None
        self._suppress_hotkey_keys = False
        self._mouse_listener: mouse.Listener | None = None
        self._keyboard_listener: keyboard.Listener | None = None
        self._pressed_modifiers: set[str] = set()
        self._hardware_key_presses: deque[_HardwareKeySample] = deque()
        self._pending_click_timer: threading.Timer | None = None
        self._pending_click_coords: tuple[int, int, str] | None = None
        self._pending_click_down_at: float | None = None
        self._pending_click_timestamp_utc: str | None = None
        self._pending_click_modifiers: list[str] | None = None
        # Reserved at mouse-down so keyboard events during the press sort after
        # the eventual click/hold/drag (index assigned at up used to invert order).
        self._pending_click_event_index: int | None = None
        self._left_button_down = False
        self._left_press_dragging = False
        self._last_move_xy: tuple[int, int] | None = None
        self._pending_screenshot: tuple[str, int, tuple[int, int]] | None = None
        self._pending_drag_end_captures: dict[int, tuple[str, int, tuple[int, int]]] | None = None
        self._pending_windows_before: tuple[WindowInfo, ...] | None = None
        self._pending_click_window: ClickWindowInfo | None = None
        # Generation tokens so deferred press captures stay tied to the gesture that
        # enqueued them (hook thread must not wait on mss/UIA).
        self._left_press_seq: int = 0
        self._right_press_seq: int = 0
        self._left_press_captures: dict[
            int, tuple[tuple[str, int, tuple[int, int]] | None, tuple[WindowInfo, ...] | None]
        ] = {}
        self._right_press_captures: dict[
            int, tuple[tuple[str, int, tuple[int, int]] | None, tuple[WindowInfo, ...] | None]
        ] = {}
        self._left_press_click_windows: dict[int, ClickWindowInfo | None] = {}
        self._right_press_click_windows: dict[int, ClickWindowInfo | None] = {}
        # Press-time FindAll caches removed (Phase 2); slots stay None.
        self._left_press_uia: dict[int, dict[str, Any] | None] = {}
        self._right_press_uia: dict[int, dict[str, Any] | None] = {}
        # Feasibility: ElementFromPoint Name/Value probed on the capture worker
        # at pending press (never on the mouse hook).
        self._left_press_efp: dict[int, dict[str, Any] | None] = {}
        self._right_press_efp: dict[int, dict[str, Any] | None] = {}
        # Pre-click idle EFP latched on the press hook when near press xy.
        self._left_press_efp_idle: dict[int, dict[str, Any] | None] = {}
        self._right_press_efp_idle: dict[int, dict[str, Any] | None] = {}
        # Drag emit waits for window-step before notifying vision (end_uia unused).
        self._uia_notify_wait: dict[int, int] = {}
        self._drag_end_captures: dict[int, dict[int, tuple[str, int, tuple[int, int]]]] = {}
        self._pending_right_coords: tuple[int, int] | None = None
        self._pending_right_down_at: float | None = None
        self._pending_right_timestamp_utc: str | None = None
        self._pending_right_modifiers: list[str] | None = None
        self._pending_right_screenshot: tuple[str, int, tuple[int, int]] | None = None
        self._pending_right_windows_before: tuple[WindowInfo, ...] | None = None
        self._pending_right_click_window: ClickWindowInfo | None = None
        self._pending_text_chars: list[str] = []
        self._pending_text_caret: int = 0
        self._pending_text_meta: dict[str, Any] | None = None
        # Burst IME summary while buffering typed chars (None = not yet sampled).
        self._pending_ime_saw_chinese: bool | None = None
        self._pending_ime_lang_id: int | None = None
        # Last known IME 中/英 mode for the foreground thread (None = unknown).
        self._last_ime_chinese: bool | None = None
        self._last_ime_lang_id: int | None = None
        self._paste_seq: int = 0
        # Empty-field frame captured after focus settles (click/Tab/etc.), consumed
        # as the text_input before-shot so we do not race the first typed glyph.
        self._pending_pre_type_screenshot: _PendingPreTypeShot | None = None
        # Settled frame for the next key_press before-shot (cannot capture on LL hook).
        self._pending_pre_key_screenshot: _PendingPreTypeShot | None = None
        self._pending_pre_key_timer: threading.Timer | None = None
        # Chinese IME Enter: delay flush until composition commits, then seal.
        self._pending_ime_commit_timer: threading.Timer | None = None
        # Serialize settle ticks (timer thread) vs cancel/start (capture worker).
        self._before_shot_stop = threading.Event()
        self._before_shot_thread: threading.Thread | None = None
        # Event JSON is patched by the probe timer and by per-step window threads.
        self._event_file_lock = threading.Lock()
        self._window_step_threads: list[threading.Thread] = []
        # text_input vision notify waits until the window step writes signals_after.
        self._pending_text_notify: set[int] = set()
        # Latest event whose after-cache is still the 0.25s sample. The next
        # gesture replaces it with the settle cache copied as that gesture's before.
        self._after_owner_index: int | None = None
        self._after_seals: dict[
            int, tuple[tuple[WindowInfo, ...] | None, dict[str, Any] | None]
        ] = {}
        # Latest finished before-shot per physical monitor (raw RGB in memory).
        # The hook pins by frame_id; the worker JPEG-encodes on adopt.
        # ``_last_settle_frame`` is the most recently published entry (any monitor).
        # The settle probe does not write these.
        self._last_settle_frames: dict[int, _RawBeforeShot] = {}
        self._last_settle_frame: _RawBeforeShot | None = None
        self._before_shot_rr_index: int = 0
        self._settle_pins: dict[int, int] = {}
        self._before_shot_frame_id: int = 0
        # Monitor rectangles so a click can match a settle sample without grabbing.
        self._pre_click_monitors: tuple[tuple[int, int, int, int, int], ...] = ()
        self._pre_click_stop = threading.Event()
        # Window list and UI Automation. Separate from the settle-probe timer.
        self._pre_click_context_thread: threading.Thread | None = None
        self._context_epoch = 0
        self._window_refresh_lock = threading.Lock()
        # Top-level windows captured with that frame; mouse-down reuses this as
        # windows_before so EnumWindows never runs on the LL hook.
        self._last_settle_windows: tuple[WindowInfo, ...] | None = None
        self._last_settle_signals: dict[str, Any] | None = None
        # First scan of a recording. Hooks start before it finishes; an action
        # that latched an empty cache uses this list once the worker reaches it.
        self._settle_windows_ready = threading.Event()
        self._start_windows: tuple[WindowInfo, ...] | None = None
        self._start_signals: dict[str, Any] | None = None
        self._slow_signal_mono: float = 0.0
        self._left_press_signals: dict[int, dict[str, Any] | None] = {}
        # Wall time of each left press, so a step's after-read can be bounded by
        # the next press even before that next step is recorded.
        self._left_press_walls: list[float] = []
        # Wall time of each left release. A scroll read taken before the previous
        # release may predate that gesture's drag, so it is no "before" for the
        # next press.
        self._left_release_walls: list[float] = []
        self._right_press_signals: dict[int, dict[str, Any] | None] = {}
        self._pending_signals_before: dict[str, Any] | None = None
        self._pending_right_signals_before: dict[str, Any] | None = None
        self._last_pointer_cursor_xy: tuple[int, int] | None = None
        # UIA focused snapshot from the last gesture boundary; used to recover
        # typing when WH_KEYBOARD_LL silently stops delivering key callbacks.
        self._focus_baseline_signals: dict[str, Any] | None = None
        # Name of the list_item under the latest left press (idle EFP). A pick
        # rewrites the owning field's value without keystrokes.
        self._last_press_list_item_name: str | None = None
        self._focus_baseline_list_item_name: str | None = None
        # Cursor of the last combobox press, as seen by the window-step worker.
        self._popup_opener_combo_xy: tuple[int, int] | None = None
        # Cursor + Name of the last date-input press (its picker popup's opener).
        self._popup_opener_date: tuple[tuple[int, int], str] | None = None
        self._keys_seen_since_last_gesture: bool = False
        self._last_key_callback_monotonic: float | None = None
        self._keyboard_restart_mono: float | None = None
        self._event_queue: queue.Queue[object] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._on_event: Callable[[RecordedEvent], None] | None = None
        # Optional Esc handler (e.g. mid-replay re-record cancel) — no second hook.
        self._on_escape_cancel: Callable[[], None] | None = None
        # Settle-UIA LED + idle ElementFromPoint label (hub marshals to Tk).
        self._on_uia_status: Callable[[dict[str, Any]], None] | None = None
        self._uia_status_state: str = "red"
        self._uia_status_after_index: int | None = None
        self._uia_status_efp_name: str = ""
        self._uia_status_efp_value: str = ""
        self._uia_status_efp_control_type: str = ""
        self._uia_status_efp_scroll: str = ""
        self._uia_status_efp_pending: bool = False
        self._uia_status_efp_parent: str = ""
        # Active background UIA work for the LED strip (EFP).
        # Insertion-ordered; keys are short labels shown on the overlay.
        self._uia_bg_active: dict[str, bool] = {}
        self._idle_efp_generation: int = 0
        self._idle_efp_timer: threading.Timer | None = None
        # Last idle probe used to re-evaluate LED after EFP.
        self._idle_efp_cursor_xy: tuple[int, int] | None = None
        self._idle_efp_probed_name: str = ""
        self._idle_efp_probed_value: str = ""
        self._idle_efp_probed_control_type: str = ""
        # Full idle ElementFromPoint payload for press-time EFP fallback.
        self._idle_efp_payload: dict[str, Any] | None = None
        self._finalizing = False
        # True when ``start()`` created a new folder; empty stop may delete it.
        # Continue-into-existing recordings keep the folder even with no new steps.
        self._created_run_dir = False

    def set_on_event(self, callback: Callable[[RecordedEvent], None] | None) -> None:
        self._on_event = callback

    def set_on_escape_cancel(
        self, callback: Callable[[], None] | None
    ) -> None:
        """When set, Esc invokes ``callback`` instead of recording a key_press."""
        with self._lock:
            self._on_escape_cancel = callback

    def set_on_uia_status(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Receive settle-UIA LED state and idle ElementFromPoint Name/Value."""
        self._on_uia_status = callback

    def is_active(self) -> bool:
        with self._lock:
            return self._accepting_input

    def is_finalizing(self) -> bool:
        with self._lock:
            return self._finalizing

    def event_count(self) -> int:
        with self._lock:
            return len(self._events)

    def run_dir(self) -> Path | None:
        with self._lock:
            return self._run_dir

    def start(
        self,
        *,
        ignore_rect: tuple[int, int, int, int] | None = None,
        ignore_rect_provider: IgnoreRectProvider | None = None,
        existing_run_dir: Path | None = None,
    ) -> Path:
        if ignore_rect_provider is not None:
            provider = ignore_rect_provider
        elif ignore_rect is not None:
            provider = lambda rect=ignore_rect: rect
        else:
            provider = lambda: None

        with self._lock:
            if self._accepting_input:
                raise RuntimeError("Recording is already active")
            if existing_run_dir is not None:
                run_dir = Path(existing_run_dir)
                if not run_dir.is_dir():
                    raise RuntimeError(f"Recording folder not found: {run_dir}")
                run_id = run_dir.name
                (run_dir / "events").mkdir(exist_ok=True)
                (run_dir / "screenshots").mkdir(exist_ok=True)
                (run_dir / "yolo_ocr").mkdir(exist_ok=True)
                next_index = next_recording_event_index(run_dir)
                session = read_json(run_dir / "session.json", {})
                started_at = utc_now_iso()
                if isinstance(session, dict):
                    raw_started = session.get("started_at_utc")
                    if isinstance(raw_started, str) and raw_started.strip():
                        started_at = raw_started.strip()
                    raw_run_id = session.get("run_id")
                    if isinstance(raw_run_id, str) and raw_run_id.strip():
                        run_id = raw_run_id.strip()
                created_run_dir = False
            else:
                run_id = unique_run_folder_name("recording")
                run_dir = self._runs_root / run_id
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "events").mkdir(exist_ok=True)
                (run_dir / "screenshots").mkdir(exist_ok=True)
                (run_dir / "yolo_ocr").mkdir(exist_ok=True)
                next_index = 1
                started_at = utc_now_iso()
                created_run_dir = True
            self._run_dir = run_dir
            self._run_id = run_id
            self._events = []
            self._next_index = next_index
            self._started_at = started_at
            self._created_run_dir = created_run_dir
            self._ignore_rect_provider = provider
            self._accepting_input = False
            self._pressed_modifiers = set()
            self._hardware_key_presses.clear()
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._pending_click_event_index = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            self._pending_screenshot = None
            self._pending_drag_end_captures = None
            self._pending_windows_before = None
            self._pending_click_window = None
            self._left_press_seq = 0
            self._right_press_seq = 0
            self._left_press_captures = {}
            self._right_press_captures = {}
            self._left_press_click_windows = {}
            self._right_press_click_windows = {}
            self._left_press_uia = {}
            self._right_press_uia = {}
            self._left_press_efp = {}
            self._right_press_efp = {}
            self._left_press_efp_idle = {}
            self._right_press_efp_idle = {}
            self._uia_notify_wait = {}
            self._drag_end_captures = {}
            self._pending_right_coords = None
            self._pending_right_down_at = None
            self._pending_right_timestamp_utc = None
            self._pending_right_modifiers = None
            self._pending_right_screenshot = None
            self._pending_right_windows_before = None
            self._pending_right_click_window = None
            self._pending_text_chars = []
            self._pending_text_caret = 0
            self._pending_text_meta = None
            self._pending_ime_saw_chinese = None
            self._pending_ime_lang_id = None
            self._last_ime_chinese = None
            self._last_ime_lang_id = None
            self._paste_seq = 0
            self._pending_pre_type_screenshot = None
            self._pending_pre_key_screenshot = None
            self._cancel_pre_key_settle_timer_locked()
            self._cancel_ime_commit_timer_locked()
            self._before_shot_stop.clear()
            self._before_shot_thread = None
            self._window_step_threads = []
            self._pending_text_notify = set()
            self._last_settle_frames = {}
            self._last_settle_frame = None
            self._before_shot_rr_index = 0
            self._settle_pins = {}
            self._before_shot_frame_id = 0
            self._last_settle_windows = None
            self._last_settle_signals = None
            self._start_windows = None
            self._start_signals = None
            self._settle_windows_ready.clear()
            self._slow_signal_mono = 0.0
            self._left_press_signals = {}
            self._left_press_walls = []
            self._left_release_walls = []
            self._right_press_signals = {}
            self._pending_signals_before = None
            self._pending_right_signals_before = None
            self._pre_click_monitors = ()
            self._last_pointer_cursor_xy = None
            self._uia_status_state = "red"
            self._uia_status_after_index = None
            self._uia_status_efp_name = ""
            self._uia_status_efp_value = ""
            self._uia_status_efp_control_type = ""
            self._uia_status_efp_scroll = ""
            self._uia_status_efp_pending = False
            self._uia_status_efp_parent = ""
            self._uia_bg_active = {}
            self._idle_efp_generation = 0
            self._idle_efp_cursor_xy = None
            self._idle_efp_probed_name = ""
            self._idle_efp_probed_value = ""
            self._idle_efp_probed_control_type = ""
            self._idle_efp_payload = None
            idle_timer = self._idle_efp_timer
            self._idle_efp_timer = None
            pending = self._pending_click_timer
            self._pending_click_timer = None
            self._event_queue = queue.Queue()

        if idle_timer is not None:
            idle_timer.cancel()
        if pending is not None:
            pending.cancel()

        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="screen-recorder-worker",
            daemon=True,
        )
        self._worker_thread.start()
        self._emit_uia_status(state="red", bg_clear=True)

        # Snapshot stays the first worker job. Hooks do not wait for it.
        self._enqueue(_DeferredCaptureJob(action="seed_settle_windows"))
        with self._lock:
            self._accepting_input = True

        self._start_pre_click_pump()
        self._start_before_shot_loop()

        self._mouse_listener = mouse.Listener(
            on_click=self._on_mouse_click,
            on_scroll=self._on_mouse_scroll,
            on_move=self._on_mouse_move,
        )
        self._keyboard_listener = keyboard.Listener(
            on_press=self._on_key_press,
            on_release=self._on_key_release,
            win32_event_filter=self._on_win32_key_filter,
        )
        self._mouse_listener.start()
        self._keyboard_listener.start()

        listener_issues = _wait_for_input_listeners(
            self._mouse_listener,
            self._keyboard_listener,
        )
        if listener_issues:
            error_message = _build_input_listener_error(listener_issues)
            self.stop()
            raise RuntimeError(error_message)

        self._log(
            run_dir,
            "recording continued" if existing_run_dir is not None else "recording started",
        )
        return run_dir

    def begin_stop(self) -> Path | None:
        """Stop capturing input and return promptly; call ``finalize_stop`` to finish."""
        listeners: list[mouse.Listener | keyboard.Listener] = []
        with self._lock:
            if self._finalizing:
                return self._run_dir
            if not self._accepting_input and self._run_dir is None:
                return None
            self._accepting_input = False
            self._finalizing = True
            self._on_escape_cancel = None
            if self._mouse_listener is not None:
                listeners.append(self._mouse_listener)
                self._mouse_listener = None
            if self._keyboard_listener is not None:
                listeners.append(self._keyboard_listener)
                self._keyboard_listener = None
            run_dir = self._run_dir
            pending = self._pending_click_timer
            pending_coords = self._pending_click_coords
            pending_down_at = self._pending_click_down_at
            left_press_dragging = self._left_press_dragging
            last_move_xy = self._last_move_xy
            pending_right_coords = self._pending_right_coords
            pending_right_down_at = self._pending_right_down_at
            if pending_coords is not None:
                press_windows = self._pending_windows_before
                press_signals = self._pending_signals_before
            else:
                press_windows = self._pending_right_windows_before
                press_signals = self._pending_right_signals_before
            self._pending_click_timer = None
            self._cancel_idle_efp_timer_locked()
            self._bump_idle_efp_generation_locked()

        self._stop_pre_click_pump(invalidate_context=True)
        self._stop_before_shot_loop()

        # A pending click/drag/right-click is flushed next and has already been
        # delivered. Seal the text after-sample from that press copy so a cache
        # refresh cannot give the typing step a different foreground.
        following_gesture = pending_coords is not None or pending_right_coords is not None
        # Drop a pending Chinese-IME Enter delay; stop must not leave text hanging.
        self._cancel_ime_commit_timer()
        stop_signals = press_signals if following_gesture else self._cached_signals_before()
        self._recover_missed_text_before_flush(stop_signals)
        self._flush_pending_text_input(
            seal_after_to_cache=following_gesture,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=following_gesture,
        )
        if pending is not None:
            pending.cancel()
        if left_press_dragging and pending_coords is not None and last_move_xy is not None:
            sx, sy, button = pending_coords
            ex, ey = last_move_xy
            if abs(sx - ex) > _DRAG_THRESHOLD_PX or abs(sy - ey) > _DRAG_THRESHOLD_PX:
                self._flush_pending_drag(sx, sy, ex, ey, button)
            else:
                hold_duration = (
                    time.monotonic() - pending_down_at if pending_down_at is not None else 0.0
                )
                if hold_duration >= _HOLD_THRESHOLD_S:
                    self._flush_pending_hold(
                        sx, sy, button, hold_duration, release_xy=(ex, ey)
                    )
                else:
                    self._flush_pending_click(sx, sy, button)
        elif pending_coords is not None:
            x, y, button = pending_coords
            hold_duration = (
                time.monotonic() - pending_down_at if pending_down_at is not None else 0.0
            )
            if hold_duration >= _HOLD_THRESHOLD_S:
                self._flush_pending_hold(x, y, button, hold_duration)
            else:
                self._flush_pending_click(x, y, button)

        if pending_right_coords is not None:
            rx, ry = pending_right_coords
            right_hold = (
                time.monotonic() - pending_right_down_at
                if pending_right_down_at is not None
                else 0.0
            )
            if right_hold >= _HOLD_THRESHOLD_S:
                self._flush_pending_right(rx, ry, kind="hold", duration_seconds=right_hold)
            else:
                self._flush_pending_right(rx, ry, kind="right_click")

        with self._lock:
            leftover_drag_end = self._pending_drag_end_captures
            self._pending_drag_end_captures = None
            stale_right, pending_right_shot = self._clear_pending_right_gesture_locked(
                discard_capture=True,
            )
            self._pending_screenshot = None
            self._pending_windows_before = None
            self._pending_signals_before = None
            self._pending_click_window = None
            self._pending_click_event_index = None
            leftover_pre_type = self._pending_pre_type_screenshot
            self._pending_pre_type_screenshot = None
            leftover_pre_key = self._pending_pre_key_screenshot
            self._pending_pre_key_screenshot = None
            self._cancel_pre_key_settle_timer_locked()
            self._cancel_ime_commit_timer_locked()
        _discard_pending_drag_end_capture_files(leftover_drag_end)
        self._discard_press_capture_entry(stale_right)
        if pending_right_shot is not None:
            right_pending = Path(pending_right_shot[0])
            if right_pending.is_file():
                try:
                    right_pending.unlink()
                except OSError:
                    pass
        if leftover_pre_type is not None:
            pending_pre = Path(leftover_pre_type.path)
            if pending_pre.is_file():
                try:
                    pending_pre.unlink()
                except OSError:
                    pass
        if leftover_pre_key is not None:
            pending_key = Path(leftover_pre_key.path)
            if pending_key.is_file():
                try:
                    pending_key.unlink()
                except OSError:
                    pass

        for listener in listeners:
            try:
                listener.stop()
            except Exception:
                pass

        # Keep the settle probe running through finalize so the last action can
        # match samples against ``final_after`` (do not cancel here).
        self._event_queue.put(_QUEUE_SENTINEL)
        return run_dir

    def finalize_stop(
        self,
        *,
        on_after_screenshot: Callable[[], None] | None = None,
    ) -> Path | None:
        """Wait for queued events, capture final screenshot, and write session artifacts.

        ``on_after_screenshot`` runs on this thread immediately after the final-after
        frame is captured (or capture fails), before slower session HTML / cleanup work.
        """
        with self._lock:
            if not self._finalizing:
                return self._run_dir
            run_dir = self._run_dir
            run_id = self._run_id
            started_at = self._started_at
            created_run_dir = self._created_run_dir
            worker = self._worker_thread

        if worker is not None and worker.is_alive():
            worker.join(timeout=15)
        self._join_window_step_threads()
        self._flush_pending_text_notifies()
        # Last gesture has no next before-seal; replace its 0.25s after with a
        # live EnumWindows sample before the hub restores.
        self._seal_last_event_after_on_stop()

        with self._lock:
            events = list(self._events)
        if run_dir is not None and events:
            self._chain_missing_scroll_before(run_dir, events)

        if run_dir is None or run_id is None or started_at is None:
            with self._lock:
                self._finalizing = False
            if on_after_screenshot is not None:
                try:
                    on_after_screenshot()
                except Exception:
                    pass
            return None

        event_paths = recording_event_paths(run_dir)
        # Fresh recording with no steps: drop the folder instead of keeping an
        # empty shell (session.json / HTML / index entry).
        if created_run_dir and not event_paths and not events:
            if on_after_screenshot is not None:
                try:
                    on_after_screenshot()
                except Exception:
                    pass
            try:
                shutil.rmtree(run_dir)
            except OSError:
                pass
            with self._lock:
                self._finalizing = False
                self._run_dir = None
                self._run_id = None
                self._started_at = None
                self._created_run_dir = False
                self._events = []
            return None

        # Capture settled UI before the hub restores (caller deiconifies after this).
        final_after = capture_final_after_screenshot(run_dir, events)
        if final_after is not None:
            self._log(run_dir, f"final after screenshot saved path={final_after}")
        else:
            self._log(run_dir, "final after screenshot capture failed")
        if on_after_screenshot is not None:
            try:
                on_after_screenshot()
            except Exception:
                pass

        event_paths = recording_event_paths(run_dir)
        manifest = SessionManifest(
            run_id=run_id,
            started_at_utc=started_at,
            stopped_at_utc=utc_now_iso(),
            event_count=len(event_paths),
            events=[path.relative_to(run_dir).as_posix() for path in event_paths],
            final_after_screenshot=(
                "screenshots/final_after.jpeg" if final_after is not None else None
            ),
        )
        write_json(run_dir / "session.json", manifest.to_dict())
        self._log(run_dir, f"recording stopped events={len(event_paths)}")
        try:
            from src.common.session_html import write_recording_html_from_run

            write_recording_html_from_run(run_dir)
        except Exception as exc:
            self._log(run_dir, f"recording html write failed: {exc}")

        with self._lock:
            self._finalizing = False
            self._created_run_dir = False
        return run_dir

    def stop(self) -> Path | None:
        """Synchronously stop and finalize a recording session."""
        self.begin_stop()
        if not self.is_finalizing():
            return None
        return self.finalize_stop()

    def set_suppress_hotkey_keys(self, suppress: bool) -> None:
        with self._lock:
            self._suppress_hotkey_keys = suppress

    def _log(self, run_dir: Path, text: str) -> None:
        append_text(run_dir / "record.log", f"{utc_now_iso()} {text}\n")

    def _enqueue_record_log(self, text: str) -> None:
        """Queue a ``record.log`` line so the keyboard hook never does disk I/O."""
        try:
            self._enqueue(
                _DeferredCaptureJob(
                    action="append_record_log",
                    meta={"text": str(text)},
                )
            )
        except Exception:
            pass

    def _log_key_press(
        self,
        *,
        action: str,
        token: str | None = None,
        typed: str | None = None,
        mods: list[str] | None = None,
        key: keyboard.Key | keyboard.KeyCode | None = None,
        ime: ImeInputState | None = None,
    ) -> None:
        """Append one key-down line to ``record.log`` for typing/debug traces.

        Safe to call from the keyboard hook: failures never raise. Logs the
        pending text buffer after the press was applied so Backspace/edits are
        visible next to the key that changed them. Disk writes are deferred to
        the capture worker so ``WH_KEYBOARD_LL`` cannot stall on OneDrive I/O.
        """
        try:
            with self._lock:
                run_dir = self._run_dir
                if run_dir is None:
                    return
                if self._pending_text_meta is not None:
                    pending = "".join(self._pending_text_chars)
                    caret = self._pending_text_caret
                    raw_index = self._pending_text_meta.get("index")
                    text_event = raw_index if isinstance(raw_index, int) else None
                else:
                    pending = None
                    caret = None
                    text_event = None
                lang_id = self._last_ime_lang_id
                chinese = self._last_ime_chinese
            if ime is not None:
                lang_label = ime.lang_label
                mode_label = ime.mode_label
            else:
                lang_label = f"0x{lang_id:04x}" if lang_id is not None else "?"
                mode_label = (
                    "zh" if chinese is True else "en" if chinese is False else "?"
                )
            mods_s = "+".join(mods) if mods else "-"
            key_s = str(key) if key is not None else "-"
            pending_s = repr(pending) if pending is not None else "-"
            caret_s = str(caret) if caret is not None else "-"
            event_s = str(text_event) if text_event is not None else "-"
            self._enqueue_record_log(
                "key "
                f"action={action} token={token!r} typed={typed!r} mods={mods_s} "
                f"key={key_s} ime={mode_label} lang={lang_label} "
                f"pending_text={pending_s} caret={caret_s} text_event={event_s}"
            )
        except Exception:
            pass

    def _note_key_callback(self) -> None:
        """Mark that the keyboard hook delivered a callback since the last gesture."""
        with self._lock:
            self._keys_seen_since_last_gesture = True
            self._last_key_callback_monotonic = time.monotonic()

    def _update_focus_baseline(self, signals: dict[str, Any] | None) -> None:
        """Remember focused UIA state at a gesture boundary for miss recovery."""
        with self._lock:
            self._focus_baseline_signals = dict(signals) if isinstance(signals, dict) else None
            self._focus_baseline_list_item_name = self._last_press_list_item_name
            self._keys_seen_since_last_gesture = False

    def _maybe_recover_missed_text_input(
        self,
        sealed_signals: dict[str, Any] | None,
    ) -> bool:
        """Synthesize pending typed chars from UIA when the keyboard hook missed.

        Call before ``_flush_pending_text_input`` on the next gesture. Returns
        True when a keyboard-hook miss was detected (recovered or unrecoverable).
        """
        with self._lock:
            run_dir = self._run_dir
            pending_chars = list(self._pending_text_chars)
            keys_seen = self._keys_seen_since_last_gesture
            baseline = (
                dict(self._focus_baseline_signals)
                if isinstance(self._focus_baseline_signals, dict)
                else None
            )
            cursor_xy = self._last_pointer_cursor_xy
            # The current press latches before emit-time recovery, so prefer it
            # over the name frozen with the baseline at the previous gesture.
            picked_item = self._last_press_list_item_name or self._focus_baseline_list_item_name
        if run_dir is None:
            self._update_focus_baseline(sealed_signals)
            return False
        if pending_chars or keys_seen:
            self._update_focus_baseline(sealed_signals)
            return False

        recovered, skip_reason = _missed_typing_from_uia_delta(baseline, sealed_signals)
        new_name, new_value, _ = _focused_signals_snapshot(sealed_signals)
        old_name = _focused_signals_snapshot(baseline)[0]
        # A list pick rewrites the owning combobox without keystrokes. The delta
        # is either the picked item itself (stop-time recovery) or the combobox's
        # pre-pick value surfacing when focus moved to it from another field
        # during the popup gestures (same caret hwnd, different focused name).
        is_combo_text_delta = bool(
            recovered
            and picked_item
            and new_name
            and old_name
            and new_name != old_name
            and str(new_value or "").strip() == recovered.strip()
        )
        if recovered and picked_item and (
            str(new_value or "").strip() == picked_item or is_combo_text_delta
        ):
            try:
                self._log(
                    run_dir,
                    "key "
                    f"action=uia_recover_skip_list_pick value={picked_item!r}",
                )
            except Exception:
                pass
            self._update_focus_baseline(sealed_signals)
            return False
        if recovered:
            try:
                self._log(
                    run_dir,
                    "key "
                    f"action=uia_recover_missed_text recovered={recovered!r}",
                )
            except Exception:
                pass
            self._append_text_input_text(
                recovered,
                cursor_xy,
                before_pending_left_click=True,
            )
            self._update_focus_baseline(sealed_signals)
            return True
        if skip_reason is not None:
            try:
                self._log(
                    run_dir,
                    "key "
                    f"action=key_hook_miss_password_unrecoverable reason={skip_reason}",
                )
            except Exception:
                pass
            self._update_focus_baseline(sealed_signals)
            return True

        self._update_focus_baseline(sealed_signals)
        return False

    def _request_keyboard_listener_restart(self, reason: str) -> None:
        """Ask the capture worker to rebuild ``keyboard.Listener`` off the hook thread."""
        self._enqueue(
            _DeferredCaptureJob(
                action="restart_keyboard_listener",
                meta={"reason": str(reason)},
            )
        )

    def _restart_keyboard_listener(self, *, reason: str = "") -> None:
        """Stop and recreate the keyboard listener after a detected hook miss."""
        now = time.monotonic()
        with self._lock:
            if not self._accepting_input or self._finalizing:
                return
            last = self._keyboard_restart_mono
            if last is not None and (now - last) < _KEYBOARD_RESTART_COOLDOWN_S:
                return
            self._keyboard_restart_mono = now
            old = self._keyboard_listener
            self._keyboard_listener = None
            run_dir = self._run_dir
        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
            try:
                old.join(timeout=0.5)
            except Exception:
                pass
        new_listener = keyboard.Listener(
            on_press=self._on_key_press,
            on_release=self._on_key_release,
            win32_event_filter=self._on_win32_key_filter,
        )
        try:
            new_listener.start()
        except Exception as exc:
            if run_dir is not None:
                self._log(
                    run_dir,
                    "keyboard listener restart failed "
                    f"reason={reason!r} error={type(exc).__name__}: {exc}",
                )
            return
        issue = _diagnose_listener_startup("鍵盤", new_listener)
        with self._lock:
            still_active = self._accepting_input and not self._finalizing
            if still_active:
                self._keyboard_listener = new_listener
            run_dir = self._run_dir
        if not still_active:
            try:
                new_listener.stop()
            except Exception:
                pass
            return
        if run_dir is None:
            return
        if issue:
            self._log(
                run_dir,
                f"keyboard listener restart failed reason={reason!r} detail={issue}",
            )
        else:
            self._log(
                run_dir,
                f"keyboard listener restarted reason={reason!r}",
            )

    def _recover_missed_text_before_flush(
        self,
        sealed_signals: dict[str, Any] | None,
    ) -> None:
        """Run UIA miss recovery and restart the keyboard hook when needed."""
        # A following gesture must cancel a delayed Chinese-IME Enter flush before
        # any recover work, matching ``_flush_pending_text_input``.
        self._cancel_ime_commit_timer()
        if self._maybe_recover_missed_text_input(sealed_signals):
            self._request_keyboard_listener_restart("uia_focus_value_miss")

    @staticmethod
    def _is_ime_composition_latin_char(ch: str) -> bool:
        """True for a single A–Z/a–z key (Chinese IME Latin composition / pinyin).

        Shift-typed letters (``_LiteralChar``) are committed literal text, not
        composition, so they are excluded.
        """
        if isinstance(ch, _LiteralChar):
            return False
        return len(ch) == 1 and ("A" <= ch <= "Z" or "a" <= ch <= "z")

    def _sync_ime_state(self) -> ImeInputState:
        """Sample IME 中/英 mode; wipe composition Latin keys on zh→en switches.

        Digits, symbols, and CJK under Chinese IME are already committed into the
        app, so they stay in the pending buffer. Letters typed with Shift are
        likewise committed literal capitals and are kept. Only unshifted Latin
        letters (pinyin / composition) are discarded before the English burst
        that follows.
        """
        state = read_ime_input_state()
        wiped: str | None = None
        kept = ""
        with self._lock:
            prev = self._last_ime_chinese
            if state.lang_id is not None:
                self._last_ime_lang_id = state.lang_id
            if state.chinese_mode is not None:
                self._last_ime_chinese = state.chinese_mode
            if prev is True and state.chinese_mode is False:
                if self._pending_text_chars:
                    kept_chars = [
                        ch
                        for ch in self._pending_text_chars
                        if not self._is_ime_composition_latin_char(ch)
                    ]
                    wiped_chars = [
                        ch
                        for ch in self._pending_text_chars
                        if self._is_ime_composition_latin_char(ch)
                    ]
                    kept = "".join(kept_chars)
                    if wiped_chars:
                        wiped = "".join(wiped_chars)
                    self._pending_text_chars = kept_chars
                    self._pending_text_caret = len(kept_chars)
                # Composition Latin keys are gone; restart IME summary for the
                # English burst that follows.
                self._pending_ime_saw_chinese = None
                self._pending_ime_lang_id = None
            run_dir = self._run_dir
        if wiped is not None and run_dir is not None:
            try:
                self._log(
                    run_dir,
                    "key "
                    f"action=ime_zh_to_en_wipe wiped={wiped!r} kept={kept!r} "
                    f"ime={state.mode_label} lang={state.lang_label}",
                )
            except Exception:
                pass
        return state

    def _flush_text_without_key_step(self) -> None:
        """Schedule a delayed sealed flush after Chinese IME Enter (no key step).

        Wait briefly so composition commits to characters, then live-sample and
        seal ``signals_after``. Do not seal the pre-Enter settle cache (still
        mid-composition) and do not leave an unsealed after for a late window
        step to race against later UI.
        """
        self._schedule_ime_commit_flush()

    def _pending_looks_like_ime_composition_locked(self) -> bool:
        """True when the pending burst looks like Latin IME composition (pinyin).

        Digits, symbols, CJK, or an empty buffer under zh mode are treated as
        already-committed text, so Enter should still become a key_press.
        """
        return any(
            self._is_ime_composition_latin_char(ch) for ch in self._pending_text_chars
        )

    def _notify_event(self, event: RecordedEvent) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass

    @staticmethod
    def _truncate_uia_status_label(text: str) -> str:
        cleaned = " ".join(str(text or "").split())
        if len(cleaned) <= _IDLE_EFP_LABEL_MAX_CHARS:
            return cleaned
        if _IDLE_EFP_LABEL_MAX_CHARS <= 1:
            return "…"
        return cleaned[: _IDLE_EFP_LABEL_MAX_CHARS - 1] + "…"

    def _led_efp_parent(
        self,
        *,
        efp_payload: dict[str, Any] | None = None,
    ) -> str:
        """Compact parent token for the LED from EFP ``parents`` (or legacy ``parent``)."""
        from src.recorder.uia_probe import (
            format_parent_signature_compact,
            format_parents_chain_compact,
        )

        payload = efp_payload
        if payload is None:
            with self._lock:
                stored = self._idle_efp_payload
            payload = stored if isinstance(stored, dict) else None
        if not isinstance(payload, dict):
            return ""
        if "parents" in payload:
            return format_parents_chain_compact(payload.get("parents"))
        return format_parent_signature_compact(payload.get("parent"))

    def _emit_uia_status(
        self,
        *,
        state: str | None = None,
        pulse: str | None = None,
        after_index: int | None | object = _EFP_UNSET,
        efp_name: str | None | object = _EFP_UNSET,
        efp_value: str | None | object = _EFP_UNSET,
        efp_control_type: str | None | object = _EFP_UNSET,
        efp_scroll: str | None | object = _EFP_UNSET,
        efp_pending: bool | None = None,
        efp_parent: str | None | object = _EFP_UNSET,
        bg_add: str | None = None,
        bg_remove: str | None = None,
        bg_clear: bool = False,
    ) -> None:
        """Publish settle-UIA LED + idle EFP labels. Safe from worker threads.

        ``bg_add`` / ``bg_remove`` / ``bg_clear`` maintain the overlay's
        background-work strip (``EFP``). ``efp_scroll`` is a compact
        ScrollPattern/RangeValue percent label (``V37%``) shown only for
        scrollbar-like leaves. ``efp_parent`` is a compact parent token
        (``⌂`` on UI) from the EFP ``parents`` chain.
        """
        with self._lock:
            bg_changed = False
            if bg_clear:
                if self._uia_bg_active:
                    self._uia_bg_active.clear()
                    bg_changed = True
            if bg_remove:
                kind = str(bg_remove).strip()
                if kind and kind in self._uia_bg_active:
                    self._uia_bg_active.pop(kind, None)
                    bg_changed = True
            if bg_add:
                kind = str(bg_add).strip()
                if kind:
                    # Re-insert so the newest activity sorts last when displayed.
                    if kind not in self._uia_bg_active:
                        bg_changed = True
                    else:
                        # Already present; still move to end for display order.
                        bg_changed = True
                    self._uia_bg_active.pop(kind, None)
                    self._uia_bg_active[kind] = True
            status_changed = False
            if state is not None:
                self._uia_status_state = str(state)
                status_changed = True
            if after_index is not _EFP_UNSET:
                self._uia_status_after_index = (
                    None if after_index is None else int(after_index)  # type: ignore[arg-type]
                )
                status_changed = True
            if efp_name is not _EFP_UNSET:
                self._uia_status_efp_name = self._truncate_uia_status_label(
                    "" if efp_name is None else str(efp_name)
                )
                status_changed = True
            if efp_value is not _EFP_UNSET:
                self._uia_status_efp_value = self._truncate_uia_status_label(
                    "" if efp_value is None else str(efp_value)
                )
                status_changed = True
            if efp_control_type is not _EFP_UNSET:
                # UIA suffix tokens are short; strip only (no Name/Value truncator).
                self._uia_status_efp_control_type = str(
                    "" if efp_control_type is None else efp_control_type
                ).strip()
                status_changed = True
            if efp_scroll is not _EFP_UNSET:
                self._uia_status_efp_scroll = self._truncate_uia_status_label(
                    "" if efp_scroll is None else str(efp_scroll)
                )
                status_changed = True
            if efp_pending is not None:
                self._uia_status_efp_pending = bool(efp_pending)
                status_changed = True
            if efp_parent is not _EFP_UNSET:
                next_efp_parent = self._truncate_uia_status_label(
                    "" if efp_parent is None else str(efp_parent)
                )
                if next_efp_parent != self._uia_status_efp_parent:
                    self._uia_status_efp_parent = next_efp_parent
                    status_changed = True
            if pulse is not None:
                status_changed = True
            # finally-guards often call bg_remove alone; skip no-op publishes.
            if not status_changed and not bg_changed:
                return
            payload = {
                "state": self._uia_status_state,
                "pulse": pulse,
                "after_index": self._uia_status_after_index,
                "efp_name": self._uia_status_efp_name,
                "efp_value": self._uia_status_efp_value,
                "efp_control_type": self._uia_status_efp_control_type,
                "efp_scroll": self._uia_status_efp_scroll,
                "efp_pending": self._uia_status_efp_pending,
                "efp_parent": self._uia_status_efp_parent,
                "bg": list(self._uia_bg_active.keys()),
            }
            callback = self._on_uia_status
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            pass

    def _cancel_idle_efp_timer_locked(self) -> None:
        timer = self._idle_efp_timer
        self._idle_efp_timer = None
        if timer is not None:
            timer.cancel()

    def _bump_idle_efp_generation_locked(self) -> int:
        self._idle_efp_generation += 1
        return int(self._idle_efp_generation)

    def _idle_efp_same_leaf_bbox_locked(self, x: int, y: int) -> bool:
        """True when ``(x, y)`` is still inside the last UIA-hub-openable EFP bbox.

        Caller holds ``_lock``. Used to skip mouse-move re-probes inside an
        Excel cell, File-tab button, or ``Position`` thumb; force-refresh
        bypasses this.

        When the cursor is over a shell/WinUI flyout but idle EFP is the
        content behind it (Explorer Items View punch-through), return False
        so the LED re-probes the popup instead of keeping the huge host bbox.
        """
        from src.recorder.uia_probe import (
            efp_payload_belongs_to_flyout,
            efp_payload_is_behind_flyout_fallthrough,
            efp_payload_is_child_hosting_container,
            efp_payload_opens_uia_hub,
            efp_payload_screen_bbox_xywh,
            flyout_hwnd_at_point,
        )

        payload = self._idle_efp_payload
        if not efp_payload_opens_uia_hub(payload):
            return False
        assert isinstance(payload, dict)
        # Untyped elements (e.g. top-level Window with control_type=None) and
        # child-hosting containers (e.g. browser document / pane) can span the
        # entire viewport; never suppress idle re-probes across them.
        if (
            not str(payload.get("control_type") or "").strip()
            or efp_payload_is_child_hosting_container(payload)
        ):
            return False
        bbox = efp_payload_screen_bbox_xywh(payload)
        if bbox is None:
            return False
        if not point_in_rect_xywh(int(x), int(y), bbox):
            return False
        flyout_hwnd = flyout_hwnd_at_point(int(x), int(y))
        if flyout_hwnd is not None and (
            efp_payload_is_behind_flyout_fallthrough(payload, flyout_hwnd)
            or not efp_payload_belongs_to_flyout(payload)
        ):
            return False
        return True

    def _schedule_idle_efp(self, x: int, y: int, *, force: bool = False) -> None:
        """Debounce ElementFromPoint for the LED label. Hook-safe (timer only).

        When ``force`` is False and the cursor remains inside a UIA-hub-openable
        idle EFP bbox, skip cancel/bump/timer so the LED label does not clear
        to pending and COM is not re-probed.
        """
        with self._lock:
            if not self._accepting_input or self._finalizing:
                return
            if not force and self._idle_efp_same_leaf_bbox_locked(int(x), int(y)):
                return
            self._cancel_idle_efp_timer_locked()
            generation = self._bump_idle_efp_generation_locked()
            self._uia_status_efp_pending = False
            # Prior timer-fire / queued probe is now stale — drop EFP activity.
            clear_efp_bg = "EFP" in self._uia_bg_active
            delay_s = (
                _IDLE_EFP_DEBOUNCE_GREEN_S
                if str(self._uia_status_state) == "green"
                else _IDLE_EFP_DEBOUNCE_S
            )
            timer = threading.Timer(
                float(delay_s),
                self._idle_efp_timer_fired,
                args=(generation, int(x), int(y)),
            )
            timer.daemon = True
            self._idle_efp_timer = timer
        timer.start()
        if clear_efp_bg:
            self._emit_uia_status(bg_remove="EFP")

    def _idle_efp_timer_fired(self, generation: int, x: int, y: int) -> None:
        with self._lock:
            if not self._accepting_input or self._finalizing:
                return
            if int(generation) != int(self._idle_efp_generation):
                return
            self._idle_efp_timer = None
        # Clear stale Name/Value while the worker probe is pending (overlay "…").
        self._emit_uia_status(
            efp_name="",
            efp_value="",
            efp_control_type="",
            efp_scroll="",
            efp_pending=True,
            efp_parent="",
            bg_add="EFP",
        )
        self._enqueue(
            _DeferredCaptureJob(
                action="idle_efp",
                cursor_xy=(int(x), int(y)),
                meta={"generation": int(generation)},
            )
        )

    def _coalesce_idle_efp_job(
        self, first: _DeferredCaptureJob
    ) -> _DeferredCaptureJob:
        """Drain queued idle_efp jobs; keep the newest and requeue the rest."""
        latest = first
        deferred: list[object] = []
        while True:
            try:
                item = self._event_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, _DeferredCaptureJob) and item.action == "idle_efp":
                latest = item
                continue
            deferred.append(item)
        for item in deferred:
            self._event_queue.put(item)
        return latest

    def _uia_path_ready_at_cursor(
        self,
        cursor_xy: tuple[int, int] | None,
        *,
        efp_payload: dict[str, Any] | None | object = _EFP_UNSET,
    ) -> bool:
        """True when idle/press EFP alone can open a UIA hub (LED green).

        Matches analysis ``_press_efp_opens_uia_hub``: labeled leaf / cell, or
        WinForms ``Position`` thumb with bbox — no covering FindAll walk.
        """
        if cursor_xy is None:
            return False
        if efp_payload is _EFP_UNSET:
            with self._lock:
                efp_payload = self._idle_efp_payload
        from src.recorder.uia_probe import efp_payload_opens_uia_hub

        return efp_payload_opens_uia_hub(
            efp_payload if isinstance(efp_payload, dict) else None
        )

    def _emit_uia_path_readiness(
        self,
        *,
        cursor_xy: tuple[int, int] | None = None,
        efp_name: str | None = None,
        efp_value: str | None = None,
        efp_control_type: str | None = None,
        after_index: int | None | object = _EFP_UNSET,
        bg_remove: str | None = None,
        efp_payload: dict[str, Any] | None | object = _EFP_UNSET,
    ) -> None:
        """Paint green when EFP alone can open a UIA hub (hub-openable leaf).

        EFP Name/Value is a live cursor preview on any LED color. Red updates
        the LED only and does not clear a just-probed label.
        """
        with self._lock:
            if cursor_xy is None:
                cursor_xy = self._idle_efp_cursor_xy
            if efp_name is None:
                efp_name = self._idle_efp_probed_name
            if efp_value is None:
                efp_value = self._idle_efp_probed_value
            if efp_control_type is None:
                efp_control_type = self._idle_efp_probed_control_type
            if efp_payload is _EFP_UNSET:
                efp_payload = self._idle_efp_payload

        efp_parent = self._led_efp_parent(
            efp_payload=efp_payload if isinstance(efp_payload, dict) else None
        )
        ready = self._uia_path_ready_at_cursor(
            cursor_xy,
            efp_payload=efp_payload if efp_payload is not _EFP_UNSET else _EFP_UNSET,
        )
        if ready:
            self._emit_uia_status(
                state="green",
                after_index=after_index,
                efp_name=efp_name or "",
                efp_value=efp_value or "",
                efp_control_type=efp_control_type or "",
                efp_pending=False,
                efp_parent=efp_parent,
                bg_remove=bg_remove,
            )
        else:
            self._emit_uia_status(
                state="red",
                after_index=after_index,
                efp_pending=False,
                efp_parent=efp_parent,
                bg_remove=bg_remove,
            )

    def _log_idle_efp_probe(
        self,
        *,
        run_dir: Path | None,
        generation: int,
        cursor_xy: tuple[int, int] | None,
        payload: dict[str, Any] | None,
    ) -> None:
        """Append LED idle-probe Name/Value to record.log (grep ``element_from_point idle``)."""
        if run_dir is None:
            return
        if cursor_xy is None:
            self._log(
                run_dir,
                f"element_from_point idle generation={int(generation)} "
                f"xy=None name='' value='' cleared=1",
            )
            return
        x, y = int(cursor_xy[0]), int(cursor_xy[1])
        name = ""
        value = ""
        bbox = None
        control_type = None
        efp_s = None
        if isinstance(payload, dict):
            name = str(payload.get("name") or "").strip()
            value = str(payload.get("value") or "").strip()
            bbox = payload.get("bbox")
            control_type = payload.get("control_type")
            efp_s = payload.get("element_from_point_s")
        self._log(
            run_dir,
            f"element_from_point idle generation={int(generation)} "
            f"xy=({x},{y}) element_from_point_s={efp_s} "
            f"name={name!r} value={value!r} "
            f"bbox={bbox!r} control_type={control_type!r}",
        )

    def _worker_idle_efp(self, job: _DeferredCaptureJob) -> None:
        """Idle EFP probe for the LED label, then green/red from usable leaf."""
        job = self._coalesce_idle_efp_job(job)
        meta = job.meta if isinstance(job.meta, dict) else {}
        try:
            generation = int(meta.get("generation") or 0)
        except (TypeError, ValueError):
            generation = 0
        cursor = job.cursor_xy
        if cursor is None:
            with self._lock:
                run_dir = self._run_dir
                self._idle_efp_cursor_xy = None
                self._idle_efp_probed_name = ""
                self._idle_efp_probed_value = ""
                self._idle_efp_probed_control_type = ""
                self._idle_efp_payload = None
            self._log_idle_efp_probe(
                run_dir=run_dir,
                generation=generation,
                cursor_xy=None,
                payload=None,
            )
            self._emit_uia_status(
                efp_name="",
                efp_value="",
                efp_control_type="",
                efp_scroll="",
                efp_pending=False,
                efp_parent="",
                bg_remove="EFP",
            )
            return
        with self._lock:
            if generation != int(self._idle_efp_generation):
                stale_before_probe = True
                run_dir = self._run_dir
            else:
                stale_before_probe = False
                run_dir = self._run_dir
        if stale_before_probe:
            self._emit_uia_status(bg_remove="EFP")
            return
        from src.recorder.uia_probe import (
            efp_payload_looks_like_scrollbar,
            element_from_point_name_value,
        )

        payload = element_from_point_name_value(int(cursor[0]), int(cursor[1]))
        with self._lock:
            if generation != int(self._idle_efp_generation):
                stale_after_probe = True
            else:
                stale_after_probe = False
                run_dir = self._run_dir
        if stale_after_probe:
            self._emit_uia_status(bg_remove="EFP")
            return
        name = ""
        value = ""
        control_type = ""
        stored: dict[str, Any] | None = None
        if isinstance(payload, dict):
            name = str(payload.get("name") or "").strip()
            value = str(payload.get("value") or "").strip()
            control_type = str(payload.get("control_type") or "").strip()
            if name or value or self._efp_payload_is_empty_leaf_sidecar(payload):
                stored = dict(payload)
        scroll_label = ""
        scroll_gate = stored if isinstance(stored, dict) else {
            "name": name,
            "value": value,
            "control_type": control_type,
        }
        if efp_payload_looks_like_scrollbar(scroll_gate):
            from src.recorder.verify_signals import (
                format_scroll_percent_label,
                read_uia_fields,
            )

            try:
                fields = read_uia_fields(
                    cursor_xy=(int(cursor[0]), int(cursor[1])),
                    want_control=False,
                    want_focused=False,
                    want_scroll=True,
                )
            except Exception:
                fields = {}
            with self._lock:
                stale_after_scroll = generation != int(self._idle_efp_generation)
            if stale_after_scroll:
                self._emit_uia_status(bg_remove="EFP")
                return
            if isinstance(fields, dict):
                source = fields.get("scroll_source")
                scroll_label = format_scroll_percent_label(
                    fields.get("scroll"),
                    source=str(source) if isinstance(source, str) else None,
                )
                if scroll_label and isinstance(stored, dict):
                    stored = dict(stored)
                    stored["scroll"] = fields.get("scroll")
                    stored["scroll_label"] = scroll_label
                    if isinstance(source, str) and source.strip():
                        stored["scroll_source"] = source.strip()
        with self._lock:
            self._idle_efp_cursor_xy = (int(cursor[0]), int(cursor[1]))
            self._idle_efp_probed_name = name
            self._idle_efp_probed_value = value
            self._idle_efp_probed_control_type = control_type
            self._idle_efp_payload = stored
        self._log_idle_efp_probe(
            run_dir=run_dir,
            generation=generation,
            cursor_xy=(int(cursor[0]), int(cursor[1])),
            payload=payload if isinstance(payload, dict) else None,
        )
        cursor_xy = (int(cursor[0]), int(cursor[1]))
        efp_parent = self._led_efp_parent(efp_payload=stored)
        self._emit_uia_status(
            efp_name=name,
            efp_value=value,
            efp_control_type=control_type,
            efp_scroll=scroll_label,
            efp_pending=False,
            efp_parent=efp_parent,
            bg_remove="EFP",
        )
        with self._lock:
            if generation != int(self._idle_efp_generation):
                return
        self._emit_uia_path_readiness(
            cursor_xy=cursor_xy,
            efp_name=name,
            efp_value=value,
            efp_control_type=control_type,
            efp_payload=stored,
        )

    def _notify_pending_text_input(self, event_index: int) -> None:
        """Fire deferred vision notify once the window step has patched (or failed)."""
        with self._lock:
            if event_index not in self._pending_text_notify:
                return
            self._pending_text_notify.discard(event_index)
            event: RecordedEvent | None = None
            for candidate in self._events:
                if candidate.index == event_index:
                    event = candidate
                    break
        if event is not None:
            self._notify_event(event)

    def _flush_pending_text_notifies(self) -> None:
        """Notify any text_input still waiting after window-step threads join."""
        with self._lock:
            pending = sorted(self._pending_text_notify)
        for event_index in pending:
            self._notify_pending_text_input(event_index)

    def _current_ignore_rects(self) -> list[IgnoreRect]:
        provider = self._ignore_rect_provider
        if provider is None:
            return []
        try:
            return _normalize_ignore_rects(provider())
        except Exception:
            return []

    def _should_ignore_mouse_point(self, x: int, y: int) -> bool:
        with self._lock:
            if not self._accepting_input:
                return True
        return _point_in_any_rect(x, y, self._current_ignore_rects())

    def _enqueue(self, item: _QueuedEvent) -> None:
        self._event_queue.put(item)

    def _capture_immediate_screenshot(
        self,
        run_dir: Path,
        index: int,
        cursor_xy: tuple[int, int],
        *,
        dest: Path | None = None,
    ) -> tuple[str, int, tuple[int, int]]:
        target = dest if dest is not None else screenshot_path_for_event(run_dir, index)
        try:
            return _capture_screenshot_at_point(cursor_xy[0], cursor_xy[1], target)
        except Exception:
            return str(target), 0, (0, 0)

    def _refresh_last_settle_windows(self) -> None:
        """Store the current top-level window list next to the settle frame.

        Called from the context loop, the settle loop, and once at recording
        start (worker thread), never from the mouse hook or the grab loop.
        Light verify signals are sampled here too. Clipboard and UI Automation
        stay on ``_refresh_slow_verify_signals``.
        """
        with self._lock:
            run_dir = self._run_dir
            epoch = self._context_epoch
        with self._window_refresh_lock:
            try:
                windows = tuple(snapshot_top_level_windows())
            except Exception:
                return
            try:
                signals = capture_fast_signals()
            except Exception:
                signals = {}
            with self._lock:
                if self._run_dir is not run_dir or epoch != self._context_epoch:
                    return
                self._last_settle_windows = windows
                merged = dict(self._last_settle_signals or {})
                merged.update(signals)
                # Opening ComboLBox must drop a prior closed-host combo_value.
                self._last_settle_signals = strip_combo_if_combolbox(merged) or merged

    def _refresh_slow_verify_signals(self) -> None:
        """Refresh clipboard and UI Automation at most once a second.

        A clipboard owner or a wedged UI Automation provider can stall. This
        runs on the context thread, so that stall cannot block a settle-probe grab.
        """
        now = time.monotonic()
        with self._lock:
            if now - self._slow_signal_mono < 1.0:
                return
            self._slow_signal_mono = now
            cursor = self._last_pointer_cursor_xy
            run_dir = self._run_dir
            epoch = self._context_epoch
        if cursor is None:
            try:
                pos = pyautogui.position()
                cursor = (int(pos.x), int(pos.y))
            except Exception:
                cursor = None
        try:
            from src.recorder.uia_thread import uia_call

            slow = uia_call(capture_slow_signals, cursor, timeout_s=2.5)
        except Exception:
            return
        if not isinstance(slow, dict) or not slow:
            return
        with self._lock:
            if self._run_dir is not run_dir or epoch != self._context_epoch:
                return
            merged = dict(self._last_settle_signals or {})
            if cursor is not None and "scroll" not in slow:
                # This read asked for scroll under the current pointer. A
                # value from an earlier pointer position names another
                # element and must not become the next press's before.
                merged = _without_scroll_fields(merged) or {}
            merged.update(slow)
            merged = strip_combo_if_combolbox(merged) or merged
            note_committed_combo_from_signals(merged)
            self._last_settle_signals = merged

    def _cached_windows_before(self) -> tuple[WindowInfo, ...] | None:
        """Pre-click window list from the last settle sample (or the start seed)."""
        with self._lock:
            cached = self._last_settle_windows
        if not cached:
            return None
        return cached

    def _cached_signals_before(self) -> dict[str, Any] | None:
        """Pre-click signal sample. The hook only copies this dict."""
        with self._lock:
            cached = self._last_settle_signals
        if not cached:
            return None
        return dict(cached)

    def _next_recorded_event(self, event_index: Any) -> Any:
        """The next recorded gesture after ``event_index``, if it exists yet."""
        if not isinstance(event_index, int):
            return None
        with self._lock:
            later = [
                ev
                for ev in self._events
                if isinstance(ev.index, int) and ev.index > event_index
            ]
        return min(later, key=lambda ev: ev.index) if later else None

    def _after_read_limits(self, event: Any, event_index: Any) -> dict[str, Any]:
        """Keyword limits for an after-read: nothing from the next gesture on.

        The next step may not be recorded yet, so also bound by the wall time
        of the next left press.
        """
        limits: dict[str, Any] = {
            "next_event": self._next_recorded_event(event_index)
        }
        press = _event_press_epoch(event)
        if press is not None:
            with self._lock:
                walls = sorted(self._left_press_walls)
            # The hook can run a few hundred ms after the event's own
            # timestamp, so find this step's own press by proximity, then take
            # the press after it.
            if walls:
                own = min(range(len(walls)), key=lambda i: abs(walls[i] - press))
                if abs(walls[own] - press) < 5.0 and own + 1 < len(walls):
                    limits["not_after"] = walls[own + 1]
        return limits

    def _claim_after_owner(self, event_index: int) -> None:
        """This event's after-cache is the 0.25s sample until a later gesture seals it.

        A newer owner is left in place. The last event is sealed at stop with a
        fresh EnumWindows sample (see ``_seal_last_event_after_on_stop``).
        """
        with self._lock:
            if event_index in self._after_seals:
                return
            owner = self._after_owner_index
            if owner is None or owner == event_index:
                self._after_owner_index = event_index

    def _fill_missing_last_scroll_after(self, run_dir: Path, last: Any) -> None:
        """Read the last scrollbar gesture's end value live when it has none.

        Nothing follows the last gesture, so a live read now is its end state.
        """
        if not _needs_scroll_reread(last) or not isinstance(last.index, int):
            return
        path = event_json_path(run_dir, last.index)
        raw = read_json(path, None)
        debug = raw.get("window_snapshot_debug") if isinstance(raw, dict) else None
        if not isinstance(debug, dict):
            return
        debug = hydrate_window_snapshot_debug(run_dir, last.index, debug) or debug
        existing = debug.get("signals_after")
        existing = existing if isinstance(existing, dict) else {}
        if _normalize_scroll_axes(existing.get("scroll")):
            return
        merged = _replace_scroll_from_reread(_without_scroll_fields(existing), last)
        if not isinstance(merged, dict) or not _normalize_scroll_axes(merged.get("scroll")):
            return
        with self._event_json_lock():
            raw = read_json(path, None)
            if not isinstance(raw, dict) or not isinstance(
                raw.get("window_snapshot_debug"), dict
            ):
                return
            raw["window_snapshot_debug"] = {**debug, "signals_after": merged}
            write_event_json(run_dir, raw)

    def _chain_missing_scroll_before(self, run_dir: Path, events: list[Any]) -> None:
        """Start a bar gesture from the previous gesture's end value.

        A press can land while the UIA queue is backed up, so no read of the bar
        exists at that time. When the immediately preceding step was a gesture
        on the same axis, nothing else moved the bar, so its end value is this
        step's start value.
        """
        ordered = sorted(
            (ev for ev in events if isinstance(getattr(ev, "index", None), int)),
            key=lambda ev: int(ev.index),
        )
        prev_after: dict[str, float] = {}
        prev_source: str | None = None
        prev_kind: str | None = None
        for event in ordered:
            path = event_json_path(run_dir, int(event.index))
            raw = read_json(path, None)
            debug = raw.get("window_snapshot_debug") if isinstance(raw, dict) else None
            if not isinstance(debug, dict):
                prev_after, prev_source, prev_kind = {}, None, None
                continue
            debug = hydrate_window_snapshot_debug(run_dir, int(event.index), debug) or debug
            before = debug.get("signals_before")
            before = before if isinstance(before, dict) else {}
            after = debug.get("signals_after")
            after = after if isinstance(after, dict) else {}
            before_axes = _normalize_scroll_axes(before.get("scroll"))
            after_axes = _normalize_scroll_axes(after.get("scroll"))
            if (
                _needs_scroll_reread(event)
                and after_axes
                and prev_kind in {"drag", "click", "hold"}
                and not any(axis in before_axes for axis in after_axes)
            ):
                chained = {
                    axis: prev_after[axis] for axis in after_axes if axis in prev_after
                }
                if chained:
                    merged = _merge_scroll_into_signals(
                        _without_scroll_fields(before),
                        chained,
                        scroll_source=prev_source,
                    )
                    with self._event_json_lock():
                        raw = read_json(path, None)
                        if isinstance(raw, dict) and isinstance(
                            raw.get("window_snapshot_debug"), dict
                        ):
                            raw["window_snapshot_debug"] = {
                                **debug,
                                "signals_before": merged,
                            }
                            write_event_json(run_dir, raw)
            prev_after = after_axes
            prev_source = (
                after.get("scroll_source")
                if isinstance(after.get("scroll_source"), str)
                else None
            )
            prev_kind = event.kind if _needs_scroll_reread(event) else None

    def _seal_last_event_after_on_stop(self) -> None:
        """Replace the last event's 0.25s after-cache with a stop-time snapshot.

        Mid-script steps get a later after from the next gesture's before-cache.
        The final gesture has no next press, so closes that finish after 0.25s
        would otherwise leave ``windows_after`` still listing the dialog and
        ``window_verify`` empty. Sample before the hub restores.

        For drag/scroll, also re-read UIA ScrollPercent at the press pin so
        stop's fast FG/windows seal does not drop the scrollbar after-sample.
        For clicks, re-read combo ValuePattern at the press pin the same way.
        """
        with self._lock:
            owner = self._after_owner_index
            run_dir = self._run_dir
            events = list(self._events)
        if owner is None and run_dir is not None and events:
            # A press after the last gesture (the Stop click) already sealed its
            # after-cache from reads that had completed, with no UIA call on the
            # press path. If none had, the scroll end value is still missing.
            self._fill_missing_last_scroll_after(run_dir, events[-1])
        if owner is None or run_dir is None:
            return
        windows: tuple[WindowInfo, ...] | None = None
        signals: dict[str, Any] | None = None
        try:
            windows = tuple(snapshot_top_level_windows())
        except Exception:
            windows = None
        try:
            signals = capture_fast_signals()
        except Exception:
            signals = None
        owner_event = next((ev for ev in events if ev.index == owner), None)
        if owner_event is not None and _needs_scroll_reread(owner_event):
            # Stop's fast sample has no scroll. Reread the dragged bar (press,
            # then release, then the bar center). Do not keep another axis.
            signals = _replace_scroll_from_reread(
                _without_scroll_fields(signals),
                owner_event,
            )
        click_pin = (
            _click_pin_xy_for_event(owner_event) if owner_event is not None else None
        )
        if click_pin is not None:
            try:
                combo_sample = read_combo_sample(cursor_xy=click_pin)
            except Exception:
                combo_sample = {}
            signals = _merge_combo_into_signals(signals, combo_sample)
        signals = strip_combo_if_combolbox(signals) if isinstance(signals, dict) else signals
        if isinstance(signals, dict):
            note_committed_combo_from_signals(signals)
        if not windows and not signals:
            return
        seal = (
            windows if windows else None,
            dict(signals) if signals else None,
        )
        with self._lock:
            if self._after_owner_index != owner:
                return
            self._after_owner_index = None
            self._after_seals[owner] = seal
        with self._event_json_lock():
            if self._patch_sealed_after_cache(run_dir, owner, seal):
                with self._lock:
                    if self._after_seals.get(owner) == seal:
                        self._after_seals.pop(owner, None)

    def _seal_open_after_cache(
        self,
        windows: tuple[WindowInfo, ...] | None,
        signals: dict[str, Any] | None,
    ) -> None:
        """Write this gesture's before-cache as the previous event's after-cache."""
        if not windows and not signals:
            return
        with self._lock:
            owner = self._after_owner_index
            events = list(self._events)
        seal_signals = dict(signals) if signals else None
        if owner is not None:
            owner_event = next((ev for ev in events if ev.index == owner), None)
            if owner_event is not None and _needs_scroll_reread(owner_event):
                # The settle cache may already be the next bar under the
                # pointer. Drop that scroll and take this drag's bar from reads
                # that already completed. No UIA call here: this runs on the
                # press path, and a timed-out call would stall the next press.
                seal_signals = _replace_scroll_from_reread(
                    _without_scroll_fields(seal_signals),
                    owner_event,
                    allow_uia=False,
                )
            elif owner_event is not None and owner_event.kind in CLICK_KINDS:
                # The next gesture's scroll was read under the next pointer, so
                # it can be another window's bar (a dialog the click opened).
                # Keep this click's own settled scroll instead.
                seal_signals = _without_scroll_fields(seal_signals)
            click_pin = (
                _click_pin_xy_for_event(owner_event)
                if owner_event is not None
                else None
            )
            if click_pin is not None:
                try:
                    combo_sample = read_combo_sample(cursor_xy=click_pin)
                except Exception:
                    combo_sample = {}
                seal_signals = _merge_combo_into_signals(seal_signals, combo_sample)
            state_pin = _press_pin_xy_for_control_state(owner_event)
            if state_pin is not None:
                seal_signals = _control_state_at_press_pin(seal_signals, state_pin)
            # Next-before under an open ComboLBox must not poison prior after.
            seal_signals = (
                strip_combo_if_combolbox(seal_signals)
                if isinstance(seal_signals, dict)
                else seal_signals
            )
            if isinstance(seal_signals, dict):
                note_committed_combo_from_signals(seal_signals)
        if not windows and not seal_signals:
            return
        seal = (
            tuple(windows) if windows else None,
            dict(seal_signals) if seal_signals else None,
        )
        with self._lock:
            if self._after_owner_index != owner or owner is None:
                return
            self._after_owner_index = None
            self._after_seals[owner] = seal
            run_dir = self._run_dir
        if run_dir is None:
            return
        # The hook must not rewrite event JSON. A window step that has not
        # finished applies the seal itself; this thread patches one that has.
        thread = threading.Thread(
            target=self._apply_stored_after_seal,
            args=(run_dir, owner),
            name=f"window-after-seal-{owner}",
            daemon=True,
        )
        thread.start()
        with self._lock:
            self._window_step_threads.append(thread)

    def _apply_stored_after_seal(self, run_dir: Path, event_index: int) -> None:
        """Patch an after-cache that the window step already wrote."""
        with self._event_json_lock():
            with self._lock:
                seal = self._after_seals.get(event_index)
            if seal is None:
                return
            if not self._patch_sealed_after_cache(run_dir, event_index, seal):
                return
            with self._lock:
                if self._after_seals.get(event_index) == seal:
                    self._after_seals.pop(event_index, None)

    def _patch_sealed_after_cache(
        self,
        run_dir: Path,
        event_index: int,
        seal: tuple[tuple[WindowInfo, ...] | None, dict[str, Any] | None],
    ) -> bool:
        """Patch a finished window debug. Caller holds the event JSON lock."""
        path = event_json_path(run_dir, event_index)
        raw = read_json(path, None)
        if not isinstance(raw, dict):
            return False
        debug = raw.get("window_snapshot_debug")
        if not isinstance(debug, dict):
            return False
        # Sidecar peels leave signals_* as paths; hydrate so point_window survives.
        hydrated = hydrate_window_snapshot_debug(run_dir, event_index, debug)
        if isinstance(hydrated, dict):
            debug = hydrated
        _apply_next_before_to_debug(debug, seal[0], seal[1])
        raw["window_snapshot_debug"] = debug
        write_event_json(run_dir, raw)
        with self._lock:
            events = self._events
            for index, event in enumerate(events):
                if event.index == event_index:
                    events[index] = RecordedEvent.from_dict(raw)
                    break
        return True

    def _start_windows_before(self) -> tuple[WindowInfo, ...] | None:
        """Window list from the recording-start scan, if that scan has finished."""
        with self._lock:
            cached = self._start_windows
        if not cached:
            return None
        return cached

    def _start_signals_before(self) -> dict[str, Any] | None:
        with self._lock:
            cached = self._start_signals
        if not cached:
            return None
        return dict(cached)

    def _discard_press_capture_entry(
        self,
        entry: tuple[
            tuple[str, int, tuple[int, int]] | None,
            tuple[WindowInfo, ...] | None,
        ]
        | None,
    ) -> None:
        if entry is None:
            return
        shot = entry[0]
        if shot is None:
            return
        path = Path(shot[0])
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def _discard_drag_end_capture_entry(
        self,
        captures: dict[int, tuple[str, int, tuple[int, int]]] | None,
    ) -> None:
        _discard_pending_drag_end_capture_files(captures)

    def _capture_pending_left_press(
        self,
        run_dir: Path,
        x: int,
        y: int,
        *,
        text_event_index: int | None = None,
        text_meta: dict[str, Any] | None = None,
    ) -> None:
        """Reuse the settle-loop window cache; defer only the before-shot off the hook.

        ``windows_before`` is the last settle snapshot (seeded at recording start),
        so title-bar close still diffs against the pre-click window list without
        enumerating windows inside ``WH_MOUSE_LL``.
        """
        settle_frame, settle_latch_note = self._latch_settle_frame(x, y)
        _ = run_dir
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        # Seal the previous event's after from settle cache before latching this
        # press's idle-EFP scroll onto signals_before.
        self._seal_open_after_cache(windows_before, signals_before)
        click_window = self._click_window_payload_at(x, y)
        with self._lock:
            self._left_press_seq += 1
            seq = self._left_press_seq
            self._left_press_walls.append(time.time())
            self._pending_screenshot = None
            self._pending_windows_before = windows_before or None
            self._pending_click_window = click_window
            self._left_press_captures[seq] = (None, windows_before or None)
            self._left_press_click_windows[seq] = click_window
            self._left_press_uia[seq] = None
            # Hook-safe memcpy of already-probed idle EFP (no live UIA here).
            idle = self._idle_efp_payload_near_press_locked(x, y)
            self._left_press_efp_idle[seq] = idle
            self._last_press_list_item_name = (
                str(idle.get("name") or "").strip() or None
                if isinstance(idle, dict)
                and str(idle.get("control_type") or "").strip().casefold() == "list_item"
                else None
            )
            # True drag-before scroll comes from idle LED probe, not post-release
            # pin re-read. Latch after sealing the prior after-cache.
            signals_before = _merge_idle_efp_scroll_into_signals(signals_before, idle)
            self._pending_signals_before = signals_before
            self._left_press_signals[seq] = signals_before
        self._enqueue(
            _DeferredCaptureJob(
                action="pending_left_press",
                cursor_xy=(x, y),
                press_seq=seq,
                action_monotonic=time.monotonic(),
                text_event_index=text_event_index,
                flush_meta=text_meta,
                settle_frame=settle_frame,
                settle_latch_note=settle_latch_note,
            )
        )
        # Other monitors, captured now so a later cross-monitor drop is pre-drag.
        self._capture_pending_drag_end_screens()

    def _capture_pending_right_press(self, run_dir: Path, x: int, y: int) -> None:
        """Reuse the settle-loop window cache; defer only the right-press before-shot."""
        settle_frame, settle_latch_note = self._latch_settle_frame(x, y)
        _ = run_dir
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        self._seal_open_after_cache(windows_before, signals_before)
        click_window = self._click_window_payload_at(x, y)
        with self._lock:
            self._right_press_seq += 1
            seq = self._right_press_seq
            self._pending_right_screenshot = None
            self._pending_right_windows_before = windows_before or None
            self._pending_right_signals_before = signals_before
            self._pending_right_click_window = click_window
            self._right_press_captures[seq] = (None, windows_before or None)
            self._right_press_signals[seq] = signals_before
            self._right_press_click_windows[seq] = click_window
            self._right_press_uia[seq] = None
            self._right_press_efp_idle[seq] = self._idle_efp_payload_near_press_locked(
                x, y
            )
        self._enqueue(
            _DeferredCaptureJob(
                action="pending_right_press",
                cursor_xy=(x, y),
                press_seq=seq,
                settle_frame=settle_frame,
                settle_latch_note=settle_latch_note,
            )
        )

    def _start_pre_click_pump(self) -> None:
        """Refresh windows and UI Automation off the mouse hook."""
        self._stop_pre_click_pump()
        self._pre_click_stop.clear()
        context = threading.Thread(
            target=self._pre_click_context_loop,
            name="screen-recorder-preclick-context",
            daemon=True,
        )
        with self._lock:
            self._pre_click_context_thread = context
        self._refresh_pre_click_monitors()
        context.start()

    def _stop_pre_click_pump(self, *, invalidate_context: bool = False) -> None:
        self._pre_click_stop.set()
        with self._lock:
            if invalidate_context:
                self._context_epoch += 1
            context = self._pre_click_context_thread
            self._pre_click_context_thread = None
        if (
            context is not None
            and context.is_alive()
            and context is not threading.current_thread()
        ):
            context.join(timeout=1.0)

    def _pre_click_context_loop(self) -> None:
        """Refresh the window list and UI Automation until stop.

        Never runs on the hook or the grab thread. Waits for the recording-start
        scan so a second EnumWindows cannot replace that list before an early
        click records it.
        """
        me = threading.current_thread()
        while not self._pre_click_stop.is_set():
            if not self._settle_windows_ready.is_set():
                if self._pre_click_stop.wait(0.02):
                    return
                continue
            with self._lock:
                if self._pre_click_context_thread is not me:
                    return
                run_dir = self._run_dir
                accepting = self._accepting_input
            if run_dir is None or not accepting:
                if self._pre_click_stop.wait(_PRE_CLICK_CONTEXT_INTERVAL_S):
                    return
                continue
            self._refresh_last_settle_windows()
            self._refresh_slow_verify_signals()
            self._refresh_pre_click_monitors()
            if self._pre_click_stop.wait(_PRE_CLICK_CONTEXT_INTERVAL_S):
                return

    def _refresh_pre_click_monitors(self) -> None:
        """Cache monitor rectangles so a click can match a frame without grabbing."""
        try:
            with mss.mss() as sct:
                monitors = tuple(
                    (
                        idx,
                        int(sct.monitors[idx]["left"]),
                        int(sct.monitors[idx]["top"]),
                        int(sct.monitors[idx]["width"]),
                        int(sct.monitors[idx]["height"]),
                    )
                    for idx in range(1, len(sct.monitors))
                )
        except Exception:
            return
        with self._lock:
            self._pre_click_monitors = monitors

    def _monitor_index_for_point(self, x: int, y: int) -> int | None:
        with self._lock:
            monitors = self._pre_click_monitors
        for index, left, top, width, height in monitors:
            if left <= int(x) < left + width and top <= int(y) < top + height:
                return int(index)
        try:
            return int(_monitor_at_point(x, y)[0])
        except Exception:
            return None

    def _monitor_fields_at_point(
        self,
        x: int,
        y: int,
    ) -> tuple[int | None, tuple[int, int] | None]:
        """Return ``(monitor_index, (left, top))`` for a global point."""
        with self._lock:
            monitors = self._pre_click_monitors
        for index, left, top, width, height in monitors:
            if left <= int(x) < left + width and top <= int(y) < top + height:
                return int(index), (int(left), int(top))
        try:
            mon_idx, left, top, _, _ = _monitor_at_point(x, y)
            return int(mon_idx), (int(left), int(top))
        except Exception:
            return None, None

    def _alloc_before_shot_frame_id(self) -> int:
        with self._lock:
            self._before_shot_frame_id += 1
            return int(self._before_shot_frame_id)

    def _install_raw_before_shot(self, frame: _RawBeforeShot) -> bool:
        """Install a grab-only raw frame for ``frame.monitor_index``."""
        mon_key = int(frame.monitor_index)
        with self._lock:
            self._last_settle_frames[mon_key] = frame
            self._last_settle_frame = frame
        return True

    def _publish_last_settle_frame(
        self,
        source: Path,
        mon_index: int,
        mon_offset: tuple[int, int],
        *,
        event_index: int | None = None,
    ) -> bool:
        """Copy a finalize/stop JPEG to the durable debug path.

        Does not update per-monitor click pins (those are raw frames from the
        before-shot loop). ``mon_index`` / ``mon_offset`` / ``event_index`` are
        accepted for call-site compatibility.
        """
        _ = mon_index, mon_offset, event_index
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None or not source.is_file():
            return False
        durable = last_settle_frame_path(run_dir)
        durable.parent.mkdir(parents=True, exist_ok=True)
        try:
            import shutil

            if source.resolve() != durable.resolve():
                shutil.copy2(source, durable)
        except OSError:
            return False
        return True

    def _latest_settle_frame_for_monitor(
        self,
        monitor_index: int,
    ) -> _RawBeforeShot | None:
        """Return the newest published before-shot for ``monitor_index``."""
        mon_key = int(monitor_index)
        with self._lock:
            published = self._last_settle_frames.get(mon_key)
            if published is not None:
                return published
            last = self._last_settle_frame
            if last is not None and int(last.monitor_index) == mon_key:
                return last
        return None

    def _latch_settle_frame(
        self,
        x: int,
        y: int,
    ) -> tuple[_RawBeforeShot | None, str]:
        """Pin the newest finished before-shot for the click's monitor.

        Hook-safe: no capture, no encode, no log I/O. The note string is logged
        later on the worker when the frame is adopted (or when adopt falls back).
        """
        click_mon = self._monitor_index_for_point(x, y)
        if click_mon is None:
            return None, f"miss xy=({int(x)},{int(y)}) reason=no_click_monitor"
        with self._lock:
            published = self._last_settle_frames.get(int(click_mon))
            if published is None:
                last = self._last_settle_frame
                if last is not None and int(last.monitor_index) == int(click_mon):
                    published = last
            if published is None:
                published_mons = sorted(int(k) for k in self._last_settle_frames.keys())
                last = self._last_settle_frame
                last_mon = int(last.monitor_index) if last is not None else None
                return (
                    None,
                    f"miss xy=({int(x)},{int(y)}) reason=no_frame_for_mon "
                    f"click_mon={int(click_mon)} published_mons={published_mons} "
                    f"last_mon={last_mon}",
                )
            frame_id = int(published.frame_id)
            self._settle_pins[frame_id] = self._settle_pins.get(frame_id, 0) + 1
            return (
                published,
                f"ok xy=({int(x)},{int(y)}) frame_id={frame_id} "
                f"mon={int(published.monitor_index)} "
                f"offset={tuple(published.monitor_offset)} "
                f"size={tuple(published.size)}",
            )

    def _log_before_shot(self, run_dir: Path | None, text: str) -> None:
        """Append a before-shot debug line; never raise (worker / tests)."""
        if run_dir is None:
            return
        log_fn = getattr(self, "_log", None)
        if not callable(log_fn):
            return
        try:
            log_fn(run_dir, f"before-shot {text}")
        except Exception:
            pass

    def _log_before_shot_finalize(
        self,
        run_dir: Path | None,
        *,
        event_index: int | None,
        press_seq: int | None,
        pending_shot: tuple[str, int, tuple[int, int]] | None,
        side: str,
    ) -> None:
        """Log whether emit reused the press pending JPEG or live-captures."""
        if pending_shot is None:
            self._log_before_shot(
                run_dir,
                f"finalize side={side} event={event_index} press_seq={press_seq} "
                f"pending=missing path=live_capture",
            )
            return
        src = Path(pending_shot[0])
        if src.is_file():
            self._log_before_shot(
                run_dir,
                f"finalize side={side} event={event_index} press_seq={press_seq} "
                f"pending=ok mon={pending_shot[1]} src={src.name}",
            )
            return
        self._log_before_shot(
            run_dir,
            f"finalize side={side} event={event_index} press_seq={press_seq} "
            f"pending=missing_file src={src.name} path=live_capture",
        )

    def _unpin_settle_frame(
        self,
        info: _RawBeforeShot | None,
    ) -> None:
        if info is None:
            return
        frame_id = int(info.frame_id)
        with self._lock:
            count = self._settle_pins.get(frame_id, 0) - 1
            if count > 0:
                self._settle_pins[frame_id] = count
                return
            self._settle_pins.pop(frame_id, None)

    def _encode_raw_before_shot(
        self,
        frame: _RawBeforeShot,
        dest: Path,
        *,
        write_durable: bool = True,
    ) -> tuple[tuple[str, int, tuple[int, int]] | None, str]:
        """JPEG-encode a raw before-shot to ``dest`` (worker / adopt path)."""
        try:
            from PIL import Image

            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if dest.is_file():
                    dest.unlink()
            except OSError:
                pass
            img = Image.frombytes("RGB", frame.size, frame.rgb)
            img.save(dest, format="JPEG")
            if write_durable:
                with self._lock:
                    run_dir = self._run_dir
                if run_dir is not None:
                    durable = last_settle_frame_path(run_dir)
                    try:
                        import shutil

                        if dest.resolve() != durable.resolve():
                            shutil.copy2(dest, durable)
                    except OSError:
                        pass
            return (
                (
                    str(dest),
                    int(frame.monitor_index),
                    (int(frame.monitor_offset[0]), int(frame.monitor_offset[1])),
                ),
                "encode_ok",
            )
        except Exception as exc:
            return None, f"encode_fail {type(exc).__name__}: {exc}"

    def _take_latched_settle_frame(
        self,
        latched: _RawBeforeShot | None,
        x: int,
        y: int,
        dest: Path,
    ) -> tuple[tuple[str, int, tuple[int, int]] | None, str]:
        """Encode the raw frame pinned at the hook when it matches the click monitor."""
        if latched is None:
            return None, "adopt_skip reason=no_latched_frame"
        try:
            click_mon = self._monitor_index_for_point(x, y)
            if click_mon is None:
                return None, (
                    f"adopt_skip reason=no_click_monitor_at_adopt "
                    f"latched_mon={int(latched.monitor_index)} "
                    f"xy=({int(x)},{int(y)})"
                )
            if int(latched.monitor_index) != int(click_mon):
                return None, (
                    f"adopt_skip reason=monitor_mismatch "
                    f"latched_mon={int(latched.monitor_index)} "
                    f"click_mon={int(click_mon)} xy=({int(x)},{int(y)})"
                )
            encoded, encode_note = self._encode_raw_before_shot(latched, dest)
            if encoded is None:
                return None, (
                    f"adopt_skip reason=encode_fail "
                    f"frame_id={int(latched.frame_id)} mon={int(latched.monitor_index)} "
                    f"{encode_note}"
                )
            return encoded, (
                f"adopt_ok frame_id={int(latched.frame_id)} "
                f"mon={int(latched.monitor_index)} dest={dest.name}"
            )
        except Exception as exc:
            return None, f"adopt_skip reason=exception {type(exc).__name__}: {exc}"
        finally:
            self._unpin_settle_frame(latched)

    def _copy_published_settle_frame(
        self,
        published: _RawBeforeShot,
        dest: Path,
    ) -> tuple[tuple[str, int, tuple[int, int]] | None, str]:
        encoded, encode_note = self._encode_raw_before_shot(published, dest)
        if encoded is None:
            return None, (
                f"published_encode_fail frame_id={int(published.frame_id)} "
                f"mon={int(published.monitor_index)} {encode_note}"
            )
        return encoded, (
            f"published_ok frame_id={int(published.frame_id)} "
            f"mon={int(published.monitor_index)} dest={dest.name}"
        )

    def _pending_screenshot_from_settle_or_capture(
        self,
        run_dir: Path,
        x: int,
        y: int,
        dest: Path,
        settle_frame: _RawBeforeShot | None = None,
        *,
        settle_latch_note: str | None = None,
        press_seq: int | None = None,
    ) -> tuple[str, int, tuple[int, int]]:
        """Adopt the before-shot frame pinned at the hook (JPEG on the worker).

        That frame is the newest before-shot loop sample for this click's
        monitor finished before mouse-down. If the pin is missing or the wrong
        monitor, reuse the latest published frame for the click monitor.
        Otherwise grab live.
        """
        prefix = f"press_seq={press_seq} " if press_seq is not None else ""
        if settle_latch_note:
            self._log_before_shot(run_dir, f"{prefix}latch {settle_latch_note}")
        taken, adopt_note = self._take_latched_settle_frame(settle_frame, x, y, dest)
        if taken is not None:
            self._log_before_shot(run_dir, f"{prefix}path=latched {adopt_note}")
            return taken
        self._log_before_shot(run_dir, f"{prefix}{adopt_note}")
        click_mon = self._monitor_index_for_point(x, y)
        if click_mon is None:
            try:
                click_mon, _, _, _, _ = _monitor_at_point(x, y)
            except Exception:
                click_mon = None
        if click_mon is not None:
            last = self._latest_settle_frame_for_monitor(int(click_mon))
            if last is not None:
                copied, published_note = self._copy_published_settle_frame(last, dest)
                if copied is not None:
                    self._log_before_shot(
                        run_dir,
                        f"{prefix}path=published_fallback "
                        f"click_mon={int(click_mon)} {published_note}",
                    )
                    return copied
                self._log_before_shot(
                    run_dir,
                    f"{prefix}published_fallback_failed "
                    f"click_mon={int(click_mon)} {published_note}",
                )
        self._log_before_shot(
            run_dir,
            f"{prefix}path=live_fallback xy=({int(x)},{int(y)}) "
            f"click_mon={click_mon} dest={dest.name}",
        )
        return _capture_screenshot_at_point(x, y, dest)

    def _queue_event(self, item: _QueuedEvent) -> None:
        self._enqueue(item)

    def _remember_pointer_cursor(self, cursor_xy: tuple[int, int]) -> None:
        with self._lock:
            self._last_pointer_cursor_xy = cursor_xy

    def _queue_pointer_event_immediate(
        self,
        *,
        kind: str,
        cursor_xy: tuple[int, int],
        button: str | None = None,
        scroll_delta: int | None = None,
        modifiers: list[str] | None = None,
        timestamp_utc: str | None = None,
        event_index: int | None = None,
    ) -> None:
        """Reserve an index and enqueue screenshot/UIA work off the mouse hook thread.

        Pass ``event_index`` to reuse an index reserved earlier (e.g. first press
        of a double-click).
        """
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            reserved_index = event_index
        # One settle-cache copy feeds the flushed text, this event's before-sample,
        # and the previous event's after-cache.
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        shared_mon, shared_off = self._monitor_fields_at_point(
            int(cursor_xy[0]),
            int(cursor_xy[1]),
        )
        # Recover before reserving this gesture's index so synthesized text sorts
        # before the following click/scroll/etc.
        self._recover_missed_text_before_flush(signals_before)
        with self._lock:
            if self._run_dir is None:
                return
            if reserved_index is None:
                index = self._next_index
                self._next_index += 1
            else:
                index = reserved_index
        self._flush_pending_text_input(
            shared_end_index=index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=windows_before,
            sealed_signals=signals_before,
            seal_sample_supplied=True,
        )
        self._remember_pointer_cursor(cursor_xy)
        # Pre-click window list comes from the settle cache. click_window is one
        # WindowFromPoint (no full window scan) and stays on the hook.
        # Screenshot stays deferred.
        self._seal_open_after_cache(windows_before, signals_before)
        self._claim_after_owner(index)
        click_window = self._click_window_payload_at(int(cursor_xy[0]), int(cursor_xy[1]))
        settle_frame, settle_latch_note = self._latch_settle_frame(
            int(cursor_xy[0]),
            int(cursor_xy[1]),
        )
        self._enqueue(
            _DeferredCaptureJob(
                action="mouse_pointer_event",
                kind=kind,
                cursor_xy=cursor_xy,
                event_index=index,
                timestamp_utc=action_timestamp_utc,
                button=button,
                modifiers=modifiers,
                scroll_delta=scroll_delta,
                windows_before=windows_before or None,
                click_window=click_window,
                signals_before=signals_before,
                refresh_pre_type=True,
                settle_frame=settle_frame,
                settle_latch_note=settle_latch_note,
                action_monotonic=time.monotonic(),
            )
        )

    def _queue_keyboard_event_immediate(
        self,
        *,
        kind: str,
        cursor_xy: tuple[int, int] | None,
        key: str | None = None,
        keys: list[str] | None = None,
        text: str | None = None,
        timestamp_utc: str | None = None,
        event_index: int | None = None,
    ) -> None:
        """Reserve indices and enqueue screenshot work off the keyboard hook thread."""
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        with self._lock:
            if self._run_dir is None:
                return
            if event_index is None:
                index = self._next_index
                self._next_index += 1
            else:
                index = event_index
            # Hand off the list object. A paste slot inside it can still be
            # filled by an earlier queued clipboard read before this job runs.
            flush_chars = self._pending_text_chars
            flush_meta = self._pending_text_meta
            ime_payload = self._pending_ime_payload_locked()
            self._pending_text_chars = []
            self._pending_text_caret = 0
            self._pending_text_meta = None
            self._pending_ime_saw_chinese = None
            self._pending_ime_lang_id = None
            self._cancel_pre_key_settle_timer_locked()
            pending_pre_key = self._pending_pre_key_screenshot
            self._pending_pre_key_screenshot = None
        if flush_meta is not None and ime_payload is not None:
            flush_meta["ime"] = ime_payload
        shared_index = index if cursor_xy is not None else None
        shared_mon: int | None = None
        shared_off: tuple[int, int] | None = None
        if cursor_xy is not None:
            shared_mon, shared_off = self._monitor_fields_at_point(
                int(cursor_xy[0]),
                int(cursor_xy[1]),
            )
        windows_before = self._cached_windows_before()
        signals_before = self._cached_signals_before()
        self._seal_open_after_cache(windows_before, signals_before)
        self._claim_after_owner(index)
        self._enqueue(
            _DeferredCaptureJob(
                action="keyboard_event",
                kind=kind,
                cursor_xy=cursor_xy,
                event_index=index,
                timestamp_utc=action_timestamp_utc,
                key=key,
                keys=keys,
                text=text,
                action_monotonic=time.monotonic(),
                flush_chars=flush_chars or None,
                flush_meta=flush_meta,
                shared_end_index=shared_index,
                shared_end_monitor=shared_mon,
                shared_end_offset=shared_off,
                pending_pre_key=pending_pre_key,
                windows_before=windows_before,
                signals_before=signals_before,
                refresh_pre_type=True,
                window_after_sealed=windows_before is not None,
                sealed_windows_after=windows_before,
                sealed_signals_after=signals_before,
            )
        )

    def _adopt_typing_monitor_settle_end_shot(
        self,
        run_dir: Path,
        text_index: int,
        typing_monitor: int,
    ) -> tuple[str, int, tuple[int, int]] | None:
        """JPEG-encode the typing monitor's before-shot cache for cross-monitor OCR.

        No live mss grab: reuse ``_last_settle_frames`` for the typing display.
        """
        dest = screenshot_path_for_event_end(run_dir, text_index)
        frame = self._latest_settle_frame_for_monitor(int(typing_monitor))
        if frame is None:
            if dest.is_file():
                return str(dest), int(typing_monitor), (0, 0)
            return None
        if dest.is_file():
            return (
                str(dest),
                int(frame.monitor_index),
                (int(frame.monitor_offset[0]), int(frame.monitor_offset[1])),
            )
        encoded, _note = self._encode_raw_before_shot(frame, dest, write_durable=False)
        return encoded

    def _discard_pending_pre_type_locked(self) -> None:
        pending = self._pending_pre_type_screenshot
        self._pending_pre_type_screenshot = None
        if pending is None:
            return
        path = Path(pending.path)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def _discard_pending_pre_key_locked(self) -> None:
        pending = self._pending_pre_key_screenshot
        self._pending_pre_key_screenshot = None
        if pending is None:
            return
        path = Path(pending.path)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def _cancel_pre_key_settle_timer_locked(self) -> None:
        pending = self._pending_pre_key_timer
        self._pending_pre_key_timer = None
        if pending is not None:
            pending.cancel()

    def _cancel_ime_commit_timer_locked(self) -> None:
        pending = self._pending_ime_commit_timer
        self._pending_ime_commit_timer = None
        if pending is not None:
            pending.cancel()

    def _cancel_ime_commit_timer(self) -> None:
        with self._lock:
            self._cancel_ime_commit_timer_locked()

    def _schedule_ime_commit_flush(self) -> None:
        """After Chinese IME Enter, flush once composition has time to commit."""
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            self._cancel_ime_commit_timer_locked()
            timer = threading.Timer(
                _IME_COMMIT_SETTLE_S, self._on_ime_commit_settle_timer
            )
            timer.daemon = True
            self._pending_ime_commit_timer = timer
            timer.start()

    def _on_ime_commit_settle_timer(self) -> None:
        with self._lock:
            self._pending_ime_commit_timer = None
            if (
                self._run_dir is None
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            run_dir = self._run_dir
        try:
            self._log(
                run_dir,
                "key action=ime_commit_flush_scheduled "
                f"delay_s={_IME_COMMIT_SETTLE_S}",
            )
        except Exception:
            pass
        self._enqueue(_DeferredCaptureJob(action="flush_ime_commit_text"))

    def _flush_ime_commit_with_sealed_sample(self) -> None:
        """Live-sample committed UIA and seal it onto the pending text_input.

        Used by the delayed IME Enter worker job and by stop when no following
        gesture already supplied an after-sample.
        """
        with self._lock:
            if not self._pending_text_chars or self._pending_text_meta is None:
                return
            meta = self._pending_text_meta
            cursor = meta.get("cursor_xy")
        cursor_xy: tuple[int, int] | None = None
        if isinstance(cursor, (tuple, list)) and len(cursor) == 2:
            try:
                cursor_xy = (int(cursor[0]), int(cursor[1]))
            except (TypeError, ValueError):
                cursor_xy = None
        try:
            signals = capture_step_signals(
                cursor_xy=cursor_xy,
                kind="text_input",
            )
        except Exception:
            signals = {}
        if not isinstance(signals, dict):
            signals = {}
        windows = self._cached_windows_before() or ()
        self._flush_pending_text_input(
            seal_after_to_cache=True,
            sealed_windows=windows,
            sealed_signals=signals,
            seal_sample_supplied=True,
        )

    def _schedule_pre_key_settle(self) -> None:
        """After typing pauses, capture a before-shot for the next Tab/Enter/etc."""
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            self._cancel_pre_key_settle_timer_locked()
            timer = threading.Timer(_PRE_KEY_SETTLE_S, self._on_pre_key_settle_timer)
            timer.daemon = True
            self._pending_pre_key_timer = timer
            timer.start()

    def _on_pre_key_settle_timer(self) -> None:
        with self._lock:
            self._pending_pre_key_timer = None
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
        self._enqueue(
            _DeferredCaptureJob(
                action="settle_pre_key",
            )
        )

    def _mirror_shot_to_pre_key(
        self,
        shot: _PendingPreTypeShot,
        run_dir: Path,
    ) -> None:
        """Copy a settled frame into the pre-key slot for the next key_press."""
        with self._lock:
            self._discard_pending_pre_key_locked()
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
            ):
                return
        dest = _pending_pre_key_capture_path(run_dir)
        src = Path(shot.path)
        try:
            if src.resolve() != dest.resolve():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(src.read_bytes())
            elif not dest.is_file():
                return
        except OSError:
            return
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
            ):
                if dest.is_file():
                    try:
                        dest.unlink()
                    except OSError:
                        pass
                return
            self._pending_pre_key_screenshot = _PendingPreTypeShot(
                path=str(dest),
                monitor_index=shot.monitor_index,
                monitor_offset=shot.monitor_offset,
                focus_xy=shot.focus_xy,
            )

    def _refresh_pending_pre_key(self) -> None:
        """Capture the current typing UI as the next key_press before-shot."""
        with self._lock:
            run_dir = self._run_dir
            if (
                run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                return
            last_click_xy = self._last_pointer_cursor_xy
            text_meta = self._pending_text_meta
            self._discard_pending_pre_key_locked()

        mouse_xy = None
        try:
            pos = pyautogui.position()
            mouse_xy = (int(pos.x), int(pos.y))
        except Exception:
            pass

        focus_xy = None
        if isinstance(text_meta, dict):
            raw_focus = text_meta.get("cursor_xy")
            if isinstance(raw_focus, (tuple, list)) and len(raw_focus) == 2:
                focus_xy = (int(raw_focus[0]), int(raw_focus[1]))
        if focus_xy is None:
            typing_focus = resolve_typing_focus(
                last_click_xy=last_click_xy,
                mouse_xy=mouse_xy,
            )
            focus_xy = typing_focus.point
        if focus_xy is None:
            return

        pending_dest = _pending_pre_key_capture_path(run_dir)
        try:
            path, mon_idx, mon_offset = _capture_screenshot_at_point(
                focus_xy[0],
                focus_xy[1],
                pending_dest,
            )
        except Exception:
            return

        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is None
            ):
                stale = Path(path)
                if stale.is_file():
                    try:
                        stale.unlink()
                    except OSError:
                        pass
                return
            self._pending_pre_key_screenshot = _PendingPreTypeShot(
                path=path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                focus_xy=(int(focus_xy[0]), int(focus_xy[1])),
            )

    def _refresh_pending_pre_type(
        self,
        cursor_xy: tuple[int, int] | None = None,
    ) -> None:
        """Capture an empty-field frame after focus settles for the next text_input."""
        with self._lock:
            run_dir = self._run_dir
            if (
                run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is not None
            ):
                return
            last_click_xy = self._last_pointer_cursor_xy
            self._discard_pending_pre_type_locked()

        mouse_xy = cursor_xy or last_click_xy
        try:
            pos = pyautogui.position()
            mouse_xy = (int(pos.x), int(pos.y))
        except Exception:
            pass

        typing_focus = resolve_typing_focus(
            last_click_xy=last_click_xy,
            mouse_xy=mouse_xy,
        )
        focus_xy = typing_focus.point
        if focus_xy is None:
            return

        pending_dest = _pending_pre_type_capture_path(run_dir)
        try:
            path, mon_idx, mon_offset = _capture_screenshot_at_point(
                focus_xy[0],
                focus_xy[1],
                pending_dest,
            )
        except Exception:
            return

        shot = _PendingPreTypeShot(
            path=path,
            monitor_index=mon_idx,
            monitor_offset=mon_offset,
            focus_xy=(int(focus_xy[0]), int(focus_xy[1])),
        )
        with self._lock:
            if (
                self._run_dir is None
                or not self._accepting_input
                or self._finalizing
                or self._pending_text_meta is not None
            ):
                stale = Path(path)
                if stale.is_file():
                    try:
                        stale.unlink()
                    except OSError:
                        pass
                return
            self._pending_pre_type_screenshot = shot
        # Same settled UI is the best before-shot for a following Tab/Enter.
        self._mirror_shot_to_pre_key(shot, run_dir)

    def _pending_ime_payload_locked(self) -> dict[str, Any] | None:
        """Build ``ime`` dict from the current burst summary, or None."""
        if (
            self._pending_ime_saw_chinese is None
            and self._pending_ime_lang_id is None
        ):
            return None
        payload: dict[str, Any] = {}
        if self._pending_ime_saw_chinese is not None:
            payload["chinese"] = bool(self._pending_ime_saw_chinese)
        if self._pending_ime_lang_id is not None:
            payload["lang_id"] = int(self._pending_ime_lang_id)
        return payload or None

    def _note_pending_ime_locked(self) -> None:
        """Fold the latest IME sample into the pending typing-burst summary."""
        lang = self._last_ime_lang_id
        chinese = self._last_ime_chinese
        if lang is not None:
            self._pending_ime_lang_id = int(lang)
        if chinese is True:
            self._pending_ime_saw_chinese = True
        elif chinese is False and self._pending_ime_saw_chinese is None:
            self._pending_ime_saw_chinese = False

    def _flush_pending_text_input(
        self,
        *,
        shared_end_index: int | None = None,
        shared_end_monitor: int | None = None,
        shared_end_offset: tuple[int, int] | None = None,
        seal_after_to_cache: bool = False,
        sealed_windows: tuple[WindowInfo, ...] | None = None,
        sealed_signals: dict[str, Any] | None = None,
        seal_sample_supplied: bool = False,
    ) -> None:
        """Detach pending typed text and enqueue OCR/screenshot work off-hook.

        ``seal_after_to_cache`` is set when a later gesture is flushing this
        text. The after-sample is that gesture's already-copied settle cache,
        not a second read. A live window read would run after the gesture and
        attribute its window change to the typing step. ``point_window`` stays
        off this sample; the gesture records its own click target.
        """
        with self._lock:
            # A following gesture (or stop) wins over a delayed Chinese IME Enter.
            self._cancel_ime_commit_timer_locked()
            chars = self._pending_text_chars
            meta = self._pending_text_meta
            ime_payload = self._pending_ime_payload_locked()
            self._pending_text_chars = []
            self._pending_text_caret = 0
            self._pending_text_meta = None
            self._pending_ime_saw_chinese = None
            self._pending_ime_lang_id = None
            self._cancel_pre_key_settle_timer_locked()
        if not chars or meta is None:
            return
        if ime_payload is not None:
            meta["ime"] = ime_payload
        if seal_after_to_cache and not seal_sample_supplied:
            sealed_windows = self._cached_windows_before()
            sealed_signals = self._cached_signals_before()
        elif not seal_after_to_cache:
            sealed_windows = None
            sealed_signals = None
        if isinstance(sealed_signals, dict):
            sealed_signals = dict(sealed_signals)
            sealed_signals.pop("point_window", None)
        sealed = sealed_windows is not None or sealed_signals is not None
        self._enqueue(
            _DeferredCaptureJob(
                action="flush_text_input",
                flush_chars=chars,
                flush_meta=meta,
                shared_end_index=shared_end_index,
                shared_end_monitor=shared_end_monitor,
                shared_end_offset=shared_end_offset,
                window_after_sealed=sealed and seal_after_to_cache,
                sealed_windows_after=sealed_windows if seal_after_to_cache else None,
                sealed_signals_after=sealed_signals if seal_after_to_cache else None,
            )
        )

    def _begin_pending_text_input(
        self,
        cursor_xy: tuple[int, int] | None,
        *,
        timestamp_utc: str | None = None,
        before_pending_left_click: bool = False,
    ) -> None:
        """Reserve the text-input event; defer UIA + before-shot off the hook thread.

        Prefer a pre-captured empty-field frame (taken after the focusing click /
        key), falling back to a live grab only when none is available.

        When ``before_pending_left_click`` is set (UIA miss recovery), steal the
        index already reserved for the pending left gesture so the synthesized
        ``text_input`` sorts before that click.
        """
        mouse_xy = cursor_xy
        try:
            pos = pyautogui.position()
            mouse_xy = (int(pos.x), int(pos.y))
        except Exception:
            pass
        with self._lock:
            if self._run_dir is None:
                return
            last_click_xy = self._last_pointer_cursor_xy
            reserved = self._pending_click_event_index
            if before_pending_left_click and reserved is not None:
                index = int(reserved)
                self._pending_click_event_index = index + 1
                if self._next_index < index + 2:
                    self._next_index = index + 2
            else:
                index = self._next_index
                self._next_index += 1
            self._pending_text_chars = []
            self._pending_text_caret = 0
            pending_pre_type = self._pending_pre_type_screenshot
            self._pending_pre_type_screenshot = None
            provisional_xy = mouse_xy or last_click_xy or cursor_xy
            self._pending_ime_saw_chinese = None
            self._pending_ime_lang_id = None
            meta: dict[str, Any] = {
                "index": index,
                "cursor_xy": provisional_xy,
                "anchor_click_xy": None,
                "focus_rect": None,
                "ocr_clip_rect": None,
                "timestamp_utc": timestamp_utc or utc_now_iso(),
                "screenshot_path": "",
                "monitor_index": None,
                "monitor_offset": None,
                "capture_ready": threading.Event(),
                "windows_before": self._last_settle_windows,
                "signals_before": (
                    dict(self._last_settle_signals) if self._last_settle_signals else None
                ),
                # Missed-hook recovery runs on the following click, after live
                # UIA focus has already moved to that click target.
                "recovered_missed_text": bool(before_pending_left_click),
            }
            # Remember which prior event this burst seals so the worker can
            # re-patch focused/caret after a live type-start refresh.
            if self._after_owner_index is not None:
                meta["sealed_after_index"] = int(self._after_owner_index)
            self._pending_text_meta = meta
        self._seal_open_after_cache(
            meta.get("windows_before") if isinstance(meta.get("windows_before"), tuple) else None,
            meta.get("signals_before") if isinstance(meta.get("signals_before"), dict) else None,
        )
        self._enqueue(
            _DeferredCaptureJob(
                action="begin_text_input",
                meta=meta,
                pending_pre_type=pending_pre_type,
                last_click_xy=last_click_xy,
                mouse_xy=mouse_xy,
            )
        )

    def _append_text_input_char(
        self,
        char: str,
        cursor_xy: tuple[int, int] | None,
        *,
        timestamp_utc: str | None = None,
        before_pending_left_click: bool = False,
        literal: bool = False,
    ) -> None:
        with self._lock:
            if self._run_dir is None:
                return
            starting_burst = self._pending_text_meta is None

        if starting_burst:
            self._begin_pending_text_input(
                cursor_xy,
                timestamp_utc=timestamp_utc,
                before_pending_left_click=before_pending_left_click,
            )

        with self._lock:
            caret = max(0, min(self._pending_text_caret, len(self._pending_text_chars)))
            stored = _LiteralChar(char) if literal else char
            self._pending_text_chars[caret:caret] = [stored]
            self._pending_text_caret = caret + 1
            self._note_pending_ime_locked()
        self._schedule_pre_key_settle()

    def _paste_slot_token(self, paste_id: int) -> str:
        return f"\ue000paste:{paste_id}\ue001"

    def _defer_clipboard_paste(
        self,
        cursor_xy: tuple[int, int] | None,
        *,
        timestamp_utc: str,
        hotkey_keys: list[str],
    ) -> None:
        """Enqueue a clipboard read. The hook must not call pyperclip.

        A slot is reserved at the current caret so keys typed while the read
        blocks stay after the pasted text. The worker fills that same list
        even if a later flush already detached it.
        """
        with self._lock:
            if self._run_dir is None:
                return
            need_begin = self._pending_text_meta is None
        if need_begin:
            self._begin_pending_text_input(cursor_xy, timestamp_utc=timestamp_utc)
        with self._lock:
            if self._pending_text_meta is None:
                return
            self._paste_seq += 1
            slot = self._paste_slot_token(self._paste_seq)
            chars = self._pending_text_chars
            caret = max(0, min(self._pending_text_caret, len(chars)))
            chars.insert(caret, slot)
            self._pending_text_caret = caret + 1
            raw_index = self._pending_text_meta.get("index")
            text_index = raw_index if isinstance(raw_index, int) else None
        self._enqueue(
            _DeferredCaptureJob(
                action="read_clipboard_paste",
                cursor_xy=cursor_xy,
                timestamp_utc=timestamp_utc,
                keys=hotkey_keys,
                meta={"paste_slot": slot, "chars": chars, "text_index": text_index},
            )
        )

    def _fill_paste_slot_locked(self, chars: list[str], slot: str, text: str | None) -> None:
        try:
            idx = chars.index(slot)
        except ValueError:
            return
        replacement = list(text) if text else []
        chars[idx : idx + 1] = replacement
        if chars is self._pending_text_chars and self._pending_text_caret > idx:
            self._pending_text_caret += len(replacement) - 1

    def _worker_read_clipboard_paste(self, job: _DeferredCaptureJob) -> None:
        pasted = _safe_clipboard_text()
        text = pasted if pasted is not None and pasted.strip() else None
        meta = job.meta or {}
        slot = meta.get("paste_slot")
        chars = meta.get("chars")
        if isinstance(slot, str) and isinstance(chars, list):
            with self._lock:
                self._fill_paste_slot_locked(chars, slot, text)
            if text:
                self._schedule_pre_key_settle()
                return
            self._persist_failed_paste_hotkey(job, chars)
            return
        if text:
            self._append_text_input_text(
                text,
                job.cursor_xy,
                timestamp_utc=job.timestamp_utc,
            )
            return
        self._persist_failed_paste_hotkey(job, None)

    def _persist_failed_paste_hotkey(
        self,
        job: _DeferredCaptureJob,
        chars: list[str] | None,
    ) -> None:
        """Record Ctrl+V as a hotkey on this worker, before stop's sentinel.

        An empty or failed clipboard read must not enqueue the hotkey behind
        the stop sentinel, or the key press is dropped.
        """
        with self._lock:
            if self._run_dir is None:
                return
            detached = chars is not None and chars is not self._pending_text_chars
            flush_chars: list[str] = []
            flush_meta = None
            orphan_index: int | None = None
            ime_payload = None
            if not detached:
                flush_chars = self._pending_text_chars
                flush_meta = self._pending_text_meta
                ime_payload = self._pending_ime_payload_locked()
                self._pending_text_chars = []
                self._pending_text_caret = 0
                self._pending_text_meta = None
                self._pending_ime_saw_chinese = None
                self._pending_ime_lang_id = None
            chars_empty = chars is None or not chars
            if chars_empty:
                raw_index = (job.meta or {}).get("text_index")
                if isinstance(raw_index, int):
                    orphan_index = raw_index
                if not detached:
                    flush_meta = None
                    flush_chars = []
                    ime_payload = None
            if orphan_index is None:
                orphan_index = self._next_index
                self._next_index += 1
            self._cancel_pre_key_settle_timer_locked()
            pending_pre_key = self._pending_pre_key_screenshot
            self._pending_pre_key_screenshot = None
        if flush_meta is not None and ime_payload is not None:
            flush_meta["ime"] = ime_payload
        if flush_chars and flush_meta is not None:
            sealed_windows = self._cached_windows_before()
            self._worker_flush_text_input(
                _DeferredCaptureJob(
                    action="flush_text_input",
                    flush_chars=flush_chars,
                    flush_meta=flush_meta,
                    window_after_sealed=sealed_windows is not None,
                    sealed_windows_after=sealed_windows,
                    sealed_signals_after=self._cached_signals_before(),
                )
            )
        self._worker_keyboard_event(
            _DeferredCaptureJob(
                action="keyboard_event",
                kind="hotkey",
                cursor_xy=job.cursor_xy,
                event_index=orphan_index,
                timestamp_utc=job.timestamp_utc,
                keys=job.keys,
                pending_pre_key=pending_pre_key,
                refresh_pre_type=True,
            )
        )

    def _append_text_input_text(
        self,
        text: str,
        cursor_xy: tuple[int, int] | None,
        *,
        timestamp_utc: str | None = None,
        before_pending_left_click: bool = False,
    ) -> None:
        if not text:
            return
        with self._lock:
            if self._run_dir is None:
                return
            starting_burst = self._pending_text_meta is None

        if starting_burst:
            self._begin_pending_text_input(
                cursor_xy,
                timestamp_utc=timestamp_utc,
                before_pending_left_click=before_pending_left_click,
            )

        with self._lock:
            caret = max(0, min(self._pending_text_caret, len(self._pending_text_chars)))
            self._pending_text_chars[caret:caret] = list(text)
            self._pending_text_caret = caret + len(text)
        self._schedule_pre_key_settle()

    def _edit_pending_text_input(self, key: keyboard.Key | keyboard.KeyCode) -> bool:
        """Apply in-burst Backspace/Delete/Left/Right/Home/End. Returns True if handled."""
        if key not in (
            keyboard.Key.backspace,
            keyboard.Key.delete,
            keyboard.Key.left,
            keyboard.Key.right,
            keyboard.Key.home,
            keyboard.Key.end,
        ):
            return False
        with self._lock:
            if self._pending_text_meta is None:
                return False
            caret = max(0, min(self._pending_text_caret, len(self._pending_text_chars)))
            if key == keyboard.Key.backspace:
                if caret > 0:
                    del self._pending_text_chars[caret - 1]
                    self._pending_text_caret = caret - 1
                else:
                    self._pending_text_caret = caret
            elif key == keyboard.Key.delete:
                if caret < len(self._pending_text_chars):
                    del self._pending_text_chars[caret]
                self._pending_text_caret = caret
            elif key == keyboard.Key.left:
                self._pending_text_caret = max(0, caret - 1)
            elif key == keyboard.Key.right:
                self._pending_text_caret = min(len(self._pending_text_chars), caret + 1)
            elif key == keyboard.Key.home:
                self._pending_text_caret = 0
            else:  # end
                self._pending_text_caret = len(self._pending_text_chars)
            edited = True
        if edited:
            self._schedule_pre_key_settle()
        return edited

    def _cancel_pending_click_timer(self) -> None:
        with self._lock:
            pending = self._pending_click_timer
            self._pending_click_timer = None
        if pending is not None:
            pending.cancel()

    def _flush_superseded_pending_left_gesture(self) -> None:
        """Emit a pending deferred left click/hold/drag before a new press replaces it.

        Left clicks stay pending for ``_DOUBLE_CLICK_INTERVAL_S`` after mouse-up.
        A second press at a different location used to cancel that timer and
        overwrite ``_pending_click_coords`` without emitting — dropping the first
        click (e.g.「篩選」then a quick flyout pick). Flush first, same as stop.
        """
        self._cancel_pending_click_timer()
        with self._lock:
            pending_coords = self._pending_click_coords
            pending_down_at = self._pending_click_down_at
            left_press_dragging = self._left_press_dragging
            last_move_xy = self._last_move_xy
        if pending_coords is None:
            return
        sx, sy, button = pending_coords
        if left_press_dragging and last_move_xy is not None:
            ex, ey = last_move_xy
            if abs(sx - ex) > _DRAG_THRESHOLD_PX or abs(sy - ey) > _DRAG_THRESHOLD_PX:
                self._flush_pending_drag(sx, sy, ex, ey, button)
                return
        hold_duration = (
            time.monotonic() - pending_down_at if pending_down_at is not None else 0.0
        )
        if hold_duration >= _HOLD_THRESHOLD_S:
            self._flush_pending_hold(sx, sy, button, hold_duration)
            return
        self._flush_pending_click(sx, sy, button)

    def _discard_pending_drag_end_captures(self) -> None:
        with self._lock:
            captures = self._pending_drag_end_captures
            self._pending_drag_end_captures = None
        _discard_pending_drag_end_capture_files(captures)

    def _capture_pending_drag_end_screens(self) -> None:
        """Grab every monitor at mouse-down for a possible cross-monitor drop."""
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_drag_end_captures is not None:
                return
            if self._left_press_seq in self._drag_end_captures:
                return
            press_seq = self._left_press_seq
        self._enqueue(
            _DeferredCaptureJob(
                action="pending_drag_end",
                press_seq=press_seq,
            )
        )

    def _take_pending_left_event_index_locked(self) -> int:
        """Consume the mouse-down reserved index, or allocate if missing."""
        reserved = self._pending_click_event_index
        self._pending_click_event_index = None
        if reserved is not None:
            return int(reserved)
        index = self._next_index
        self._next_index += 1
        return index

    def _clear_pending_left_gesture(self) -> None:
        self._discard_pending_drag_end_captures()
        with self._lock:
            seq = self._left_press_seq
            stale = self._left_press_captures.pop(seq, None)
            drag_stale = self._drag_end_captures.pop(seq, None)
            self._left_press_seq += 1
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._pending_click_event_index = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            self._pending_screenshot = None
            self._pending_windows_before = None
            self._pending_signals_before = None
            self._pending_click_window = None
            self._left_press_click_windows.pop(seq, None)
            self._left_press_uia.pop(seq, None)
            self._left_press_efp.pop(seq, None)
            self._left_press_efp_idle.pop(seq, None)
            self._left_press_signals.pop(seq, None)
        self._discard_press_capture_entry(stale)
        self._discard_drag_end_capture_entry(drag_stale)

    def _clear_pending_right_gesture_locked(
        self,
        *,
        discard_capture: bool = True,
    ) -> tuple[
        tuple[tuple[str, int, tuple[int, int]] | None, tuple[WindowInfo, ...] | None] | None,
        tuple[str, int, tuple[int, int]] | None,
    ]:
        """Clear pending right-button gesture state.

        ``discard_capture=False`` (flush → emit) only drops mouse-down coords so
        a second mouse-up cannot flush again. Keep ``press_seq`` and the per-press
        maps (captures / EFP / click_window / signals) plus pending screenshot
        fallbacks for ``emit_right_gesture`` — same contract as left-click emit.
        """
        seq = self._right_press_seq
        stale = self._right_press_captures.pop(seq, None) if discard_capture else None
        if discard_capture:
            self._right_press_seq += 1
        self._pending_right_coords = None
        self._pending_right_down_at = None
        self._pending_right_timestamp_utc = None
        self._pending_right_modifiers = None
        if not discard_capture:
            # Emit worker still owns press maps + pending fallbacks.
            return None, None
        pending_shot = self._pending_right_screenshot
        self._pending_right_screenshot = None
        self._pending_right_windows_before = None
        self._pending_right_signals_before = None
        self._pending_right_click_window = None
        self._right_press_click_windows.pop(seq, None)
        self._right_press_uia.pop(seq, None)
        self._right_press_efp.pop(seq, None)
        self._right_press_efp_idle.pop(seq, None)
        self._right_press_signals.pop(seq, None)
        return stale, pending_shot

    def _clear_pending_right_gesture(self) -> None:
        with self._lock:
            stale, pending_shot = self._clear_pending_right_gesture_locked(
                discard_capture=True,
            )
        self._discard_press_capture_entry(stale)
        if pending_shot is not None:
            src = Path(pending_shot[0])
            if src.is_file():
                try:
                    src.unlink()
                except OSError:
                    pass

    def _snapshot_pressed_modifiers(self) -> list[str] | None:
        with self._lock:
            return _ordered_modifiers(self._pressed_modifiers)

    def _schedule_deferred_click(self, x: int, y: int, button: str, down_at: float) -> None:
        delay = max(0.0, _DOUBLE_CLICK_INTERVAL_S - (time.monotonic() - down_at))
        self._cancel_pending_click_timer()
        timer = threading.Timer(
            delay,
            self._emit_pending_click,
            args=(x, y, button),
        )
        timer.daemon = True
        with self._lock:
            self._pending_click_timer = timer
        timer.start()

    def _flush_pending_click(self, x: int, y: int, button: str) -> None:
        self._emit_pending_left_gesture(
            kind="click",
            x=x,
            y=y,
            button=button,
        )

    def _emit_pending_left_gesture(
        self,
        *,
        kind: str,
        x: int,
        y: int,
        button: str,
        timestamp_utc: str | None = None,
    ) -> bool:
        """Emit a deferred left click/double-click via ``emit_left_gesture``.

        Keeps the first-press capture maps (UIA / EFP / click_window) so the
        worker can attach ``uia_snapshot``. Clears only the deferred-click
        timer/coords so a following mouse-up does not emit again.
        """
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return False
            if self._pending_click_coords != (x, y, button):
                return False
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        # Recover before reserving the click index so text_input sorts earlier.
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return False
            if self._pending_click_coords != (x, y, button):
                return False
            click_index = self._take_pending_left_event_index_locked()
            press_seq = self._left_press_seq
            resolved_timestamp = (
                timestamp_utc
                or self._pending_click_timestamp_utc
                or utc_now_iso()
            )
            modifiers = self._pending_click_modifiers
            action_monotonic = self._pending_click_down_at or time.monotonic()
            self._pending_click_timer = None
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._claim_after_owner(click_index)
        shared_mon, shared_off = self._monitor_fields_at_point(x, y)
        self._flush_pending_text_input(
            shared_end_index=click_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._discard_pending_drag_end_captures()
        self._remember_pointer_cursor((x, y))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_left_gesture",
                kind=kind,
                cursor_xy=(x, y),
                event_index=click_index,
                timestamp_utc=resolved_timestamp,
                button=button,
                modifiers=modifiers,
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
            )
        )
        return True

    def _flush_pending_hold(
        self,
        x: int,
        y: int,
        button: str,
        duration_seconds: float,
        release_xy: tuple[int, int] | None = None,
    ) -> None:
        # Keep the release point when the pointer moved a little during the
        # hold: a short scrollbar-thumb drag stays under the drag threshold, and
        # analysis promotes it to a drag only when the scroll value changed.
        end_xy: tuple[int, int] | None = None
        if release_xy is not None:
            rx, ry = int(release_xy[0]), int(release_xy[1])
            if (rx, ry) != (int(x), int(y)):
                end_xy = (rx, ry)
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            if self._pending_click_coords != (x, y, button):
                return
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_click_coords != (x, y, button):
                return
            hold_index = self._take_pending_left_event_index_locked()
            press_seq = self._left_press_seq
            timestamp_utc = self._pending_click_timestamp_utc or utc_now_iso()
            modifiers = self._pending_click_modifiers
            action_monotonic = self._pending_click_down_at or time.monotonic()
            self._pending_click_timer = None
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._claim_after_owner(hold_index)
        shared_mon, shared_off = self._monitor_fields_at_point(x, y)
        self._flush_pending_text_input(
            shared_end_index=hold_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._discard_pending_drag_end_captures()
        self._remember_pointer_cursor((x, y))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_left_gesture",
                kind="hold",
                cursor_xy=(x, y),
                end_xy=end_xy,
                event_index=hold_index,
                timestamp_utc=timestamp_utc,
                button=button,
                modifiers=modifiers,
                duration_seconds=round(float(duration_seconds), 3),
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
            )
        )

    def _flush_pending_right(
        self,
        x: int,
        y: int,
        *,
        kind: str,
        duration_seconds: float | None = None,
    ) -> None:
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            if self._pending_right_coords != (x, y):
                return
            press_windows = self._pending_right_windows_before
            press_signals = self._pending_right_signals_before
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_right_coords != (x, y):
                return
            right_index = self._next_index
            self._next_index += 1
            press_seq = self._right_press_seq
            timestamp_utc = self._pending_right_timestamp_utc or utc_now_iso()
            modifiers = self._pending_right_modifiers
            action_monotonic = self._pending_right_down_at or time.monotonic()
            press_windows = self._pending_right_windows_before
            press_signals = self._pending_right_signals_before
            # Keep press_seq + capture/EFP maps for the emit worker (mirrors left).
            self._clear_pending_right_gesture_locked(discard_capture=False)
        self._claim_after_owner(right_index)
        shared_mon, shared_off = self._monitor_fields_at_point(x, y)
        self._flush_pending_text_input(
            shared_end_index=right_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._remember_pointer_cursor((x, y))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_right_gesture",
                kind=kind,
                cursor_xy=(x, y),
                event_index=right_index,
                timestamp_utc=timestamp_utc,
                button="right",
                modifiers=modifiers,
                duration_seconds=(
                    round(float(duration_seconds), 3) if duration_seconds is not None else None
                ),
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
            )
        )

    def _flush_pending_drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        button: str,
    ) -> None:
        with self._lock:
            run_dir = self._run_dir
            if run_dir is None:
                return
            if self._pending_click_coords != (x1, y1, button):
                return
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._recover_missed_text_before_flush(press_signals)
        with self._lock:
            if self._run_dir is None:
                return
            if self._pending_click_coords != (x1, y1, button):
                return
            drag_index = self._take_pending_left_event_index_locked()
            press_seq = self._left_press_seq
            pending_drag_end = self._pending_drag_end_captures
            self._pending_drag_end_captures = None
            # Claim the slot even when the mouse-down grab is still queued.
            # None means the worker should fill this slot. Stop must not delete
            # those files out from under the emit job.
            if pending_drag_end is not None or press_seq not in self._drag_end_captures:
                self._drag_end_captures[press_seq] = pending_drag_end
            timestamp_utc = self._pending_click_timestamp_utc or utc_now_iso()
            modifiers = self._pending_click_modifiers
            action_monotonic = self._pending_click_down_at or time.monotonic()
            self._pending_click_timer = None
            self._pending_click_coords = None
            self._pending_click_down_at = None
            self._pending_click_timestamp_utc = None
            self._pending_click_modifiers = None
            self._left_button_down = False
            self._left_press_dragging = False
            self._last_move_xy = None
            press_windows = self._pending_windows_before
            press_signals = self._pending_signals_before
        self._claim_after_owner(drag_index)
        end_click_window = self._click_window_payload_at(x2, y2)
        # Text after shares the drag *press* before-shot (start monitor).
        shared_mon, shared_off = self._monitor_fields_at_point(x1, y1)
        self._flush_pending_text_input(
            shared_end_index=drag_index,
            shared_end_monitor=shared_mon,
            shared_end_offset=shared_off,
            seal_after_to_cache=True,
            sealed_windows=press_windows,
            sealed_signals=press_signals,
            seal_sample_supplied=True,
        )
        self._remember_pointer_cursor((x2, y2))
        self._enqueue(
            _DeferredCaptureJob(
                action="emit_left_gesture",
                kind="drag",
                cursor_xy=(x1, y1),
                end_xy=(x2, y2),
                event_index=drag_index,
                timestamp_utc=timestamp_utc,
                button=button,
                modifiers=modifiers,
                press_seq=press_seq,
                refresh_pre_type=True,
                action_monotonic=action_monotonic,
                end_click_window=end_click_window,
            )
        )

    def _worker_loop(self) -> None:
        while True:
            item = self._event_queue.get()
            if item is _QUEUE_SENTINEL:
                return
            if isinstance(item, tuple) and len(item) == 2 and item[0] is _DRAIN_MARKER:
                done = item[1]
                if isinstance(done, threading.Event):
                    done.set()
                continue
            if isinstance(item, _DeferredCaptureJob):
                self._process_deferred_capture_job(item)
            elif isinstance(item, _QueuedEvent):
                self._persist_queued_event(item)

    def wait_for_deferred_work(self, timeout: float = 2.0) -> None:
        """Block until previously enqueued capture jobs/events are processed.

        Used by tests; production stop path drains via the worker sentinel.
        """
        done = threading.Event()
        self._event_queue.put((_DRAIN_MARKER, done))
        if not done.wait(timeout):
            raise TimeoutError(f"deferred capture work did not finish within {timeout:.1f}s")

    def _process_deferred_capture_job(self, job: _DeferredCaptureJob) -> None:
        if job.action == "begin_text_input":
            self._worker_begin_text_input(job)
        elif job.action == "flush_text_input":
            self._worker_flush_text_input(job)
        elif job.action == "flush_ime_commit_text":
            self._flush_ime_commit_with_sealed_sample()
        elif job.action == "keyboard_event":
            self._worker_keyboard_event(job)
        elif job.action == "settle_pre_key":
            self._refresh_pending_pre_key()
        elif job.action == "pending_left_press":
            self._worker_pending_left_press(job)
        elif job.action == "pending_right_press":
            self._worker_pending_right_press(job)
        elif job.action == "pending_drag_end":
            self._worker_pending_drag_end(job)
        elif job.action == "emit_left_gesture":
            self._worker_emit_left_gesture(job)
        elif job.action == "emit_right_gesture":
            self._worker_emit_right_gesture(job)
        elif job.action == "mouse_pointer_event":
            self._worker_mouse_pointer_event(job)
        elif job.action == "seed_settle_windows":
            try:
                self._refresh_last_settle_windows()
                with self._lock:
                    self._start_windows = self._last_settle_windows
                    self._start_signals = (
                        dict(self._last_settle_signals) if self._last_settle_signals else None
                    )
            finally:
                self._settle_windows_ready.set()
                done = (job.meta or {}).get("done")
                if isinstance(done, threading.Event):
                    done.set()
        elif job.action == "read_clipboard_paste":
            self._worker_read_clipboard_paste(job)
        elif job.action == "idle_efp":
            self._worker_idle_efp(job)
        elif job.action == "append_record_log":
            meta = job.meta if isinstance(job.meta, dict) else {}
            text = meta.get("text")
            with self._lock:
                run_dir = self._run_dir
            if run_dir is not None and isinstance(text, str) and text:
                try:
                    self._log(run_dir, text)
                except Exception:
                    pass
        elif job.action == "restart_keyboard_listener":
            meta = job.meta if isinstance(job.meta, dict) else {}
            reason = str(meta.get("reason") or "")
            self._restart_keyboard_listener(reason=reason)
        # Window settle and UI Automation run on a per-step thread started
        # after the event is saved.

    def _event_json_lock(self) -> threading.Lock:
        """Lock for event JSON. Sessions built without ``__init__`` get one on first use."""
        lock = getattr(self, "_event_file_lock", None)
        if lock is not None:
            return lock
        lock = threading.Lock()
        self._event_file_lock = lock
        return lock


    def _pointer_cursor_for_capture(self) -> tuple[int, int] | None:
        with self._lock:
            cursor = self._last_pointer_cursor_xy
        if cursor is not None:
            return cursor
        try:
            pos = pyautogui.position()
            return (int(pos.x), int(pos.y))
        except Exception:
            return None

    def _grab_screenshot(
        self,
        cursor: tuple[int, int] | None,
        dest: Path,
        *,
        monitor_index: int | None = None,
    ) -> tuple[int, tuple[int, int]]:
        """Capture one frame for before-shot or settle (separate mss contexts)."""
        if monitor_index is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with mss.mss() as sct:
                mon_idx = resolve_monitor_index(sct, int(monitor_index))
                monitor = sct.monitors[mon_idx]
                shot = sct.grab(monitor)
                from PIL import Image

                img = Image.frombytes("RGB", shot.size, shot.rgb)
                img.save(dest, format="JPEG")
                return int(mon_idx), (int(monitor["left"]), int(monitor["top"]))
        if cursor is not None:
            _, mon_idx, mon_offset = _capture_screenshot_at_point(
                int(cursor[0]), int(cursor[1]), dest
            )
            return int(mon_idx), (int(mon_offset[0]), int(mon_offset[1]))
        capture_all_screens_to_file(dest)
        return 0, (0, 0)

    def _start_before_shot_loop(self) -> None:
        """Grab fresh per-monitor raw frames for the whole recording.

        Round-robins each physical monitor into in-memory RGB. Mouse-down pins
        that monitor's latest finished frame; the worker JPEG-encodes on adopt.
        Continuously refreshes so the next action can pin a recent frame.
        """
        self._before_shot_stop.clear()
        thread = threading.Thread(
            target=self._before_shot_loop,
            name="screen-recorder-before-shot",
            daemon=True,
        )
        with self._lock:
            self._before_shot_thread = thread
            run_dir = self._run_dir
        thread.start()
        if run_dir is not None:
            self._log(run_dir, "before-shot loop start")

    def _stop_before_shot_loop(self) -> None:
        stop = getattr(self, "_before_shot_stop", None)
        if stop is not None:
            stop.set()
        with self._lock:
            thread = getattr(self, "_before_shot_thread", None)
            self._before_shot_thread = None
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=2.0)

    def _before_shot_monitor_targets(
        self,
    ) -> tuple[tuple[int, int, int, int, int], ...]:
        """Physical monitors to round-robin (mss index 1..N)."""
        with self._lock:
            monitors = self._pre_click_monitors
        if monitors:
            return monitors
        self._refresh_pre_click_monitors()
        with self._lock:
            return self._pre_click_monitors

    def _next_before_shot_monitor(
        self,
        monitors: tuple[tuple[int, int, int, int, int], ...],
    ) -> int | None:
        if not monitors:
            return None
        with self._lock:
            rr = self._before_shot_rr_index % len(monitors)
            self._before_shot_rr_index = rr + 1
        return int(monitors[rr][0])

    def _before_shot_loop(self) -> None:
        try:
            with mss.mss() as sct:
                while not self._before_shot_stop.is_set():
                    self._capture_and_publish_before_shot(sct)
                    if self._before_shot_stop.is_set():
                        return
                    if self._before_shot_stop.wait(_BEFORE_SHOT_INTERVAL_S):
                        return
        except Exception as exc:
            with self._lock:
                run_dir = self._run_dir
            if run_dir is not None:
                self._log(run_dir, f"before-shot loop failed: {exc}")

    def _grab_raw_before_shot(
        self,
        sct: Any,
        monitor_index: int,
    ) -> _RawBeforeShot:
        """Grab one monitor into an in-memory RGB frame (no JPEG)."""
        mon_idx = resolve_monitor_index(sct, int(monitor_index))
        monitor = sct.monitors[mon_idx]
        shot = sct.grab(monitor)
        return _RawBeforeShot(
            frame_id=self._alloc_before_shot_frame_id(),
            rgb=bytes(shot.rgb),
            size=(int(shot.width), int(shot.height)),
            monitor_index=int(mon_idx),
            monitor_offset=(int(monitor["left"]), int(monitor["top"])),
        )

    def _capture_and_publish_before_shot(self, sct: Any | None = None) -> bool:
        """Grab the next round-robin monitor into the in-memory before-shot slot."""
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None or self._before_shot_stop.is_set():
            return False
        monitors = self._before_shot_monitor_targets()
        mon_target = self._next_before_shot_monitor(monitors)
        try:
            if mon_target is None:
                cursor = self._pointer_cursor_for_capture()
                if cursor is None:
                    return False
                mon_target = self._monitor_index_for_point(int(cursor[0]), int(cursor[1]))
                if mon_target is None:
                    try:
                        mon_target, _, _, _, _ = _monitor_at_point(
                            int(cursor[0]), int(cursor[1])
                        )
                    except Exception:
                        return False
            if sct is None:
                with mss.mss() as owned:
                    frame = self._grab_raw_before_shot(owned, int(mon_target))
            else:
                frame = self._grab_raw_before_shot(sct, int(mon_target))
        except Exception as exc:
            self._log(run_dir, f"before-shot capture failed: {exc}")
            return False
        if self._before_shot_stop.is_set():
            return False
        return self._install_raw_before_shot(frame)

    def _discard_pending_pre_type_file(
        self,
        pending: _PendingPreTypeShot | None,
    ) -> None:
        if pending is None:
            return
        path = Path(pending.path)
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                pass

    def _click_window_payload_at(self, x: int, y: int) -> ClickWindowInfo | None:
        """Resolve press-time window under the cursor (screen coords)."""
        try:
            return resolve_click_window(int(x), int(y))
        except Exception:
            return None

    def _foreground_hwnd(self) -> int:
        if os.name != "nt":
            return 0
        try:
            return int(ctypes.windll.user32.GetForegroundWindow() or 0)
        except Exception:
            return 0

    def _release_uia_notify_slot(self, event_index: int) -> None:
        """Decrement pending UIA wait; notify vision when the last slot clears."""
        with self._lock:
            left = self._uia_notify_wait.get(event_index, 0) - 1
            if left <= 0:
                self._uia_notify_wait.pop(event_index, None)
                event = next(
                    (ev for ev in self._events if ev.index == event_index),
                    None,
                )
            else:
                self._uia_notify_wait[event_index] = left
                event = None
        if event is not None and event.kind != "text_input":
            self._notify_event(event)

    def _release_drag_uia_notify(self, item: _QueuedEvent) -> None:
        """Clear one notify slot after drag window-step finished (end_uia unused)."""
        if item.kind != "drag":
            return
        self._release_uia_notify_slot(item.event_index)

    @staticmethod
    def _efp_name_value_pair(
        payload: dict[str, Any] | None,
    ) -> tuple[str, str]:
        if not isinstance(payload, dict):
            return "", ""
        return (
            str(payload.get("name") or "").strip(),
            str(payload.get("value") or "").strip(),
        )

    @staticmethod
    def _efp_payload_is_empty_leaf_sidecar(payload: dict[str, Any] | None) -> bool:
        """True for an empty-label concrete UIA leaf (e.g. WinForms icon button).

        Excludes containers (``group``/``pane``/``list``/``window``) so idle
        hover only latches an actual control leaf for YOLO+OCR verify sidecars.
        """
        if not isinstance(payload, dict):
            return False
        from src.recorder.uia_probe import (
            _EFP_USABLE_LABELED_LEAF_CONTROL_TYPES,
            efp_payload_screen_bbox_xywh,
        )

        control_type = str(payload.get("control_type") or "").strip().lower()
        if control_type not in _EFP_USABLE_LABELED_LEAF_CONTROL_TYPES:
            return False
        return efp_payload_screen_bbox_xywh(payload) is not None

    @staticmethod
    def _efp_payload_usable(payload: dict[str, Any] | None) -> bool:
        name, value = RecordingSession._efp_name_value_pair(payload)
        if name or value:
            return True
        return RecordingSession._efp_payload_is_empty_leaf_sidecar(payload)

    @staticmethod
    def _idle_efp_reusable_for_press(
        idle: dict[str, Any] | None,
        click_window: ClickWindowInfo | None,
    ) -> bool:
        """True when near-press idle EFP may skip a live probe on this press.

        Usable Name/Value alone is not enough over a flyout: idle may still be
        Explorer Items View behind ``快顯主機`` (bbox covers the popup). Those
        leaves must not block the flyout-scoped live EFP probe.
        """
        if not RecordingSession._efp_payload_usable(idle):
            return False
        if click_window is None or not bool(click_window.is_flyout):
            return True
        from src.recorder.uia_probe import (
            efp_payload_belongs_to_flyout,
            efp_payload_is_behind_flyout_fallthrough,
        )

        hwnd = int(click_window.hwnd or 0)
        flyout_hwnd = hwnd if hwnd > 0 else None
        if efp_payload_is_behind_flyout_fallthrough(idle, flyout_hwnd):
            return False
        if not efp_payload_belongs_to_flyout(idle):
            return False
        return True

    def _idle_efp_payload_near_press_locked(
        self,
        x: int,
        y: int,
    ) -> dict[str, Any] | None:
        """Copy idle EFP when probe xy is near press or press is in leaf bbox.

        Caller holds ``_lock``. The 12px probe-distance rule still applies.
        When the idle payload has a screen xywh ``bbox``, a press inside that
        leaf also latches (click stayed on the same control the LED named).
        """
        payload = self._idle_efp_payload
        if not self._efp_payload_usable(payload):
            return None
        cursor = self._idle_efp_cursor_xy
        if cursor is None:
            return None
        assert isinstance(payload, dict)
        dx = int(cursor[0]) - int(x)
        dy = int(cursor[1]) - int(y)
        if (dx * dx + dy * dy) <= (_IDLE_EFP_PRESS_MAX_DIST_PX ** 2):
            return dict(payload)
        # Child-hosting containers (e.g. browser document / pane) and untyped
        # elements (e.g. top-level Window with control_type=None) can span the
        # whole viewport; do not reuse a distant idle hover just because the
        # bbox still contains the press.
        from src.recorder.uia_probe import efp_payload_is_child_hosting_container

        if (
            not str(payload.get("control_type") or "").strip()
            or efp_payload_is_child_hosting_container(payload)
        ):
            return None
        raw_bbox = payload.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            try:
                bbox = (
                    int(raw_bbox[0]),
                    int(raw_bbox[1]),
                    int(raw_bbox[2]),
                    int(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                return None
            if bbox[2] > 0 and bbox[3] > 0 and point_in_rect_xywh(int(x), int(y), bbox):
                return dict(payload)
        return None

    def _resolve_press_element_from_point(
        self,
        live: dict[str, Any] | None,
        idle: dict[str, Any] | None,
        *,
        run_dir: Path | None = None,
        press_seq: int | None = None,
        cursor_xy: tuple[int, int] | None = None,
        uia_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Prefer near-press idle EFP when live Name/Value diverges.

        Live wins when names match or idle was not latched near the press.
        ``uia_snapshot`` is ignored (recording no longer attaches FindAll).
        """
        _ = uia_snapshot
        idle_ok = self._efp_payload_usable(idle)
        live_ok = self._efp_payload_usable(live)
        idle_name, idle_value = self._efp_name_value_pair(idle)
        live_name, live_value = self._efp_name_value_pair(live)
        source = "live"
        chosen: dict[str, Any] | None
        if idle_ok and (not live_ok or (live_name, live_value) != (idle_name, idle_value)):
            source = "idle_only" if not live_ok else "idle_fallback"
            chosen = dict(idle) if isinstance(idle, dict) else None
        elif live_ok:
            source = "live"
            chosen = dict(live) if isinstance(live, dict) else None
        else:
            source = "live"
            chosen = live if isinstance(live, dict) else None
        if run_dir is not None:
            xy = ""
            if cursor_xy is not None:
                xy = f" xy=({int(cursor_xy[0])},{int(cursor_xy[1])})"
            where = f"press_seq={press_seq}" if press_seq is not None else "press"
            self._log(
                run_dir,
                f"element_from_point {where}{xy} source={source} "
                f"live_name={live_name!r} live_value={live_value!r} "
                f"idle_name={idle_name!r} idle_value={idle_value!r}",
            )
        return chosen

    def _probe_element_from_point_at(
        self,
        cursor_xy: tuple[int, int] | None,
        *,
        run_dir: Path | None = None,
        press_seq: int | None = None,
        event_index: int | None = None,
    ) -> dict[str, Any] | None:
        """ElementFromPoint Name/Value (+elapsed) off the hook for tool args."""
        if cursor_xy is None:
            return None
        from src.recorder.uia_probe import element_from_point_name_value

        x = int(cursor_xy[0])
        y = int(cursor_xy[1])
        try:
            payload = element_from_point_name_value(x, y)
        except Exception as exc:
            if run_dir is not None:
                where = (
                    f"event={event_index}"
                    if event_index is not None
                    else f"press_seq={press_seq}"
                )
                self._log(
                    run_dir,
                    f"element_from_point {where} xy=({x},{y}) "
                    f"failed {type(exc).__name__}: {exc}",
                )
            return None
        if run_dir is not None and isinstance(payload, dict):
            where = (
                f"event={event_index}"
                if event_index is not None
                else f"press_seq={press_seq}"
            )
            efp_s = payload.get("element_from_point_s")
            name = payload.get("name")
            value = payload.get("value")
            bbox = payload.get("bbox")
            control_type = payload.get("control_type")
            self._log(
                run_dir,
                f"element_from_point {where} xy=({x},{y}) "
                f"element_from_point_s={efp_s} "
                f"name={name!r} value={value!r} "
                f"bbox={bbox!r} control_type={control_type!r}",
            )
        return payload if isinstance(payload, dict) else None

    def _latch_press_scroll_before(
        self,
        job: _DeferredCaptureJob,
        efp: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Read the pressed scrollbar's value when idle EFP did not latch one.

        The idle probe can miss a fast press (debounce) or land on a groove
        button, and the settle cache then holds another bar's value. A before
        on the wrong axis shares no axis with the after-sample, so no scroll
        assertion is stored. Read the press pin now and replace that stale value.
        """
        if job.press_seq is None or job.cursor_xy is None:
            return efp
        from src.recorder.uia_probe import efp_payload_looks_like_scrollbar

        looks_scrollbar = isinstance(efp, dict) and efp_payload_looks_like_scrollbar(efp)
        # A press whose ElementFromPoint timed out has no name/type at all. The
        # settle cache's scroll then belongs to whatever was hovered earlier.
        unknown_target = not looks_scrollbar and not (
            isinstance(efp, dict)
            and any(
                efp.get(key)
                for key in ("name", "value", "control_type", "parents")
            )
        )
        if not looks_scrollbar and not unknown_target:
            return efp
        axis = _efp_scroll_axis(efp)
        with self._lock:
            held = self._left_press_signals.get(job.press_seq)
        have = _normalize_scroll_axes(
            held.get("scroll") if isinstance(held, dict) else None
        )
        efp_have = _normalize_scroll_axes(efp.get("scroll")) if isinstance(efp, dict) else {}
        efp_matches = bool(efp_have) and (axis is None or axis in efp_have)
        held_matches = bool(have) and looks_scrollbar and (axis is None or axis in have)
        pin = (int(job.cursor_xy[0]), int(job.cursor_xy[1]))
        # Reads that completed before the press cost no UIA call. The press
        # worker can run many seconds late, so bound by the press time.
        press_wall = (
            time.time() - (time.monotonic() - job.action_monotonic)
            if job.action_monotonic is not None
            else None
        )
        # A read taken before the previous release may predate that gesture's
        # drag (the bar has moved since), so only newer reads can be a before.
        prior_release: float | None = None
        if press_wall is not None:
            with self._lock:
                recent_releases = [
                    w
                    for w in self._left_release_walls
                    if press_wall - 30.0 < w < press_wall
                ]
            prior_release = max(recent_releases) if recent_releases else None
        observed = latest_scroll_observation(
            [pin],
            not_before=(
                prior_release
                if prior_release is not None
                else (press_wall - 30.0) if press_wall is not None else None
            ),
            # A read that completes after the mouse-down may have sampled the
            # thumb mid-drag (the UIA queue delays when a read really runs).
            not_after=press_wall,
            axes={axis} if axis else None,
        )
        if observed is None and (efp_matches or held_matches) and prior_release is None:
            # The press payload / settle cache already names this bar, and no
            # completed read is newer. After a recent gesture they may predate it.
            return efp
        if observed is not None:
            # The idle EFP payload and settle cache can predate the previous
            # drag of this bar. Every read records an observation, so the
            # newest one near the press is at least as new as either.
            sample = {"scroll": observed[0]}
            if observed[1]:
                sample["scroll_source"] = observed[1]
            press_host = latest_scroll_host(
                [pin],
                not_before=(
                    prior_release
                    if prior_release is not None
                    else (press_wall - 30.0) if press_wall is not None else None
                ),
                not_after=press_wall,
                axes=set(observed[0]),
            )
            if press_host is not None:
                sample["scroll_host"] = press_host
        elif looks_scrollbar:
            try:
                sample = read_scroll_sample(cursor_xy=pin)
            except Exception:
                sample = {}
        else:
            sample = {}
        axes = _normalize_scroll_axes(
            sample.get("scroll") if isinstance(sample, dict) else None
        )
        usable = bool(axes) and (axis is None or axis in axes)
        if not looks_scrollbar and not usable:
            return efp
        source = sample.get("scroll_source") if isinstance(sample, dict) else None
        sample_host = sample.get("scroll_host") if isinstance(sample, dict) else None
        with self._lock:
            signals = dict(self._left_press_signals.get(job.press_seq) or {})
            # A held value on another axis is stale; drop it either way.
            signals = _without_scroll_fields(signals) or {}
            if usable:
                signals = (
                    _merge_scroll_into_signals(
                        signals,
                        axes,
                        scroll_source=str(source) if isinstance(source, str) else None,
                        scroll_host=(
                            sample_host if isinstance(sample_host, dict) else None
                        ),
                    )
                    or signals
                )
            self._left_press_signals[job.press_seq] = signals
            if self._left_press_seq == job.press_seq:
                self._pending_signals_before = signals
        if not usable:
            return efp
        target = observed[3] if observed is not None else None
        from src.recorder.uia_probe import efp_scrollbar_parent_bbox_xywh

        bar_bbox = (
            efp_scrollbar_parent_bbox_xywh(target) if isinstance(target, dict) else None
        )
        # The read may have been taken elsewhere along the bar (or on another
        # bar); only adopt its target when the press is inside that bar.
        fill_target = (
            unknown_target
            and bar_bbox is not None
            and bar_bbox[0] <= pin[0] <= bar_bbox[0] + bar_bbox[2]
            and bar_bbox[1] <= pin[1] <= bar_bbox[1] + bar_bbox[3]
        )
        if not isinstance(efp, dict) and not fill_target:
            return efp
        out = dict(efp) if isinstance(efp, dict) else {}
        out["scroll"] = axes
        if isinstance(source, str) and source.strip():
            out["scroll_source"] = source.strip()
        if fill_target:
            # The press EFP timed out, but a completed read near the press
            # already found the scrollbar part. Use it as the press target so
            # the step is still a UIA scrollbar drag, not a pixel offset.
            leaf_bbox = target.get("bbox")
            on_leaf = (
                isinstance(leaf_bbox, (list, tuple))
                and len(leaf_bbox) >= 4
                and int(leaf_bbox[0]) <= pin[0] <= int(leaf_bbox[0]) + int(leaf_bbox[2])
                and int(leaf_bbox[1]) <= pin[1] <= int(leaf_bbox[1]) + int(leaf_bbox[3])
            )
            for key in ("name", "value", "control_type", "parents"):
                if target.get(key):
                    out[key] = target[key]
            # The hub gate needs a leaf bbox. A groove press is not on the
            # thumb the read found, so fall back to the bar it sits in.
            out["bbox"] = list(leaf_bbox) if on_leaf else list(bar_bbox)
        return out

    def _worker_pending_left_press(self, job: _DeferredCaptureJob) -> None:
        if job.press_seq is None or job.cursor_xy is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        with self._lock:
            run_dir = self._run_dir
            idle_efp = self._left_press_efp_idle.get(job.press_seq)
            click_window = self._left_press_click_windows.get(job.press_seq)
        if run_dir is None:
            self._unpin_settle_frame(job.settle_frame)
            return

        # Live EFP when idle is empty/unusable, or when a flyout press still
        # carries behind-popup Items View idle (must not skip HWND-scoped probe).
        live_efp: dict[str, Any] | None = None
        if not self._idle_efp_reusable_for_press(idle_efp, click_window):
            idle_efp = None
            live_efp = self._probe_element_from_point_at(
                job.cursor_xy,
                run_dir=run_dir,
                press_seq=job.press_seq,
            )
        efp = self._resolve_press_element_from_point(
            live_efp,
            idle_efp,
            run_dir=run_dir,
            press_seq=job.press_seq,
            cursor_xy=job.cursor_xy,
            uia_snapshot=None,
        )
        efp = self._latch_press_scroll_before(job, efp)

        # Typing OCR/after no longer live-grabs on press; flush adopts the next
        # before (same monitor) or the typing-monitor settle cache (cross-mon).

        pending_dest = _pending_capture_path(run_dir, job.press_seq)
        try:
            info = self._pending_screenshot_from_settle_or_capture(
                run_dir,
                int(job.cursor_xy[0]),
                int(job.cursor_xy[1]),
                pending_dest,
                job.settle_frame,
                settle_latch_note=job.settle_latch_note,
                press_seq=job.press_seq,
            )
        except Exception as exc:
            self._log_before_shot(
                run_dir,
                f"press_seq={job.press_seq} adopt_exception "
                f"{type(exc).__name__}: {exc}",
            )
            info = None
        with self._lock:
            prev = self._left_press_captures.get(job.press_seq)
            windows_before = prev[1] if prev is not None else None
            self._left_press_captures[job.press_seq] = (info, windows_before)
            self._left_press_efp[job.press_seq] = efp
            self._left_press_uia[job.press_seq] = None
            if self._left_press_seq == job.press_seq:
                self._pending_screenshot = info
                if windows_before is not None:
                    self._pending_windows_before = windows_before

    def _worker_pending_right_press(self, job: _DeferredCaptureJob) -> None:
        if job.press_seq is None or job.cursor_xy is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        with self._lock:
            run_dir = self._run_dir
            idle_efp = self._right_press_efp_idle.get(job.press_seq)
            click_window = self._right_press_click_windows.get(job.press_seq)
        if run_dir is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        live_efp: dict[str, Any] | None = None
        if not self._idle_efp_reusable_for_press(idle_efp, click_window):
            idle_efp = None
            live_efp = self._probe_element_from_point_at(
                job.cursor_xy,
                run_dir=run_dir,
                press_seq=job.press_seq,
            )
        efp = self._resolve_press_element_from_point(
            live_efp,
            idle_efp,
            run_dir=run_dir,
            press_seq=job.press_seq,
            cursor_xy=job.cursor_xy,
            uia_snapshot=None,
        )
        pending_dest = _pending_right_capture_path(run_dir, job.press_seq)
        try:
            info = self._pending_screenshot_from_settle_or_capture(
                run_dir,
                int(job.cursor_xy[0]),
                int(job.cursor_xy[1]),
                pending_dest,
                job.settle_frame,
                settle_latch_note=job.settle_latch_note,
                press_seq=job.press_seq,
            )
        except Exception as exc:
            self._log_before_shot(
                run_dir,
                f"press_seq={job.press_seq} adopt_exception "
                f"{type(exc).__name__}: {exc}",
            )
            info = None
        with self._lock:
            prev = self._right_press_captures.get(job.press_seq)
            windows_before = prev[1] if prev is not None else None
            self._right_press_captures[job.press_seq] = (info, windows_before)
            self._right_press_efp[job.press_seq] = efp
            self._right_press_uia[job.press_seq] = None
            if self._right_press_seq == job.press_seq:
                self._pending_right_screenshot = info
                if windows_before is not None:
                    self._pending_right_windows_before = windows_before

    def _worker_pending_drag_end(self, job: _DeferredCaptureJob) -> None:
        if job.press_seq is None:
            return
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None:
            return
        try:
            captures = _capture_all_monitors_to_pending(run_dir)
        except Exception:
            return
        with self._lock:
            claimed = self._drag_end_captures.get(job.press_seq, _DRAG_END_UNCLAIMED)
            gesture_gone = (
                job.press_seq not in self._left_press_captures
                and job.press_seq != self._left_press_seq
                and claimed is _DRAG_END_UNCLAIMED
            )
            if gesture_gone:
                # Gesture already cleared without emit; drop files.
                _discard_pending_drag_end_capture_files(captures)
                return
            if claimed is _DRAG_END_UNCLAIMED:
                self._drag_end_captures[job.press_seq] = captures
                if self._left_press_seq == job.press_seq:
                    self._pending_drag_end_captures = captures
                return
            if claimed is None:
                # Mouse-up already reserved this slot. Keep the files off the
                # pending pointer so stop() cannot unlink them before emit.
                self._drag_end_captures[job.press_seq] = captures
                return
            _discard_pending_drag_end_capture_files(captures)

    def _worker_emit_left_gesture(self, job: _DeferredCaptureJob) -> None:
        if job.event_index is None or job.kind is None or job.cursor_xy is None:
            return
        with self._lock:
            run_dir = self._run_dir
            press_seq = job.press_seq
            entry = (
                self._left_press_captures.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            click_window = (
                self._left_press_click_windows.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._left_press_uia.pop(press_seq, None)
            uia_snapshot = None
            element_from_point = (
                self._left_press_efp.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._left_press_efp_idle.pop(press_seq, None)
            signals_before = (
                self._left_press_signals.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            drag_end = (
                self._drag_end_captures.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if entry is None and press_seq is not None and self._left_press_seq == press_seq:
                entry = (self._pending_screenshot, self._pending_windows_before)
                click_window = self._pending_click_window
                if signals_before is None:
                    signals_before = self._pending_signals_before
                self._pending_screenshot = None
                self._pending_windows_before = None
                self._pending_signals_before = None
                self._pending_click_window = None
            if drag_end is None and press_seq is not None and self._left_press_seq == press_seq:
                drag_end = self._pending_drag_end_captures
                self._pending_drag_end_captures = None
        if run_dir is None:
            self._discard_press_capture_entry(entry)
            self._discard_drag_end_capture_entry(drag_end)
            return

        pending_shot = entry[0] if entry is not None else None
        pending_windows = entry[1] if entry is not None else None
        if not pending_windows:
            pending_windows = self._start_windows_before()
        if not signals_before:
            signals_before = self._start_signals_before()
        # Drag fallback: when idle EFP did not latch a press-time scroll, sample
        # the press pin after release. Never overwrite a real before (post-drag
        # pin reads see the resting value and erase the delta).
        if (
            job.kind == "drag"
            and job.cursor_xy is not None
            and not _signals_have_scroll(signals_before)
        ):
            pin_xy = (int(job.cursor_xy[0]), int(job.cursor_xy[1]))
            try:
                sample = read_scroll_sample(cursor_xy=pin_xy)
            except Exception:
                sample = {}
            if isinstance(sample, dict):
                signals_before = _merge_scroll_into_signals(
                    signals_before,
                    sample.get("scroll"),
                    scroll_source=(
                        str(sample["scroll_source"])
                        if isinstance(sample.get("scroll_source"), str)
                        else None
                    ),
                    scroll_host=(
                        sample["scroll_host"]
                        if isinstance(sample.get("scroll_host"), dict)
                        else None
                    ),
                )
        self._log_before_shot_finalize(
            run_dir,
            event_index=job.event_index,
            press_seq=press_seq,
            pending_shot=pending_shot,
            side="left",
        )
        shot_path, mon_idx, mon_offset = _finalize_screenshot(
            run_dir,
            job.event_index,
            job.cursor_xy,
            pending_shot,
        )
        end_shot_path = ""
        end_mon_idx: int | None = None
        end_mon_offset: tuple[int, int] | None = None
        if job.kind == "drag" and job.end_xy is not None:
            release_mon = _release_monitor_index(job.end_xy)
            if (
                release_mon is not None
                and int(release_mon) == int(mon_idx)
                and shot_path
                and Path(shot_path).is_file()
            ):
                # Drop stayed on the press monitor: both anchors share that frame.
                end_shot_path, end_mon_idx, end_mon_offset = (
                    _copy_mouse_down_screenshot_as_drag_end(
                        run_dir,
                        job.event_index,
                        shot_path,
                        mon_idx,
                        mon_offset,
                    )
                )
                self._discard_drag_end_capture_entry(drag_end)
            else:
                end_shot_path, end_mon_idx, end_mon_offset = (
                    _finalize_drag_end_screenshot(
                        run_dir,
                        job.event_index,
                        job.end_xy,
                        drag_end,
                        fallback_mon_idx=mon_idx,
                        fallback_mon_offset=mon_offset,
                    )
                )
        else:
            self._discard_drag_end_capture_entry(drag_end)

        # Drag notify waits for window-step; end_uia stays absent (no FindAll).
        if job.kind == "drag":
            with self._lock:
                self._uia_notify_wait[int(job.event_index)] = 1

        self._persist_queued_event(
            _QueuedEvent(
                kind=job.kind,
                cursor_xy=job.cursor_xy,
                end_xy=job.end_xy,
                event_index=job.event_index,
                timestamp_utc=job.timestamp_utc or utc_now_iso(),
                screenshot_path=shot_path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                end_screenshot_path=end_shot_path,
                end_monitor_index=end_mon_idx,
                end_monitor_offset=end_mon_offset,
                button=job.button,
                modifiers=job.modifiers,
                duration_seconds=job.duration_seconds,
                windows_before=pending_windows,
                click_window=click_window,
                end_click_window=job.end_click_window,
                uia_snapshot=uia_snapshot,
                end_uia_snapshot=None,
                element_from_point=(
                    element_from_point if isinstance(element_from_point, dict) else None
                ),
                signals_before=signals_before,
                action_monotonic=job.action_monotonic,
            )
        )
        if job.refresh_pre_type:
            refresh_xy = job.end_xy if job.kind == "drag" and job.end_xy is not None else job.cursor_xy
            self._refresh_pending_pre_type(refresh_xy)

    def _worker_emit_right_gesture(self, job: _DeferredCaptureJob) -> None:
        if job.event_index is None or job.kind is None or job.cursor_xy is None:
            return
        with self._lock:
            run_dir = self._run_dir
            press_seq = job.press_seq
            entry = (
                self._right_press_captures.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            click_window = (
                self._right_press_click_windows.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._right_press_uia.pop(press_seq, None)
            uia_snapshot = None
            element_from_point = (
                self._right_press_efp.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if press_seq is not None:
                self._right_press_efp_idle.pop(press_seq, None)
            signals_before = (
                self._right_press_signals.pop(press_seq, None)
                if press_seq is not None
                else None
            )
            if entry is None and press_seq is not None and self._right_press_seq == press_seq:
                entry = (self._pending_right_screenshot, self._pending_right_windows_before)
                click_window = self._pending_right_click_window
                if signals_before is None:
                    signals_before = self._pending_right_signals_before
                self._pending_right_screenshot = None
                self._pending_right_windows_before = None
                self._pending_right_signals_before = None
                self._pending_right_click_window = None
        if run_dir is None:
            self._discard_press_capture_entry(entry)
            return
        pending_shot = entry[0] if entry is not None else None
        pending_windows = entry[1] if entry is not None else None
        if not pending_windows:
            pending_windows = self._start_windows_before()
        if not signals_before:
            signals_before = self._start_signals_before()
        self._log_before_shot_finalize(
            run_dir,
            event_index=job.event_index,
            press_seq=press_seq,
            pending_shot=pending_shot,
            side="right",
        )
        shot_path, mon_idx, mon_offset = _finalize_screenshot(
            run_dir,
            job.event_index,
            job.cursor_xy,
            pending_shot,
        )
        self._persist_queued_event(
            _QueuedEvent(
                kind=job.kind,
                cursor_xy=job.cursor_xy,
                event_index=job.event_index,
                timestamp_utc=job.timestamp_utc or utc_now_iso(),
                screenshot_path=shot_path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                button=job.button or "right",
                modifiers=job.modifiers,
                duration_seconds=job.duration_seconds,
                windows_before=pending_windows,
                click_window=click_window,
                uia_snapshot=uia_snapshot,
                element_from_point=(
                    element_from_point if isinstance(element_from_point, dict) else None
                ),
                signals_before=signals_before,
                action_monotonic=job.action_monotonic,
            )
        )
        if job.refresh_pre_type:
            self._refresh_pending_pre_type(job.cursor_xy)

    def _worker_mouse_pointer_event(self, job: _DeferredCaptureJob) -> None:
        if job.event_index is None or job.kind is None or job.cursor_xy is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None:
            self._unpin_settle_frame(job.settle_frame)
            return
        dest = screenshot_path_for_event(run_dir, job.event_index)
        try:
            shot_path, mon_idx, mon_offset = self._pending_screenshot_from_settle_or_capture(
                run_dir,
                int(job.cursor_xy[0]),
                int(job.cursor_xy[1]),
                dest,
                job.settle_frame,
                settle_latch_note=job.settle_latch_note,
                press_seq=job.press_seq,
            )
        except Exception as exc:
            self._log_before_shot(
                run_dir,
                f"event={job.event_index} adopt_exception "
                f"{type(exc).__name__}: {exc} path=live_capture",
            )
            shot_path, mon_idx, mon_offset = self._capture_immediate_screenshot(
                run_dir,
                job.event_index,
                job.cursor_xy,
            )
        efp = self._probe_element_from_point_at(
            job.cursor_xy,
            run_dir=run_dir,
            event_index=job.event_index,
        )
        # Recording no longer attaches FindAll snapshots (EFP + YOLO only).
        self._persist_queued_event(
            _QueuedEvent(
                kind=job.kind,
                cursor_xy=job.cursor_xy,
                event_index=job.event_index,
                timestamp_utc=job.timestamp_utc or utc_now_iso(),
                screenshot_path=shot_path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                button=job.button,
                modifiers=job.modifiers,
                scroll_delta=job.scroll_delta,
                windows_before=job.windows_before or self._start_windows_before(),
                click_window=job.click_window,
                uia_snapshot=None,
                element_from_point=efp if isinstance(efp, dict) else None,
                signals_before=job.signals_before or self._start_signals_before(),
                action_monotonic=job.action_monotonic,
            )
        )
        if job.refresh_pre_type:
            self._refresh_pending_pre_type(job.cursor_xy)

    @staticmethod
    def _merge_typing_ready_signals(
        existing: dict[str, Any] | None,
        live_ready: dict[str, Any],
    ) -> dict[str, Any]:
        """Copy ``existing`` and overlay live focused only.

        Windows / foreground / caret stay from the settle cache so sealing a
        following gesture does not pull later window deltas into the typing
        step, and so type-start edit hosts (e.g. Excel ``EXCEL6``) are not
        baked into ``ready.caret``.

        Focused value is replaced when the focused control **name** changes
        (including empty vs non-empty — click→type onto an unnamed edit must
        not keep the previous field's AccName) or when prior focused was
        missing. Same-name refreshes keep the settle value so an IME
        composition before-cache is not overwritten by a mid-burst live sample.
        """
        merged = dict(existing) if isinstance(existing, dict) else {}
        focused = live_ready.get("focused")
        if isinstance(focused, dict) and focused:
            live_name = str(focused.get("name") or "").strip()
            prior = merged.get("focused")
            prior_name = ""
            if isinstance(prior, dict):
                prior_name = str(prior.get("name") or "").strip()
            if not isinstance(prior, dict) or not prior:
                merged["focused"] = dict(focused)
            elif live_name != prior_name:
                # Empty live name (WinForms grid cell) after a named field click
                # is a real focus change; keeping the prior AccName poisons
                # ``ready.focused``.
                merged["focused"] = dict(focused)
        return merged

    def _sample_typing_ready_signals(
        self,
        focus_xy: tuple[int, int] | None,
    ) -> dict[str, Any]:
        """Live focused at type-burst start for ``ready.focused``.

        Caret is not sampled here: settle ``signals_before`` keeps pre-type
        caret truth. Empty when UIA sampling fails — callers keep the settle.
        """
        try:
            live = capture_step_signals(cursor_xy=focus_xy, kind="text_input")
        except Exception:
            live = {}
        if not isinstance(live, dict):
            live = {}
        out: dict[str, Any] = {}
        focused = live.get("focused")
        # With neither a caret nor a foreground window the target is between
        # windows (e.g. a dropdown opening) and UIA reports the desktop.
        in_a_window = bool(live.get("caret")) or bool(live.get("foreground"))
        if in_a_window and isinstance(focused, dict) and focused:
            out["focused"] = dict(focused)
        return out

    def _repatch_sealed_after_ready_signals(
        self,
        event_index: int,
        live_ready: dict[str, Any],
    ) -> None:
        """Update focused (and optional caret) on a previously sealed after-cache.

        Type-start refresh passes focused-only patches; caret write support
        remains for callers that still supply it. Does not reclaim
        ``_after_owner_index``. Updates a still-pending seal in
        ``_after_seals`` and patches event JSON when debug already exists.
        """
        focused = live_ready.get("focused")
        caret = live_ready.get("caret")
        has_focused = isinstance(focused, dict) and bool(focused)
        has_caret = isinstance(caret, dict) and bool(caret)
        if not has_focused and not has_caret:
            return

        with self._lock:
            run_dir = self._run_dir
            seal = self._after_seals.get(event_index)
            if seal is not None:
                windows, signals = seal
                signals = dict(signals) if isinstance(signals, dict) else {}
                if has_focused:
                    signals["focused"] = dict(focused)
                if has_caret:
                    signals["caret"] = dict(caret)
                self._after_seals[event_index] = (windows, signals)

        if run_dir is None:
            return

        with self._event_json_lock():
            path = event_json_path(run_dir, event_index)
            raw = read_json(path, None)
            if not isinstance(raw, dict):
                return
            debug = raw.get("window_snapshot_debug")
            if not isinstance(debug, dict):
                return
            hydrated = hydrate_window_snapshot_debug(run_dir, event_index, debug)
            if isinstance(hydrated, dict):
                debug = hydrated
            after = debug.get("signals_after")
            after = dict(after) if isinstance(after, dict) else {}
            if has_focused:
                after["focused"] = dict(focused)
            if has_caret:
                after["caret"] = dict(caret)
            debug["signals_after"] = after
            raw["window_snapshot_debug"] = debug
            write_event_json(run_dir, raw)
            with self._lock:
                events = self._events
                for index, event in enumerate(events):
                    if event.index == event_index:
                        events[index] = RecordedEvent.from_dict(raw)
                        break

    def _refresh_text_input_ready_signals(
        self,
        meta: dict[str, Any],
        focus_xy: tuple[int, int] | None,
    ) -> None:
        """Replace stale settle focused with a live type-start sample.

        Fast click→type often seals the prior click before the slow UIA settle
        refresh lands; without this, ``ready.focused`` names the previous field.
        Caret stays on the settle before-cache so edit-mode hosts are not
        asserted as pre-type readiness.
        """
        live_ready = self._sample_typing_ready_signals(focus_xy)
        before = meta.get("signals_before")
        if meta.get("recovered_missed_text"):
            # Keep the field whose UIA value grew. Live focus now belongs to the
            # click that triggered recovery (取消 / 修改), not the typed field.
            return
        if not live_ready:
            # No live read: the settle cache usually still names the previous
            # field (or the desktop), so it must not become ``ready.focused``.
            # The value stays for the post-type ``focused`` comparison.
            if isinstance(before, dict) and before.get("focused"):
                meta["signals_before"] = {
                    **before,
                    READY_FOCUSED_UNVERIFIED_KEY: True,
                }
            return
        merged = self._merge_typing_ready_signals(
            before if isinstance(before, dict) else None,
            live_ready,
        )
        meta["signals_before"] = merged
        # Only re-seal / settle-update keys that the merge actually changed
        # (focused name change or missing prior). Caret is never patched here.
        patched: dict[str, Any] = {}
        merged_focused = merged.get("focused")
        before_focused = (
            before.get("focused") if isinstance(before, dict) else None
        )
        if merged_focused is not before_focused and isinstance(merged_focused, dict):
            patched["focused"] = dict(merged_focused)
        if not patched:
            return
        with self._lock:
            settle = dict(self._last_settle_signals or {})
            settle.update(patched)
            self._last_settle_signals = settle
        sealed_idx = meta.get("sealed_after_index")
        if isinstance(sealed_idx, int):
            self._repatch_sealed_after_ready_signals(sealed_idx, patched)

    def _worker_begin_text_input(self, job: _DeferredCaptureJob) -> None:
        meta = job.meta
        if meta is None:
            self._discard_pending_pre_type_file(job.pending_pre_type)
            return
        ready = meta.get("capture_ready")
        try:
            if meta.get("capture_closed"):
                self._discard_pending_pre_type_file(job.pending_pre_type)
                return

            with self._lock:
                run_dir = self._run_dir
            if run_dir is None:
                self._discard_pending_pre_type_file(job.pending_pre_type)
                return

            typing_focus = resolve_typing_focus(
                last_click_xy=job.last_click_xy,
                mouse_xy=job.mouse_xy,
            )
            if meta.get("recovered_missed_text"):
                settle_focus = _typing_focus_from_settle_caret(meta.get("signals_before"))
                if settle_focus is not None:
                    typing_focus = settle_focus
            focus_xy = typing_focus.point
            index = int(meta["index"])
            if meta.get("capture_closed"):
                self._discard_pending_pre_type_file(job.pending_pre_type)
                return

            meta["cursor_xy"] = focus_xy
            meta["focus_rect"] = typing_focus.rect
            # Sample live focus first: the OCR clip enumeration walks the whole
            # window and would otherwise hold the UIA worker past this read's
            # timeout, leaving the stale pre-type focus in place.
            self._refresh_text_input_ready_signals(meta, focus_xy)
            meta["ocr_clip_rect"] = sample_uia_ocr_clip_rect(
                caret_xy=focus_xy,
                focus_rect=typing_focus.rect,
                allow_enumerate=False,
            )

            pending_pre_type = job.pending_pre_type
            if pending_pre_type is not None and not _pre_type_focus_still_valid(
                pending_pre_type.focus_xy,
                focus_xy,
            ):
                # Focus moved (e.g. Enter launched an app; login field auto-focused).
                # Reusing the old frame would show the previous UI as the before-shot.
                self._discard_pending_pre_type_file(pending_pre_type)
                pending_pre_type = None

            shot_path = ""
            mon_idx: int | None = None
            mon_offset: tuple[int, int] | None = None
            if focus_xy is not None:
                shot_path, mon_idx, mon_offset = _finalize_screenshot(
                    run_dir,
                    index,
                    focus_xy,
                    (
                        pending_pre_type.as_finalize_tuple()
                        if pending_pre_type is not None
                        else None
                    ),
                )
            else:
                self._discard_pending_pre_type_file(pending_pre_type)

            if meta.get("capture_closed"):
                # Flushed while we captured; drop a late before-shot file if unused.
                return

            meta["screenshot_path"] = shot_path
            meta["monitor_index"] = mon_idx
            meta["monitor_offset"] = mon_offset
        finally:
            if isinstance(ready, threading.Event):
                ready.set()

    def _worker_flush_text_input(self, job: _DeferredCaptureJob) -> None:
        chars = job.flush_chars
        meta = job.flush_meta
        if not chars or meta is None:
            return

        meta["capture_closed"] = True
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None:
            return

        index = int(meta["index"])
        shot_xy = meta.get("cursor_xy")
        if not meta.get("screenshot_path") and shot_xy is not None:
            shot_path, mon_idx, mon_offset = _finalize_screenshot(
                run_dir,
                index,
                (int(shot_xy[0]), int(shot_xy[1])),
                None,
            )
            meta["screenshot_path"] = shot_path
            meta["monitor_index"] = mon_idx
            meta["monitor_offset"] = mon_offset

        end_shot_path = ""
        end_mon_idx: int | None = None
        end_mon_offset: tuple[int, int] | None = None
        # Prefer a pre-key settle frame (captured before Tab/Enter) over a frame
        # that may already show the key's focus change.
        preferred_end = job.pending_pre_key
        if preferred_end is not None:
            dest = screenshot_path_for_event_end(run_dir, index)
            src = Path(preferred_end.path)
            if src.is_file():
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if src.resolve() != dest.resolve():
                        dest.write_bytes(src.read_bytes())
                    end_shot_path = str(dest)
                    end_mon_idx = preferred_end.monitor_index
                    end_mon_offset = preferred_end.monitor_offset
                except OSError:
                    end_shot_path = ""

        typing_mon: int | None = None
        raw_typing_mon = meta.get("monitor_index")
        if isinstance(raw_typing_mon, int):
            typing_mon = raw_typing_mon
        elif shot_xy is not None:
            typing_mon = self._monitor_index_for_point(int(shot_xy[0]), int(shot_xy[1]))

        next_mon = job.shared_end_monitor
        same_monitor = (
            job.shared_end_index is not None
            and (
                typing_mon is None
                or next_mon is None
                or int(typing_mon) == int(next_mon)
            )
        )

        # Same monitor (or unknown): share the next gesture's before-shot path.
        # Cross-monitor: JPEG the typing monitor's before-shot cache for OCR.
        if not end_shot_path and same_monitor and job.shared_end_index is not None:
            end_shot_path = str(screenshot_path_for_event(run_dir, job.shared_end_index))
            end_mon_idx = job.shared_end_monitor
            end_mon_offset = job.shared_end_offset
        if (
            not end_shot_path
            and typing_mon is not None
            and (
                job.shared_end_index is None
                or (
                    next_mon is not None
                    and int(typing_mon) != int(next_mon)
                )
            )
        ):
            settle_shot = self._adopt_typing_monitor_settle_end_shot(
                run_dir,
                index,
                int(typing_mon),
            )
            if settle_shot is not None:
                end_shot_path, end_mon_idx, end_mon_offset = settle_shot
        if not end_shot_path and job.shared_end_index is not None:
            end_shot_path = str(screenshot_path_for_event(run_dir, job.shared_end_index))
            end_mon_idx = job.shared_end_monitor
            end_mon_offset = job.shared_end_offset

        ime_raw = meta.get("ime")
        ime_payload = ime_raw if isinstance(ime_raw, dict) else None
        self._persist_queued_event(
            _QueuedEvent(
                kind="text_input",
                cursor_xy=meta.get("cursor_xy"),
                event_index=index,
                timestamp_utc=str(meta["timestamp_utc"]),
                screenshot_path=str(meta.get("screenshot_path") or ""),
                monitor_index=meta.get("monitor_index"),
                monitor_offset=meta.get("monitor_offset"),
                end_screenshot_path=end_shot_path,
                end_monitor_index=end_mon_idx,
                end_monitor_offset=end_mon_offset,
                text="".join(chars),
                anchor_click_xy=None,
                focus_rect=meta.get("focus_rect"),
                ocr_clip_rect=meta.get("ocr_clip_rect"),
                windows_before=meta.get("windows_before") or self._start_windows_before(),
                signals_before=meta.get("signals_before") or self._start_signals_before(),
                action_monotonic=job.action_monotonic,
                window_after_sealed=job.window_after_sealed,
                windows_after=job.sealed_windows_after,
                signals_after=job.sealed_signals_after,
                ime=ime_payload,
            )
        )
        # Sealed by a following gesture: after is already that gesture's before
        # and is final. Claiming here lets a later press overwrite this step via
        # ``_seal_open_after_cache`` once the gesture owner was cleared (e.g.
        # type → click → type → click steals the first text's after).
        # IME-commit sealed samples (no shared_end_index) still claim so a
        # following gesture can refine via ``_seal_open_after_cache``.
        # Unsealed text claims so the open 0.25s after stays until the next gesture.
        if not (job.window_after_sealed and job.shared_end_index is not None):
            self._claim_after_owner(index)

    def _worker_keyboard_event(self, job: _DeferredCaptureJob) -> None:
        pending_pre_key = job.pending_pre_key
        if job.flush_chars and job.flush_meta is not None:
            self._worker_flush_text_input(
                _DeferredCaptureJob(
                    action="flush_text_input",
                    flush_chars=job.flush_chars,
                    flush_meta=job.flush_meta,
                    shared_end_index=job.shared_end_index,
                    shared_end_monitor=job.shared_end_monitor,
                    shared_end_offset=job.shared_end_offset,
                    pending_pre_key=pending_pre_key,
                    window_after_sealed=job.window_after_sealed,
                    sealed_windows_after=job.sealed_windows_after,
                    sealed_signals_after=job.sealed_signals_after,
                )
            )

        with self._lock:
            run_dir = self._run_dir
        if run_dir is None or job.event_index is None or job.kind is None:
            if pending_pre_key is not None:
                self._discard_pending_pre_type_file(pending_pre_key)
            return

        shot_path = ""
        mon_idx: int | None = None
        mon_offset: tuple[int, int] | None = None
        if job.cursor_xy is not None:
            shot_path, mon_idx, mon_offset = _finalize_screenshot(
                run_dir,
                job.event_index,
                job.cursor_xy,
                (
                    pending_pre_key.as_finalize_tuple()
                    if pending_pre_key is not None
                    else None
                ),
            )
            pending_pre_key = None
        elif pending_pre_key is not None:
            self._discard_pending_pre_type_file(pending_pre_key)
            pending_pre_key = None

        self._persist_queued_event(
            _QueuedEvent(
                kind=job.kind,
                cursor_xy=job.cursor_xy,
                event_index=job.event_index,
                timestamp_utc=job.timestamp_utc or utc_now_iso(),
                screenshot_path=shot_path,
                monitor_index=mon_idx,
                monitor_offset=mon_offset,
                key=job.key,
                keys=job.keys,
                text=job.text,
                windows_before=job.windows_before or self._start_windows_before(),
                signals_before=job.signals_before or self._start_signals_before(),
                action_monotonic=job.action_monotonic,
            )
        )
        if job.refresh_pre_type:
            self._refresh_pending_pre_type(job.cursor_xy)

    def _sleep_remaining_window_settle(self, item: _QueuedEvent) -> None:
        """Sleep only the settle time still left since the gesture."""
        delay = settle_delay_for_click(item.cursor_xy, item.windows_before)
        started = item.action_monotonic
        if started is None:
            time.sleep(delay)
            return
        remaining = delay - (time.monotonic() - float(started))
        if remaining > 0:
            time.sleep(remaining)

    def _uia_reader_or_timeout(self) -> tuple[Callable[..., dict[str, Any]], dict[str, bool]]:
        """Run UI Automation on a side thread and report when it exceeds the timeout."""
        timed_out = {"value": False}

        def reader(kind: str | None, cursor_xy: tuple[int, int] | None) -> dict[str, Any]:
            done = threading.Event()
            box: dict[str, Any] = {}

            def _run() -> None:
                try:
                    value = read_uia_for_kind(kind, cursor_xy)
                except Exception:
                    value = {}
                box["value"] = value if isinstance(value, dict) else {}
                done.set()

            thread = threading.Thread(target=_run, name="window-step-uia", daemon=True)
            thread.start()
            if not done.wait(_WINDOW_UIA_TIMEOUT_S):
                timed_out["value"] = True
                return {}
            value = box.get("value", {})
            return value if isinstance(value, dict) else {}

        return reader, timed_out

    def _with_opener_combo(
        self,
        item: _QueuedEvent,
        signals_after: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Add the opener combobox's live value after a press inside its popup.

        Chrome can leave UIA focus on a stale popup option after a ``<select>``
        pick, and the combobox under the pick point is a different one, so
        neither ``focused`` nor ``combo_value`` carries the committed value.
        Window-step items resolve in event order, so the last combobox press
        seen here is the popup's opener.
        """
        if item.kind not in CLICK_KINDS or item.cursor_xy is None:
            return signals_after
        window = item.click_window
        opener_xy = self._popup_opener_combo_xy
        # Popup presses first: their EFP can be the combobox under the popup.
        in_popup = window is not None and not str(window.title or "").strip()
        if not in_popup:
            efp = item.element_from_point if isinstance(item.element_from_point, dict) else {}
            if str(efp.get("control_type") or "").strip().casefold() == "combo_box":
                self._popup_opener_combo_xy = (int(item.cursor_xy[0]), int(item.cursor_xy[1]))
            return signals_after
        if opener_xy is None:
            return signals_after
        try:
            sample = read_combo_sample(cursor_xy=opener_xy)
        except Exception:
            sample = {}
        value = str((sample or {}).get("combo_value") or "").strip()
        if not value:
            return signals_after
        out = dict(signals_after or {})
        out["opener_combo"] = {"xy": list(opener_xy), "value": value}
        return out

    def _with_opener_date(
        self,
        item: _QueuedEvent,
        signals_after: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Add the opener date input's live value after a press inside its picker.

        UIA focus inside Chrome's picker is a day cell, so neither ``focused``
        nor the press point carries the input's committed value.
        """
        if item.kind not in CLICK_KINDS or item.cursor_xy is None:
            return signals_after
        window = item.click_window
        in_popup = window is not None and not str(window.title or "").strip()
        if not in_popup:
            efp = item.element_from_point if isinstance(item.element_from_point, dict) else {}
            name = str(efp.get("name") or "").strip()
            if (
                str(efp.get("control_type") or "").strip().casefold() == "input"
                and name
            ):
                self._popup_opener_date = (
                    (int(item.cursor_xy[0]), int(item.cursor_xy[1])),
                    name,
                )
            return signals_after
        if self._popup_opener_date is None:
            return signals_after
        opener_xy, opener_name = self._popup_opener_date
        from src.recorder.verify_signals import edit_value_at

        sample = edit_value_at(cursor_xy=opener_xy)
        value = str(sample.get("value") or "").strip()
        if str(sample.get("name") or "").strip() != opener_name or not value:
            return signals_after
        out = dict(signals_after or {})
        out["opener_date"] = {"xy": list(opener_xy), "name": opener_name, "value": value}
        return out

    def _resolve_window_change(
        self,
        item: _QueuedEvent,
    ) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
        if not item.windows_before and not item.signals_before:
            # Still keep a sealed after-sample (e.g. delayed IME Enter commit).
            if item.window_after_sealed:
                debug = _window_resolve_failure_debug("missing_before_cache")
                debug["signals_before"] = {}
                debug["signals_after"] = dict(item.signals_after or {})
                debug["signal_kind"] = item.kind
                return None, None, debug
            return None, None, _window_resolve_failure_debug("missing_before_cache")
        signals_before = dict(item.signals_before or {})
        point_before = identity_from_click_window(item.click_window)
        if point_before is not None:
            signals_before["point_window"] = point_before
        uia_after_timed_out = False
        if item.window_after_sealed:
            # The next gesture already happened. Use the cache copied before it
            # instead of enumerating windows now.
            windows_after = list(item.windows_after or [])
            signals_after = dict(item.signals_after or {})
            signals_after = strip_combo_if_combolbox(signals_after) or signals_after
            # Settle seal often omits combo_value; re-sample at the press pin
            # when after is not still an open ComboLBox (hover text is stripped).
            if item.kind in CLICK_KINDS and "combo_value" not in signals_after:
                pin_xy = (
                    (int(item.cursor_xy[0]), int(item.cursor_xy[1]))
                    if (
                        isinstance(item.cursor_xy, (list, tuple))
                        and len(item.cursor_xy) >= 2
                        and item.cursor_xy[0] is not None
                        and item.cursor_xy[1] is not None
                    )
                    else None
                )
                if pin_xy is not None:
                    try:
                        combo_sample = read_combo_sample(cursor_xy=pin_xy)
                    except Exception:
                        combo_sample = {}
                    signals_after = (
                        _merge_combo_into_signals(signals_after, combo_sample)
                        or signals_after
                    )
                    signals_after = (
                        strip_combo_if_combolbox(signals_after) or signals_after
                    )
                    note_committed_combo_from_signals(signals_after)
            if _needs_scroll_reread(item) and not _signals_scroll_matches_event(
                signals_after, item
            ):
                signals_after = _replace_scroll_from_reread(
                    _without_scroll_fields(
                        signals_after if isinstance(signals_after, dict) else {}
                    ),
                    item,
                    **self._after_read_limits(item, item.event_index),
                ) or signals_after
        else:
            self._sleep_remaining_window_settle(item)
            windows_after = []
            if item.windows_before:
                try:
                    windows_after = snapshot_top_level_windows()
                except Exception as exc:
                    return None, None, _window_resolve_failure_debug(
                        "snapshot_error",
                        detail=f"{type(exc).__name__}: {exc}",
                    )
            uia_reader, uia_timed_out = self._uia_reader_or_timeout()
            try:
                # Drag/scroll: read the press point first. A matching axis is
                # canonicalized there. A miss, timeout, or other bar is reread
                # at release and at the press-time bar center.
                signal_xy = item.cursor_xy
                signals_after = capture_step_signals(
                    cursor_xy=signal_xy,
                    kind=item.kind,
                    uia_reader=uia_reader,
                )
            except Exception:
                signals_after = {}
            # Keep the window enum + fast signals even when UIA stalls; only
            # the UIA fields are missing (timed-out reader returned {}).
            uia_after_timed_out = bool(uia_timed_out["value"])
            if _needs_scroll_reread(item):
                same_bar = _signals_scroll_matches_event(signals_after, item)
                if same_bar and not uia_after_timed_out:
                    signals_after = _canonicalize_signals_scroll(
                        signals_after, cursor_xy=signal_xy
                    ) or signals_after
                else:
                    # Window-step UIA shares a 1.0s cut. Retry on its own
                    # budget so drag instructions can still use ScrollPercent
                    # / 值N from the bar that was dragged.
                    signals_after = _replace_scroll_from_reread(
                        _without_scroll_fields(
                            signals_after
                            if isinstance(signals_after, dict)
                            else {}
                        ),
                        item,
                        **self._after_read_limits(item, item.event_index),
                    ) or signals_after
        signals_after = self._with_opener_combo(item, signals_after)
        signals_after = self._with_opener_date(item, signals_after)
        change: dict[str, Any] | None = None
        title: str | None = None
        debug: dict[str, Any] = {}
        if item.windows_before:
            result = diff_snapshots_with_debug(
                list(item.windows_before),
                windows_after,
                click_xy=item.cursor_xy,
            )
            debug = dict(result.debug)
            if result.change is not None:
                change = result.change.to_dict()
                title = result.change.title or None
                if (
                    isinstance(change, dict)
                    and str(change.get("action") or "") == "close"
                    and not change.get("from_title_bar_close")
                    and close_click_is_title_bar(
                        change,
                        click_xy=item.cursor_xy,
                        element_from_point=(
                            item.element_from_point
                            if isinstance(item.element_from_point, dict)
                            else None
                        ),
                        windows_before=item.windows_before,
                        target_hwnd=debug.get("target_hwnd"),
                    )
                ):
                    change["from_title_bar_close"] = True
        debug["signals_before"] = signals_before
        debug["signals_after"] = signals_after
        debug["signal_kind"] = item.kind
        debug.update(_scroll_gesture_debug(item))
        if uia_after_timed_out:
            debug["uia_timed_out"] = True
        return change, title, debug

    def _persist_queued_event(self, item: _QueuedEvent) -> None:
        with self._lock:
            if self._run_dir is None:
                return
            run_dir = self._run_dir

        click_window_payload: dict[str, Any] | None = None
        if item.click_window is not None:
            offset = item.monitor_offset if item.monitor_offset is not None else (0, 0)
            click_window_payload = item.click_window.to_local_payload(offset)
        end_click_window_payload: dict[str, Any] | None = None
        if item.end_click_window is not None:
            end_offset = (
                item.end_monitor_offset if item.end_monitor_offset is not None else (0, 0)
            )
            end_click_window_payload = item.end_click_window.to_local_payload(end_offset)

        event = RecordedEvent(
            index=item.event_index,
            timestamp_utc=item.timestamp_utc,
            kind=item.kind,
            cursor_xy=item.cursor_xy,
            end_xy=item.end_xy,
            button=item.button,
            modifiers=item.modifiers,
            key=item.key,
            keys=item.keys,
            text=item.text,
            scroll_delta=item.scroll_delta,
            duration_seconds=item.duration_seconds,
            screenshot_path=item.screenshot_path,
            monitor_index=item.monitor_index,
            monitor_offset=item.monitor_offset,
            end_screenshot_path=item.end_screenshot_path,
            end_monitor_index=item.end_monitor_index,
            end_monitor_offset=item.end_monitor_offset,
            anchor_click_xy=item.anchor_click_xy,
            focus_rect=item.focus_rect,
            ocr_clip_rect=item.ocr_clip_rect,
            click_window=click_window_payload,
            end_click_window=end_click_window_payload,
            uia_snapshot=item.uia_snapshot if isinstance(item.uia_snapshot, dict) else None,
            end_uia_snapshot=(
                item.end_uia_snapshot if isinstance(item.end_uia_snapshot, dict) else None
            ),
            element_from_point=(
                item.element_from_point
                if isinstance(item.element_from_point, dict)
                else None
            ),
            ime=item.ime if isinstance(item.ime, dict) else None,
        )
        with self._event_json_lock():
            write_event_json(run_dir, event.to_dict())
        with self._lock:
            if self._run_dir is None:
                return
            self._events.append(event)
            if event.kind == "text_input":
                # Resolve must see signals_after.focused.value; notify after patch.
                self._pending_text_notify.add(event.index)
            uia_waiting = self._uia_notify_wait.get(event.index, 0)
        if event.kind != "text_input" and uia_waiting == 0:
            self._notify_event(event)
        if event.kind in _UIA_STATUS_PULSE_KINDS:
            pulse = (
                "attach"
                if isinstance(event.uia_snapshot, dict)
                else "miss"
            )
            # Pulse then red until idle EFP re-greens from a UIA-hub-openable leaf.
            self._emit_uia_status(
                state="red",
                pulse=pulse,
                after_index=int(event.index),
            )
        self._start_window_step(item)

    def _start_window_step(self, item: _QueuedEvent) -> None:
        """Diff windows and sample debug focus_rect off the fast lane."""
        thread = threading.Thread(
            target=self._window_step_body,
            args=(item,),
            name=f"window-step-{item.event_index}",
            daemon=True,
        )
        with self._lock:
            self._window_step_threads = [
                running for running in self._window_step_threads if running.is_alive()
            ]
            self._window_step_threads.append(thread)
        thread.start()

    def _sample_debug_focus_for_item(
        self,
        item: _QueuedEvent,
    ) -> tuple[tuple[int, int, int, int] | None, dict[str, Any] | None]:
        """Post-settle focused snapshot + overlay rect for pointer steps.

        Prefers GetFocusedElement name/value/bbox/type/automationId. Falls back
        to caret/UIA bounds-only sampling when the rich snapshot is unavailable.
        """
        from src.recorder.uia_probe import focused_element_focus_rect

        focused = sample_focused_element()
        if isinstance(focused, dict):
            rect = focused_element_focus_rect(focused)
            if rect is not None:
                return rect, focused
        return (
            sample_debug_focus_rect(
                last_click_xy=item.cursor_xy,
                mouse_xy=item.cursor_xy,
            ),
            None,
        )

    def _sample_debug_focus_rect_for_item(
        self,
        item: _QueuedEvent,
    ) -> tuple[int, int, int, int] | None:
        """Focused-element bounds after settle, for screenshot overlays only."""
        rect, _focused = self._sample_debug_focus_for_item(item)
        return rect

    def _window_step_body(self, item: _QueuedEvent) -> None:
        change: dict[str, Any] | None = None
        title: str | None = None
        debug: dict[str, Any] | None = None
        focus_rect: tuple[int, int, int, int] | None = None
        focused_element: dict[str, Any] | None = None
        need_window = bool(
            item.windows_before or item.signals_before or item.window_after_sealed
        )
        if need_window:
            change, title, debug = self._resolve_window_change(item)
            # Sealed after-cache means the next gesture already ran; sampling
            # focus now would describe that later gesture, not this one.
            if not item.window_after_sealed:
                focus_rect, focused_element = self._sample_debug_focus_for_item(item)
        else:
            self._sleep_remaining_window_settle(item)
            focus_rect, focused_element = self._sample_debug_focus_for_item(item)
            # Same outcome as ``_resolve_window_change`` with an empty before-cache.
            debug = _window_resolve_failure_debug("missing_before_cache")
        # Phase 2: no settle/seed FindAll; drag end_uia stays absent.
        if (
            change is None
            and title is None
            and debug is None
            and focus_rect is None
            and focused_element is None
        ):
            # Still release deferred text_input / drag vision notify.
            self._notify_pending_text_input(item.event_index)
            self._release_drag_uia_notify(item)
            return
        self._patch_window_change(
            item.event_index,
            change,
            title,
            debug,
            focus_rect=focus_rect,
            focused_element=focused_element,
        )
        self._release_drag_uia_notify(item)

    def _patch_window_change(
        self,
        event_index: int,
        change: dict[str, Any] | None,
        title: str | None,
        debug: dict[str, Any] | None,
        *,
        focus_rect: tuple[int, int, int, int] | None = None,
        focused_element: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None:
            self._notify_pending_text_input(event_index)
            return
        path = event_json_path(run_dir, event_index)
        with self._event_json_lock():
            with self._lock:
                seal = self._after_seals.pop(event_index, None)
                sealed_event = next(
                    (ev for ev in self._events if ev.index == event_index), None
                )
            if seal is not None and isinstance(debug, dict):
                if sealed_event is None:
                    raw_event = read_json(path, None)
                    if isinstance(raw_event, dict):
                        try:
                            sealed_event = RecordedEvent.from_dict(raw_event)
                        except Exception:
                            sealed_event = None
                if sealed_event is not None and _needs_scroll_reread(sealed_event):
                    # The seal can land before the event existed, when the
                    # hook could not tell a scrollbar drag. Its scroll is the
                    # next gesture's settle value; keep this step's own.
                    seal = (
                        seal[0],
                        _replace_scroll_from_reread(
                            _without_scroll_fields(seal[1]),
                            sealed_event,
                            allow_uia=False,
                            **self._after_read_limits(sealed_event, event_index),
                        ),
                    )
                elif sealed_event is not None and sealed_event.kind in CLICK_KINDS:
                    # Same rule as at seal time: the next gesture's scroll is
                    # not this click's after.
                    seal = (seal[0], _without_scroll_fields(seal[1]))
                _apply_next_before_to_debug(debug, seal[0], seal[1])
            raw = read_json(path, None)
            if not isinstance(raw, dict):
                if seal is not None:
                    with self._lock:
                        self._after_seals.setdefault(event_index, seal)
            else:
                if change is not None or title is not None or debug is not None:
                    raw["window_change"] = change
                    raw["target_window_title"] = title
                    raw["window_snapshot_debug"] = debug
                # Keep typing-time focus_rect when already set; fill clicks/keys here.
                if focus_rect is not None and raw.get("focus_rect") is None:
                    raw["focus_rect"] = [
                        int(focus_rect[0]),
                        int(focus_rect[1]),
                        int(focus_rect[2]),
                        int(focus_rect[3]),
                    ]
                if (
                    isinstance(focused_element, dict)
                    and raw.get("focused_element") is None
                ):
                    raw["focused_element"] = dict(focused_element)
                write_event_json(run_dir, raw)
                with self._lock:
                    events = self._events
                    for index, event in enumerate(events):
                        if event.index == event_index:
                            events[index] = RecordedEvent.from_dict(raw)
                            break
        # Outside the JSON lock so vision prefetch cannot deadlock on event I/O.
        self._notify_pending_text_input(event_index)

    def _join_window_step_threads(self) -> None:
        with self._lock:
            threads = list(self._window_step_threads)
        deadline = time.monotonic() + _WINDOW_STEP_JOIN_TIMEOUT_S
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)

    def _emit_pending_click(self, x: int, y: int, button: str) -> None:
        self._flush_pending_click(x, y, button)

    def _reconcile_sticky_left_press_from_os(self) -> bool:
        """Close a tracked left press when the OS already reports the button up.

        Missed pynput mouse-ups leave ``_left_button_down`` stuck. Recover by
        synthesizing release at the press point. Returns True when a press was
        closed.
        """
        with self._lock:
            if not self._left_button_down or self._pending_click_coords is None:
                return False
            sx, sy, _btn = self._pending_click_coords
            down_at = self._pending_click_down_at
        os_down = _os_mouse_button_down(_VK_LBUTTON)
        if os_down is not False:
            return False
        if (
            down_at is not None
            and time.monotonic() - down_at < _STICKY_PRESS_OS_TRUST_AFTER_S
        ):
            return False
        self._on_left_mouse_up(sx, sy, synthesized=True)
        return True

    def _on_mouse_move(self, x: int, y: int) -> None:
        ix, iy = int(x), int(y)
        with self._lock:
            self._last_move_xy = (ix, iy)
            self._last_pointer_cursor_xy = (ix, iy)
            accepting = self._accepting_input and not self._finalizing
            left_down = self._left_button_down
            pending_coords = self._pending_click_coords
            dragging = self._left_press_dragging
            sx = sy = 0
            if pending_coords is not None:
                sx, sy, _btn = pending_coords
        if accepting:
            # Debounce idle ElementFromPoint for the LED Name/Value label.
            self._schedule_idle_efp(ix, iy)
        if not left_down or pending_coords is None:
            return
        # Missed mouse-up: OS says released but we still track a press. Synthesize
        # up at the press point so a later far move cannot become a false drag
        # (toolbar click → flyout pick).
        if self._reconcile_sticky_left_press_from_os():
            return
        if dragging:
            return
        if abs(sx - ix) > _DRAG_THRESHOLD_PX or abs(sy - iy) > _DRAG_THRESHOLD_PX:
            with self._lock:
                self._left_press_dragging = True
            self._cancel_pending_click_timer()

    def _on_left_mouse_down(
        self,
        ix: int,
        iy: int,
        btn: str,
        *,
        timestamp_utc: str | None = None,
    ) -> None:
        # A click will flush pending text after the double-click window; cancel
        # a delayed Chinese IME Enter flush so it cannot race and seal first.
        self._cancel_ime_commit_timer()
        now = time.monotonic()
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        with self._lock:
            pending_coords = self._pending_click_coords
            down_at = self._pending_click_down_at
            pending_timer = self._pending_click_timer
        if (
            pending_coords is not None
            and down_at is not None
            and now - down_at <= _DOUBLE_CLICK_INTERVAL_S
        ):
            px, py, pbtn = pending_coords
            if (
                pbtn == "left"
                and abs(px - ix) <= _DOUBLE_CLICK_MAX_DIST_PX
                and abs(py - iy) <= _DOUBLE_CLICK_MAX_DIST_PX
            ):
                if pending_timer is not None:
                    pending_timer.cancel()
                # Reuse the first press (capture / UIA / EFP) via emit_left_gesture.
                # Do not clear press maps or go through mouse_pointer_event (no UIA).
                self._emit_pending_left_gesture(
                    kind="double_click",
                    x=px,
                    y=py,
                    button=pbtn,
                    timestamp_utc=action_timestamp_utc,
                )
                return

        # Not a double-click: keep any deferred first click instead of dropping it.
        if pending_coords is not None:
            self._flush_superseded_pending_left_gesture()
            now = time.monotonic()
        else:
            self._cancel_pending_click_timer()
        with self._lock:
            run_dir = self._run_dir
            has_pending_text = bool(self._pending_text_chars)
            text_meta = self._pending_text_meta
            self._pending_click_coords = (ix, iy, btn)
            self._pending_click_down_at = now
            self._pending_click_timestamp_utc = action_timestamp_utc
            self._pending_click_modifiers = _ordered_modifiers(self._pressed_modifiers)
            self._pending_click_event_index = self._next_index
            self._next_index += 1
            self._left_button_down = True
            self._left_press_dragging = False
            self._last_move_xy = (ix, iy)
        if (
            run_dir is not None
            and has_pending_text
            and text_meta is not None
        ):
            self._capture_pending_left_press(
                run_dir,
                ix,
                iy,
                text_event_index=int(text_meta["index"]),
                text_meta=text_meta,
            )
        elif run_dir is not None:
            self._capture_pending_left_press(run_dir, ix, iy)

    def _on_left_mouse_up(
        self,
        ix: int,
        iy: int,
        *,
        synthesized: bool = False,
    ) -> None:
        with self._lock:
            pending_coords = self._pending_click_coords
            down_at = self._pending_click_down_at
            dragging = self._left_press_dragging
            self._left_button_down = False
            self._last_move_xy = (ix, iy)
            if pending_coords is not None:
                self._left_release_walls.append(time.time())
        if pending_coords is None:
            return
        sx, sy, button = pending_coords
        if dragging:
            # Interim movement may arm drag, but a release near the press point
            # is a click (or hold), not a drag.
            if (
                abs(sx - ix) > _DRAG_THRESHOLD_PX
                or abs(sy - iy) > _DRAG_THRESHOLD_PX
            ):
                self._flush_pending_drag(sx, sy, ix, iy, button)
                return
            with self._lock:
                self._left_press_dragging = False
        # OS/key recovery for a missed up: wall-clock since down is "how long we
        # were stuck", not how long the user held — never promote to hold.
        # Flush immediately (no double-click deferral): a recovered press is not
        # awaiting a second click, and deferral can race with stop into a hold.
        if synthesized:
            self._flush_pending_click(sx, sy, button)
            return
        hold_duration = time.monotonic() - down_at if down_at is not None else 0.0
        if hold_duration >= _HOLD_THRESHOLD_S:
            self._flush_pending_hold(
                sx, sy, button, hold_duration, release_xy=(ix, iy)
            )
            return
        if down_at is None:
            self._flush_pending_click(sx, sy, button)
            return
        self._schedule_deferred_click(sx, sy, button, down_at)

    def _on_right_mouse_down(
        self,
        ix: int,
        iy: int,
        *,
        timestamp_utc: str | None = None,
    ) -> None:
        self._cancel_ime_commit_timer()
        action_timestamp_utc = timestamp_utc or utc_now_iso()
        self._clear_pending_right_gesture()
        with self._lock:
            run_dir = self._run_dir
            has_pending_text = bool(self._pending_text_chars)
            text_meta = self._pending_text_meta
            self._pending_right_coords = (ix, iy)
            self._pending_right_down_at = time.monotonic()
            self._pending_right_timestamp_utc = action_timestamp_utc
            self._pending_right_modifiers = _ordered_modifiers(self._pressed_modifiers)
        if (
            run_dir is not None
            and has_pending_text
            and text_meta is not None
        ):
            # OCR end-shot for the prior text burst is handled when left-click
            # also flushes; right-click only starts a new gesture off-hook.
            pass
        if run_dir is not None:
            self._capture_pending_right_press(run_dir, ix, iy)

    def _on_right_mouse_up(self, ix: int, iy: int) -> None:
        with self._lock:
            pending_coords = self._pending_right_coords
            down_at = self._pending_right_down_at
        if pending_coords is None:
            return
        sx, sy = pending_coords
        hold_duration = time.monotonic() - down_at if down_at is not None else 0.0
        if hold_duration >= _HOLD_THRESHOLD_S:
            self._flush_pending_right(sx, sy, kind="hold", duration_seconds=hold_duration)
            return
        self._flush_pending_right(sx, sy, kind="right_click")

    def _on_mouse_click(self, x: int, y: int, button: mouse.Button, pressed: bool) -> None:
        timestamp_utc = utc_now_iso()
        btn = _normalize_button(button)
        ix, iy = int(x), int(y)
        # Never drop a release while we already track that button as down —
        # ignore_rect must not swallow the matching up (sticky press → false drag).
        if not pressed:
            if btn == "left":
                with self._lock:
                    tracking_left = self._left_button_down
                if tracking_left:
                    self._on_left_mouse_up(ix, iy)
                    return
            elif btn == "right":
                with self._lock:
                    tracking_right = self._pending_right_coords is not None
                if tracking_right:
                    self._on_right_mouse_up(ix, iy)
                    return
        if self._should_ignore_mouse_point(ix, iy):
            return
        if btn == "left":
            if pressed:
                self._on_left_mouse_down(ix, iy, btn, timestamp_utc=timestamp_utc)
            else:
                self._on_left_mouse_up(ix, iy)
            return
        if btn == "right":
            if pressed:
                self._on_right_mouse_down(ix, iy, timestamp_utc=timestamp_utc)
            else:
                self._on_right_mouse_up(ix, iy)
            return
        if not pressed:
            return
        kind = "middle_click" if btn == "middle" else "click"
        self._queue_pointer_event_immediate(
            kind=kind,
            cursor_xy=(ix, iy),
            button=btn,
            modifiers=self._snapshot_pressed_modifiers(),
            timestamp_utc=timestamp_utc,
        )

    def _on_mouse_scroll(self, x: int, y: int, _dx: int, dy: int) -> None:
        timestamp_utc = utc_now_iso()
        if self._should_ignore_mouse_point(int(x), int(y)):
            return
        clicks = int(dy)
        if clicks == 0:
            clicks = -1 if dy < 0 else 1
        self._queue_pointer_event_immediate(
            kind="scroll",
            cursor_xy=(int(x), int(y)),
            scroll_delta=clicks,
            timestamp_utc=timestamp_utc,
        )

    def _on_win32_key_filter(self, msg: int, data: Any) -> None:
        """Stash the hardware scan code for this key-down. Must stay cheap.

        pynput calls this on the low-level hook thread and then drops
        ``scanCode`` and ``flags``. Returning ``None`` still delivers the key.
        """
        if int(msg) not in (_WM_KEYDOWN, _WM_SYSKEYDOWN):
            return None
        try:
            sample = _HardwareKeySample(
                vk=int(data.vkCode),
                scan=int(data.scanCode),
                extended=bool(int(data.flags) & _LLKHF_EXTENDED),
            )
        except Exception:
            return None
        with self._lock:
            self._hardware_key_presses.append(sample)
        return None

    def _pop_hardware_key_sample_locked(self) -> _HardwareKeySample | None:
        if not self._hardware_key_presses:
            return None
        return self._hardware_key_presses.popleft()

    def _on_key_press(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        timestamp_utc = utc_now_iso()
        with self._lock:
            suppress = self._suppress_hotkey_keys
            active = self._accepting_input
            escape_cancel = self._on_escape_cancel
            # Pop even when this press is ignored so the queue stays aligned
            # with key-down callbacks.
            hardware = self._pop_hardware_key_sample_locked()
        if not active:
            return
        self._note_key_callback()
        if key == keyboard.Key.esc and escape_cancel is not None:
            try:
                escape_cancel()
            except Exception:
                pass
            return
        # Close a sticky left press before typing/hotkeys so a missed mouse-up
        # cannot invert gesture vs text order or inflate into a false hold.
        self._reconcile_sticky_left_press_from_os()
        # Sample before applying the key so a prior 中→英 switch (e.g. Shift
        # release, or language-bar click) clears composition Latin keys first.
        ime = self._sync_ime_state()
        if suppress and key in _HOTKEY_SUPPRESS_KEYS:
            mod = _modifier_name(key)
            if mod:
                with self._lock:
                    self._pressed_modifiers.add(mod)
            self._log_key_press(
                action="suppress", token=_key_token(key), key=key, ime=ime
            )
            return

        mod = _modifier_name(key)
        if mod:
            with self._lock:
                self._pressed_modifiers.add(mod)
            self._log_key_press(action="mod_down", token=mod, key=key, ime=ime)
            return

        if key in _LOCK_KEYS:
            # Still pop hardware sample above; never emit a key_press/hotkey step.
            self._log_key_press(
                action="ignored_lock", token=_key_token(key), key=key, ime=ime
            )
            return

        try:
            pos = pyautogui.position()
            cursor_xy = (int(pos.x), int(pos.y))
        except Exception:
            cursor_xy = None

        with self._lock:
            mods = sorted(self._pressed_modifiers)

        hardware_char = _numpad_char_from_hardware(hardware)
        token = hardware_char or _key_token(key)
        if token is None:
            self._log_key_press(
                action="ignored_no_token", mods=mods, key=key, ime=ime
            )
            return

        typed = hardware_char or _key_char(key)
        # Shift alone only changes case/symbols — treat printable keys as typing,
        # not hotkeys. Ctrl/Alt/Win (+ optional Shift) remain hotkeys.
        if mods == ["shift"]:
            if typed and typed.isprintable():
                self._append_text_input_char(
                    typed,
                    cursor_xy,
                    timestamp_utc=timestamp_utc,
                    literal=True,
                )
                self._log_key_press(
                    action="type",
                    token=token,
                    typed=typed,
                    mods=mods,
                    key=key,
                    ime=ime,
                )
                return
            if key == keyboard.Key.space:
                self._append_text_input_char(" ", cursor_xy, timestamp_utc=timestamp_utc)
                self._log_key_press(
                    action="type",
                    token=token,
                    typed=" ",
                    mods=mods,
                    key=key,
                    ime=ime,
                )
                return

        if mods:
            if is_recording_toggle_hotkey(mods + [token]):
                # Global recording toggle (Ctrl+Shift+R) — never record as a step.
                self._log_key_press(
                    action="recording_toggle",
                    token=token,
                    typed=typed,
                    mods=mods,
                    key=key,
                    ime=ime,
                )
                return
            if _is_paste_hotkey(mods, token):
                # Clipboard owners can block pyperclip.paste for a long time.
                # Read it on the worker, same as screenshots, so this hook returns.
                self._defer_clipboard_paste(
                    cursor_xy,
                    timestamp_utc=timestamp_utc,
                    hotkey_keys=mods + [token],
                )
                self._log_key_press(
                    action="paste",
                    token=token,
                    typed=typed,
                    mods=mods,
                    key=key,
                    ime=ime,
                )
                return
            self._queue_keyboard_event_immediate(
                kind="hotkey",
                cursor_xy=cursor_xy,
                keys=mods + [token],
                timestamp_utc=timestamp_utc,
            )
            self._log_key_press(
                action="hotkey",
                token=token,
                typed=typed,
                mods=mods,
                key=key,
                ime=ime,
            )
            return

        if typed and typed.isprintable():
            self._append_text_input_char(typed, cursor_xy, timestamp_utc=timestamp_utc)
            self._log_key_press(
                action="type",
                token=token,
                typed=typed,
                mods=mods,
                key=key,
                ime=ime,
            )
            return

        if key == keyboard.Key.space:
            self._append_text_input_char(" ", cursor_xy, timestamp_utc=timestamp_utc)
            self._log_key_press(
                action="type",
                token=token,
                typed=" ",
                mods=mods,
                key=key,
                ime=ime,
            )
            return

        if not mods and self._edit_pending_text_input(key):
            self._log_key_press(
                action=f"edit_{token}",
                token=token,
                typed=typed,
                mods=mods,
                key=key,
                ime=ime,
            )
            return

        # Chinese IME: Enter commits composition / candidates when the pending
        # burst looks like Latin composition (e.g. pinyin). Digits, symbols,
        # CJK, or bare Enter under zh still need a real key_press (Excel cell
        # confirm, dialog OK, etc.).
        if key == keyboard.Key.enter and ime.chinese_mode is True:
            with self._lock:
                composition_like = self._pending_looks_like_ime_composition_locked()
            if composition_like:
                self._flush_text_without_key_step()
                self._log_key_press(
                    action="ime_commit_enter",
                    token=token,
                    typed=typed,
                    mods=mods,
                    key=key,
                    ime=ime,
                )
                return

        if key in _SPECIAL_KEYS or isinstance(key, keyboard.Key):
            self._queue_keyboard_event_immediate(
                kind="key_press",
                cursor_xy=cursor_xy,
                key=token,
                timestamp_utc=timestamp_utc,
            )
            self._log_key_press(
                action="key_press",
                token=token,
                typed=typed,
                mods=mods,
                key=key,
                ime=ime,
            )
            return

        self._log_key_press(
            action="dropped", token=token, typed=typed, mods=mods, key=key, ime=ime
        )

    def _on_key_release(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        with self._lock:
            active = self._accepting_input
        if active:
            self._note_key_callback()
        mod = _modifier_name(key)
        if mod:
            with self._lock:
                self._pressed_modifiers.discard(mod)
            # Shift toggles 中/英 on many Chinese IMEs at key-up; wipe here so
            # composition Latin keys do not stick around for the English burst.
            # Shift-typed capitals are already committed and are kept.
            if mod == "shift" and active:
                self._sync_ime_state()
