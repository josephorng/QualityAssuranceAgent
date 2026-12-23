"""Key tables and key/mouse-button helpers: numpad, modifiers, paste hotkey."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

from pynput import keyboard, mouse

from src.common.io_utils import read_clipboard_text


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
