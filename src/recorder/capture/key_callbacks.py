"""Keyboard listener callbacks."""

from __future__ import annotations

from typing import Any

import pyautogui
from pynput import keyboard

from src.recorder.models import (
    utc_now_iso,
)
from src.recorder.hotkey import is_recording_toggle_hotkey
from src.recorder.capture.keys import (
    _SPECIAL_KEYS,
    _LOCK_KEYS,
    _HOTKEY_SUPPRESS_KEYS,
    _LLKHF_EXTENDED,
    _WM_KEYDOWN,
    _WM_SYSKEYDOWN,
    _HardwareKeySample,
    _numpad_char_from_hardware,
    _key_char,
    _key_token,
    _modifier_name,
    _is_paste_hotkey,
)


class KeyCallbacksMixin:
    """Keyboard listener callbacks."""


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
