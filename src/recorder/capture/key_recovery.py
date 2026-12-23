"""Key logging, keyboard listener restarts, missed text recovery, and IME sync."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pynput import keyboard

from src.common.io_utils import append_text
from src.recorder.models import (
    utc_now_iso,
)
from src.recorder.ime_state import ImeInputState, read_ime_input_state
from src.recorder.capture.records import (
    _DeferredCaptureJob,
)
from src.recorder.capture.keys import (
    _LiteralChar,
)
from src.recorder.capture.listeners import (
    _KEYBOARD_RESTART_COOLDOWN_S,
    _diagnose_listener_startup,
)
from src.recorder.capture.typing_focus import (
    _focused_signals_snapshot,
    _missed_typing_from_uia_delta,
)


class KeyRecoveryMixin:
    """Key logging, keyboard listener restarts, missed text recovery, and IME sync."""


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
