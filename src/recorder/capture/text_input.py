"""Pending text input: IME payloads, characters, clipboard paste, edits."""

from __future__ import annotations

import threading
from typing import Any

import pyautogui
from pynput import keyboard

from src.recorder.models import (
    utc_now_iso,
)
from src.recorder.window_snapshot import (
    WindowInfo,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
)
from src.recorder.capture.keys import (
    _LiteralChar,
    _safe_clipboard_text,
)


class TextInputMixin:
    """Pending text input: IME payloads, characters, clipboard paste, edits."""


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
