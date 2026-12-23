"""Worker steps for typing: ready signals, text input, key events."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from src.common.io_utils import read_json
from src.recorder.focus_point import (
    resolve_typing_focus,
)
from src.recorder.uia_probe import sample_uia_ocr_clip_rect
from src.recorder.models import (
    RecordedEvent,
    event_json_path,
    hydrate_window_snapshot_debug,
    screenshot_path_for_event,
    screenshot_path_for_event_end,
    utc_now_iso,
    write_event_json,
)
from src.recorder.verify_signals import (
    READY_FOCUSED_UNVERIFIED_KEY,
    capture_step_signals,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
    _pre_type_focus_still_valid,
    _QueuedEvent,
)
from src.recorder.capture.screenshots import (
    _finalize_screenshot,
)
from src.recorder.capture.typing_focus import (
    _typing_focus_from_settle_caret,
)


class TypingWorkersMixin:
    """Worker steps for typing: ready signals, text input, key events."""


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
