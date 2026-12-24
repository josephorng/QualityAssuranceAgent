from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common.io_utils import append_text, read_json, write_json
from src.common.run_state import get_run_state_manager, reset_run_state_manager
from src.common.runtime_context import set_runtime_env
from src.common.settings import load_settings
from src.recorder.analyze import analyze_event_to_cache, caption_role_from_recorded_event
from src.recorder.vision_context import (
    build_vision_context,
    primary_candidate_char_target,
    recording_pointer_yolo_ocr_failed,
    run_pointer_event_yolo_ocr,
    save_text_resolution_cache,
    try_rebuild_text_input_from_cache,
    try_rebuild_vision_from_cache,
)
from src.recorder.coalesce import (
    _elapsed_seconds,
    coalesce_chinese_ime_candidate_keys,
    coalesce_consecutive_same_location_clicks,
    coalesce_consecutive_scrolls,
    coalesce_consecutive_text_inputs,
    coalesce_middle_click_autoscroll,
    coalesce_text_inputs_bridged_by_edit_keys,
    reclassify_flyout_pick_drags_as_clicks,
    reclassify_negligible_drags_as_clicks,
    retarget_ime_candidate_end_screenshots,
    text_contains_cjk,
)
from src.recorder.date_pick import collapse_date_picker_picks
from src.recorder.combo_pick import (
    collapse_combo_dropdown_picks,
    combo_pick_marker,
    combo_pick_window_verify,
)
from src.recorder.scrollbar_drag import promote_scrollbar_holds_to_drags
from src.recorder.text_choose import (
    apply_text_choice_hard_rules,
    choose_text_input_with_llm,
    needs_llm_text_choice,
    normalize_uia_text,
)
from src.recorder.text_resolve import (
    event_with_resolved_text,
    focused_uia_text_from_event,
    resolve_text_input_text,
)
from src.recorder.models import (
    RecordedEvent,
    event_json_path,
    final_after_screenshot_path,
    hydrate_window_snapshot_debug,
)
from src.recorder.window_snapshot import (
    foreground_identities_from_debug,
    is_agent_app_restore,
    limit_appeared_to_later_foreground,
    limit_disappeared_absent_from_next_before,
    normalize_window_verify_disabled,
    omit_foreground_when_structural,
    resolve_window_change,
    window_verify_from_debug,
)


_FINAL_AFTER_RELATIVE = "screenshots/final_after.jpeg"
# Cap concurrent Triton YOLO+OCR jobs so the GPU is not flooded.
_DEFAULT_VISION_WORKERS = 4
# Cap concurrent LLM calls so local/remote vLLM is not flooded.
_DEFAULT_LLM_WORKERS = 4
_UNSET: Any = object()
# Each event contributes vision + instruction work units.
_PROGRESS_UNITS_PER_EVENT = 2

_ANALYSIS_PHASE_LABELS: dict[str, str] = {
    "coalesce": "Event coalesce / prep",
    "vision": "Vision (UIA / YOLO+OCR)",
    "text_choice": "Text-choice LLM",
    "instruction": "Instruction build",
    "assemble": "Write analysis JSON",
    "yolo_ocr_retry": "YOLO/OCR retry",
    "tool_cache_rebuild": "Tool-cache rebuild",
    "html_write": "Recording HTML write",
}

# Short Chinese labels for the hub status line during analysis.
_ANALYSIS_PHASE_UI_LABELS: dict[str, str] = {
    "coalesce": "整理事件",
    "vision": "視覺辨識",
    "text_choice": "文字判斷",
    "instruction": "產生指令",
    "assemble": "整理結果",
    "yolo_ocr_retry": "重試辨識",
    "tool_cache_rebuild": "重建快取",
    "html_write": "產生報告",
}


def _analysis_phase_detail(phase: str, event_index: int | None = None) -> str:
    label = _ANALYSIS_PHASE_UI_LABELS.get(phase, phase)
    if event_index is None:
        return label
    return f"{label} · 事件 {event_index}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _round_seconds(value: float) -> float:
    return round(float(value), 3)


class _AnalysisPhaseTimer:
    """Wall-clock phase timings for one ``analyze_recording_session`` run."""

    def __init__(self) -> None:
        self.started_at_utc = _utc_now_iso()
        self._started_perf = time.perf_counter()
        self.phases: list[dict[str, Any]] = []

    @contextmanager
    def phase(self, kind: str, **extra: Any) -> Iterator[dict[str, Any]]:
        started_at = _utc_now_iso()
        started_perf = time.perf_counter()
        entry: dict[str, Any] = {
            "kind": kind,
            "label": _ANALYSIS_PHASE_LABELS.get(kind, kind),
            "started_at_utc": started_at,
        }
        try:
            yield entry
        finally:
            entry["duration_seconds"] = _round_seconds(time.perf_counter() - started_perf)
            for key, value in extra.items():
                if value is not None:
                    entry[key] = value
            self.phases.append(entry)

    def finish(self) -> dict[str, Any]:
        finished_at = _utc_now_iso()
        total = _round_seconds(time.perf_counter() - self._started_perf)
        summary: dict[str, Any] = {
            "total_seconds": total,
        }
        for phase in self.phases:
            kind = phase.get("kind")
            duration = phase.get("duration_seconds")
            if not isinstance(kind, str) or not isinstance(duration, (int, float)):
                continue
            summary[f"{kind}_seconds"] = float(duration)
            event_cpu = phase.get("event_cpu_seconds")
            if isinstance(event_cpu, (int, float)):
                summary[f"{kind}_event_cpu_seconds"] = float(event_cpu)
        return {
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": finished_at,
            "duration_seconds": total,
            "phases": list(self.phases),
            "summary": summary,
        }


def _env_max_workers(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name, "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return default


def _vision_max_workers() -> int:
    return _env_max_workers("RECORDING_VISION_WORKERS", _DEFAULT_VISION_WORKERS)


def _llm_max_workers() -> int:
    return _env_max_workers("RECORDING_LLM_WORKERS", _DEFAULT_LLM_WORKERS)


class _AnalysisProgress:
    """Thread-safe multi-phase progress: vision + instruction per event."""

    def __init__(
        self,
        event_count: int,
        on_progress: Callable[[int, int, str], None] | None,
        *,
        detail: str = "",
    ) -> None:
        self._lock = threading.Lock()
        self._done = 0
        self._total = max(1, event_count * _PROGRESS_UNITS_PER_EVENT)
        self._detail = detail
        self._on_progress = on_progress
        self._emit_unlocked()

    @property
    def total(self) -> int:
        return self._total

    @property
    def done(self) -> int:
        with self._lock:
            return self._done

    def _emit_unlocked(self) -> None:
        if self._on_progress is not None:
            self._on_progress(self._done, self._total, self._detail)

    def set_detail(self, detail: str) -> None:
        """Update status detail without changing progress counts."""
        with self._lock:
            self._detail = detail
            self._emit_unlocked()

    def bump(self, units: int = 1) -> None:
        if units <= 0:
            return
        with self._lock:
            self._done = min(self._total, self._done + units)
            self._emit_unlocked()

    def reserve(self, units: int) -> None:
        """Add work units so a late retry pass can move the progress bar."""
        if units <= 0:
            return
        with self._lock:
            self._total += units
            self._emit_unlocked()

    def complete(self) -> None:
        with self._lock:
            self._done = self._total
            self._emit_unlocked()


def _is_trailing_agent_restore(event: RecordedEvent) -> bool:
    change = resolve_window_change(
        event.window_change,
        event.window_snapshot_debug,
        event.cursor_xy,
    )
    return is_agent_app_restore(change)


def _write_final_after_from_source(
    run_dir: Path,
    source_screenshot: str,
    *,
    log_info: Callable[[str], None] | None = None,
) -> bool:
    """Copy ``source_screenshot`` to the session final-after path and update session.json.

    On multi-monitor setups, keep an existing ``final_after`` from
    ``capture_final_after_screenshot`` (full virtual desktop) instead of replacing
    it with a single-monitor restore-event shot.
    """
    src = Path(source_screenshot)
    if not src.is_file():
        return False
    dest = final_after_screenshot_path(run_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.resolve() != src.resolve():
        keep_existing = False
        if dest.is_file():
            try:
                import mss

                with mss.mss() as sct:
                    # monitors[0] is the virtual desktop; >2 entries ⇒ 2+ physical.
                    keep_existing = len(sct.monitors) > 2
            except Exception:
                keep_existing = False
        if keep_existing:
            if log_info is not None:
                log_info(
                    "keeping existing multi-monitor final after; "
                    f"skip restore overwrite path={dest}"
                )
        else:
            dest.write_bytes(src.read_bytes())
    session_path = run_dir / "session.json"
    session = read_json(session_path, {})
    if not isinstance(session, dict):
        session = {}
    session["final_after_screenshot"] = _FINAL_AFTER_RELATIVE
    write_json(session_path, session)
    if log_info is not None:
        log_info(f"final after screenshot set from restore event path={dest}")
    return True


def _drop_trailing_agent_restore(
    events: list[RecordedEvent],
    *,
    run_dir: Path | None = None,
    log_info: Callable[[str], None] | None = None,
) -> tuple[list[RecordedEvent], str | None]:
    """Omit trailing restores of the hub window (common stop-recording artifacts).

    Drops every consecutive trailing agent-restore event. When ``run_dir`` is set,
    also deletes those events' raw files and prefers the earliest dropped restore
    screenshot as the last action's after-frame (UI just before the hub restored).

    Returns ``(kept_events, trailing_restore_end_utc)``. The timestamp is retained
    for callers/tests that still unpack the pair; settle timing no longer uses it.
    """
    if not events:
        return events, None

    dropped: list[RecordedEvent] = []
    while events and _is_trailing_agent_restore(events[-1]):
        last = events[-1]
        change = resolve_window_change(
            last.window_change,
            last.window_snapshot_debug,
            last.cursor_xy,
        )
        if log_info is not None:
            title = change.get("title") if isinstance(change, dict) else None
            log_info(
                f"dropping trailing agent restore event index={last.index} "
                f"title={title!r}"
            )
        dropped.append(last)
        events = events[:-1]

    trailing_restore_end_utc: str | None = None
    if dropped:
        # dropped[-1] is the earliest restore (first click that brought the hub back).
        trailing_restore_end_utc = dropped[-1].timestamp_utc

    if dropped and run_dir is not None:
        # dropped[0] is the last restore; dropped[-1] is the earliest (first restore click).
        # Copy before purge — purge deletes the restore event's screenshot files.
        first_restore = dropped[-1]
        if first_restore.screenshot_path:
            _write_final_after_from_source(
                run_dir,
                first_restore.screenshot_path,
                log_info=log_info,
            )
        for last in dropped:
            try:
                from src.common.runs_report_server import purge_recording_event_from_session

                remaining = purge_recording_event_from_session(run_dir, last.index)
                if log_info is not None:
                    log_info(
                        f"purged trailing agent restore event index={last.index} "
                        f"remaining={remaining}"
                    )
            except ValueError as exc:
                if log_info is not None:
                    log_info(
                        f"purge trailing agent restore event index={last.index} "
                        f"skipped: {exc}"
                    )
    return events, trailing_restore_end_utc


def _resolve_final_after_screenshot(run_dir: Path) -> str | None:
    """Return an existing final-after screenshot path for the last analyzed action."""
    session = read_json(run_dir / "session.json", {})
    if isinstance(session, dict):
        raw = session.get("final_after_screenshot")
        if isinstance(raw, str) and raw.strip():
            candidate = Path(raw.strip())
            if not candidate.is_file():
                candidate = run_dir / raw.strip()
            if candidate.is_file():
                return str(candidate)
    fallback = final_after_screenshot_path(run_dir)
    return str(fallback) if fallback.is_file() else None


def _load_events(run_dir: Path) -> list[RecordedEvent]:
    manifest_raw = read_json(run_dir / "session.json", {})
    events: list[RecordedEvent] = []
    if isinstance(manifest_raw, dict):
        paths = manifest_raw.get("events")
        # Non-empty manifest order wins. Empty ``events: []`` (e.g. seeded
        # ``.rerecord_tmp``) falls through so on-disk event JSON is not hidden.
        if isinstance(paths, list) and paths:
            for rel in paths:
                if not isinstance(rel, str):
                    continue
                raw = read_json(run_dir / rel, None)
                if isinstance(raw, dict):
                    events.append(RecordedEvent.from_dict(raw))
            return events

    events_dir = run_dir / "events"
    if not events_dir.is_dir():
        return []
    for path in sorted(events_dir.glob("event_*.json")):
        raw = read_json(path, None)
        if isinstance(raw, dict):
            events.append(RecordedEvent.from_dict(raw))
    return events


def _bind_run_state_for_analysis(run_dir: Path, run_id: str) -> None:
    """Attach the recording folder as the active run so vision/LLM logging can write run.log."""
    run_dir = run_dir.resolve()
    set_runtime_env(run_dir, run_id)
    reset_run_state_manager()
    manager = get_run_state_manager()
    if manager.paths is None:
        manager.init_run("screen_recording_analysis", run_folder_name=run_dir.name)


@dataclass
class _PreparedEvent:
    event: RecordedEvent
    event_for_llm: RecordedEvent
    vision: dict[str, Any]
    text_resolution: dict[str, Any] | None
    vision_seconds: float | None = None
    vision_cache_hit: bool = False
    text_choice_seconds: float | None = None
    instruction_seconds: float | None = None
    time_profile: list[dict[str, Any]] = field(default_factory=list)


def _findall_s_from_snapshot(snapshot: dict[str, Any] | None) -> float | None:
    """Recording-time FindAll elapsed from a persisted ``uia_snapshot``."""
    if not isinstance(snapshot, dict):
        return None
    raw = snapshot.get("findall_s")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    if float(raw) < 0:
        return None
    return round(float(raw), 3)


def _build_event_analysis_time_profile(prepared: _PreparedEvent) -> list[dict[str, Any]]:
    """Per-event analysis phases for ``analysis/event_NNN.json``."""
    profile: list[dict[str, Any]] = []
    if prepared.vision_seconds is not None:
        vision_entry: dict[str, Any] = {
            "kind": "vision",
            "label": "Vision prep (UIA / YOLO+OCR or cache)",
            "duration_seconds": prepared.vision_seconds,
        }
        if prepared.vision_cache_hit:
            vision_entry["cache_hit"] = True
        path = prepared.vision.get("vision_path")
        if isinstance(path, str) and path.strip():
            vision_entry["vision_path"] = path.strip()
        findall_s = _findall_s_from_snapshot(prepared.event.uia_snapshot)
        if findall_s is not None:
            vision_entry["findall_s"] = findall_s
        end_findall_s = _findall_s_from_snapshot(prepared.event.end_uia_snapshot)
        if end_findall_s is not None:
            vision_entry["end_findall_s"] = end_findall_s
        profile.append(vision_entry)
    if prepared.text_choice_seconds is not None:
        profile.append(
            {
                "kind": "text_choice_llm",
                "label": "Text-choice LLM",
                "duration_seconds": prepared.text_choice_seconds,
            }
        )
    if prepared.instruction_seconds is not None:
        profile.append(
            {
                "kind": "instruction",
                "label": "Instruction build (deterministic or LLM)",
                "duration_seconds": prepared.instruction_seconds,
            }
        )
    return profile


async def prepare_event_vision(
    event: RecordedEvent,
    *,
    run_dir: Path,
    log_info: Callable[[str], None],
) -> _PreparedEvent:
    """Resolve typing text (if needed) and run YOLO+OCR for one event.

    Reuses fingerprinted ``yolo_ocr`` / text-resolution caches when present.
    """
    started = time.perf_counter()
    text_resolution: dict[str, Any] | None = None
    from src.recorder.uia_probe import apply_recorded_efp_same_bbox_wrapper

    apply_recorded_efp_same_bbox_wrapper(event)
    event_for_llm = event
    vision_cache_hit = False
    if event.kind == "text_input":
        cached_text = try_rebuild_text_input_from_cache(event, run_dir)
        if cached_text is not None:
            text_resolution, vision = cached_text
            resolved_text = text_resolution.get("resolved_text")
            if resolved_text is None:
                resolved_text = text_resolution.get("recorded_text") or event.text or ""
            event_for_llm = event_with_resolved_text(event, {"text": resolved_text})
            log_info(f"vision cache hit event={event.index} kind=text_input")
            return _PreparedEvent(
                event=event,
                event_for_llm=event_for_llm,
                vision=vision,
                text_resolution=text_resolution,
                vision_seconds=_round_seconds(time.perf_counter() - started),
                vision_cache_hit=True,
            )
        resolved = await resolve_text_input_text(
            event,
            run_dir=run_dir,
            log_info=log_info,
        )
        text_resolution = {
            "recorded_text": resolved.get("recorded_text"),
            "uia_text": resolved.get("uia_text"),
            "ime": resolved.get("ime") if isinstance(resolved.get("ime"), dict) else None,
            "ocr_text": resolved.get("ocr_text"),
            "ocr_options": list(resolved.get("ocr_options") or []),
            "resolved_text": resolved.get("text"),
            "source": resolved.get("source"),
            "meaningful": resolved.get("meaningful"),
            "reason": resolved.get("reason"),
        }
        save_text_resolution_cache(run_dir, event, text_resolution)
        event_for_llm = event_with_resolved_text(event, resolved)
        vision = resolved.get("vision") or await build_vision_context(
            event_for_llm,
            run_dir=run_dir,
            log_info=log_info,
        )
    else:
        caption_role = caption_role_from_recorded_event(event)
        if caption_role is not None:
            log_info(
                f"caption button skip vision event={event.index} role={caption_role}"
            )
            return _PreparedEvent(
                event=event,
                event_for_llm=event,
                vision={
                    "used_vision": False,
                    "candidate_text": "",
                    "candidates": [],
                    "local_cursor": list(event.cursor_xy)
                    if event.cursor_xy is not None
                    else None,
                    "selection_method": "caption_button",
                    "caption_role": caption_role,
                },
                text_resolution=None,
                vision_seconds=_round_seconds(time.perf_counter() - started),
                vision_cache_hit=False,
            )
        cached_vision = try_rebuild_vision_from_cache(event, run_dir)
        if cached_vision is not None:
            log_info(f"vision cache hit event={event.index} kind={event.kind}")
            return _PreparedEvent(
                event=event,
                event_for_llm=event,
                vision=cached_vision,
                text_resolution=None,
                vision_seconds=_round_seconds(time.perf_counter() - started),
                vision_cache_hit=True,
            )
        vision = await build_vision_context(
            event,
            run_dir=run_dir,
            log_info=log_info,
        )
    return _PreparedEvent(
        event=event,
        event_for_llm=event_for_llm,
        vision=vision,
        text_resolution=text_resolution,
        vision_seconds=_round_seconds(time.perf_counter() - started),
        vision_cache_hit=vision_cache_hit,
    )


def _prepared_typing_is_chinese(prepared: _PreparedEvent) -> bool:
    """True when OCR/resolved typing text contains CJK (Chinese IME commit)."""
    texts: list[str | None] = []
    tr = prepared.text_resolution
    if isinstance(tr, dict):
        texts.append(tr.get("resolved_text") if isinstance(tr.get("resolved_text"), str) else None)
        texts.append(tr.get("ocr_text") if isinstance(tr.get("ocr_text"), str) else None)
        options = tr.get("ocr_options")
        if isinstance(options, list):
            for opt in options:
                if isinstance(opt, str):
                    texts.append(opt)
    texts.append(prepared.event_for_llm.text)
    texts.append(prepared.event.text)
    return any(text_contains_cjk(text) for text in texts)


def _fold_chinese_ime_after_text_resolve(
    events: list[RecordedEvent],
    prepared_list: list[_PreparedEvent | None],
    *,
    log_info: Callable[[str], None],
) -> tuple[list[RecordedEvent], list[_PreparedEvent | None]]:
    """Drop IME nav key events after Chinese typing; keep prepared rows aligned."""
    chinese_indexes = {
        prepared.event.index
        for prepared in prepared_list
        if prepared is not None
        and prepared.event.kind == "text_input"
        and _prepared_typing_is_chinese(prepared)
    }
    if not chinese_indexes:
        return events, prepared_list

    folded = coalesce_chinese_ime_candidate_keys(events, chinese_indexes)
    if len(folded) == len(events):
        return events, prepared_list

    by_index = {
        prepared.event.index: prepared
        for prepared in prepared_list
        if prepared is not None
    }
    new_prepared: list[_PreparedEvent | None] = []
    for event in folded:
        prepared = by_index.get(event.index)
        if prepared is None:
            new_prepared.append(None)
            continue
        # Keep resolved text/vision; refresh event refs to coalesced end-shot fields.
        prepared.event = event
        prepared.event_for_llm = event_with_resolved_text(
            event,
            {"text": (prepared.event_for_llm.text if prepared.event_for_llm.text is not None else event.text) or ""},
        )
        new_prepared.append(prepared)

    dropped = len(events) - len(folded)
    log_info(
        f"folded Chinese IME candidate keys dropped={dropped} "
        f"chinese_text_events={sorted(chinese_indexes)}"
    )
    return folded, new_prepared


def _persist_coalesced_events(
    run_dir: Path,
    events: list[RecordedEvent],
    *,
    log_info: Callable[[str], None],
) -> None:
    try:
        from src.common.runs_report_server import sync_recording_events

        sync_result = sync_recording_events(run_dir, events)
        purged = sync_result.get("purged") or []
        if purged:
            log_info(
                "persisted coalesced events "
                f"kept={sync_result.get('kept')} purged={purged}"
            )
        else:
            log_info(
                f"persisted coalesced events kept={sync_result.get('kept')} purged=[]"
            )
    except Exception as exc:
        log_info(f"persist coalesced events failed: {exc}")


# Backward-compatible private alias.
_prepare_event_vision = prepare_event_vision


async def _prepare_all_event_visions(
    events: list[RecordedEvent],
    *,
    run_dir: Path,
    log_info: Callable[[str], None],
    should_cancel: Callable[[], bool] | None,
    max_workers: int,
    on_vision_start: Callable[[int], None] | None = None,
    on_vision_done: Callable[[], None] | None = None,
) -> tuple[list[_PreparedEvent | None], bool]:
    """Run vision for events in parallel (bounded). Returns (results, cancelled)."""
    sem = asyncio.Semaphore(max_workers)
    cancelled = False
    results: list[_PreparedEvent | None] = [None] * len(events)

    async def _one(pos: int, event: RecordedEvent) -> None:
        nonlocal cancelled
        if should_cancel is not None and should_cancel():
            cancelled = True
            return
        async with sem:
            if should_cancel is not None and should_cancel():
                cancelled = True
                return
            if on_vision_start is not None:
                on_vision_start(event.index)
            log_info(f"vision event {event.index} kind={event.kind}")
            results[pos] = await _prepare_event_vision(
                event,
                run_dir=run_dir,
                log_info=log_info,
            )
            if on_vision_done is not None:
                on_vision_done()

    await asyncio.gather(*[_one(pos, event) for pos, event in enumerate(events)])
    if cancelled:
        log_info("analyze_recording_session cancelled during vision phase")
    return results, cancelled


def _hydrate_uia_text_from_event(
    text_resolution: dict[str, Any],
    event: RecordedEvent,
    *,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Fill empty ``uia_text`` / ``ime`` from the recorded event when present."""
    updated = dict(text_resolution)
    changed = False
    if not normalize_uia_text(updated.get("uia_text")):
        uia = focused_uia_text_from_event(event, run_dir=run_dir)
        if uia:
            updated["uia_text"] = uia
            changed = True
    if not isinstance(updated.get("ime"), dict) and isinstance(event.ime, dict):
        updated["ime"] = dict(event.ime)
        changed = True
    return updated if changed else text_resolution


def _reload_event_for_text_refine(
    event: RecordedEvent,
    *,
    run_dir: Path,
) -> RecordedEvent:
    """Prefer on-disk event JSON so late window-step UIA patches are visible."""
    raw = read_json(event_json_path(run_dir, event.index), None)
    if not isinstance(raw, dict):
        return event
    try:
        return RecordedEvent.from_dict(raw)
    except Exception:
        return event


async def _refine_all_text_resolutions(
    prepared_list: list[_PreparedEvent | None],
    *,
    run_dir: Path,
    log_info: Callable[[str], None],
    should_cancel: Callable[[], bool] | None,
    max_workers: int,
    on_text_choice_start: Callable[[int], None] | None = None,
) -> bool:
    """Batch text-only LLM choice for typing events where recorded ≠ OCR.

    Runs after vision prep (and coalesce) so candidates are final. Soft-fails per
    event: on cancel/LLM errors the prefer-recorded resolution is kept.
    Returns True when cancelled.
    """
    sem = asyncio.Semaphore(max_workers)
    cancelled = False

    def _apply_refined(prepared: _PreparedEvent, refined: dict[str, Any]) -> None:
        previous = prepared.text_resolution or {}
        if (
            refined.get("resolved_text") == previous.get("resolved_text")
            and refined.get("source") == previous.get("source")
            and refined.get("reason") == previous.get("reason")
            and refined.get("uia_text") == previous.get("uia_text")
        ):
            return
        prepared.text_resolution = refined
        prepared.event_for_llm = event_with_resolved_text(
            prepared.event,
            {"text": refined.get("resolved_text") or ""},
        )
        save_text_resolution_cache(run_dir, prepared.event, refined)

    async def _one(prepared: _PreparedEvent) -> None:
        nonlocal cancelled
        if should_cancel is not None and should_cancel():
            cancelled = True
            return
        text_resolution = prepared.text_resolution
        if prepared.event.kind != "text_input" or text_resolution is None:
            return

        event = _reload_event_for_text_refine(prepared.event, run_dir=run_dir)
        prepared.event = event
        text_resolution = _hydrate_uia_text_from_event(
            text_resolution,
            event,
            run_dir=run_dir,
        )

        if not needs_llm_text_choice(text_resolution):
            started = time.perf_counter()
            _apply_refined(prepared, apply_text_choice_hard_rules(text_resolution))
            prepared.text_choice_seconds = _round_seconds(
                time.perf_counter() - started
            )
            return

        async with sem:
            if should_cancel is not None and should_cancel():
                cancelled = True
                return
            if on_text_choice_start is not None:
                on_text_choice_start(event.index)
            log_info(
                f"text choice LLM event={event.index} "
                f"recorded={text_resolution.get('recorded_text')!r} "
                f"ocr={text_resolution.get('ocr_text')!r}"
            )
            started = time.perf_counter()
            image_paths: list[str] = []
            for shot in (
                event.end_screenshot_path,
                event.screenshot_path,
            ):
                if isinstance(shot, str) and shot.strip():
                    image_paths.append(shot.strip())
            refined = await choose_text_input_with_llm(
                text_resolution,
                log_info=log_info,
                image_paths=image_paths,
            )
            prepared.text_choice_seconds = _round_seconds(
                time.perf_counter() - started
            )
            _apply_refined(prepared, refined)
            log_info(
                f"text choice done event={event.index} "
                f"source={refined.get('source')} "
                f"resolved={refined.get('resolved_text')!r}"
            )

    tasks = [
        _one(prepared)
        for prepared in prepared_list
        if prepared is not None and prepared.event.kind == "text_input"
    ]
    if tasks:
        await asyncio.gather(*tasks)
    if cancelled:
        log_info("analyze_recording_session cancelled during text choice phase")
    return cancelled


async def _analyze_all_event_instructions(
    prepared_list: list[_PreparedEvent | None],
    *,
    run_dir: Path,
    log_info: Callable[[str], None],
    should_cancel: Callable[[], bool] | None,
    max_workers: int,
    on_instruction_start: Callable[[int], None] | None = None,
    on_instruction_done: Callable[[], None] | None = None,
) -> tuple[list[Any], bool]:
    """Run instruction LLM for prepared events in parallel (bounded).

    Returns a list aligned with ``prepared_list``: ``_UNSET`` if never started
    (cancel), ``None`` if LLM failed, or the analyze_event_to_cache payload.
    """
    sem = asyncio.Semaphore(max_workers)
    cancelled = False
    results: list[Any] = [_UNSET] * len(prepared_list)

    async def _one(pos: int, prepared: _PreparedEvent) -> None:
        nonlocal cancelled
        if should_cancel is not None and should_cancel():
            cancelled = True
            return
        async with sem:
            if should_cancel is not None and should_cancel():
                cancelled = True
                return
            event = prepared.event
            if on_instruction_start is not None:
                on_instruction_start(event.index)
            log_info(f"processing event {event.index} kind={event.kind}")
            started = time.perf_counter()
            try:
                results[pos] = await analyze_event_to_cache(
                    prepared.event_for_llm,
                    run_dir=run_dir,
                    vision=prepared.vision,
                    log_info=log_info,
                )
            except Exception as exc:
                # Belt-and-suspenders: keep sibling instruction jobs alive.
                log_info(
                    f"instruction LLM job failed event={event.index}: "
                    f"{type(exc).__name__}: {exc}"
                )
                results[pos] = None
            prepared.instruction_seconds = _round_seconds(
                time.perf_counter() - started
            )
            if on_instruction_done is not None:
                on_instruction_done()

    tasks = []
    for pos, prepared in enumerate(prepared_list):
        if prepared is None:
            continue
        tasks.append(_one(pos, prepared))
    if tasks:
        await asyncio.gather(*tasks)
    if cancelled:
        log_info("analyze_recording_session cancelled during instruction LLM phase")
    return results, cancelled


def _foregrounds_from_event_debug(
    event: RecordedEvent,
    run_dir: Path,
    *,
    include_before: bool = True,
) -> list[dict[str, Any]]:
    """Foreground samples for one event, loading signal sidecars when peeled."""
    debug = hydrate_window_snapshot_debug(
        run_dir,
        event.index,
        event.window_snapshot_debug,
    )
    return foreground_identities_from_debug(debug, include_before=include_before)


def _foregrounds_after_appeared(
    events: list[RecordedEvent],
    event_pos: int,
    *,
    run_dir: Path,
) -> list[dict[str, Any]]:
    """Foregrounds that can justify an appeared window on this step.

    Includes this step's after-foreground, because the new window often becomes
    foreground before the next step, and every later step's foreground.
    On disk those samples are sidecar paths, not inline dicts.
    """
    if event_pos < 0 or event_pos >= len(events):
        return []
    found = _foregrounds_from_event_debug(
        events[event_pos],
        run_dir,
        include_before=False,
    )
    for later in events[event_pos + 1 :]:
        found.extend(_foregrounds_from_event_debug(later, run_dir))
    return found


def _next_step_windows_before(
    events: list[RecordedEvent],
    event_pos: int,
) -> list[Any] | None:
    """``windows_before`` of the following step, or None on the last step."""
    next_pos = event_pos + 1
    if next_pos < 0 or next_pos >= len(events):
        return None
    debug = events[next_pos].window_snapshot_debug
    if not isinstance(debug, dict):
        return None
    raw = debug.get("windows_before")
    if not isinstance(raw, list):
        return None
    return raw


def _preserved_window_verify_disabled(
    analysis_path: Path,
    predicate: dict[str, Any],
) -> list[str]:
    """Keep unchecked conditions across re-analysis when they still apply."""
    try:
        existing = read_json(analysis_path, None)
    except (OSError, ValueError):
        return []
    if not isinstance(existing, dict):
        return []
    return normalize_window_verify_disabled(
        predicate,
        existing.get("window_verify_disabled"),
        strict=False,
    )


def _write_event_analysis(
    analysis_path: Path,
    *,
    event: RecordedEvent,
    result: dict[str, Any],
    instruction: str,
    vision: dict[str, Any],
    expected_outcome: str | None,
    use_expected_outcome: bool,
    elapsed_since_previous: float | None,
    text_resolution: dict[str, Any] | None,
    later_foregrounds: list[dict[str, Any]] | None = None,
    next_windows_before: list[Any] | None = None,
    time_profile: list[dict[str, Any]] | None = None,
    run_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Write ``analysis/event_NNN.json``; return assemble timing profile entries."""
    from src.recorder.compile_tool_calls import compile_tool_calls
    from src.recorder.uia_replay_repair import (
        apply_in_hub_twin_to_analysis,
        build_yolo_ocr_fallback_from_vision,
        yolo_ocr_fallback_payload,
    )

    assemble_started = time.perf_counter()
    resolved_run_dir = Path(run_dir) if run_dir is not None else analysis_path.parent.parent
    # Pass run_dir so landmark_geometry can fall back to yolo_ocr/ when the
    # in-memory vision payload is candidate-thin (analysis only keeps text).
    compile_started = time.perf_counter()
    tool_calls = compile_tool_calls(
        event,
        instruction,
        vision=vision,
        run_dir=resolved_run_dir,
    )
    compile_seconds = _round_seconds(time.perf_counter() - compile_started)
    # Signal samples are often peeled to sidecar paths on disk. Hydrate before
    # building window_verify, and fall back to this step's after-foreground when
    # the caller omitted later_foregrounds (otherwise every appeared entry drops).
    hydrated_debug = hydrate_window_snapshot_debug(
        resolved_run_dir,
        event.index,
        event.window_snapshot_debug,
    )
    verify_debug = (
        hydrated_debug
        if isinstance(hydrated_debug, dict)
        else event.window_snapshot_debug
    )
    appear_foregrounds = list(later_foregrounds or [])
    if not appear_foregrounds and isinstance(verify_debug, dict):
        appear_foregrounds = foreground_identities_from_debug(
            verify_debug,
            include_before=False,
        )
    # Keep foreground until after appear filtering. Omitting it first lets
    # limit_appeared_to_later_foreground wipe the only assertion when the new
    # window is dropped as never-foreground noise.
    window_verify = window_verify_from_debug(
        verify_debug,
        typed_text=event.text if event.kind == "text_input" else None,
        omit_structural_foreground=False,
    )
    window_verify = limit_appeared_to_later_foreground(
        window_verify,
        appear_foregrounds,
    )
    window_verify = limit_disappeared_absent_from_next_before(
        window_verify,
        next_windows_before,
    )
    window_verify = omit_foreground_when_structural(window_verify)
    combo_pick = combo_pick_marker(event)
    if combo_pick is not None:
        window_verify = {
            **{
                k: v
                for k, v in (window_verify or {}).items()
                if k not in ("focused", "combo_value")
            },
            **combo_pick_window_verify(combo_pick),
        }
    disabled = _preserved_window_verify_disabled(analysis_path, window_verify)
    fallback_started = time.perf_counter()
    fallback = build_yolo_ocr_fallback_from_vision(
        event,
        vision,
        run_dir=run_dir or analysis_path.parent.parent,
    )
    if fallback is None:
        try:
            existing = read_json(analysis_path, None)
        except (OSError, ValueError):
            existing = None
        if isinstance(existing, dict):
            fallback = yolo_ocr_fallback_payload(existing.get("yolo_ocr_fallback"))
    in_hub_meta: dict[str, Any] = {}
    apply_in_hub_twin_to_analysis(
        in_hub_meta,
        event,
        vision,
        run_dir=run_dir or analysis_path.parent.parent,
    )
    fallback_seconds = _round_seconds(time.perf_counter() - fallback_started)
    profile = list(time_profile or [])
    assemble_seconds = _round_seconds(time.perf_counter() - assemble_started)
    profile.append(
        {
            "kind": "assemble",
            "label": "Write analysis JSON",
            "duration_seconds": assemble_seconds,
            "assemble_compile_seconds": compile_seconds,
            "assemble_fallback_seconds": fallback_seconds,
        }
    )
    write_json(
        analysis_path,
        {
            "event_index": event.index,
            "instruction": instruction,
            **(
                {"use_char_target": result["use_char_target"]}
                if "use_char_target" in result
                else {}
            ),
            **(
                {"expected_outcome": expected_outcome}
                if expected_outcome is not None
                else {}
            ),
            "use_expected_outcome": use_expected_outcome,
            "skip_on_fail": False,
            "continue_only_on_fail": False,
            **(
                {"elapsed_since_previous_seconds": elapsed_since_previous}
                if elapsed_since_previous is not None
                else {}
            ),
            "vision": {
                "used_vision": vision.get("used_vision"),
                "candidate_text": vision.get("candidate_text"),
            },
            **(
                {"text_resolution": text_resolution}
                if text_resolution is not None
                else {}
            ),
            **(
                {"window_change": event.window_change}
                if event.window_change is not None
                else {}
            ),
            # Intentionally omit window_snapshot_debug (esp. fat signals_*);
            # event JSON + signals/ sidecars own that data for HTML/debug.
            "window_verify": window_verify,
            **(
                {"window_verify_disabled": disabled}
                if disabled
                else {}
            ),
            **({"tool_calls": tool_calls} if tool_calls is not None else {}),
            **(
                {"yolo_ocr_fallback": fallback}
                if fallback is not None
                else {}
            ),
            **(in_hub_meta if fallback is not None else {}),
            **(
                {"time_profile": profile}
                if profile
                else {}
            ),
        },
    )
    return profile


def _count_pointer_yolo_ocr_failures(
    run_dir: Path,
    events: list[RecordedEvent],
) -> int:
    """Pointer steps that still show 「YOLO/OCR 未偵測到目標」 in the recording HTML."""
    return sum(
        1
        for event in events
        if recording_pointer_yolo_ocr_failed(run_dir, event.index, event.kind)
    )


def _persist_retried_pointer_instruction(
    run_dir: Path,
    event: RecordedEvent,
    vision: dict[str, Any],
    log_info: Callable[[str], None],
) -> bool:
    """Rebuild a pointer instruction from a fresh YOLO/OCR pass.

    Returns True when the stored instruction text changed. Steps with no click
    point keep their instruction so the user can pick a target. Steps with no
    analysis file keep the new detections only.
    """
    from src.recorder.analyze import rebuild_pointer_instruction, use_char_target_enabled
    from src.recorder.compile_tool_calls import set_analysis_tool_calls

    yolo_error = vision.get("yolo_error")
    if yolo_error:
        log_info(f"retry yolo/ocr event {event.index} still failed: {yolo_error}")
        return False

    destination = vision.get("destination") if isinstance(vision.get("destination"), dict) else {}
    start_candidates = vision.get("candidates") if isinstance(vision.get("candidates"), list) else []
    end_candidates = (
        destination.get("candidates") if isinstance(destination.get("candidates"), list) else []
    )
    if not start_candidates and (event.kind != "drag" or not end_candidates):
        log_info(f"retry yolo/ocr event {event.index} still has no targets")
        return False
    if event.cursor_xy is None:
        log_info(
            f"retry yolo/ocr event {event.index} detected targets; click point still missing"
        )
        return False

    analysis_path = run_dir / "analysis" / f"event_{event.index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        log_info(
            f"retry yolo/ocr event {event.index}: detections saved; no analysis file to update"
        )
        return False

    use_char_target = use_char_target_enabled(analysis)
    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        destination,
        include_nearby=True,
        use_char_target=use_char_target,
    )
    if not rebuilt:
        log_info(
            f"retry yolo/ocr event {event.index}: detections saved but instruction was not rebuilt"
        )
        return False

    previous = analysis.get("instruction")
    analysis["instruction"] = rebuilt
    analysis["vision"] = {
        "used_vision": vision.get("used_vision"),
        "candidate_text": vision.get("candidate_text"),
    }
    analysis.pop("landmarks", None)
    if primary_candidate_char_target(vision) is not None:
        analysis["use_char_target"] = use_char_target
    else:
        analysis.pop("use_char_target", None)
    set_analysis_tool_calls(
        analysis,
        event,
        run_dir=run_dir,
        vision=vision,
    )
    from src.recorder.uia_replay_repair import (
        apply_in_hub_twin_to_analysis,
        build_yolo_ocr_fallback_from_vision,
        yolo_ocr_fallback_payload,
    )

    # Keep an existing OCR twin unless this vision pass rebuilt a new one.
    preserved = yolo_ocr_fallback_payload(analysis.get("yolo_ocr_fallback"))
    twin = build_yolo_ocr_fallback_from_vision(event, vision, run_dir=run_dir)
    if twin is not None:
        analysis["yolo_ocr_fallback"] = twin
        apply_in_hub_twin_to_analysis(analysis, event, vision, run_dir=run_dir)
    elif preserved is not None:
        analysis["yolo_ocr_fallback"] = preserved
    write_json(analysis_path, analysis)
    log_info(f"retry yolo/ocr event {event.index} rebuilt: {rebuilt}")
    return previous != rebuilt


async def _retry_failed_pointer_yolo_ocr(
    events: list[RecordedEvent],
    *,
    run_dir: Path,
    log_info: Callable[[str], None],
    should_cancel: Callable[[], bool] | None,
    on_reserve: Callable[[int], None] | None = None,
    on_retry_start: Callable[[int], None] | None = None,
    on_done: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Re-run YOLO/OCR once for pointer steps whose persisted detection failed.

    Retries are sequential. The usual cause is a Triton timeout while several
    vision jobs were in flight; a second pass after analysis is less likely to
    time out. Returns counts for the finish dialog.
    """
    targets = [
        event
        for event in events
        if recording_pointer_yolo_ocr_failed(
            run_dir,
            event.index,
            event.kind,
            require_payload=True,
        )
    ]
    stats: dict[str, Any] = {
        "retried": 0,
        "recovered": 0,
        "failed": 0,
        "cancelled": False,
        "instructions_changed": False,
    }
    if targets:
        if on_reserve is not None:
            on_reserve(len(targets))
        log_info(f"retry yolo/ocr start events={len(targets)}")
        for event in targets:
            if should_cancel is not None and should_cancel():
                stats["cancelled"] = True
                log_info("retry yolo/ocr cancelled by user")
                break
            stats["retried"] += 1
            if on_retry_start is not None:
                on_retry_start(event.index)
            log_info(f"retry yolo/ocr event {event.index} kind={event.kind}")
            try:
                vision = await asyncio.to_thread(
                    run_pointer_event_yolo_ocr,
                    event,
                    run_dir=run_dir,
                    persist_debug=True,
                )
            except Exception as exc:
                log_info(
                    f"retry yolo/ocr event {event.index} error: "
                    f"{type(exc).__name__}: {exc}"
                )
            else:
                if _persist_retried_pointer_instruction(run_dir, event, vision, log_info):
                    stats["instructions_changed"] = True
            if on_done is not None:
                on_done()
        attempted = targets[: int(stats["retried"])]
        stats["recovered"] = sum(
            1
            for event in attempted
            if not recording_pointer_yolo_ocr_failed(run_dir, event.index, event.kind)
        )
        log_info(
            "retry yolo/ocr done "
            f"retried={stats['retried']} recovered={stats['recovered']}"
        )
    stats["failed"] = _count_pointer_yolo_ocr_failures(run_dir, events)
    return stats


async def analyze_recording_session(
    run_dir: Path,
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Analyze all events in a recording session and write hub-script instructions."""
    run_dir = Path(run_dir)
    log_path = run_dir / "import.log"
    manifest_raw = read_json(run_dir / "session.json", {})
    run_id = run_dir.name
    if isinstance(manifest_raw, dict) and isinstance(manifest_raw.get("run_id"), str):
        run_id = manifest_raw["run_id"]

    log_lock = threading.Lock()

    def log_info(text: str) -> None:
        with log_lock:
            append_text(log_path, f"{text}\n")

    _bind_run_state_for_analysis(run_dir, run_id)
    phase_timer = _AnalysisPhaseTimer()
    try:
        settings = load_settings()
        vision_workers = _vision_max_workers()
        llm_workers = _llm_max_workers()
        log_info(
            "analyze_recording_session llm "
            f"backend={settings.llm_backend} model={settings.brain_lm} host={settings.ollama_host}"
        )
        log_info(
            f"analyze_recording_session vision_workers={vision_workers} "
            f"llm_workers={llm_workers}"
        )
        if on_progress is not None:
            on_progress(0, 1, _analysis_phase_detail("coalesce"))
        with phase_timer.phase("coalesce"):
            events = collapse_date_picker_picks(collapse_combo_dropdown_picks(
                coalesce_consecutive_scrolls(
                    coalesce_consecutive_same_location_clicks(
                        retarget_ime_candidate_end_screenshots(
                            coalesce_consecutive_text_inputs(
                                coalesce_text_inputs_bridged_by_edit_keys(
                                    reclassify_flyout_pick_drags_as_clicks(
                                        coalesce_middle_click_autoscroll(
                                            promote_scrollbar_holds_to_drags(
                                                reclassify_negligible_drags_as_clicks(
                                                    _load_events(run_dir)
                                                ),
                                                run_dir,
                                            ),
                                            run_dir,
                                        )
                                    )
                                )
                            )
                        )
                    )
                ),
                run_dir,
            ), run_dir)
            events, _trailing_restore_end_utc = _drop_trailing_agent_restore(
                events,
                run_dir=run_dir,
                log_info=log_info,
            )
            _persist_coalesced_events(run_dir, events, log_info=log_info)
            final_after_screenshot = _resolve_final_after_screenshot(run_dir)
            if final_after_screenshot is not None:
                log_info(f"final after screenshot ready path={final_after_screenshot}")
            log_info(
                f"analyze_recording_session start events={len(events)} run_id={run_id}"
            )

        cached = 0
        skipped = 0
        cancelled = False
        processed = 0
        errors: list[dict[str, Any]] = []
        instructions: list[str] = []
        expected_outcomes: list[str | None] = []
        progress = _AnalysisProgress(
            len(events),
            on_progress,
            detail=_analysis_phase_detail("vision"),
        )

        with phase_timer.phase("vision") as vision_phase:
            prepared_list, vision_cancelled = await _prepare_all_event_visions(
                events,
                run_dir=run_dir,
                log_info=log_info,
                should_cancel=should_cancel,
                max_workers=vision_workers,
                on_vision_start=lambda idx: progress.set_detail(
                    _analysis_phase_detail("vision", idx)
                ),
                on_vision_done=progress.bump,
            )
            vision_cpu = sum(
                float(prepared.vision_seconds)
                for prepared in prepared_list
                if prepared is not None and prepared.vision_seconds is not None
            )
            vision_phase["event_cpu_seconds"] = _round_seconds(vision_cpu)
            vision_phase["cache_hits"] = sum(
                1
                for prepared in prepared_list
                if prepared is not None and prepared.vision_cache_hit
            )
        if vision_cancelled:
            cancelled = True

        progress.set_detail(_analysis_phase_detail("text_choice"))
        with phase_timer.phase("text_choice") as text_phase:
            text_choice_cancelled = await _refine_all_text_resolutions(
                prepared_list,
                run_dir=run_dir,
                log_info=log_info,
                should_cancel=should_cancel,
                max_workers=llm_workers,
                on_text_choice_start=lambda idx: progress.set_detail(
                    _analysis_phase_detail("text_choice", idx)
                ),
            )
            text_cpu = sum(
                float(prepared.text_choice_seconds)
                for prepared in prepared_list
                if prepared is not None and prepared.text_choice_seconds is not None
            )
            text_phase["event_cpu_seconds"] = _round_seconds(text_cpu)
        if text_choice_cancelled:
            cancelled = True

        events, prepared_list = _fold_chinese_ime_after_text_resolve(
            events,
            prepared_list,
            log_info=log_info,
        )
        _persist_coalesced_events(run_dir, events, log_info=log_info)

        progress.set_detail(_analysis_phase_detail("instruction"))
        with phase_timer.phase("instruction") as instruction_phase:
            instruction_results, llm_cancelled = await _analyze_all_event_instructions(
                prepared_list,
                run_dir=run_dir,
                log_info=log_info,
                should_cancel=should_cancel,
                max_workers=llm_workers,
                on_instruction_start=lambda idx: progress.set_detail(
                    _analysis_phase_detail("instruction", idx)
                ),
                on_instruction_done=progress.bump,
            )
            instruction_cpu = sum(
                float(prepared.instruction_seconds)
                for prepared in prepared_list
                if prepared is not None and prepared.instruction_seconds is not None
            )
            instruction_phase["event_cpu_seconds"] = _round_seconds(instruction_cpu)
        if llm_cancelled:
            cancelled = True

        # Ordered assemble: report lists, per-event analysis JSON.
        previous_instruction_event: RecordedEvent | None = None
        progress.set_detail(_analysis_phase_detail("assemble"))
        with phase_timer.phase("assemble"):
            for event_pos, event in enumerate(events):
                if should_cancel is not None and should_cancel():
                    cancelled = True
                    log_info("analyze_recording_session cancelled by user")
                    break

                progress.set_detail(_analysis_phase_detail("assemble", event.index))
                prepared = prepared_list[event_pos]
                if prepared is None:
                    cancelled = True
                    log_info(
                        f"skipping event {event.index}: vision not prepared (cancelled)"
                    )
                    break

                result = instruction_results[event_pos]
                if result is _UNSET:
                    cancelled = True
                    log_info(
                        f"skipping event {event.index}: "
                        "instruction LLM not started (cancelled)"
                    )
                    break

                vision = prepared.vision
                text_resolution = prepared.text_resolution
                analysis_path = run_dir / "analysis" / f"event_{event.index:03d}.json"
                analysis_path.parent.mkdir(parents=True, exist_ok=True)

                if result is None:
                    skipped += 1
                    processed += 1
                    errors.append(
                        {"event_index": event.index, "error": "llm_analysis_failed"}
                    )
                    continue

                instruction = result["instruction"]
                cached += 1
                processed += 1
                elapsed_since_previous: float | None = None
                if previous_instruction_event is not None:
                    elapsed_since_previous = _elapsed_seconds(
                        previous_instruction_event.timestamp_utc,
                        event.timestamp_utc,
                    )

                instructions.append(instruction)
                expected_outcomes.append(None)
                previous_instruction_event = event
                event_time_profile = _build_event_analysis_time_profile(prepared)
                prepared.time_profile = _write_event_analysis(
                    analysis_path,
                    event=event,
                    result=result,
                    instruction=instruction,
                    vision=vision,
                    expected_outcome=None,
                    use_expected_outcome=False,
                    elapsed_since_previous=elapsed_since_previous,
                    text_resolution=text_resolution,
                    later_foregrounds=_foregrounds_after_appeared(
                        events, event_pos, run_dir=run_dir
                    ),
                    next_windows_before=_next_step_windows_before(events, event_pos),
                    time_profile=event_time_profile,
                    run_dir=run_dir,
                )
                assemble_entry = next(
                    (
                        entry
                        for entry in prepared.time_profile
                        if isinstance(entry, dict) and entry.get("kind") == "assemble"
                    ),
                    None,
                )
                assemble_s = (
                    float(assemble_entry["duration_seconds"])
                    if isinstance(assemble_entry, dict)
                    and isinstance(assemble_entry.get("duration_seconds"), (int, float))
                    else None
                )
                if assemble_s is not None and assemble_s >= 2.0:
                    compile_s = assemble_entry.get("assemble_compile_seconds")
                    fallback_s = assemble_entry.get("assemble_fallback_seconds")
                    log_info(
                        f"assemble event={event.index} {assemble_s:.3f}s "
                        f"compile={compile_s} fallback={fallback_s}"
                    )
                log_info(f"cached event {event.index}: {instruction}")

        yolo_stats: dict[str, Any] | None = None
        if not cancelled:
            progress.set_detail(_analysis_phase_detail("yolo_ocr_retry"))
            with phase_timer.phase("yolo_ocr_retry"):
                yolo_stats = await _retry_failed_pointer_yolo_ocr(
                    events,
                    run_dir=run_dir,
                    log_info=log_info,
                    should_cancel=should_cancel,
                    on_reserve=progress.reserve,
                    on_retry_start=lambda idx: progress.set_detail(
                        _analysis_phase_detail("yolo_ocr_retry", idx)
                    ),
                    on_done=progress.bump,
                )
            if yolo_stats["cancelled"]:
                cancelled = True
            elif yolo_stats["instructions_changed"]:
                from src.common.script_helper import collect_recording_instructions

                instructions, expected_outcomes = collect_recording_instructions(run_dir)

        if not cancelled:
            progress.complete()

        report = {
            "run_id": run_id,
            "recorded": len(events),
            "processed": processed,
            "cached": cached,
            "skipped": skipped,
            "cancelled": cancelled,
            "errors": errors,
            "instructions": instructions,
            "expected_outcomes": expected_outcomes,
        }
        if yolo_stats is not None and not yolo_stats["cancelled"]:
            report["yolo_ocr_failed"] = int(yolo_stats["failed"])
            report["yolo_ocr_retried"] = int(yolo_stats["retried"])
            report["yolo_ocr_recovered"] = int(yolo_stats["recovered"])
        try:
            from src.recorder.compile_tool_calls import ensure_recording_tool_cache

            progress.set_detail(_analysis_phase_detail("tool_cache_rebuild"))
            with phase_timer.phase("tool_cache_rebuild"):
                # Recompile so UIA steps pick up landmark_geometry from
                # yolo_ocr/ sidecars (copy-only rebuild would keep thin args).
                ensure_recording_tool_cache(run_dir)
        except Exception as exc:
            log_info(f"analyze_recording_session tool cache rebuild failed: {exc}")

        analysis_timing = phase_timer.finish()
        report["analysis_timing"] = analysis_timing
        write_json(run_dir / "report.json", report)
        # HTML is written after report.json so the profile tab can read
        # analysis_timing. HTML generation itself is not a profiled phase.
        try:
            from src.common.session_html import write_recording_html_from_run

            progress.set_detail(_analysis_phase_detail("html_write"))
            write_recording_html_from_run(run_dir)
        except Exception as exc:
            log_info(f"analyze_recording_session html write failed: {exc}")
        failed_note = ""
        if "yolo_ocr_failed" in report:
            failed_note = (
                f" yolo_ocr_failed={report['yolo_ocr_failed']}"
                f" retried={report.get('yolo_ocr_retried', 0)}"
                f" recovered={report.get('yolo_ocr_recovered', 0)}"
            )
        timing_note = ""
        summary = analysis_timing.get("summary")
        if isinstance(summary, dict):
            total = summary.get("total_seconds")
            if isinstance(total, (int, float)):
                timing_note = f" analysis_s={float(total):.3f}"
        log_info(
            f"analyze_recording_session done recorded={len(events)} "
            f"cached={cached} skipped={skipped}{failed_note}{timing_note}"
        )
        return report
    finally:
        reset_run_state_manager()
