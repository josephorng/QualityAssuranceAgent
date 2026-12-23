"""Delete recording events and hand their verification off to neighbors."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from src.common.io_utils import read_json, write_json
from src.recorder.window_snapshot import (
    foreground_identities_from_debug,
    limit_appeared_to_later_foreground,
    limit_disappeared_absent_from_next_before,
    normalize_window_verify_disabled,
    omit_foreground_when_structural,
    window_verify_from_debug,
    window_verify_has_assertions,
)
from src.common.run_control import mark_recording_replay_dirty
from src.common.script_helper import (
    invalidate_recording_replay_cache,
)
from src.common.session_html import (
    recording_event_json_paths,
    write_recording_html_from_run,
)
from src.recorder.analyze import (
    use_expected_outcome_enabled,
)
from src.recorder.models import (
    RecordedEvent,
    event_json_path,
    hydrate_window_snapshot_debug,
    screenshot_path_for_event,
    screenshot_path_for_event_end,
)
from src.common.runs_report_server._shared import (
    _rebuild_report_instructions,
)
from src.common.runs_report_server.run_folders import (
    resolve_deletable_run_folder,
)


def _unlink_if_under_run(run_dir: Path, path: Path) -> None:
    try:
        resolved = path.resolve()
        resolved.relative_to(run_dir.resolve())
    except (OSError, ValueError):
        return
    if resolved.is_file():
        try:
            resolved.unlink()
        except OSError:
            pass


def _resolve_event_media_path(run_dir: Path, raw: Any) -> Path | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    candidate = Path(raw.strip())
    if not candidate.is_absolute():
        candidate = run_dir / candidate
    return candidate


def _collect_protected_media(run_dir: Path, events: list[Any]) -> set[Path]:
    """Return resolved screenshot paths still referenced by surviving events."""
    protected: set[Path] = set()
    for ev in events:
        if isinstance(ev, dict):
            raw_paths = (ev.get("screenshot_path"), ev.get("end_screenshot_path"))
        else:
            raw_paths = (getattr(ev, "screenshot_path", None), getattr(ev, "end_screenshot_path", None))
        for raw in raw_paths:
            media = _resolve_event_media_path(run_dir, raw)
            if media is not None:
                try:
                    protected.add(media.resolve())
                except OSError:
                    protected.add(media)
    return protected


def _delete_recording_event_files(
    run_dir: Path,
    event_index: int,
    event: dict[str, Any],
    *,
    protected_media: set[Path] | None = None,
) -> None:
    def _is_protected(path: Path) -> bool:
        if not protected_media:
            return False
        try:
            return path.resolve() in protected_media
        except OSError:
            return path in protected_media

    for key in ("screenshot_path", "end_screenshot_path"):
        media = _resolve_event_media_path(run_dir, event.get(key))
        if media is not None and not _is_protected(media):
            _unlink_if_under_run(run_dir, media)

    for path in (
        event_json_path(run_dir, event_index),
        run_dir / "analysis" / f"event_{event_index:03d}.json",
        screenshot_path_for_event(run_dir, event_index),
        screenshot_path_for_event_end(run_dir, event_index),
    ):
        if not _is_protected(path):
            _unlink_if_under_run(run_dir, path)

    yolo_dir = run_dir / "yolo_ocr"
    if yolo_dir.is_dir():
        prefix = f"event_{event_index:03d}"
        for path in yolo_dir.glob(f"{prefix}*"):
            if path.is_file():
                _unlink_if_under_run(run_dir, path)


def _remaining_recording_event_paths(run_dir: Path) -> list[Path]:
    events_dir = run_dir / "events"
    if not events_dir.is_dir():
        return []
    paths = [path for path in events_dir.glob("event_*.json") if path.is_file()]
    paths.sort(key=lambda path: path.name)
    return paths


def _rewrite_session_event_list(
    run_dir: Path,
    event_paths: list[Path] | None = None,
) -> int:
    if event_paths is None:
        event_paths = recording_event_json_paths(run_dir)
    remaining = len(event_paths)
    session_path = run_dir / "session.json"
    session = read_json(session_path, {})
    if not isinstance(session, dict):
        session = {}
    session["event_count"] = remaining
    session["events"] = [
        path.relative_to(run_dir).as_posix() for path in event_paths
    ]
    write_json(session_path, session)
    return remaining


def _session_ordered_event_indices(run_dir: Path) -> list[int]:
    """Return event indexes in ``session.json`` / filename order."""
    ordered: list[int] = []
    for path in recording_event_json_paths(run_dir):
        raw = read_json(path, None)
        if not isinstance(raw, dict):
            continue
        index = raw.get("index")
        if isinstance(index, int) and not isinstance(index, bool) and index >= 1:
            ordered.append(index)
    return ordered


def _event_window_snapshot_debug(
    run_dir: Path,
    event_index: int,
) -> dict[str, Any] | None:
    """Hydrated ``window_snapshot_debug`` for one on-disk event, or None."""
    raw = read_json(event_json_path(run_dir, event_index), None)
    if not isinstance(raw, dict):
        return None
    debug = raw.get("window_snapshot_debug")
    if not isinstance(debug, dict):
        return None
    hydrated = hydrate_window_snapshot_debug(run_dir, event_index, debug)
    return hydrated if isinstance(hydrated, dict) else debug


def _handoff_foregrounds(
    run_dir: Path,
    *,
    donor_debug: dict[str, Any],
    ordered: list[int],
    donor_index: int,
    delete_set: set[int],
) -> list[dict[str, Any]]:
    """Donor after-foreground plus later surviving steps' foreground samples."""
    found = foreground_identities_from_debug(donor_debug, include_before=False)
    try:
        donor_pos = ordered.index(donor_index)
    except ValueError:
        return found
    for later_index in ordered[donor_pos + 1 :]:
        if later_index in delete_set:
            continue
        later_debug = _event_window_snapshot_debug(run_dir, later_index)
        if later_debug is None:
            continue
        found.extend(foreground_identities_from_debug(later_debug))
    return found


def _recompute_window_verify_for_handoff(
    run_dir: Path,
    *,
    recipient_index: int,
    donor_index: int,
    ordered: list[int],
    delete_set: set[int],
    next_survivor_index: int | None,
) -> dict[str, Any] | None:
    """Build verify for recipient-before → donor-after. None when snapshots missing."""
    recipient_event = read_json(event_json_path(run_dir, recipient_index), None)
    recipient_debug = _event_window_snapshot_debug(run_dir, recipient_index)
    donor_debug = _event_window_snapshot_debug(run_dir, donor_index)
    if not isinstance(recipient_debug, dict) or not isinstance(donor_debug, dict):
        return None
    before = recipient_debug.get("windows_before")
    after = donor_debug.get("windows_after")
    if not isinstance(before, list) or not isinstance(after, list):
        return None

    signal_kind = (
        str(recipient_debug.get("signal_kind") or "").strip()
        or str(donor_debug.get("signal_kind") or "").strip()
        or None
    )
    synthetic: dict[str, Any] = {
        "windows_before": before,
        "windows_after": after,
        "signal_kind": signal_kind,
    }
    signals_before = recipient_debug.get("signals_before")
    if isinstance(signals_before, dict):
        synthetic["signals_before"] = signals_before
    signals_after = donor_debug.get("signals_after")
    if isinstance(signals_after, dict):
        synthetic["signals_after"] = signals_after

    typed_text = None
    if isinstance(recipient_event, dict) and recipient_event.get("kind") == "text_input":
        text = recipient_event.get("text")
        typed_text = text if isinstance(text, str) else None

    predicate = window_verify_from_debug(
        synthetic,
        typed_text=typed_text,
        omit_structural_foreground=False,
    )
    predicate = limit_appeared_to_later_foreground(
        predicate,
        _handoff_foregrounds(
            run_dir,
            donor_debug=donor_debug,
            ordered=ordered,
            donor_index=donor_index,
            delete_set=delete_set,
        ),
    )
    next_windows_before = None
    if next_survivor_index is not None:
        next_debug = _event_window_snapshot_debug(run_dir, next_survivor_index)
        if isinstance(next_debug, dict):
            raw_next = next_debug.get("windows_before")
            if isinstance(raw_next, list):
                next_windows_before = raw_next
    predicate = limit_disappeared_absent_from_next_before(
        predicate,
        next_windows_before,
    )
    return omit_foreground_when_structural(predicate)


_NON_HANDOFF_VERIFY_KEYS = (
    "scroll",
    "scroll_source",
    "scroll_host",
    "combo_value",
    "focused",
    "ready",
    "clipboard",
)


def _preserve_recipient_action_verify(
    predicate: dict[str, Any],
    recipient_verify: Any,
) -> dict[str, Any]:
    """Never inherit action-specific verify from a deleted step; keep recipient's own."""
    out = {k: v for k, v in predicate.items() if k not in _NON_HANDOFF_VERIFY_KEYS}
    if isinstance(recipient_verify, dict):
        for key in _NON_HANDOFF_VERIFY_KEYS:
            if key in recipient_verify:
                out[key] = copy.deepcopy(recipient_verify[key])
    return out


def _fallback_window_verify_for_handoff(
    recipient: dict[str, Any],
    donor: dict[str, Any],
) -> dict[str, Any]:
    """When snapshots are missing: keep recipient if donor verify is empty."""
    donor_verify = donor.get("window_verify")
    if isinstance(donor_verify, dict):
        donor_handoff = {
            k: v for k, v in donor_verify.items() if k not in _NON_HANDOFF_VERIFY_KEYS
        }
        if window_verify_has_assertions(donor_handoff):
            return copy.deepcopy(donor_handoff)
    recipient_verify = recipient.get("window_verify")
    if isinstance(recipient_verify, dict):
        return copy.deepcopy(recipient_verify)
    return {}


def _copy_verification_between_analyses(
    run_dir: Path,
    *,
    donor_index: int,
    recipient_index: int,
    ordered: list[int] | None = None,
    delete_set: set[int] | None = None,
    next_survivor_index: int | None = None,
) -> None:
    """Hand off verification so the survivor ends at the deleted step's after frame.

    Prefers recomputing ``window_verify`` from the recipient's before snapshot and
    the donor's after snapshot. When those lists are missing, falls back to the
    donor analysis blob, but keeps the recipient verify when the donor is empty
    so deleting no-op middle steps cannot wipe an earlier ``appeared``.
    """
    if donor_index == recipient_index:
        return
    donor_path = run_dir / "analysis" / f"event_{donor_index:03d}.json"
    recipient_path = run_dir / "analysis" / f"event_{recipient_index:03d}.json"
    donor = read_json(donor_path, None)
    recipient = read_json(recipient_path, None)
    if not isinstance(donor, dict) or not isinstance(recipient, dict):
        return

    if "expected_outcome" in donor:
        recipient["expected_outcome"] = donor["expected_outcome"]
    else:
        recipient.pop("expected_outcome", None)

    if "use_expected_outcome" in donor:
        recipient["use_expected_outcome"] = bool(donor.get("use_expected_outcome"))
    else:
        recipient["use_expected_outcome"] = use_expected_outcome_enabled(donor)

    recipient["skip_on_fail"] = bool(donor.get("skip_on_fail"))
    recipient["continue_only_on_fail"] = bool(donor.get("continue_only_on_fail"))
    if recipient["continue_only_on_fail"]:
        recipient["skip_on_fail"] = False

    original_recipient_verify = recipient.get("window_verify")
    session_order = ordered if ordered is not None else _session_ordered_event_indices(run_dir)
    deleted = delete_set if delete_set is not None else {donor_index}
    recomputed = _recompute_window_verify_for_handoff(
        run_dir,
        recipient_index=recipient_index,
        donor_index=donor_index,
        ordered=session_order,
        delete_set=deleted,
        next_survivor_index=next_survivor_index,
    )
    if recomputed is not None:
        handed_off = recomputed
    else:
        handed_off = _fallback_window_verify_for_handoff(recipient, donor)
    recipient["window_verify"] = _preserve_recipient_action_verify(
        handed_off, original_recipient_verify
    )

    disabled_source = donor.get("window_verify_disabled")
    if not isinstance(disabled_source, list):
        disabled_source = recipient.get("window_verify_disabled")
    normalized = normalize_window_verify_disabled(
        recipient.get("window_verify"),
        disabled_source if isinstance(disabled_source, list) else [],
        strict=False,
    )
    if normalized:
        recipient["window_verify_disabled"] = normalized
    else:
        recipient.pop("window_verify_disabled", None)

    recipient.pop("settle_after_seconds", None)

    write_json(recipient_path, recipient)


def _handoff_verification_before_delete(
    run_dir: Path,
    delete_indices: list[int],
) -> None:
    """Move each deleted run's last-step verification onto the previous survivor.

    Consecutive deletes in session order hand off once from the last deleted
    event in that run (the after state the previous survivor now reaches).
    Deleting the first event(s) has no recipient and skips handoff.
    """
    delete_set = {index for index in delete_indices}
    if not delete_set:
        return
    ordered = _session_ordered_event_indices(run_dir)
    if not ordered:
        return

    index = 0
    while index < len(ordered):
        if ordered[index] not in delete_set:
            index += 1
            continue
        run_start = index
        while index < len(ordered) and ordered[index] in delete_set:
            index += 1
        if run_start == 0:
            continue
        donor_index = ordered[index - 1]
        recipient_index = ordered[run_start - 1]
        next_survivor = ordered[index] if index < len(ordered) else None
        _copy_verification_between_analyses(
            run_dir,
            donor_index=donor_index,
            recipient_index=recipient_index,
            ordered=ordered,
            delete_set=delete_set,
            next_survivor_index=next_survivor,
        )


def purge_recording_events_from_session(
    run_dir: Path,
    event_indices: list[int],
) -> int:
    """Delete one or more events' files and update ``session.json``.

    Does not rebuild ``report.json`` or HTML. Returns the remaining event count.
    Raises ``ValueError`` when indices are empty/invalid or any event is missing.
    """
    run_dir = Path(run_dir)
    if not event_indices:
        raise ValueError("event_indices is empty")

    unique: list[int] = []
    seen: set[int] = set()
    for raw in event_indices:
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
            raise ValueError("invalid event index")
        if raw in seen:
            continue
        seen.add(raw)
        unique.append(raw)

    pending: list[tuple[int, dict[str, Any]]] = []
    for event_index in unique:
        event_path = event_json_path(run_dir, event_index)
        event = read_json(event_path, None)
        if not isinstance(event, dict):
            raise ValueError(f"event not found: {event_index}")
        pending.append((event_index, event))

    survivors: list[dict[str, Any]] = []
    for path in _remaining_recording_event_paths(run_dir):
        raw_ev = read_json(path, None)
        if not isinstance(raw_ev, dict):
            continue
        try:
            idx = int(raw_ev.get("index", 0))
        except (TypeError, ValueError):
            continue
        if idx not in seen:
            survivors.append(raw_ev)
    protected_media = _collect_protected_media(run_dir, survivors)

    for event_index, event in pending:
        _delete_recording_event_files(
            run_dir,
            event_index,
            event,
            protected_media=protected_media,
        )
    return _rewrite_session_event_list(run_dir)


def purge_recording_event_from_session(run_dir: Path, event_index: int) -> int:
    """Delete one event's files and update ``session.json``.

    Does not rebuild ``report.json`` or HTML. Returns the remaining event count.
    Raises ``ValueError`` when the event is missing or the index is invalid.
    """
    return purge_recording_events_from_session(run_dir, [event_index])


def sync_recording_events(run_dir: Path, events: list[RecordedEvent]) -> dict[str, Any]:
    """Make on-disk events/session match ``events`` (survivors after coalesce).

    Writes each survivor event JSON, deletes absorbed event files, and rewrites
    ``session.json``. Returns ``{"kept": ..., "purged": [...], "remaining": ...}``.
    """
    run_dir = Path(run_dir)
    (run_dir / "events").mkdir(parents=True, exist_ok=True)

    keep_indices = {int(event.index) for event in events}
    protected_media = _collect_protected_media(run_dir, events)
    purged: list[int] = []
    events_dir = run_dir / "events"
    for path in list(events_dir.glob("event_*.json")):
        if not path.is_file():
            continue
        raw = read_json(path, None)
        if not isinstance(raw, dict):
            continue
        try:
            index = int(raw.get("index", 0))
        except (TypeError, ValueError):
            continue
        if index not in keep_indices:
            _delete_recording_event_files(
                run_dir,
                index,
                raw,
                protected_media=protected_media,
            )
            purged.append(index)

    for event in events:
        write_json(event_json_path(run_dir, event.index), event.to_dict())

    remaining = _rewrite_session_event_list(
        run_dir,
        [event_json_path(run_dir, event.index) for event in events],
    )
    purged.sort()
    return {"kept": len(events), "purged": purged, "remaining": remaining}


def _rebuild_recording_after_event_purge(run_dir: Path, remaining: int) -> None:
    from src.recorder.compile_tool_calls import rebuild_recording_instruction_tool_cache

    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)
    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    report["recorded"] = remaining
    if "processed" in report:
        report["processed"] = remaining
    if "cached" in report:
        analysis_dir = run_dir / "analysis"
        cached = (
            len(list(analysis_dir.glob("event_*.json")))
            if analysis_dir.is_dir()
            else 0
        )
        report["cached"] = cached
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)
    rebuild_recording_instruction_tool_cache(run_dir)
    write_recording_html_from_run(run_dir, update_index=True)


def delete_recording_events(
    runs_root: Path,
    run_id: str,
    event_indices: list[int],
) -> dict[str, Any]:
    """Delete one or more recorded events and rebuild report/HTML once.

    Before removing files, each deleted step's verification (expected outcome,
    window checks, settle) is copied onto the previous surviving step, because
    that survivor now ends at the deleted step's after frame. Consecutive
    deletes hand off from the last deleted step in the run.

    Returns ``{"event_indices": [...], "deleted": n, "remaining": ...}``.
    Raises ``ValueError`` for invalid input / missing events.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    unique: list[int] = []
    seen: set[int] = set()
    for raw in event_indices:
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
            raise ValueError("invalid event index")
        if raw in seen:
            continue
        seen.add(raw)
        unique.append(raw)
    _handoff_verification_before_delete(run_dir, unique)
    remaining = purge_recording_events_from_session(run_dir, unique)
    _rebuild_recording_after_event_purge(run_dir, remaining)
    return {
        "event_indices": unique,
        "deleted": len(unique),
        "remaining": remaining,
    }


def delete_recording_event(
    runs_root: Path,
    run_id: str,
    event_index: int,
) -> dict[str, Any]:
    """Delete one recorded event and rebuild report/HTML artifacts.

    Returns ``{"event_index": ..., "remaining": ...}``. Raises ``ValueError``
    for invalid input / missing events.
    """
    result = delete_recording_events(runs_root, run_id, [event_index])
    return {"event_index": event_index, "remaining": result["remaining"]}
