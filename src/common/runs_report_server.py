"""Localhost HTTP server for browsing/deleting run reports under ``runs_dir``.

Browsers cannot delete folders from a ``file://`` page, so the hub opens the
reports index via this loopback server and the page POSTs to ``/api/runs/<id>/delete``.
Bug reports POST to ``/api/runs/<id>/bug`` to zip a run folder onto a network share.
Recording landmark edits POST to ``/api/runs/<id>/events/<n>/landmarks``
(also accepts optional primary-target index swaps).
Recording typed-text edits POST to ``/api/runs/<id>/events/<n>/text``.
Recording expected-outcome edits POST to ``/api/runs/<id>/events/<n>/expected_outcome``.
Recording verify-condition toggles POST to ``/api/runs/<id>/events/<n>/verify_conditions``.
Recording bulk verification toggles POST to ``/api/runs/<id>/verifications``
with ``{"enabled": false}`` to uncheck every step, or ``true`` to check them.
Recording event deletes POST to ``/api/runs/<id>/events/<n>/delete``.
Recording bulk event deletes POST to ``/api/runs/<id>/events/delete`` with
``{"event_indices": [1, 2, ...]}``.
Recording event inserts POST to ``/api/runs/<id>/events/add``.
Recording instruction edits POST to ``/api/runs/<id>/events/<n>/instruction``.
Recording character-target edits POST to ``/api/runs/<id>/events/<n>/char_target``.
Recording step fail-policy edits POST to ``/api/runs/<id>/events/<n>/step_fail_policy``.
Recording YOLO/OCR retry POST to ``/api/runs/<id>/events/<n>/yolo_ocr``.
Recording click-target pick POST to ``/api/runs/<id>/events/<n>/pick_target``.
Recording folder rename POST to ``/api/runs/<id>/rename``.
Recording HTML rebuild POST to ``/api/runs/<id>/rebuild``.
"""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import tempfile
import threading
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from cua_mcp.char_target import parse_char_target_instruction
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
from src.common.nearby_side import (
    NearbyHint,
    apply_nearby_landmarks,
    extract_nearby_hints_from_instruction,
    normalize_nearby_hints,
)
from src.common.run_control import mark_recording_replay_dirty
from src.common.script_helper import (
    collect_recording_instructions,
    invalidate_recording_replay_cache,
)
from src.common.session_html import (
    recording_event_json_paths,
    refresh_session_html_if_stale,
    window_verify_check_rows,
    write_recording_html_from_run,
    write_runs_index_html,
)
from src.recorder.analyze import (
    instruction_for_key,
    instruction_for_scroll,
    instruction_for_text_input,
    rebuild_pointer_instruction,
    use_char_target_enabled,
    use_expected_outcome_enabled,
)
from src.recorder.models import (
    POINTER_EVENT_KINDS,
    RecordedEvent,
    event_json_path,
    hydrate_window_snapshot_debug,
    next_recording_event_index,
    screenshot_path_for_event,
    screenshot_path_for_event_end,
    utc_now_iso,
)
from src.recorder.vision_context import (
    candidate_bbox_key,
    drag_end_vision,
    drag_end_yolo_suffix,
    format_drag_candidate_anchor,
    local_to_global_xy,
    primary_candidate_char_target,
    reorder_yolo_ocr_primary,
    run_pointer_event_yolo_ocr,
    vision_from_yolo_ocr,
)


def _persist_analysis_with_tool_calls(
    run_dir: Path,
    analysis_path: Path,
    analysis: dict[str, Any],
    *,
    event: RecordedEvent | None = None,
    event_index: int | None = None,
) -> None:
    """Write analysis JSON with recompiled ``tool_calls`` and rebuild recording cache."""
    from src.recorder.compile_tool_calls import (
        rebuild_recording_instruction_tool_cache,
        set_analysis_tool_calls,
    )

    resolved_event = event
    if resolved_event is None:
        index = event_index
        if index is None:
            raw_index = analysis.get("event_index")
            index = raw_index if isinstance(raw_index, int) else None
        if isinstance(index, int):
            payload = read_json(event_json_path(run_dir, index), None)
            if isinstance(payload, dict):
                resolved_event = RecordedEvent.from_dict(payload)
    if resolved_event is not None:
        set_analysis_tool_calls(analysis, resolved_event, run_dir=run_dir)
    else:
        analysis.pop("tool_calls", None)
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)
    rebuild_recording_instruction_tool_cache(run_dir)


# Allow Unicode folder names (CJK, spaces); reject path separators and Windows-illegal chars.
_RUN_ID_ILLEGAL_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_RUN_ID_MAX_LEN = 191
_DELETE_PATH_RE = re.compile(r"^/api/runs/([^/]+)/delete/?$")
_BUG_PATH_RE = re.compile(r"^/api/runs/([^/]+)/bug/?$")
_RENAME_PATH_RE = re.compile(r"^/api/runs/([^/]+)/rename/?$")
_REBUILD_PATH_RE = re.compile(r"^/api/runs/([^/]+)/rebuild/?$")
_LANDMARKS_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/landmarks/?$"
)
_EVENT_DELETE_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/delete/?$"
)
_EVENTS_BULK_DELETE_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/delete/?$"
)
_EVENT_TEXT_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/text/?$"
)
_EVENT_EXPECTED_OUTCOME_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/expected_outcome/?$"
)
_EVENT_VERIFY_CONDITIONS_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/verify_conditions/?$"
)
_RECORDING_VERIFICATIONS_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/verifications/?$"
)
_EVENT_INSTRUCTION_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/instruction/?$"
)
_EVENT_CHAR_TARGET_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/char_target/?$"
)
_EVENT_STEP_FAIL_POLICY_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/step_fail_policy/?$"
)
_EVENT_YOLO_OCR_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/yolo_ocr/?$"
)
_EVENT_PICK_TARGET_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/pick_target/?$"
)
_EVENT_ADD_PATH_RE = re.compile(r"^/api/runs/([^/]+)/events/add/?$")
_TYPED_TEXT_MAX_LEN = 8192
_EXPECTED_OUTCOME_MAX_LEN = 8192
_INSTRUCTION_MAX_LEN = 8192
_ADDABLE_EVENT_KINDS = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "text_input",
        "key_press",
        "hotkey",
        "scroll",
        "wait",
        "condition",
        "manual",
    }
)
_CHAR_TARGET_EVENT_KINDS = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "hold",
    }
)

# Default destination for "report bug" zip copies (Windows UNC share).
BUG_REPORT_SHARE_DIR = Path(r"\\192.168.0.9\Joseph\CUA-BUG")

_server_lock = threading.Lock()
_active_server: RunsReportServer | None = None


class RunsReportServer:
    """Serve ``runs_root`` on ``127.0.0.1`` and accept report delete / bug-zip POSTs."""

    def __init__(self, runs_root: Path) -> None:
        self.runs_root = Path(runs_root).resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("runs report server is not running")
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def is_running(self) -> bool:
        return (
            self._httpd is not None
            and self._thread is not None
            and self._thread.is_alive()
        )

    def start(self) -> str:
        if self.is_running():
            return self.base_url

        handler = _make_handler(self.runs_root)
        # Bind loopback only; port 0 picks a free ephemeral port.
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        httpd.daemon_threads = True
        self._httpd = httpd

        thread = threading.Thread(
            target=httpd.serve_forever,
            name="runs-report-server",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return self.base_url

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        thread = self._thread
        self._thread = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)


def ensure_runs_report_server(runs_root: Path) -> RunsReportServer:
    """Return a running server for ``runs_root``, replacing any other active server."""
    global _active_server
    runs_root = Path(runs_root).resolve()
    with _server_lock:
        if (
            _active_server is not None
            and _active_server.runs_root == runs_root
            and _active_server.is_running()
        ):
            return _active_server
        if _active_server is not None:
            _active_server.stop()
            _active_server = None
        server = RunsReportServer(runs_root)
        server.start()
        _active_server = server
        return server


def stop_runs_report_server() -> None:
    global _active_server
    with _server_lock:
        if _active_server is not None:
            _active_server.stop()
            _active_server = None


def delete_run_report_folder(runs_root: Path, run_id: str) -> Path:
    """Delete one direct child run folder under ``runs_root`` and rebuild the index.

    Raises ``ValueError`` for invalid ids / path traversal / missing folders.
    """
    target = resolve_deletable_run_folder(runs_root, run_id)
    parent = target.parent
    shutil.rmtree(target)
    _rebuild_reports_index(api_root=runs_root, mutated_parent=parent)
    return target


def _is_valid_run_id(run_id: str) -> bool:
    """Validate a direct-child folder name under the runs root."""
    if not isinstance(run_id, str):
        return False
    cleaned = run_id.strip()
    if not cleaned or cleaned in {".", ".."}:
        return False
    if len(cleaned) > _RUN_ID_MAX_LEN:
        return False
    if _RUN_ID_ILLEGAL_RE.search(cleaned):
        return False
    if Path(cleaned).name != cleaned:
        return False
    return True


def _report_folder_bases(api_root: Path) -> list[Path]:
    """Containers that may hold run/recording folders for the given API root.

    When the hub serves the common parent of ``runs`` and ``recordings``, look in
    both configured dirs. Otherwise keep the legacy single-root behavior.
    """
    root = Path(api_root).resolve()
    bases = [root]
    try:
        from src.common.settings import (
            reports_serve_root,
            resolve_recordings_dir,
            resolve_runs_dir,
        )

        runs = resolve_runs_dir()
        recordings = resolve_recordings_dir()
        if root == reports_serve_root(runs, recordings):
            for extra in (runs, recordings):
                resolved = Path(extra).resolve()
                if resolved not in bases:
                    bases.append(resolved)
    except Exception:
        pass
    return bases


def _rebuild_reports_index(*, api_root: Path, mutated_parent: Path) -> None:
    """Rebuild ``index.html`` after a run/recording folder mutation."""
    serve = Path(api_root).resolve()
    parent = Path(mutated_parent).resolve()
    try:
        from src.common.settings import (
            reports_serve_root,
            resolve_recordings_dir,
            resolve_runs_dir,
        )

        runs = resolve_runs_dir()
        recordings = resolve_recordings_dir()
        if serve == reports_serve_root(runs, recordings):
            write_runs_index_html(runs, recordings_root=recordings, backfill=False)
            if (
                parent == Path(recordings).resolve()
                and Path(recordings).resolve() != Path(runs).resolve()
            ):
                write_runs_index_html(parent, backfill=False)
            return
    except Exception:
        pass
    write_runs_index_html(parent, backfill=False)


def _static_allowed_roots(serve_root: Path) -> list[Path]:
    """Limit static file serving to runs/recordings when serving their parent."""
    root = Path(serve_root).resolve()
    try:
        from src.common.settings import (
            reports_serve_root,
            resolve_recordings_dir,
            resolve_runs_dir,
        )

        runs = Path(resolve_runs_dir()).resolve()
        recordings = Path(resolve_recordings_dir()).resolve()
        if root == reports_serve_root(runs, recordings) and runs != recordings:
            return [runs, recordings]
    except Exception:
        pass
    return [root]


def resolve_deletable_run_folder(runs_root: Path, run_id: str) -> Path:
    """Validate ``run_id`` and return the absolute path of a deletable run folder."""
    if not _is_valid_run_id(run_id):
        raise ValueError("invalid run id")
    if Path(run_id).name != run_id:
        raise ValueError("invalid run id")

    last_error = "run folder not found"
    for base in _report_folder_bases(runs_root):
        target = (base / run_id).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            last_error = "run folder is outside runs root"
            continue
        if target.parent != base:
            last_error = "run folder must be a direct child of runs root"
            continue
        if target.is_dir():
            return target
        last_error = "run folder not found"
    raise ValueError(last_error)


def rename_recording_folder(
    runs_root: Path,
    run_id: str,
    new_name: Any,
) -> dict[str, Any]:
    """Rename a recording folder under ``runs_root`` and rebuild HTML/index.

    Returns ``{"old_id": ..., "new_id": ...}``.
    """
    if not isinstance(new_name, str):
        raise ValueError("name must be a string")
    cleaned = new_name.strip()
    if not _is_valid_run_id(cleaned):
        raise ValueError("invalid run name")

    source = resolve_deletable_run_folder(runs_root, run_id)
    if cleaned == source.name:
        return {"old_id": run_id, "new_id": cleaned}

    container = source.parent
    dest = (container / cleaned).resolve()
    try:
        dest.relative_to(container)
    except ValueError as exc:
        raise ValueError("run folder is outside runs root") from exc
    if dest.parent != container:
        raise ValueError("run folder must be a direct child of runs root")
    if dest.exists():
        raise ValueError("a folder with that name already exists")

    source.rename(dest)
    write_recording_html_from_run(dest, update_index=True)
    return {"old_id": run_id, "new_id": cleaned}


def rebuild_recording_html_report(
    runs_root: Path,
    run_id: str,
) -> dict[str, Any]:
    """Rewrite ``recording_steps.html`` from the recording's current analysis.

    Returns ``{"html": "recording_steps.html"}``.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    events_dir = run_dir / "events"
    if not events_dir.is_dir():
        raise ValueError("not a recording folder")
    path = write_recording_html_from_run(run_dir, update_index=False)
    return {"html": path.name}


def _hints_from_selected_payload(raw: Any) -> list[NearbyHint]:
    if not isinstance(raw, list):
        return []
    return normalize_nearby_hints(raw)


def _drop_primary_from_hints(
    hints: list[NearbyHint],
    vision: dict[str, Any],
) -> list[NearbyHint]:
    """Omit landmarks that duplicate the primary target label."""
    candidates = vision.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return hints
    primary_label = format_drag_candidate_anchor(candidates[0])
    if not primary_label:
        return hints
    return [hint for hint in hints if hint.label != primary_label]


def _load_recording_event_kind(run_dir: Path, event_index: int) -> str:
    event_path = run_dir / "events" / f"event_{event_index:03d}.json"
    payload = read_json(event_path, {})
    if isinstance(payload, dict):
        kind = payload.get("kind")
        if isinstance(kind, str) and kind.strip():
            return kind.strip()
    return ""


def _rebuild_report_instructions(run_dir: Path, report: dict[str, Any]) -> list[str]:
    """Rebuild ``instructions`` / ``expected_outcomes`` from analysis files (preserves wait lines)."""
    instructions, expected_outcomes = collect_recording_instructions(run_dir)
    report["instructions"] = instructions
    report["expected_outcomes"] = expected_outcomes
    return instructions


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


def _optional_stripped_str(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    return cleaned or None


def _parse_after_event_index(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("invalid after_event_index")
    if value < 0:
        raise ValueError("invalid after_event_index")
    return value


def _parse_hotkey_keys(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts = [item.strip() for item in value.replace(",", "+").split("+") if item.strip()]
    elif isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError("keys must be a string or list")
    return parts or None


def _parse_scroll_delta(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("invalid scroll_delta")
    if value == 0:
        raise ValueError("scroll_delta must be non-zero")
    return value


def _parse_duration_seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("invalid duration_seconds")
    if value <= 0:
        raise ValueError("duration_seconds must be positive")
    return float(value)


def _parse_condition_presence(value: Any) -> str:
    if value is None:
        return "has"
    if not isinstance(value, str):
        raise ValueError("invalid presence")
    cleaned = value.strip().lower()
    if cleaned in {"has", "有", "visible", "exists"}:
        return "has"
    if cleaned in {"missing", "沒有", "not_visible", "absent", "none"}:
        return "missing"
    raise ValueError("presence must be has or missing")


def _instruction_for_condition(
    *,
    presence: str,
    target: str,
    then_action: str | None,
) -> str:
    prefix = "如果畫面上沒有" if presence == "missing" else "如果畫面上有"
    if then_action:
        return f"{prefix}{target}，則{then_action}"
    return f"{prefix}{target}"


def _next_recording_event_index(run_dir: Path) -> int:
    return next_recording_event_index(run_dir)


def _copy_previous_screenshot(
    run_dir: Path,
    source_event: dict[str, Any] | None,
    dest_index: int,
) -> str:
    if not isinstance(source_event, dict):
        return ""
    src = _resolve_event_media_path(run_dir, source_event.get("screenshot_path"))
    if src is None or not src.is_file():
        raw_index = source_event.get("index")
        if isinstance(raw_index, int) and raw_index > 0:
            fallback = screenshot_path_for_event(run_dir, raw_index)
            if fallback.is_file():
                src = fallback
    if src is None or not src.is_file():
        return ""
    dest = screenshot_path_for_event(run_dir, dest_index)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    try:
        return dest.relative_to(run_dir).as_posix()
    except ValueError:
        return str(dest)


def _monitor_index_from_event(source_event: dict[str, Any] | None) -> int | None:
    if not isinstance(source_event, dict):
        return None
    raw = source_event.get("monitor_index")
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw


def _monitor_offset_from_event(
    source_event: dict[str, Any] | None,
) -> tuple[int, int] | None:
    if not isinstance(source_event, dict):
        return None
    raw = source_event.get("monitor_offset")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        return int(raw[0]), int(raw[1])
    except (TypeError, ValueError):
        return None


def _candidate_center_xy(candidate: dict[str, Any]) -> tuple[int, int] | None:
    center = candidate.get("center")
    if isinstance(center, (list, tuple)) and len(center) == 2:
        try:
            return int(center[0]), int(center[1])
        except (TypeError, ValueError):
            return None
    bbox = candidate.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x, y, w, h = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        except (TypeError, ValueError):
            return None
        return x + w // 2, y + h // 2
    return None


def _clear_analysis_wait_instruction(run_dir: Path, event_index: int) -> None:
    """Drop a virtual ``wait_instruction`` so a real wait event is not duplicated."""
    if event_index < 1:
        return
    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict) or "wait_instruction" not in analysis:
        return
    analysis.pop("wait_instruction", None)
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)


def _instruction_for_added_event(
    *,
    kind: str,
    instruction: str | None,
    text: str | None,
    key: str | None,
    keys: list[str] | None,
    scroll_delta: int | None,
    duration_seconds: float | None,
    presence: str | None = None,
    then_action: str | None = None,
) -> str:
    if instruction:
        return instruction
    placeholder = RecordedEvent(index=1, timestamp_utc=utc_now_iso(), kind=kind)
    if kind == "text_input":
        generated = instruction_for_text_input(text or "")
    elif kind in {"key_press", "hotkey"}:
        placeholder.key = key
        placeholder.keys = keys
        generated = instruction_for_key(placeholder)
    elif kind == "scroll":
        placeholder.scroll_delta = scroll_delta
        generated = instruction_for_scroll(placeholder, {})
    elif kind == "wait" and duration_seconds is not None:
        generated = f"等待 {math.ceil(duration_seconds)} 秒"
    elif kind == "condition" and text:
        generated = _instruction_for_condition(
            presence=presence or "has",
            target=text,
            then_action=then_action,
        )
    else:
        generated = None
    if not generated:
        raise ValueError("instruction is empty")
    return generated


def add_recording_event(
    runs_root: Path,
    run_id: str,
    *,
    kind: Any,
    after_event_index: Any = None,
    instruction: Any = None,
    expected_outcome: Any = None,
    text: Any = None,
    key: Any = None,
    keys: Any = None,
    scroll_delta: Any = None,
    duration_seconds: Any = None,
    presence: Any = None,
    then_action: Any = None,
) -> dict[str, Any]:
    """Insert a user-authored recording event and rebuild report/HTML artifacts."""
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("kind is required")
    kind = kind.strip()
    if kind not in _ADDABLE_EVENT_KINDS:
        raise ValueError("unknown kind")

    after = _parse_after_event_index(after_event_index)
    ordered_paths = recording_event_json_paths(run_dir)
    ordered_rels = [path.relative_to(run_dir).as_posix() for path in ordered_paths]
    if after is not None and after > 0:
        after_rel = event_json_path(run_dir, after).relative_to(run_dir).as_posix()
        if after_rel not in ordered_rels:
            raise ValueError("after_event_index not found")

    typed_text = _optional_stripped_str(text, field_name="text")
    key_name = _optional_stripped_str(key, field_name="key")
    hotkey_keys = _parse_hotkey_keys(keys)
    parsed_scroll = _parse_scroll_delta(scroll_delta)
    parsed_duration = _parse_duration_seconds(duration_seconds)
    parsed_instruction = _optional_stripped_str(instruction, field_name="instruction")
    parsed_then = _optional_stripped_str(then_action, field_name="then_action")
    parsed_presence: str | None = None
    if parsed_instruction is not None and len(parsed_instruction) > _INSTRUCTION_MAX_LEN:
        raise ValueError("instruction is too long")
    if not isinstance(expected_outcome, (str, type(None))):
        raise ValueError("expected_outcome must be a string")
    if isinstance(expected_outcome, str) and len(expected_outcome) > _EXPECTED_OUTCOME_MAX_LEN:
        raise ValueError("expected_outcome is too long")
    cleaned_outcome = expected_outcome.strip() if isinstance(expected_outcome, str) else None
    cleaned_outcome = cleaned_outcome or None

    click_count: int | None = None
    button: str | None = None
    if kind == "click":
        click_count = 1
        button = "left"
        if not parsed_instruction:
            raise ValueError("instruction is empty")
    elif kind == "double_click":
        click_count = 2
        button = "left"
        if not parsed_instruction:
            raise ValueError("instruction is empty")
    elif kind == "right_click":
        button = "right"
        if not parsed_instruction:
            raise ValueError("instruction is empty")
    elif kind == "text_input":
        if not typed_text:
            raise ValueError("text is empty")
    elif kind == "key_press":
        if not key_name:
            raise ValueError("key is empty")
    elif kind == "hotkey":
        if not hotkey_keys:
            raise ValueError("keys is empty")
    elif kind == "scroll":
        if parsed_scroll is None:
            raise ValueError("scroll_delta is required")
    elif kind == "wait":
        if parsed_duration is None:
            raise ValueError("duration_seconds is required")
    elif kind == "condition":
        if not typed_text:
            raise ValueError("text is empty")
        parsed_presence = _parse_condition_presence(presence)
    elif kind == "manual":
        if not parsed_instruction:
            raise ValueError("instruction is empty")

    resolved_instruction = _instruction_for_added_event(
        kind=kind,
        instruction=parsed_instruction,
        text=typed_text,
        key=key_name,
        keys=hotkey_keys,
        scroll_delta=parsed_scroll,
        duration_seconds=parsed_duration,
        presence=parsed_presence,
        then_action=parsed_then,
    )
    if len(resolved_instruction) > _INSTRUCTION_MAX_LEN:
        raise ValueError("instruction is too long")

    new_index = _next_recording_event_index(run_dir)
    previous_event: dict[str, Any] | None = None
    if after is None and ordered_paths:
        previous_event = read_json(ordered_paths[-1], None)
        previous_event = previous_event if isinstance(previous_event, dict) else None
    elif after is not None and after > 0:
        previous_event = read_json(event_json_path(run_dir, after), None)
        previous_event = previous_event if isinstance(previous_event, dict) else None
    screenshot_rel = _copy_previous_screenshot(run_dir, previous_event, new_index)

    if kind == "wait":
        # Materializing a wait before the next step should replace any virtual wait line.
        follow_index: int | None = None
        if after is None:
            follow_index = None
        elif after == 0:
            if ordered_paths:
                first = read_json(ordered_paths[0], None)
                if isinstance(first, dict) and isinstance(first.get("index"), int):
                    follow_index = first["index"]
        else:
            after_rel = event_json_path(run_dir, after).relative_to(run_dir).as_posix()
            try:
                after_pos = ordered_rels.index(after_rel)
            except ValueError:
                after_pos = -1
            if 0 <= after_pos < len(ordered_rels) - 1:
                following = read_json(run_dir / ordered_rels[after_pos + 1], None)
                if isinstance(following, dict) and isinstance(following.get("index"), int):
                    follow_index = following["index"]
        if follow_index is not None:
            _clear_analysis_wait_instruction(run_dir, follow_index)

    event = RecordedEvent(
        index=new_index,
        timestamp_utc=utc_now_iso(),
        kind=kind,
        button=button,
        key=key_name,
        keys=hotkey_keys,
        text=typed_text,
        scroll_delta=parsed_scroll,
        duration_seconds=parsed_duration,
        click_count=click_count,
        screenshot_path=screenshot_rel,
        monitor_index=_monitor_index_from_event(previous_event) if kind in POINTER_EVENT_KINDS else None,
        monitor_offset=_monitor_offset_from_event(previous_event) if kind in POINTER_EVENT_KINDS else None,
    )
    event_payload = event.to_dict()
    if kind == "condition":
        event_payload["presence"] = parsed_presence or "has"
        if parsed_then:
            event_payload["then_action"] = parsed_then
    (run_dir / "events").mkdir(parents=True, exist_ok=True)
    (run_dir / "analysis").mkdir(parents=True, exist_ok=True)
    write_json(event_json_path(run_dir, new_index), event_payload)
    analysis_payload: dict[str, Any] = {
        "event_index": new_index,
        "instruction": resolved_instruction,
        "expected_outcome": cleaned_outcome,
        "use_expected_outcome": use_expected_outcome_enabled(
            {"expected_outcome": cleaned_outcome}
        ),
    }
    _persist_analysis_with_tool_calls(
        run_dir,
        run_dir / "analysis" / f"event_{new_index:03d}.json",
        analysis_payload,
        event=event,
        event_index=new_index,
    )

    new_rel = event_json_path(run_dir, new_index).relative_to(run_dir).as_posix()
    if after is None:
        ordered_rels.append(new_rel)
    elif after == 0:
        ordered_rels.insert(0, new_rel)
    else:
        after_rel = event_json_path(run_dir, after).relative_to(run_dir).as_posix()
        ordered_rels.insert(ordered_rels.index(after_rel) + 1, new_rel)
    remaining = _rewrite_session_event_list(
        run_dir,
        [run_dir / rel for rel in ordered_rels],
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    report["recorded"] = remaining
    if "processed" in report:
        report["processed"] = remaining
    if "cached" in report:
        analysis_dir = run_dir / "analysis"
        report["cached"] = (
            len(list(analysis_dir.glob("event_*.json"))) if analysis_dir.is_dir() else 0
        )
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)
    write_recording_html_from_run(run_dir, update_index=True)
    return {
        "event_index": new_index,
        "remaining": remaining,
        "instruction": resolved_instruction,
    }


def _optional_int_index(value: Any, *, field_name: str) -> int | None:
    """Parse an optional primary-target index from a JSON body field."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"invalid {field_name}")
    if value < 0:
        raise ValueError(f"invalid {field_name}")
    return value


def apply_recording_event_landmarks(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    selected: Any,
    selected_end: Any = None,
    primary_index: Any = None,
    primary_end_index: Any = None,
) -> dict[str, Any]:
    """Reformat one event instruction from selected landmarks/targets and persist.

    When ``primary_index`` / ``primary_end_index`` is provided, rebuilds the base
    instruction from the chosen YOLO/OCR candidate (reordering when the index is
    non-zero) and does not re-rank via ``ensure_click_primary_candidate``, so an
    explicit user pick is honored even when auto-ranking would prefer another
    overlapping detection. Nearby landmark checkboxes are then applied.

    Returns ``{"instruction": ..., "rebuilt": bool}``. Raises ``ValueError`` for
    invalid input.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")
    instruction = analysis.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction not found")

    kind = _load_recording_event_kind(run_dir, event_index)
    if kind not in {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "scroll",
        "drag",
        "hold",
    }:
        raise ValueError("event does not support landmarks")

    start_primary = _optional_int_index(primary_index, field_name="primary_index")
    end_primary = (
        _optional_int_index(primary_end_index, field_name="primary_end_index")
        if kind == "drag"
        else None
    )

    # Any explicit primary radio selection rebuilds from that candidate. Index 0
    # still rebuilds so a desynced instruction can catch up to the persisted
    # YOLO order. Skip ensure_click_primary_candidate so auto-ranking cannot
    # override the user's pick (e.g. icon beating single-char 「是」).
    rebuilt = False
    if start_primary is not None:
        if start_primary != 0:
            reorder_yolo_ocr_primary(run_dir, event_index, start_primary, suffix="")
        rebuilt = True

    if kind == "drag" and end_primary is not None:
        if end_primary != 0:
            reorder_yolo_ocr_primary(
                run_dir,
                event_index,
                end_primary,
                suffix=drag_end_yolo_suffix(run_dir, event_index),
            )
        rebuilt = True

    start_hints = _hints_from_selected_payload(selected)
    end_hints = _hints_from_selected_payload(selected_end) if kind == "drag" else []

    if rebuilt:
        event_path = event_json_path(run_dir, event_index)
        event_payload = read_json(event_path, None)
        if not isinstance(event_payload, dict):
            raise ValueError("event not found")
        event = RecordedEvent.from_dict(event_payload)
        vision = vision_from_yolo_ocr(run_dir, event_index, suffix="")
        destination = drag_end_vision(run_dir, event_index) if kind == "drag" else {}
        rebuilt_instruction = rebuild_pointer_instruction(
            event,
            vision,
            destination,
            include_nearby=False,
            use_char_target=use_char_target_enabled(analysis),
            promote_primary=False,
        )
        if not rebuilt_instruction:
            raise ValueError("unable to rebuild instruction for selected target")
        instruction = rebuilt_instruction
        start_hints = _drop_primary_from_hints(start_hints, vision)
        if kind == "drag":
            end_hints = _drop_primary_from_hints(end_hints, destination)
    else:
        instruction = instruction.strip()

    new_instruction = apply_nearby_landmarks(
        instruction,
        start_hints,
        kind=kind,
        end_hints=end_hints if kind == "drag" else None,
    )

    landmarks_payload: dict[str, Any] = {
        "selected": [
            {"label": hint.label, "side": hint.side.value if hint.side else None}
            for hint in start_hints
        ]
    }
    if kind == "drag":
        landmarks_payload["selected_end"] = [
            {"label": hint.label, "side": hint.side.value if hint.side else None}
            for hint in end_hints
        ]
    if start_primary is not None:
        landmarks_payload["primary_index"] = 0 if start_primary != 0 else start_primary
    if kind == "drag" and end_primary is not None:
        landmarks_payload["primary_end_index"] = (
            0 if end_primary != 0 else end_primary
        )

    analysis["instruction"] = new_instruction
    analysis["landmarks"] = landmarks_payload
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {"instruction": new_instruction, "rebuilt": rebuilt}


def _replace_ocr_choice_text(
    resolution: dict[str, Any],
    cleaned: str,
    *,
    choice_text: str | None,
) -> None:
    """Update ``ocr_text`` / ``ocr_options`` so the selected OCR choice shows ``cleaned``."""
    previous_resolved = str(resolution.get("resolved_text") or "").strip()
    old_ocr = str(resolution.get("ocr_text") or "").strip()
    target = (choice_text or "").strip() or previous_resolved or old_ocr
    resolution["ocr_text"] = cleaned
    options = resolution.get("ocr_options")
    if not isinstance(options, list):
        resolution["ocr_options"] = [cleaned]
        return
    new_options: list[str] = []
    replaced = False
    seen: set[str] = set()
    for item in options:
        text = str(item or "").strip()
        if not text:
            continue
        if not replaced and target and text == target:
            text = cleaned
            replaced = True
        if text in seen:
            continue
        seen.add(text)
        new_options.append(text)
    if not replaced and cleaned and cleaned not in seen:
        new_options.insert(0, cleaned)
    resolution["ocr_options"] = new_options


def apply_recording_event_text(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    text: Any,
    source: Any = None,
    choice_text: Any = None,
) -> dict[str, Any]:
    """Replace typed text for one ``text_input`` event and persist instruction artifacts.

    When ``source`` is ``\"ocr\"`` or ``\"recorded\"``, also update that choice so the
    HTML OCR / 鍵盤 buttons stay in sync with the applied value.

    Returns ``{"text": ..., "instruction": ..., "source": ...}``. Raises ``ValueError``
    for invalid input.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > _TYPED_TEXT_MAX_LEN:
        raise ValueError("text is too long")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text is empty")

    selected_source = ""
    if isinstance(source, str):
        selected_source = source.strip().lower()
    if selected_source and selected_source not in {"ocr", "recorded"}:
        raise ValueError("source must be ocr or recorded")
    selected_choice = choice_text.strip() if isinstance(choice_text, str) else None
    if selected_choice == "":
        selected_choice = None

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    kind = event_payload.get("kind")
    if kind != "text_input":
        raise ValueError("event does not support typed-text edits")

    previous_text = event_payload.get("text")
    event_payload["text"] = cleaned
    write_json(event_path, event_payload)

    instruction = instruction_for_text_input(cleaned)
    if instruction is None:
        raise ValueError("text is empty")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if isinstance(analysis, dict):
        analysis["instruction"] = instruction
        resolution = analysis.get("text_resolution")
        if not isinstance(resolution, dict):
            resolution = {}
            analysis["text_resolution"] = resolution
        if "recorded_text" not in resolution:
            recorded = previous_text if isinstance(previous_text, str) else cleaned
            resolution["recorded_text"] = recorded
        if selected_source == "recorded":
            resolution["recorded_text"] = cleaned
        elif selected_source == "ocr":
            _replace_ocr_choice_text(
                resolution,
                cleaned,
                choice_text=selected_choice,
            )
        resolution["resolved_text"] = cleaned
        resolution["source"] = "user"
        resolution["reason"] = "edited in recording_steps.html"
        _persist_analysis_with_tool_calls(
            run_dir,
            analysis_path,
            analysis,
            event_index=event_index,
        )

        report_path = run_dir / "report.json"
        report = read_json(report_path, {})
        if not isinstance(report, dict):
            report = {}
        _rebuild_report_instructions(run_dir, report)
        write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {
        "text": cleaned,
        "instruction": instruction,
        "source": selected_source or None,
    }


def apply_recording_event_step_fail_policy(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    skip_on_fail: Any,
    continue_only_on_fail: Any,
) -> dict[str, Any]:
    """Persist mutually exclusive fail-policy flags for one recorded event.

    Returns ``{"skip_on_fail": bool, "continue_only_on_fail": bool}``.
    Raises ``ValueError`` when both flags are true or inputs are not booleans.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(skip_on_fail, bool):
        raise ValueError("skip_on_fail must be a boolean")
    if not isinstance(continue_only_on_fail, bool):
        raise ValueError("continue_only_on_fail must be a boolean")
    if skip_on_fail and continue_only_on_fail:
        raise ValueError("skip_on_fail and continue_only_on_fail are mutually exclusive")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    analysis["skip_on_fail"] = skip_on_fail
    analysis["continue_only_on_fail"] = continue_only_on_fail
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)
    write_recording_html_from_run(run_dir, update_index=False)
    return {
        "skip_on_fail": skip_on_fail,
        "continue_only_on_fail": continue_only_on_fail,
    }


def apply_recording_event_expected_outcome(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    expected_outcome: Any,
    use_expected_outcome: Any = None,
) -> dict[str, Any]:
    """Replace verification text for one recorded event and persist artifacts.

    Empty / whitespace-only values clear ``expected_outcome`` (stored as ``null``).
    When ``use_expected_outcome`` is omitted, saving non-empty text enables verification;
    clearing text disables it. An explicit boolean toggles verification independently
    of whether outcome text is present (baseline verify still requires the flag on).
    Returns ``{"expected_outcome": str|None, "use_expected_outcome": bool}``.
    Raises ``ValueError`` for invalid input.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(expected_outcome, str):
        raise ValueError("expected_outcome must be a string")
    if len(expected_outcome) > _EXPECTED_OUTCOME_MAX_LEN:
        raise ValueError("expected_outcome is too long")
    cleaned = expected_outcome.strip() or None
    if use_expected_outcome is not None and not isinstance(use_expected_outcome, bool):
        raise ValueError("use_expected_outcome must be a boolean")
    if use_expected_outcome is None:
        enabled = bool(cleaned)
    else:
        enabled = use_expected_outcome

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    analysis["expected_outcome"] = cleaned
    analysis["use_expected_outcome"] = enabled
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {"expected_outcome": cleaned, "use_expected_outcome": enabled}


def apply_recording_event_verify_conditions(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    disabled: Any,
) -> dict[str, Any]:
    """Persist which window/signal checks are unchecked for one recorded event.

    ``disabled`` is a list of ``key`` or ``key:index`` selectors. An empty list
    checks every condition again. Replay skips the stored selectors. Synthetic
    ``click_window`` from tool args is allowed even when absent from
    ``window_verify``.
    Returns ``{"disabled": list[str]}``.
    """
    from src.recorder.window_snapshot import effective_window_verify_predicate

    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    predicate = effective_window_verify_predicate(analysis)
    normalized = normalize_window_verify_disabled(
        predicate,
        disabled,
        strict=True,
    )
    if normalized:
        analysis["window_verify_disabled"] = normalized
    else:
        analysis.pop("window_verify_disabled", None)
    write_json(analysis_path, analysis)
    mark_recording_replay_dirty()
    invalidate_recording_replay_cache(run_dir)
    write_recording_html_from_run(run_dir, update_index=False)
    return {"disabled": normalized}


def _all_window_verify_selectors(analysis: dict[str, Any]) -> list[str]:
    """Selectors for every window/signal check shown on the recording page."""
    from src.recorder.window_snapshot import effective_window_verify_predicate

    raw: list[str] = []
    for key, index, _label, _value, _enabled in window_verify_check_rows(analysis):
        raw.append(key if index is None else f"{key}:{index}")
    return normalize_window_verify_disabled(
        effective_window_verify_predicate(analysis),
        raw,
        strict=False,
    )


def apply_recording_verifications(
    runs_root: Path,
    run_id: str,
    *,
    enabled: Any,
) -> dict[str, Any]:
    """Check or uncheck every verification box on every recorded step.

    ``enabled`` false clears ``use_expected_outcome`` and disables every
    window/signal condition. ``enabled`` true turns those checks back on.
    Expected-outcome text is left in place. Returns ``{"enabled": bool, "updated": int}``.
    """
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean")
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    updated = 0
    for event_path in recording_event_json_paths(run_dir):
        payload = read_json(event_path, None)
        if not isinstance(payload, dict):
            continue
        raw_index = payload.get("index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int) or raw_index < 1:
            continue
        analysis_path = run_dir / "analysis" / f"event_{raw_index:03d}.json"
        analysis = read_json(analysis_path, None)
        if not isinstance(analysis, dict):
            continue
        analysis["use_expected_outcome"] = enabled
        if enabled:
            analysis.pop("window_verify_disabled", None)
        else:
            selectors = _all_window_verify_selectors(analysis)
            if selectors:
                analysis["window_verify_disabled"] = selectors
            else:
                analysis.pop("window_verify_disabled", None)
        write_json(analysis_path, analysis)
        updated += 1

    if updated:
        mark_recording_replay_dirty()
        invalidate_recording_replay_cache(run_dir)
        report_path = run_dir / "report.json"
        report = read_json(report_path, {})
        if not isinstance(report, dict):
            report = {}
        _rebuild_report_instructions(run_dir, report)
        write_json(report_path, report)
        write_recording_html_from_run(run_dir, update_index=False)
    return {"enabled": enabled, "updated": updated}


def apply_recording_event_instruction(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    instruction: Any,
) -> dict[str, Any]:
    """Replace the hub-script instruction for one recorded event and persist artifacts."""
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    if not isinstance(instruction, str):
        raise ValueError("instruction must be a string")
    if len(instruction) > _INSTRUCTION_MAX_LEN:
        raise ValueError("instruction is too long")
    cleaned = instruction.strip()
    if not cleaned:
        raise ValueError("instruction is empty")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        analysis = {"event_index": event_index}

    analysis["instruction"] = cleaned
    analysis["use_char_target"] = parse_char_target_instruction(cleaned) is not None
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {
        "instruction": cleaned,
        "use_char_target": analysis["use_char_target"],
    }


def apply_recording_event_char_target(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    use_char_target: Any,
) -> dict[str, Any]:
    """Rebuild one click instruction with or without the recorded character.

    Returns ``{"instruction": ..., "use_char_target": bool}``.
    Raises ``ValueError`` for invalid input.
    """
    if not isinstance(use_char_target, bool):
        raise ValueError("use_char_target must be a boolean")

    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    kind = _load_recording_event_kind(run_dir, event_index)
    if kind not in _CHAR_TARGET_EVENT_KINDS:
        raise ValueError("event does not support character targeting")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        raise ValueError("analysis not found")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    event = RecordedEvent.from_dict(event_payload)

    vision = vision_from_yolo_ocr(run_dir, event_index, suffix="")
    if primary_candidate_char_target(vision) is None:
        raise ValueError("clicked character is not available")

    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        None,
        include_nearby=False,
        use_char_target=use_char_target,
        promote_primary=False,
    )
    if not rebuilt:
        raise ValueError("unable to rebuild instruction for character target")

    landmarks_payload = analysis.get("landmarks")
    if isinstance(landmarks_payload, dict):
        start_hints = _hints_from_selected_payload(landmarks_payload.get("selected"))
    else:
        current = analysis.get("instruction")
        start_hints = extract_nearby_hints_from_instruction(
            current if isinstance(current, str) else ""
        )

    new_instruction = apply_nearby_landmarks(rebuilt, start_hints, kind=kind)
    analysis["instruction"] = new_instruction
    analysis["use_char_target"] = use_char_target
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event=event,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {"instruction": new_instruction, "use_char_target": use_char_target}


def rerun_recording_event_yolo_ocr(
    runs_root: Path,
    run_id: str,
    event_index: int,
) -> dict[str, Any]:
    """Re-run YOLO/OCR for one pointer event, rebuild the instruction, and persist.

    When the event has no ``cursor_xy``, runs a full-image detect and returns
    ``needs_pick_target=True`` without overwriting the instruction so the user
    can choose a click target next.

    Returns ``instruction``, ``detection_count``, ``candidate_count``, and
    optionally ``needs_pick_target``. Raises ``ValueError`` for invalid input
    and ``RuntimeError`` when inference fails or yields no usable targets.
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    event = RecordedEvent.from_dict(event_payload)
    if event.kind not in POINTER_EVENT_KINDS:
        raise ValueError("event does not support YOLO/OCR")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        analysis = {"event_index": event_index}
    use_char_target = use_char_target_enabled(analysis)

    vision = run_pointer_event_yolo_ocr(event, run_dir=run_dir, persist_debug=True)
    yolo_error = vision.get("yolo_error")
    if yolo_error:
        raise RuntimeError(str(yolo_error))

    destination = vision.get("destination") if isinstance(vision.get("destination"), dict) else {}
    start_candidates = vision.get("candidates") if isinstance(vision.get("candidates"), list) else []
    end_candidates = (
        destination.get("candidates") if isinstance(destination.get("candidates"), list) else []
    )
    if not start_candidates and (event.kind != "drag" or not end_candidates):
        raise RuntimeError("YOLO/OCR 沒有偵測到目標。請確認 Triton 可用後再試。")

    # Manual/added pointer steps have a screenshot but no click point yet.
    if event.cursor_xy is None:
        write_recording_html_from_run(run_dir, update_index=False)
        existing = analysis.get("instruction")
        instruction = existing if isinstance(existing, str) else ""
        return {
            "instruction": instruction,
            "detection_count": int(vision.get("detection_count") or len(start_candidates)),
            "candidate_count": len(start_candidates),
            "needs_pick_target": True,
        }

    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        destination,
        include_nearby=True,
        use_char_target=use_char_target,
    )
    if not rebuilt:
        raise RuntimeError("已寫入 YOLO/OCR，但無法自動重建指令。")

    analysis["instruction"] = rebuilt
    analysis["vision"] = {
        "used_vision": vision.get("used_vision"),
        "candidate_text": vision.get("candidate_text"),
    }
    analysis.pop("landmarks", None)
    from src.recorder.uia_replay_repair import (
        apply_in_hub_twin_to_analysis,
        build_yolo_ocr_fallback_from_vision,
    )

    rebuilt_twin = build_yolo_ocr_fallback_from_vision(event, vision, run_dir=run_dir)
    if rebuilt_twin is not None:
        analysis["yolo_ocr_fallback"] = rebuilt_twin
        apply_in_hub_twin_to_analysis(analysis, event, vision, run_dir=run_dir)
    else:
        analysis.pop("yolo_ocr_fallback", None)
        analysis.pop("in_hub_twin", None)
        analysis.pop("in_hub_twin_checked", None)
    if primary_candidate_char_target(vision) is not None:
        analysis["use_char_target"] = use_char_target
    else:
        analysis.pop("use_char_target", None)
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event=event,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)

    write_recording_html_from_run(run_dir, update_index=False)
    return {
        "instruction": rebuilt,
        "detection_count": int(vision.get("detection_count") or len(start_candidates)),
        "candidate_count": len(start_candidates),
        "needs_pick_target": False,
    }


def pick_recording_event_target(
    runs_root: Path,
    run_id: str,
    event_index: int,
    *,
    primary_index: Any,
) -> dict[str, Any]:
    """Set ``cursor_xy`` from a chosen detection, re-rank YOLO near it, rebuild instruction.

    Used after a null-cursor full-image detect. ``primary_index`` indexes the
    persisted ``yolo_ocr`` candidates list (before re-ranking).
    """
    run_dir = resolve_deletable_run_folder(runs_root, run_id)
    if not isinstance(event_index, int) or event_index < 1:
        raise ValueError("invalid event index")
    chosen_index = _optional_int_index(primary_index, field_name="primary_index")
    if chosen_index is None:
        raise ValueError("primary_index is required")

    event_path = event_json_path(run_dir, event_index)
    event_payload = read_json(event_path, None)
    if not isinstance(event_payload, dict):
        raise ValueError("event not found")
    event = RecordedEvent.from_dict(event_payload)
    if event.kind not in POINTER_EVENT_KINDS:
        raise ValueError("event does not support pick target")
    if event.kind == "drag":
        raise ValueError("drag pick target is not supported")

    vision_before = vision_from_yolo_ocr(run_dir, event_index, suffix="")
    candidates = vision_before.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("yolo_ocr not found")
    if chosen_index >= len(candidates):
        raise ValueError("primary index out of range")
    chosen = candidates[chosen_index]
    if not isinstance(chosen, dict):
        raise ValueError("invalid candidate")
    local_center = _candidate_center_xy(chosen)
    if local_center is None:
        raise ValueError("candidate has no center")
    chosen_bbox = candidate_bbox_key(chosen)

    event.cursor_xy = local_to_global_xy(event, local_center)
    write_json(event_path, event.to_dict())

    vision = run_pointer_event_yolo_ocr(event, run_dir=run_dir, persist_debug=True)
    yolo_error = vision.get("yolo_error")
    if yolo_error:
        raise RuntimeError(str(yolo_error))
    new_candidates = vision.get("candidates") if isinstance(vision.get("candidates"), list) else []
    if not new_candidates:
        raise RuntimeError("YOLO/OCR 沒有偵測到目標。請確認 Triton 可用後再試。")

    match_index = 0
    if chosen_bbox is not None:
        for index, candidate in enumerate(new_candidates):
            if not isinstance(candidate, dict):
                continue
            if candidate_bbox_key(candidate) == chosen_bbox:
                match_index = index
                break
    if match_index != 0:
        reorder_yolo_ocr_primary(run_dir, event_index, match_index, suffix="")
        vision = vision_from_yolo_ocr(run_dir, event_index, suffix="")

    analysis_path = run_dir / "analysis" / f"event_{event_index:03d}.json"
    analysis = read_json(analysis_path, None)
    if not isinstance(analysis, dict):
        analysis = {"event_index": event_index}
    use_char_target = use_char_target_enabled(analysis)

    rebuilt = rebuild_pointer_instruction(
        event,
        vision,
        {},
        include_nearby=True,
        use_char_target=use_char_target,
    )
    if not rebuilt:
        raise RuntimeError("已設定點擊點，但無法自動重建指令。")

    analysis["instruction"] = rebuilt
    analysis["vision"] = {
        "used_vision": vision.get("used_vision"),
        "candidate_text": vision.get("candidate_text"),
    }
    analysis.pop("landmarks", None)
    from src.recorder.uia_replay_repair import (
        apply_in_hub_twin_to_analysis,
        build_yolo_ocr_fallback_from_vision,
    )

    rebuilt_twin = build_yolo_ocr_fallback_from_vision(event, vision, run_dir=run_dir)
    if rebuilt_twin is not None:
        analysis["yolo_ocr_fallback"] = rebuilt_twin
        apply_in_hub_twin_to_analysis(analysis, event, vision, run_dir=run_dir)
    else:
        analysis.pop("yolo_ocr_fallback", None)
        analysis.pop("in_hub_twin", None)
        analysis.pop("in_hub_twin_checked", None)
    if primary_candidate_char_target(vision) is not None:
        analysis["use_char_target"] = use_char_target
    else:
        analysis.pop("use_char_target", None)
    _persist_analysis_with_tool_calls(
        run_dir,
        analysis_path,
        analysis,
        event=event,
        event_index=event_index,
    )

    report_path = run_dir / "report.json"
    report = read_json(report_path, {})
    if not isinstance(report, dict):
        report = {}
    _rebuild_report_instructions(run_dir, report)
    write_json(report_path, report)
    write_recording_html_from_run(run_dir, update_index=False)

    return {
        "instruction": rebuilt,
        "cursor_xy": list(event.cursor_xy) if event.cursor_xy else None,
        "primary_index": 0,
        "candidate_count": len(new_candidates),
    }


def zip_run_report_to_bug_share(
    runs_root: Path,
    run_id: str,
    dest_dir: Path | None = None,
) -> Path:
    """Zip one run folder and copy the archive to the bug-report share.

    Returns the destination ``.zip`` path. Raises ``ValueError`` for invalid ids
    and ``OSError`` when the share/path is unreachable or not writable.
    """
    target = resolve_deletable_run_folder(runs_root, run_id)
    dest_root = Path(dest_dir) if dest_dir is not None else BUG_REPORT_SHARE_DIR
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"bug share not reachable: {dest_root} ({exc})") from exc

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_name = f"{run_id}_{stamp}.zip"
    dest_path = dest_root / dest_name

    with tempfile.TemporaryDirectory(prefix="cua-bug-") as tmp:
        archive_base = Path(tmp) / run_id
        zip_path = Path(
            shutil.make_archive(
                str(archive_base),
                "zip",
                root_dir=str(target.parent),
                base_dir=target.name,
            )
        )
        try:
            shutil.copy2(zip_path, dest_path)
        except OSError as exc:
            raise OSError(f"failed to copy zip to bug share: {dest_path} ({exc})") from exc

    return dest_path


def _make_handler(runs_root: Path) -> type[SimpleHTTPRequestHandler]:
    root = runs_root.resolve()
    allowed_roots = _static_allowed_roots(root)
    denied_path = str((root / ".runs-report-denied" / "missing").resolve())

    class RunsReportHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(root), **kwargs)

        def translate_path(self, path: str) -> str:  # noqa: A003
            translated = Path(super().translate_path(path)).resolve()
            for allowed in allowed_roots:
                try:
                    translated.relative_to(allowed)
                except ValueError:
                    continue
                return str(translated)
            return denied_path

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            # Keep hub console quiet during normal browsing.
            return

        def handle(self) -> None:  # noqa: A003
            try:
                super().handle()
            except ConnectionError:
                # Browser closed the socket after the handler finished the
                # mutation (common on Windows while a large delete was in flight).
                return

        def do_GET(self) -> None:  # noqa: N802
            self._refresh_requested_session_html()
            super().do_GET()

        def do_HEAD(self) -> None:  # noqa: N802
            self._refresh_requested_session_html()
            super().do_HEAD()

        def _refresh_requested_session_html(self) -> None:
            parsed = urlparse(self.path)
            if Path(unquote(parsed.path)).name != "session_steps.html":
                return
            try:
                translated = Path(self.translate_path(parsed.path))
            except (OSError, ValueError):
                return
            if translated.name != "session_steps.html":
                return
            try:
                refresh_session_html_if_stale(translated.parent)
            except (OSError, ValueError):
                return

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            delete_match = _DELETE_PATH_RE.fullmatch(path)
            bug_match = _BUG_PATH_RE.fullmatch(path)
            landmarks_match = _LANDMARKS_PATH_RE.fullmatch(path)
            event_text_match = _EVENT_TEXT_PATH_RE.fullmatch(path)
            event_outcome_match = _EVENT_EXPECTED_OUTCOME_PATH_RE.fullmatch(path)
            event_verify_match = _EVENT_VERIFY_CONDITIONS_PATH_RE.fullmatch(path)
            recording_verifications_match = _RECORDING_VERIFICATIONS_PATH_RE.fullmatch(path)
            event_instruction_match = _EVENT_INSTRUCTION_PATH_RE.fullmatch(path)
            event_char_target_match = _EVENT_CHAR_TARGET_PATH_RE.fullmatch(path)
            event_step_fail_policy_match = _EVENT_STEP_FAIL_POLICY_PATH_RE.fullmatch(path)
            event_yolo_ocr_match = _EVENT_YOLO_OCR_PATH_RE.fullmatch(path)
            event_pick_target_match = _EVENT_PICK_TARGET_PATH_RE.fullmatch(path)
            event_delete_match = _EVENT_DELETE_PATH_RE.fullmatch(path)
            events_bulk_delete_match = _EVENTS_BULK_DELETE_PATH_RE.fullmatch(path)
            event_add_match = _EVENT_ADD_PATH_RE.fullmatch(path)

            if delete_match is not None:
                run_id = delete_match.group(1)
                try:
                    deleted = delete_run_report_folder(root, run_id)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "deleted": deleted.name})
                return

            if bug_match is not None:
                run_id = bug_match.group(1)
                try:
                    dest = zip_run_report_to_bug_share(root, run_id)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(
                    200,
                    {"ok": True, "run_id": run_id, "copied_to": str(dest)},
                )
                return

            rename_match = _RENAME_PATH_RE.fullmatch(path)
            if rename_match is not None:
                run_id = rename_match.group(1)
                try:
                    body = self._read_json_body()
                    result = rename_recording_folder(
                        root, run_id, body.get("name")
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            rebuild_match = _REBUILD_PATH_RE.fullmatch(path)
            if rebuild_match is not None:
                run_id = rebuild_match.group(1)
                try:
                    result = rebuild_recording_html_report(root, run_id)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if landmarks_match is not None:
                run_id = landmarks_match.group(1)
                event_index_raw = landmarks_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_landmarks(
                        root,
                        run_id,
                        event_index,
                        selected=body.get("selected"),
                        selected_end=body.get("selected_end"),
                        primary_index=body.get("primary_index"),
                        primary_end_index=body.get("primary_end_index"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_text_match is not None:
                run_id = event_text_match.group(1)
                event_index_raw = event_text_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_text(
                        root,
                        run_id,
                        event_index,
                        text=body.get("text"),
                        source=body.get("source"),
                        choice_text=body.get("choice_text"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_outcome_match is not None:
                run_id = event_outcome_match.group(1)
                event_index_raw = event_outcome_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_expected_outcome(
                        root,
                        run_id,
                        event_index,
                        expected_outcome=body.get("expected_outcome"),
                        use_expected_outcome=body.get("use_expected_outcome"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_verify_match is not None:
                run_id = event_verify_match.group(1)
                event_index_raw = event_verify_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_verify_conditions(
                        root,
                        run_id,
                        event_index,
                        disabled=body.get("disabled"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if recording_verifications_match is not None:
                run_id = recording_verifications_match.group(1)
                try:
                    body = self._read_json_body()
                    result = apply_recording_verifications(
                        root,
                        run_id,
                        enabled=body.get("enabled"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_instruction_match is not None:
                run_id = event_instruction_match.group(1)
                event_index_raw = event_instruction_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_instruction(
                        root,
                        run_id,
                        event_index,
                        instruction=body.get("instruction"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_char_target_match is not None:
                run_id = event_char_target_match.group(1)
                event_index_raw = event_char_target_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_char_target(
                        root,
                        run_id,
                        event_index,
                        use_char_target=body.get("use_char_target"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_step_fail_policy_match is not None:
                run_id = event_step_fail_policy_match.group(1)
                event_index_raw = event_step_fail_policy_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_step_fail_policy(
                        root,
                        run_id,
                        event_index,
                        skip_on_fail=body.get("skip_on_fail"),
                        continue_only_on_fail=body.get("continue_only_on_fail"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_yolo_ocr_match is not None:
                run_id = event_yolo_ocr_match.group(1)
                event_index_raw = event_yolo_ocr_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    result = rerun_recording_event_yolo_ocr(root, run_id, event_index)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except RuntimeError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_pick_target_match is not None:
                run_id = event_pick_target_match.group(1)
                event_index_raw = event_pick_target_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = pick_recording_event_target(
                        root,
                        run_id,
                        event_index,
                        primary_index=body.get("primary_index"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except RuntimeError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_add_match is not None:
                run_id = event_add_match.group(1)
                try:
                    body = self._read_json_body()
                    result = add_recording_event(
                        root,
                        run_id,
                        kind=body.get("kind"),
                        after_event_index=body.get("after_event_index"),
                        instruction=body.get("instruction"),
                        expected_outcome=body.get("expected_outcome"),
                        text=body.get("text"),
                        key=body.get("key"),
                        keys=body.get("keys"),
                        scroll_delta=body.get("scroll_delta"),
                        duration_seconds=body.get("duration_seconds"),
                        presence=body.get("presence"),
                        then_action=body.get("then_action"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if events_bulk_delete_match is not None:
                run_id = events_bulk_delete_match.group(1)
                try:
                    body = self._read_json_body()
                    raw_indices = body.get("event_indices")
                    if not isinstance(raw_indices, list):
                        raise ValueError("event_indices must be a list")
                    event_indices: list[int] = []
                    for item in raw_indices:
                        if isinstance(item, bool) or not isinstance(item, int):
                            raise ValueError("invalid event index")
                        event_indices.append(item)
                    result = delete_recording_events(root, run_id, event_indices)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_delete_match is not None:
                run_id = event_delete_match.group(1)
                event_index_raw = event_delete_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    result = delete_recording_event(root, run_id, event_index)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            self._send_json(404, {"ok": False, "error": "not found"})

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise ValueError("invalid content length") from exc
            if length < 0 or length > 1_000_000:
                raise ValueError("invalid content length")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("invalid json body") from exc
            if not isinstance(payload, dict):
                raise ValueError("json body must be an object")
            return payload

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return RunsReportHandler
