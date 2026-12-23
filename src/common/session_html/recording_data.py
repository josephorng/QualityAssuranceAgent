"""Load recording manifests, events, and analyses for the recording page."""

from __future__ import annotations

from datetime import datetime
from math import ceil
from pathlib import Path
from typing import Any

from src.common.script_helper import (
    _load_json_dict,
    recording_event_json_paths,
)
from src.common.session_html._constants import (
    _RECORDING_KIND_LABELS,
)
from src.common.session_html.formatting import (
    _timestamp_text,
)
from src.common.session_html.run_dirs import (
    _resolve_index_run_datetime,
)


def _load_session_manifest(run_root: Path) -> dict[str, Any] | None:
    return _load_json_dict(run_root / "session.json")


def _resolve_recording_screenshot(raw: str | None, run_root: Path) -> Path | None:
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    for resolved in (
        run_root / candidate if not candidate.is_absolute() else None,
        run_root / "screenshots" / candidate.name,
    ):
        if resolved is not None and resolved.is_file():
            return resolved
    return None


def _recording_kind_label(kind: str, click_count: Any = None) -> str:
    if kind == "click":
        try:
            count = int(click_count) if click_count is not None else None
        except (TypeError, ValueError):
            count = None
        if count is not None and count >= 2:
            return f"連按{count}下"
    return _RECORDING_KIND_LABELS.get(kind, kind or "事件")


def _format_xy(value: Any) -> str | None:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return f"({int(value[0])}, {int(value[1])})"
        except (TypeError, ValueError):
            return f"({value[0]}, {value[1]})"
    return None


def _recording_duration_seconds(manifest: dict[str, Any] | None) -> float | None:
    if not isinstance(manifest, dict):
        return None
    started = manifest.get("started_at_utc")
    stopped = manifest.get("stopped_at_utc")
    if not isinstance(started, str) or not isinstance(stopped, str):
        return None
    try:
        start_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
        stop_dt = datetime.fromisoformat(stopped.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (stop_dt - start_dt).total_seconds())


def _resolve_recording_datetime(run_root: Path, manifest: dict[str, Any] | None) -> str:
    if isinstance(manifest, dict):
        for key in ("started_at_utc", "stopped_at_utc"):
            value = manifest.get(key)
            if isinstance(value, str) and value.strip():
                formatted = _timestamp_text(value)
                if formatted:
                    return formatted
    return _resolve_index_run_datetime(run_root, None)


def _load_recording_events(run_root: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in recording_event_json_paths(run_root):
        payload = _load_json_dict(path)
        if payload is not None:
            events.append(payload)
    return events


def _load_recording_analysis(run_root: Path, event_index: int) -> dict[str, Any] | None:
    return _load_json_dict(run_root / "analysis" / f"event_{event_index:03d}.json")


def _recording_elapsed_wait_seconds(
    previous_event: dict[str, Any] | None,
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
) -> int | None:
    """Return ceil'd wait seconds for the gap before ``event``, or ``None``."""
    if previous_event is None:
        return None
    elapsed: float | None = None
    if isinstance(analysis, dict):
        raw = analysis.get("elapsed_since_previous_seconds")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            elapsed = float(raw)
    if elapsed is None:
        prev_ts = previous_event.get("timestamp_utc")
        curr_ts = event.get("timestamp_utc")
        if isinstance(prev_ts, str) and isinstance(curr_ts, str):
            try:
                previous = datetime.fromisoformat(prev_ts.replace("Z", "+00:00"))
                current = datetime.fromisoformat(curr_ts.replace("Z", "+00:00"))
            except ValueError:
                return None
            if previous.tzinfo is None or current.tzinfo is None:
                return None
            delta = (current - previous).total_seconds()
            if delta > 0:
                elapsed = delta
    if elapsed is None or elapsed <= 0:
        return None
    seconds = int(ceil(elapsed))
    return seconds if seconds >= 1 else None
