"""Run folder discovery, run report loading, and index-relative links."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

from src.common.script_helper import (
    script_display_name,
)
from src.common.session_report import (
    _queue_script_name_from_run_log,
    _resolve_script_metadata,
    _resolve_started_at_utc,
)
from src.common.session_html._constants import (
    _HTML_NAME,
    _RUN_FOLDER_TS_RE,
)
from src.common.session_html.formatting import (
    runs_index_html_path,
    _timestamp_text,
)


def _format_duration_seconds(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    seconds = max(0.0, float(value))
    if seconds >= 60:
        minutes = int(seconds // 60)
        rem = seconds - minutes * 60
        return f"{minutes}m {rem:.0f}s"
    return f"{seconds:.1f}s"


def _load_run_report(run_root: Path) -> dict[str, Any] | None:
    path = run_root / "report.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _reason_badge_class(reason: str, *, has_failures: bool) -> str:
    if has_failures:
        return "fail"
    normalized = reason.strip().lower()
    if normalized in {"completed", "success", "ok"}:
        return "ok"
    if normalized:
        return "neutral"
    return "neutral"


def _resolve_index_script_name(run_root: Path, report: dict[str, Any] | None) -> str:
    """Prefer the saved instruction/script filename, then smart goal text, then folder name.

    Queue ``run.log`` markers win over ``report.json``: async queue report writes can
    bake the *next* script's ``CUA_SCRIPT_PATH`` into the previous report.
    """

    def _filename_from(payload: dict[str, Any] | None) -> str | None:
        if not isinstance(payload, dict):
            return None
        path = payload.get("script_path")
        if isinstance(path, str) and path.strip():
            return script_display_name(Path(path.strip()))
        name = payload.get("script_name")
        if isinstance(name, str) and name.strip() and name.strip() != "智能模式":
            return name.strip()
        return None

    def _smart_goal_from(payload: dict[str, Any] | None) -> str | None:
        if not isinstance(payload, dict):
            return None
        goal = payload.get("smart_goal")
        if isinstance(goal, str) and goal.strip():
            return goal.strip()
        return None

    queue_name = _queue_script_name_from_run_log(run_root)
    if queue_name:
        return queue_name

    filename = _filename_from(report)
    if filename:
        return filename
    goal = _smart_goal_from(report)
    if goal:
        return goal
    if isinstance(report, dict):
        name = report.get("script_name")
        if isinstance(name, str) and name.strip():
            return name.strip()

    meta = _resolve_script_metadata(run_root)
    filename = _filename_from(meta)
    if filename:
        return filename
    goal = _smart_goal_from(meta)
    if goal:
        return goal
    if meta.get("script_name"):
        return meta["script_name"]

    return run_root.name


def _resolve_index_run_datetime(run_root: Path, report: dict[str, Any] | None) -> str:
    if isinstance(report, dict):
        for key in ("started_at_utc", "generated_at_utc"):
            value = report.get(key)
            if isinstance(value, str) and value.strip():
                formatted = _timestamp_text(value)
                if formatted:
                    return formatted
        steps = report.get("steps")
        if isinstance(steps, list):
            started = _resolve_started_at_utc(run_root, steps)
            if started:
                formatted = _timestamp_text(started)
                if formatted:
                    return formatted

    started = _resolve_started_at_utc(run_root, [])
    if started:
        formatted = _timestamp_text(started)
        if formatted:
            return formatted

    match = _RUN_FOLDER_TS_RE.match(run_root.name)
    if match is not None:
        date_part, time_part = match.groups()
        try:
            dt = datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S").replace(
                tzinfo=timezone.utc
            )
            formatted = _timestamp_text(dt)
            if formatted:
                return formatted
        except ValueError:
            pass

    return "—"


def _sort_attr(value: Any) -> str:
    """Render a ``data-sort`` attribute for client-side table sorting."""
    if value is None:
        return ' data-sort=""'
    if isinstance(value, float):
        text = f"{value:.6f}".rstrip("0").rstrip(".")
    else:
        text = str(value)
    return f' data-sort="{escape(text, quote=True)}"'


def _render_index_row(run_root: Path) -> str:
    run_id = run_root.name
    href = escape(f"{quote(run_id, safe='')}/{_HTML_NAME}", quote=True)
    report = _load_run_report(run_root)
    script_name_raw = _resolve_index_script_name(run_root, report)
    script_name = escape(script_name_raw)
    run_time_raw = _resolve_index_run_datetime(run_root, report)
    run_time = escape(run_time_raw)
    run_id_title = escape(run_id, quote=True)
    summary = report.get("summary") if isinstance(report, dict) else None
    if not isinstance(summary, dict):
        summary = {}

    reason = ""
    if isinstance(report, dict):
        raw_reason = report.get("session_end_reason")
        if isinstance(raw_reason, str):
            reason = raw_reason.strip()

    step_count = summary.get("step_count")
    tool_count = summary.get("tool_call_count")
    failed_steps = summary.get("failed_step_count")
    failed_tools = summary.get("failed_tool_count")
    duration_raw = summary.get("total_duration_seconds")
    duration = _format_duration_seconds(duration_raw)

    failed_step_n = failed_steps if isinstance(failed_steps, int) else 0
    failed_tool_n = failed_tools if isinstance(failed_tools, int) else 0
    has_failures = failed_step_n > 0 or failed_tool_n > 0

    reason_label = escape(reason) if reason else "—"
    reason_class = _reason_badge_class(reason, has_failures=has_failures)
    reason_html = (
        f'<span class="badge {reason_class}">{reason_label}</span>'
        if reason
        else "—"
    )

    def _count_text(value: Any) -> str:
        return escape(str(value)) if isinstance(value, int) else "—"

    duration_sort = (
        float(duration_raw) if isinstance(duration_raw, (int, float)) else None
    )

    script_label = escape(script_name_raw, quote=True)
    return (
        "<tr>"
        f'<td class="select-col" data-label="選取" data-sort="">'
        f'<input type="checkbox" class="select-run" data-run-id="{run_id_title}" '
        f'data-run-label="{script_label}" '
        f'aria-label="選取報告 {run_id_title}"></td>'
        f'<td data-label="執行"{_sort_attr(script_name_raw)}>'
        f'<a href="{href}" title="{run_id_title}">{script_name}</a></td>'
        f'<td data-label="時間"{_sort_attr(run_time_raw)}>{run_time}</td>'
        f'<td data-label="結束原因"{_sort_attr(reason or "")}>{reason_html}</td>'
        f'<td data-label="步驟"{_sort_attr(step_count if isinstance(step_count, int) else None)}>'
        f"{_count_text(step_count)}</td>"
        f'<td data-label="工具"{_sort_attr(tool_count if isinstance(tool_count, int) else None)}>'
        f"{_count_text(tool_count)}</td>"
        f'<td data-label="失敗步驟"'
        f'{_sort_attr(failed_steps if isinstance(failed_steps, int) else None)}>'
        f"{_count_text(failed_steps)}</td>"
        f'<td data-label="失敗工具"'
        f'{_sort_attr(failed_tools if isinstance(failed_tools, int) else None)}>'
        f"{_count_text(failed_tools)}</td>"
        f'<td data-label="耗時"{_sort_attr(duration_sort)}>{escape(duration)}</td>'
        f'<td data-label="操作" class="actions" data-sort="">'
        f'<button type="button" class="bug-run" data-run-id="{run_id_title}" '
        f'data-run-label="{script_label}" '
        f'title="回報 bug" '
        f'aria-label="回報 bug {run_id_title}">🐛</button>'
        f'<button type="button" class="delete-run" data-run-id="{run_id_title}" '
        f'data-run-label="{script_label}" '
        f'title="刪除報告" aria-label="刪除報告 {run_id_title}">🗑</button></td>'
        "</tr>"
    )


def _iter_html_run_dirs(runs_root: Path, *, smart: bool) -> list[Path]:
    if not runs_root.is_dir():
        return []
    found: list[Path] = []
    for child in runs_root.iterdir():
        if not child.is_dir() or _is_recording_run_dir(child):
            continue
        if _is_smart_run_dir(child) != smart:
            continue
        if (child / _HTML_NAME).is_file():
            found.append(child)
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _iter_report_run_dirs(runs_root: Path) -> list[Path]:
    return _iter_html_run_dirs(runs_root, smart=False)


def _iter_smart_report_run_dirs(runs_root: Path) -> list[Path]:
    return _iter_html_run_dirs(runs_root, smart=True)


def _is_recording_run_dir(run_root: Path) -> bool:
    """Recording folders: finished ones have ``session.json``; aborted starts keep ``events/``."""
    root = Path(run_root)
    return (root / "session.json").is_file() or (root / "events").is_dir()


def _is_smart_run_dir(run_root: Path) -> bool:
    if run_root.name.startswith("smart_"):
        return True
    if (run_root / "smart_state.json").is_file():
        return True
    report = _load_run_report(run_root)
    if not isinstance(report, dict):
        return False
    if report.get("run_mode") == "smart":
        return True
    if isinstance(report.get("smart_cycles"), list):
        return True
    goal = report.get("smart_goal")
    return isinstance(goal, str) and bool(goal.strip())


def _iter_recording_source_dirs(runs_root: Path) -> list[Path]:
    if not runs_root.is_dir():
        return []
    found: list[Path] = []
    for child in runs_root.iterdir():
        if child.is_dir() and _is_recording_run_dir(child) and (child / "session.json").is_file():
            found.append(child)
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _iter_recording_report_dirs(runs_root: Path) -> list[Path]:
    """List recording folders for the index, including incomplete/aborted shells.

    Finished recordings usually have ``recording_steps.html``. Aborted starts may
    only have ``events/`` (and optionally ``session.json``); still list them so
    the index delete control can remove the leftover folder.
    """
    if not runs_root.is_dir():
        return []
    found: list[Path] = []
    for child in runs_root.iterdir():
        if child.is_dir() and _is_recording_run_dir(child):
            found.append(child)
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _primary_runs_index_root(reports_dir: Path) -> Path | None:
    """Primary runs dir when ``reports_dir`` is a recordings dir served beside it.

    A recordings dir holds no run reports, so an ``index.html`` written there has
    empty 執行報告 / 智能模式 tabs. When both dirs share a parent that parent is the
    HTTP document root (see ``reports_serve_root``), so the primary runs index is
    reachable from recordings pages and is used instead.
    """
    try:
        from src.common.settings import resolve_recordings_dir, resolve_runs_dir

        runs = resolve_runs_dir()
        recordings = resolve_recordings_dir()
    except Exception:
        return None
    if runs == recordings or runs.parent != recordings.parent:
        return None
    if Path(reports_dir).resolve() != recordings:
        return None
    return runs


def _reports_index_href(run_root: Path, *, fragment: str = "") -> str:
    """Link from a report page to the index that actually lists every report."""
    run_root = Path(run_root).resolve()
    index_dir = _primary_runs_index_root(run_root.parent) or run_root.parent
    href = _href_relative_to_index(runs_index_html_path(index_dir), run_root)
    return f"{href}{fragment}"


def _default_recordings_root_for_index(runs_root: Path) -> Path:
    """When indexing the primary runs dir, also include the configured recordings dir."""
    try:
        from src.common.settings import resolve_recordings_dir, resolve_runs_dir

        if Path(runs_root).resolve() == resolve_runs_dir():
            return resolve_recordings_dir()
    except Exception:
        pass
    return Path(runs_root)


def _merge_recording_report_dirs(
    runs_root: Path, recordings_root: Path
) -> list[Path]:
    by_name: dict[str, Path] = {}
    for root in (Path(runs_root), Path(recordings_root)):
        for child in _iter_recording_report_dirs(root):
            # Prefer the dedicated recordings folder when names collide.
            if child.name not in by_name or root.resolve() == Path(recordings_root).resolve():
                by_name[child.name] = child
    found = list(by_name.values())
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _href_relative_to_index(target: Path, index_dir: Path) -> str:
    """Build a URL-safe relative href from ``index_dir`` to ``target``."""
    rel = Path(os.path.relpath(target, index_dir)).as_posix()
    parts = []
    for part in rel.split("/"):
        if part in {".", ".."}:
            parts.append(part)
        else:
            parts.append(quote(part, safe=""))
    return "/".join(parts)
