"""Run folder operations: delete, rename, rebuild HTML, index refresh, bug-share zip."""

from __future__ import annotations

import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from src.common.session_html import (
    write_recording_html_from_run,
    write_runs_index_html,
)
from src.common.runs_report_server._constants import (
    _RUN_ID_ILLEGAL_RE,
    _RUN_ID_MAX_LEN,
    BUG_REPORT_SHARE_DIR,
)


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
