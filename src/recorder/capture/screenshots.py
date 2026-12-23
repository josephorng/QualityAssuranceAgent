"""Pending screenshot paths, monitor captures, and drag-end screenshots."""

from __future__ import annotations

from pathlib import Path

import mss

from src.eye.capture import capture_all_screens_to_file, resolve_monitor_index
from src.recorder.models import (
    RecordedEvent,
    final_after_screenshot_path,
    screenshot_path_for_event,
    screenshot_path_for_event_end,
)


def _pending_capture_path(run_dir: Path, press_seq: int | None = None) -> Path:
    if press_seq is None:
        return run_dir / "screenshots" / "_pending_capture.jpeg"
    return run_dir / "screenshots" / f"_pending_capture_{int(press_seq)}.jpeg"


def _pending_right_capture_path(run_dir: Path, press_seq: int | None = None) -> Path:
    if press_seq is None:
        return run_dir / "screenshots" / "_pending_right_capture.jpeg"
    return run_dir / "screenshots" / f"_pending_right_capture_{int(press_seq)}.jpeg"


def _pending_pre_type_capture_path(run_dir: Path) -> Path:
    return run_dir / "screenshots" / "_pending_pre_type.jpeg"


def _pending_pre_key_capture_path(run_dir: Path) -> Path:
    return run_dir / "screenshots" / "_pending_pre_key.jpeg"


def _pending_drag_end_capture_path(run_dir: Path, monitor_index: int) -> Path:
    return run_dir / "screenshots" / f"_pending_drag_end_mon{monitor_index}.jpeg"


def _capture_all_monitors_to_pending(
    run_dir: Path,
) -> dict[int, tuple[str, int, tuple[int, int]]]:
    """Capture every physical monitor at mouse-down, before a drag ghost exists."""
    captures: dict[int, tuple[str, int, tuple[int, int]]] = {}
    with mss.mss() as sct:
        for raw_idx in range(1, len(sct.monitors)):
            mon_idx = resolve_monitor_index(sct, raw_idx)
            monitor = sct.monitors[mon_idx]
            dest = _pending_drag_end_capture_path(run_dir, mon_idx)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shot = sct.grab(monitor)
            from PIL import Image

            img = Image.frombytes("RGB", shot.size, shot.rgb)
            img.save(dest, format="JPEG")
            captures[mon_idx] = (
                str(dest),
                mon_idx,
                (int(monitor["left"]), int(monitor["top"])),
            )
    return captures


def _discard_pending_drag_end_capture_files(
    captures: dict[int, tuple[str, int, tuple[int, int]]] | None,
) -> None:
    if not captures:
        return
    for path, _, _ in captures.values():
        pending = Path(path)
        try:
            if pending.is_file():
                pending.unlink()
        except OSError:
            pass


def _finalize_drag_end_screenshot(
    run_dir: Path,
    index: int,
    end_xy: tuple[int, int],
    pending_captures: dict[int, tuple[str, int, tuple[int, int]]] | None,
    *,
    fallback_mon_idx: int,
    fallback_mon_offset: tuple[int, int],
) -> tuple[str, int, tuple[int, int]]:
    """Pick the mouse-down monitor at ``end_xy`` and save it as ``event_{index}_end``.

    Used when the release is on a different monitor from the press shot.
    Same-monitor drops copy the press screenshot instead.
    """
    end_dest = screenshot_path_for_event_end(run_dir, index)
    if not pending_captures:
        try:
            return _capture_screenshot_at_point(end_xy[0], end_xy[1], end_dest)
        except Exception:
            return str(end_dest), fallback_mon_idx, fallback_mon_offset

    raw_idx, _, _, _, _ = _monitor_at_point(end_xy[0], end_xy[1])
    with mss.mss() as sct:
        end_mon_idx = resolve_monitor_index(sct, raw_idx)

    entry = pending_captures.get(end_mon_idx)
    if entry is None:
        try:
            return _capture_screenshot_at_point(end_xy[0], end_xy[1], end_dest)
        except Exception:
            return str(end_dest), fallback_mon_idx, fallback_mon_offset

    src = Path(entry[0])
    end_dest.parent.mkdir(parents=True, exist_ok=True)
    if end_dest.is_file():
        end_dest.unlink()
    if src.is_file():
        src.replace(end_dest)
    else:
        try:
            return _capture_screenshot_at_point(end_xy[0], end_xy[1], end_dest)
        except Exception:
            return str(end_dest), fallback_mon_idx, fallback_mon_offset

    for mon_idx, (path, _, _) in pending_captures.items():
        if mon_idx == end_mon_idx:
            continue
        pending = Path(path)
        if pending.is_file():
            pending.unlink()

    return str(end_dest), entry[1], entry[2]


def _release_monitor_index(end_xy: tuple[int, int]) -> int | None:
    """Resolved mss monitor index under the drag release point."""
    try:
        raw_idx, _, _, _, _ = _monitor_at_point(end_xy[0], end_xy[1])
    except Exception:
        return None
    try:
        with mss.mss() as sct:
            return int(resolve_monitor_index(sct, raw_idx))
    except Exception:
        return int(raw_idx)


def _copy_mouse_down_screenshot_as_drag_end(
    run_dir: Path,
    index: int,
    press_shot_path: str,
    press_mon_idx: int,
    press_mon_offset: tuple[int, int],
) -> tuple[str, int, tuple[int, int]]:
    """Use the mouse-down press frame as the drag end shot (same pixels)."""
    end_dest = screenshot_path_for_event_end(run_dir, index)
    src = Path(press_shot_path)
    end_dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file() and src.resolve() != end_dest.resolve():
        try:
            if end_dest.is_file():
                end_dest.unlink()
        except OSError:
            pass
        import shutil

        shutil.copy2(src, end_dest)
    return str(end_dest), press_mon_idx, press_mon_offset


def _finalize_screenshot(
    run_dir: Path,
    index: int,
    cursor_xy: tuple[int, int],
    pending: tuple[str, int, tuple[int, int]] | None,
) -> tuple[str, int, tuple[int, int]]:
    """Move a pre-captured pending screenshot or capture now into ``event_{index}``."""
    dest = screenshot_path_for_event(run_dir, index)
    if pending is not None:
        src = Path(pending[0])
        if src.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file():
                dest.unlink()
            src.replace(dest)
            return str(dest), pending[1], pending[2]
    try:
        return _capture_screenshot_at_point(cursor_xy[0], cursor_xy[1], dest)
    except Exception:
        return str(dest), 0, (0, 0)


def _monitor_at_point(x: int, y: int) -> tuple[int, int, int, int, int]:
    """Return monitor index, left, top, width, height for a desktop point."""
    with mss.mss() as sct:
        for idx in range(1, len(sct.monitors)):
            mon = sct.monitors[idx]
            left = int(mon["left"])
            top = int(mon["top"])
            width = int(mon["width"])
            height = int(mon["height"])
            if left <= x < left + width and top <= y < top + height:
                return idx, left, top, width, height
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        return (
            1 if len(sct.monitors) > 1 else 0,
            int(mon["left"]),
            int(mon["top"]),
            int(mon["width"]),
            int(mon["height"]),
        )


def _capture_screenshot_at_point(x: int, y: int, dest: Path) -> tuple[str, int, tuple[int, int]]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx, left, top, width, height = _monitor_at_point(x, y)
    with mss.mss() as sct:
        mon_idx = resolve_monitor_index(sct, idx)
        monitor = sct.monitors[mon_idx]
        shot = sct.grab(monitor)
        from PIL import Image

        img = Image.frombytes("RGB", shot.size, shot.rgb)
        img.save(dest, format="JPEG")
        return str(dest), mon_idx, (int(monitor["left"]), int(monitor["top"]))


def capture_final_after_screenshot(
    run_dir: Path,
    events: list[RecordedEvent],
) -> str | None:
    """Capture settled UI after the last action (before the hub window is restored).

    Always grabs the full virtual desktop (all monitors) so playback verification
    matches Eye's multi-monitor live frame. ``events`` is unused (kept for
    call-site compatibility). Returns the saved path, or ``None`` when capture fails.
    """
    _ = events
    dest = final_after_screenshot_path(run_dir)
    try:
        capture_all_screens_to_file(dest)
        return str(dest)
    except Exception:
        return None
