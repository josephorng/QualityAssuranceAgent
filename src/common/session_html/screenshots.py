"""Resolve screenshots and bake focus/target/landmark overlays onto them."""

from __future__ import annotations

import os
from html import escape
from pathlib import Path
from typing import Any



def _resolve_run_screenshot(raw: str | None, run_root: Path) -> Path | None:
    """Resolve a ``hand.csv`` screenshot path to an existing file, regardless of cwd.

    Stored paths may be absolute or relative to the repo root (the app's working directory),
    e.g. ``runs/<run_id>/eye/<file>.png``. Returns ``None`` when no candidate exists.
    """
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate
        # Relocated run folders leave absolute paths to another machine/cwd.
        if candidate.name:
            remapped = run_root / "eye" / candidate.name
            if remapped.is_file():
                return remapped
        return None
    repo_root = run_root.parent.parent
    for resolved in (repo_root / candidate, run_root / "eye" / candidate.name):
        if resolved.is_file():
            return resolved
    return None


def _recording_roots_for_remap(run_root: Path) -> list[Path]:
    """Candidate ``recordings`` roots when remapping absolute paths from other machines."""
    roots: list[Path] = []
    parent = run_root.parent
    # Typical layout: <repo>/runs/<run_id> → <repo>/recordings
    roots.append(parent.parent / "recordings")
    # When runs and recordings are siblings under the same parent already named runs.
    if parent.name.lower() != "recordings":
        roots.append(parent / "recordings")
    try:
        from src.common.settings import resolve_recordings_dir

        roots.append(resolve_recordings_dir())
    except Exception:
        pass
    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


def _resolve_baseline_screenshot(raw: str | None, run_root: Path) -> Path | None:
    """Resolve a recording after-baseline path for session HTML.

    Handles absolute paths that still exist, paths under the run's ``eye/`` folder,
    and relocated machine paths that still contain ``recordings/<id>/screenshots/...``.
    """
    if not raw or not str(raw).strip():
        return None
    text = str(raw).strip()
    found = _resolve_run_screenshot(text, run_root)
    if found is not None:
        return found
    candidate = Path(text)
    if candidate.is_file():
        return candidate
    parts = candidate.parts
    for index, part in enumerate(parts):
        if part.lower() != "recordings" or index + 1 >= len(parts):
            continue
        relative = Path(*parts[index + 1 :])
        for recordings_root in _recording_roots_for_remap(run_root):
            mapped = recordings_root / relative
            if mapped.is_file():
                return mapped
        break
    if candidate.name:
        for recordings_root in _recording_roots_for_remap(run_root):
            if not recordings_root.is_dir():
                continue
            # Last resort: basename under any recording's screenshots folder.
            for shot in recordings_root.glob(f"*/screenshots/{candidate.name}"):
                if shot.is_file():
                    return shot
    return None


def _relative_img_src(screenshot: Path | None, run_root: Path) -> str | None:
    """Return an ``<img src>`` value relative to the HTML file (which lives in ``run_root``)."""
    if screenshot is None:
        return None
    resolved = screenshot.resolve()
    run_resolved = run_root.resolve()
    try:
        rel = resolved.relative_to(run_resolved)
        return str(rel).replace("\\", "/")
    except ValueError:
        pass
    # Prefer a relative path for siblings (e.g. ``../recordings/...``) so HTTP report
    # serving from the common parent works; fall back to file:// across drives.
    try:
        return Path(os.path.relpath(resolved, run_resolved)).as_posix()
    except ValueError:
        return resolved.as_uri()


def _parse_focus_rect(raw: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    except (TypeError, ValueError):
        return None


def _local_screen_rect_from_event(
    event: dict[str, Any],
    rect: tuple[int, int, int, int],
    *,
    use_end: bool,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = rect
    offset = event.get("end_monitor_offset") if use_end else event.get("monitor_offset")
    if use_end and not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        offset = event.get("monitor_offset")
    ox = oy = 0
    if isinstance(offset, (list, tuple)) and len(offset) == 2:
        try:
            ox, oy = int(offset[0]), int(offset[1])
        except (TypeError, ValueError):
            ox = oy = 0
    return left - ox, top - oy, right - ox, bottom - oy


def _local_focus_rect_from_event(
    event: dict[str, Any],
    *,
    use_end: bool,
) -> tuple[int, int, int, int] | None:
    parsed = _parse_focus_rect(event.get("focus_rect"))
    if parsed is None:
        return None
    return _local_screen_rect_from_event(event, parsed, use_end=use_end)


def _rect_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    rect: tuple[int, int, int, int] | None,
    *,
    use_end: bool = False,
) -> tuple[int, int, int, int] | None:
    """Map a screen LTRB into the screenshot's pixel space."""
    if event is None or screenshot is None or rect is None:
        return None
    if "screenshots" in {part.lower() for part in screenshot.parts}:
        return _local_screen_rect_from_event(event, rect, use_end=use_end)
    return rect


def _focus_rect_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    *,
    use_end: bool = False,
) -> tuple[int, int, int, int] | None:
    """Map ``focus_rect`` into the screenshot's pixel space.

    Recording monitor shots use monitor-local coords. Live eye / full-desktop
    shots keep screen coords so a dual-monitor capture still lines up.
    """
    if event is None:
        return None
    return _rect_for_screenshot(
        event,
        screenshot,
        _parse_focus_rect(event.get("focus_rect")),
        use_end=use_end,
    )


def _foreground_rect_from_event_signals(
    event: dict[str, Any] | None,
    *,
    after: bool,
    run_root: Path | None = None,
) -> tuple[int, int, int, int] | None:
    """Display-only foreground window LTRB from ``window_snapshot_debug`` signals."""
    if event is None:
        return None
    debug = event.get("window_snapshot_debug")
    if not isinstance(debug, dict):
        return None
    if run_root is not None:
        from src.recorder.models import hydrate_window_snapshot_debug

        raw_index = event.get("index")
        if isinstance(raw_index, int):
            hydrated = hydrate_window_snapshot_debug(run_root, raw_index, debug)
            if isinstance(hydrated, dict):
                debug = hydrated
    signals = debug.get("signals_after" if after else "signals_before")
    if not isinstance(signals, dict):
        return None
    return _parse_focus_rect(signals.get("foreground_rect"))


def _foreground_rect_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    *,
    after: bool,
    use_end: bool = False,
    run_root: Path | None = None,
) -> tuple[int, int, int, int] | None:
    return _rect_for_screenshot(
        event,
        screenshot,
        _foreground_rect_from_event_signals(event, after=after, run_root=run_root),
        use_end=use_end,
    )


def _landmark_overlay_cache_key(landmarks: list[dict[str, Any]] | None) -> str:
    if not landmarks:
        return ""
    parts: list[str] = []
    for item in landmarks:
        if not isinstance(item, dict):
            continue
        rect = item.get("rect")
        parts.append(
            f"{item.get('label')}|{item.get('side')}|{rect}"
        )
    return ";".join(parts)


def _peer_rects_cache_key(
    peer_rects: list[tuple[int, int, int, int]] | None,
) -> str:
    if not peer_rects:
        return ""
    return ";".join(str(rect) for rect in peer_rects)


def _ensure_focus_rect_annotated_image(
    screenshot: Path,
    focus_rect: tuple[int, int, int, int] | None = None,
    *,
    run_root: Path,
    cursor_xy: tuple[int, int] | None = None,
    foreground_rect: tuple[int, int, int, int] | None = None,
    target_rect: tuple[int, int, int, int] | None = None,
    peer_rects: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> Path | None:
    """Bake focus / foreground / target / peer / landmark overlays under ``focus_rect_debug``."""
    import hashlib

    from src.common.io_utils import imread_bgr, imwrite_bgr
    from src.recorder.text_resolve import draw_focus_rect_bgr

    if (
        focus_rect is None
        and foreground_rect is None
        and target_rect is None
        and not peer_rects
        and not landmarks
    ):
        return None
    try:
        mtime_ns = screenshot.stat().st_mtime_ns
    except OSError:
        return None
    cursor_key = ""
    if cursor_xy is not None:
        cursor_key = f"|{int(cursor_xy[0])},{int(cursor_xy[1])}"
    landmark_key = _landmark_overlay_cache_key(landmarks)
    peer_key = _peer_rects_cache_key(peer_rects)
    # v3: also mark every same-class input/scrollbar peer.
    digest = hashlib.sha1(
        (
            f"{screenshot.resolve()}|{mtime_ns}|{focus_rect}|{foreground_rect}"
            f"|{target_rect}|{peer_key}|{landmark_key}{cursor_key}|overlay_v3"
        ).encode("utf-8")
    ).hexdigest()[:16]
    dest = Path(run_root) / "focus_rect_debug" / f"{screenshot.stem}_{digest}.png"
    if dest.is_file():
        return dest
    bgr = imread_bgr(screenshot)
    if bgr is None:
        return None
    annotated = draw_focus_rect_bgr(
        bgr,
        focus_rect,
        cursor_local=cursor_xy,
        foreground_rect_local=foreground_rect,
        target_rect_local=target_rect,
        peer_rects_local=peer_rects,
        landmarks=landmarks,
    )
    if not imwrite_bgr(dest, annotated):
        return None
    return dest


def _display_screenshot_with_focus_rect(
    screenshot: Path | None,
    run_root: Path,
    *,
    focus_rect: tuple[int, int, int, int] | None = None,
    cursor_xy: tuple[int, int] | None = None,
    foreground_rect: tuple[int, int, int, int] | None = None,
    target_rect: tuple[int, int, int, int] | None = None,
    peer_rects: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> Path | None:
    if screenshot is None:
        return None
    if (
        focus_rect is None
        and foreground_rect is None
        and target_rect is None
        and not peer_rects
        and not landmarks
    ):
        return screenshot
    annotated = _ensure_focus_rect_annotated_image(
        screenshot,
        focus_rect,
        run_root=run_root,
        cursor_xy=cursor_xy,
        foreground_rect=foreground_rect,
        target_rect=target_rect,
        peer_rects=peer_rects,
        landmarks=landmarks,
    )
    return annotated if annotated is not None else screenshot


def _cursor_xy_from_event(event: dict[str, Any] | None) -> tuple[int, int] | None:
    if event is None:
        return None
    cursor = event.get("cursor_xy")
    if not isinstance(cursor, (list, tuple)) or len(cursor) != 2:
        return None
    try:
        return int(cursor[0]), int(cursor[1])
    except (TypeError, ValueError):
        return None


def _monitor_offset_xy(
    event: dict[str, Any] | None,
    *,
    use_end: bool = False,
) -> tuple[int, int]:
    if event is None:
        return 0, 0
    offset = event.get("end_monitor_offset") if use_end else event.get("monitor_offset")
    if use_end and not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        offset = event.get("monitor_offset")
    if isinstance(offset, (list, tuple)) and len(offset) == 2:
        try:
            return int(offset[0]), int(offset[1])
        except (TypeError, ValueError):
            return 0, 0
    return 0, 0


def _shift_rect_ltrb(
    rect: tuple[int, int, int, int],
    dx: int,
    dy: int,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = rect
    return left + dx, top + dy, right + dx, bottom + dy


def _shift_landmark_overlays(
    landmarks: list[dict[str, Any]],
    dx: int,
    dy: int,
) -> list[dict[str, Any]]:
    if dx == 0 and dy == 0:
        return landmarks
    shifted: list[dict[str, Any]] = []
    for item in landmarks:
        if not isinstance(item, dict):
            continue
        rect = item.get("rect")
        if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
            continue
        try:
            ltrb = (
                int(rect[0]),
                int(rect[1]),
                int(rect[2]),
                int(rect[3]),
            )
        except (TypeError, ValueError):
            continue
        shifted.append(
            {
                "label": item.get("label"),
                "side": item.get("side"),
                "rect": _shift_rect_ltrb(ltrb, dx, dy),
            }
        )
    return shifted


def _shift_peer_rects(
    peer_rects: list[tuple[int, int, int, int]],
    dx: int,
    dy: int,
) -> list[tuple[int, int, int, int]]:
    if dx == 0 and dy == 0:
        return list(peer_rects)
    return [_shift_rect_ltrb(rect, dx, dy) for rect in peer_rects]


def _target_bbox_xywh_from_args(args: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(args, dict):
        return None
    raw = args.get("target_bbox")
    if isinstance(raw, dict):
        try:
            return (
                int(raw["x"]),
                int(raw["y"]),
                int(raw["w"]),
                int(raw["h"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            return int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])
        except (TypeError, ValueError):
            return None
    return None


def _nearby_objects_from_args(args: Any) -> list[Any] | None:
    if not isinstance(args, dict):
        return None
    for key in ("nearby_objects_arg", "nearby_objects"):
        raw = args.get(key)
        if isinstance(raw, list) and raw:
            return raw
    return None


def _cursor_xy_from_args(args: Any) -> tuple[int, int] | None:
    """Live cursor / click point from hand tool args (``x`` / ``y``)."""
    if not isinstance(args, dict):
        return None
    try:
        x = args.get("x")
        y = args.get("y")
        if x is None or y is None:
            return None
        return int(x), int(y)
    except (TypeError, ValueError):
        return None


def _peer_bboxes_xywh_from_args(args: Any) -> list[tuple[int, int, int, int]]:
    if not isinstance(args, dict):
        return []
    raw = args.get("peer_bboxes")
    if not isinstance(raw, list):
        return []
    out: list[tuple[int, int, int, int]] = []
    for item in raw:
        if isinstance(item, dict):
            try:
                out.append(
                    (
                        int(item["x"]),
                        int(item["y"]),
                        int(item["w"]),
                        int(item["h"]),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            try:
                out.append((int(item[0]), int(item[1]), int(item[2]), int(item[3])))
            except (TypeError, ValueError):
                continue
    return out


def _landmarks_from_args(args: Any) -> list[dict[str, Any]]:
    """Live landmark overlays: ``{"label", "side", "rect": LTRB}``."""
    if not isinstance(args, dict):
        return []
    raw = args.get("landmarks")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        rect = item.get("rect")
        if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
            continue
        try:
            ltrb = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        except (TypeError, ValueError):
            continue
        label = item.get("label")
        side = item.get("side")
        out.append(
            {
                "label": label if isinstance(label, str) else "",
                "side": side if isinstance(side, str) else None,
                "rect": list(ltrb),
            }
        )
    return out


_LIVE_MOVE_OVERLAY_ACTIONS = frozenset(
    {
        "move_mouse",
        "move_mouse_visual",
        "drag",
        "drag_to",
    }
)
_LIVE_POINTER_OVERLAY_ACTIONS = frozenset(
    {
        *_LIVE_MOVE_OVERLAY_ACTIONS,
        "click",
        "double_click",
        "right_click",
        "hold",
    }
)
_LIVE_OVERLAY_ARG_KEYS = ("target_bbox", "peer_bboxes", "landmarks")


def _with_prior_live_overlay_args(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Carry move_mouse overlay geometry onto later click rows in the same step."""
    enriched: list[dict[str, Any]] = []
    prior: dict[str, Any] = {}
    for operation in operations:
        if not isinstance(operation, dict):
            enriched.append(operation)
            continue
        action = str(operation.get("action") or "")
        args = operation.get("args")
        args_dict = args if isinstance(args, dict) else {}
        if action in _LIVE_MOVE_OVERLAY_ACTIONS and _target_bbox_xywh_from_args(args_dict):
            prior = {
                key: args_dict[key]
                for key in _LIVE_OVERLAY_ARG_KEYS
                if key in args_dict
            }
            enriched.append(operation)
            continue
        if action in _LIVE_POINTER_OVERLAY_ACTIONS and prior:
            merged = dict(args_dict)
            for key, value in prior.items():
                if key not in merged:
                    merged[key] = value
            enriched.append({**operation, "args": merged})
            continue
        enriched.append(operation)
    return enriched


def _overlay_rects_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    target_local: tuple[int, int, int, int] | None,
    landmarks_local: list[dict[str, Any]],
    peer_rects_local: list[tuple[int, int, int, int]] | None = None,
    *,
    use_end: bool = False,
    as_screen: bool = False,
) -> tuple[
    tuple[int, int, int, int] | None,
    list[dict[str, Any]],
    list[tuple[int, int, int, int]],
]:
    """Map vision-local overlay geometry into the screenshot pixel space.

    YOLO candidate boxes are monitor-local. Recording ``screenshots/`` frames use
    those local coords as-is. Live eye / full-desktop frames need screen coords
    (``local + monitor_offset``), also used when ``as_screen=True``.
    """
    peers_local = list(peer_rects_local or [])
    use_screen = as_screen
    if not use_screen and screenshot is not None:
        use_screen = "screenshots" not in {part.lower() for part in screenshot.parts}
    if not use_screen:
        return target_local, list(landmarks_local), peers_local
    ox, oy = _monitor_offset_xy(event, use_end=use_end)
    target = (
        _shift_rect_ltrb(target_local, ox, oy) if target_local is not None else None
    )
    return (
        target,
        _shift_landmark_overlays(landmarks_local, ox, oy),
        _shift_peer_rects(peers_local, ox, oy),
    )


def _resolve_recording_click_overlays(
    *,
    recording_root: Path,
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    screenshot: Path | None,
    use_end: bool = False,
    as_screen: bool = False,
    nearby_objects: list[Any] | None = None,
) -> tuple[
    tuple[int, int, int, int] | None,
    list[dict[str, Any]],
    list[tuple[int, int, int, int]],
]:
    """Resolve click-target + peer + landmark overlays for a recording pointer event."""
    from src.recorder.models import POINTER_EVENT_KINDS
    from src.recorder.vision_context import (
        drag_end_vision,
        resolve_click_overlay_geometry,
        vision_from_yolo_ocr,
    )

    kind = str(event.get("kind") or "")
    if kind not in POINTER_EVENT_KINDS:
        return None, [], []
    raw_index = event.get("index")
    if not isinstance(raw_index, int) or raw_index <= 0:
        return None, [], []
    instruction = ""
    if isinstance(analysis, dict):
        raw_instruction = analysis.get("instruction")
        if isinstance(raw_instruction, str):
            instruction = raw_instruction
    if use_end and kind == "drag":
        vision = drag_end_vision(recording_root, raw_index)
        location = "終點"
    else:
        vision = vision_from_yolo_ocr(recording_root, raw_index, suffix="")
        location = "起點" if kind == "drag" else "附近"
    target_local, landmarks_local, peers_local = resolve_click_overlay_geometry(
        vision,
        instruction,
        location=location,
        nearby_objects=nearby_objects,
    )
    return _overlay_rects_for_screenshot(
        event,
        screenshot,
        target_local,
        landmarks_local,
        peers_local,
        use_end=use_end,
        as_screen=as_screen,
    )


def _local_cursor_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    *,
    use_end: bool = False,
) -> tuple[int, int] | None:
    """Cursor in the same coordinate space as ``_focus_rect_for_screenshot``."""
    if event is None or screenshot is None:
        return None
    cursor = _cursor_xy_from_event(event)
    if cursor is None:
        return None
    if "screenshots" not in {part.lower() for part in screenshot.parts}:
        return cursor
    offset = event.get("end_monitor_offset") if use_end else event.get("monitor_offset")
    if use_end and not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        offset = event.get("monitor_offset")
    if isinstance(offset, (list, tuple)) and len(offset) == 2:
        try:
            return cursor[0] - int(offset[0]), cursor[1] - int(offset[1])
        except (TypeError, ValueError):
            return cursor
    return cursor


def _render_shot_html(
    label: str,
    screenshot: Path | None,
    run_root: Path,
    *,
    focus_rect_local: tuple[int, int, int, int] | None = None,
    cursor_xy: tuple[int, int] | None = None,
    foreground_rect_local: tuple[int, int, int, int] | None = None,
    target_rect_local: tuple[int, int, int, int] | None = None,
    peer_rects_local: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> str:
    display = _display_screenshot_with_focus_rect(
        screenshot,
        run_root,
        focus_rect=focus_rect_local,
        cursor_xy=cursor_xy,
        foreground_rect=foreground_rect_local,
        target_rect=target_rect_local,
        peer_rects=peer_rects_local,
        landmarks=landmarks,
    )
    src = _relative_img_src(display, run_root)
    if src is None:
        body = '<p class="missing">無螢幕截圖</p>'
    else:
        esc = escape(src, quote=True)
        body = (
            f'<a href="{esc}" target="_blank" rel="noopener">'
            f'<img src="{esc}" alt="{escape(label)}" loading="lazy"></a>'
        )
    return f'<div class="shot"><p class="label">{escape(label)}</p>{body}</div>'
