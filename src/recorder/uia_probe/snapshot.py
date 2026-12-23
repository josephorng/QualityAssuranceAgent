"""Whole-screen and hover-subtree UIA snapshots."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from typing import Any

from src.recorder.focus_point import (
    _com_release,
)
from src.recorder.uia_probe._constants import (
    RectXywh,
    ScreenXyxy,
    LabeledScreenXyxy,
    LabeledRectXywh,
    UIA_CONTROL_TYPE_SUFFIX,
)
from src.recorder.uia_probe._types import (
    WalkBudgets,
)
from src.recorder.uia_probe.labels import (
    canonicalize_uia_shell_status_label,
    unpack_uia_labeled,
)
from src.recorder.uia_probe.rect_filters import (
    filter_uia_input_rects,
    filter_uia_scrollbar_rects,
    filter_uia_labeled_text_rects,
    _window_screen_xywh,
)
from src.recorder.uia_probe.timing import (
    bind_findall_timing,
    attach_findall_timing,
    _merge_findall_timing_fields,
)
from src.recorder.uia_probe.snapshot_labels import (
    efp_cover_label_from_payload,
    snapshot_efp_label_covered,
)
from src.recorder.uia_probe.element_from_point import (
    _element_from_point_name_value_impl,
)
from src.recorder.uia_probe.com_core import (
    _coinitialize_uia,
    _create_uia_automation,
    _element_from_handle,
    _element_from_point,
    _climb_hover_findall_root,
)
from src.recorder.uia_probe.walk import (
    default_walk_budgets,
    hover_walk_budgets,
    hover_cursor_roi_half_px,
    cursor_roi_clip_xyxy,
    snapshot_uia_timeouts_for_budgets,
)
from src.recorder.uia_probe.enumeration import (
    _clip_xyxy_for_root,
    enumerate_edit_document_scrollbar_screen,
)


# One FindAll snapshot at a time across seed/settle/hover callers.
_SNAPSHOT_FINDALL_LOCK = threading.Lock()
# Set while a gated snapshot owns the lock (inner UIA-worker reentry skips).
_SNAPSHOT_FINDALL_BUSY = False


def _refetch_and_enrich_uia_snapshot(
    hwnd: int,
    snapshot: dict[str, Any] | None,
    *,
    cursor_xy: tuple[int, int],
    budgets: WalkBudgets | None,
    cursor_roi_half_px: int | None = None,
) -> dict[str, Any] | None:
    """One cursor-climbed FindAll refetch when EFP names an uncovered leaf.

    Sparse nearby landmarks are filled at analysis via YOLO/OCR peer merge,
    not by folding EFP probes into FindAll ``texts``. Runs on the UIA worker
    thread only.
    """
    if not isinstance(snapshot, dict):
        return snapshot
    try:
        cx, cy = int(cursor_xy[0]), int(cursor_xy[1])
    except (TypeError, ValueError, IndexError):
        return snapshot

    efp = _element_from_point_name_value_impl(cx, cy)
    efp_label = efp_cover_label_from_payload(efp)
    out: dict[str, Any] = dict(snapshot)

    if efp_label:
        covered = snapshot_efp_label_covered(out, (cx, cy), efp_label)
        if not covered:
            started = time.perf_counter()
            with bind_findall_timing() as samples:
                refetched = _snapshot_uia_screen_impl(
                    int(hwnd),
                    cursor_xy=(cx, cy),
                    budgets=budgets,
                    cursor_roi_half_px=cursor_roi_half_px,
                )
            timed = attach_findall_timing(
                refetched if isinstance(refetched, dict) else None,
                samples,
                wall_s=time.perf_counter() - started,
            )
            if isinstance(timed, dict):
                merged = _merge_findall_timing_fields(out, timed)
                # Prefer refetch leaf lists; keep summed timing on merged.
                for key in ("texts", "inputs", "scrollbars", "input_labels", "window"):
                    if key in timed:
                        merged[key] = timed[key]
                merged["findall_refetch"] = 1
                out = merged
    return out


def _snapshot_dict_from_lists(
    hwnd: int,
    inputs: list[ScreenXyxy],
    scrollbars: list[ScreenXyxy],
    labeled: list[LabeledScreenXyxy],
    input_labels: list[str] | None = None,
) -> dict[str, object]:
    window = _window_screen_xywh(int(hwnd))
    texts: list[dict[str, object]] = []
    for item in labeled:
        box, label, control_type = unpack_uia_labeled(item)
        text = canonicalize_uia_shell_status_label(label)
        if not text:
            continue
        entry: dict[str, object] = {"bbox": [int(v) for v in box], "text": text}
        if control_type:
            entry["control_type"] = control_type
        texts.append(entry)
    labels = list(input_labels or [])
    while len(labels) < len(inputs):
        labels.append("")
    labels = labels[: len(inputs)]
    out: dict[str, object] = {
        "window": [int(v) for v in window] if window is not None else None,
        "inputs": [[int(v) for v in box] for box in inputs],
        "scrollbars": [[int(v) for v in box] for box in scrollbars],
        "texts": texts,
    }
    if any(str(label or "").strip() for label in labels):
        out["input_labels"] = [str(label or "") for label in labels]
    return out


def _snapshot_uia_screen_impl(
    hwnd: int,
    *,
    cursor_xy: tuple[int, int] | None = None,
    budgets: WalkBudgets | None = None,
    cursor_roi_half_px: int | None = None,
) -> dict[str, object] | None:
    """Climb from cursor when given, then budgeted walk under the local root.

    When ``cursor_roi_half_px`` is set with ``cursor_xy``, the walk clip is
    intersected with a cursor-centered ROI (hover warm path).
    """
    if os.name != "nt" or not int(hwnd or 0):
        return None
    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return None
    automation: ctypes.c_void_p | None = None
    point_el: ctypes.c_void_p | None = None
    climb_root: ctypes.c_void_p | None = None
    try:
        automation = _create_uia_automation()
        if automation is None:
            return None
        root: ctypes.c_void_p | None = None
        point: tuple[int, int] | None = None
        if cursor_xy is not None:
            point = (int(cursor_xy[0]), int(cursor_xy[1]))
            point_el = _element_from_point(automation, point[0], point[1])
            window = _window_screen_xywh(int(hwnd))
            window_area = 0
            if window is not None:
                window_area = max(0, int(window[2]) * int(window[3]))
            if point_el is not None and window_area > 0:
                climb_root = _climb_hover_findall_root(
                    automation,
                    point_el,
                    top_hwnd=int(hwnd),
                    window_area=window_area,
                )
            root = climb_root
        if root is None:
            root = _element_from_handle(automation, int(hwnd))
            climb_root = root
        if root is None:
            return None
        clip_xyxy: ScreenXyxy | None = None
        if point is not None and cursor_roi_half_px is not None:
            root_clip = _clip_xyxy_for_root(root, int(hwnd))
            clip_xyxy = cursor_roi_clip_xyxy(
                point,
                half_px=int(cursor_roi_half_px),
                clamp_to=root_clip,
            )
        inputs, scrollbars, labeled, input_labels = (
            enumerate_edit_document_scrollbar_screen(
                int(hwnd),
                root_element=root,
                automation=automation,
                cursor_xy=point,
                budgets=budgets,
                clip_xyxy=clip_xyxy,
            )
        )
        return _snapshot_dict_from_lists(
            int(hwnd), inputs, scrollbars, labeled, input_labels
        )
    except Exception:
        return None
    finally:
        _com_release(climb_root)
        _com_release(point_el)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def snapshot_uia_screen(
    hwnd: int,
    *,
    cursor_xy: tuple[int, int] | None = None,
    budgets: WalkBudgets | None = None,
    enrich: bool = True,
    wait: bool = True,
    cursor_roi_half_px: int | None = None,
) -> dict[str, object] | None:
    """Budgeted UIA walk under ``hwnd`` (optional cursor climb) for analysis.

    Called after settle on the window-step thread (and once at recording seed).
    Returns ``None`` when the hwnd cannot be queried. An empty tree is still a
    snapshot (analysis must not FindAll again). Marshals onto the UIA worker
    thread when not already running there.

    Successful snapshots include ``findall_s`` (and usually ``findall_count``);
    truncated walks also stamp ``walk_truncated`` / ``walk_stop_reason``.

    When ``cursor_xy`` is set and ``enrich`` is true, an EFP cover miss triggers
    one cursor-climbed FindAll refetch (``findall_refetch=1``). Sparse nearby
    fill is left to analysis YOLO/OCR peer merge, not recording-time EFP scans.

    Only one gated FindAll runs at a time. ``wait=True`` (settle/seed/typing)
    blocks until the lock is free. ``wait=False`` (hover) returns ``None``
    immediately when another FindAll is in flight. Cursor enrich refetch uses
    ``_snapshot_uia_screen_impl`` directly so it does not re-enter this gate;
    a UIA-worker call that somehow re-enters while busy runs without
    re-acquiring the lock.

    ``cursor_roi_half_px`` (hover) intersects the walk clip with a cursor ROI.
    """
    if os.name != "nt" or not int(hwnd or 0):
        return None
    from src.recorder.uia_thread import uia_call, uia_worker_is_current_thread

    effective_budgets = budgets or default_walk_budgets()
    use_enrich = bool(enrich and cursor_xy is not None)
    roi_half = (
        int(cursor_roi_half_px)
        if cursor_roi_half_px is not None
        else None
    )

    def _run() -> dict[str, object] | None:
        started = time.perf_counter()
        with bind_findall_timing() as samples:
            if cursor_xy is not None:
                snap = _snapshot_uia_screen_impl(
                    int(hwnd),
                    cursor_xy=cursor_xy,
                    budgets=effective_budgets,
                    cursor_roi_half_px=roi_half,
                )
            else:
                try:
                    inputs, scrollbars, labeled, input_labels = (
                        enumerate_edit_document_scrollbar_screen(
                            int(hwnd),
                            cursor_xy=None,
                            budgets=effective_budgets,
                        )
                    )
                except Exception:
                    snap = None
                else:
                    snap = _snapshot_dict_from_lists(
                        int(hwnd), inputs, scrollbars, labeled, input_labels
                    )
        timed = attach_findall_timing(
            snap if isinstance(snap, dict) else None,
            samples,
            wall_s=time.perf_counter() - started,
        )
        if use_enrich and isinstance(timed, dict):
            return _refetch_and_enrich_uia_snapshot(
                int(hwnd),
                timed,
                cursor_xy=(int(cursor_xy[0]), int(cursor_xy[1])),
                budgets=effective_budgets,
                cursor_roi_half_px=roi_half,
            )
        return timed

    timeout_s = snapshot_uia_timeouts_for_budgets(
        effective_budgets,
        enrich=use_enrich,
    )

    global _SNAPSHOT_FINDALL_BUSY
    # Inner reentry on the UIA worker (should be rare; enrich uses _impl).
    if uia_worker_is_current_thread() and _SNAPSHOT_FINDALL_BUSY:
        try:
            return _run()
        except Exception:
            return None

    if wait:
        _SNAPSHOT_FINDALL_LOCK.acquire()
        acquired = True
    else:
        acquired = _SNAPSHOT_FINDALL_LOCK.acquire(blocking=False)
        if not acquired:
            return None
    _SNAPSHOT_FINDALL_BUSY = True
    try:
        try:
            return uia_call(_run, timeout_s=timeout_s)
        except Exception:
            return None
    finally:
        _SNAPSHOT_FINDALL_BUSY = False
        if acquired:
            _SNAPSHOT_FINDALL_LOCK.release()


def snapshot_uia_hover_subtree(
    hwnd: int,
    x: int,
    y: int,
) -> dict[str, object] | None:
    """Hover warm-up: ElementFromPoint climb, then budgeted ControlView walk.

    Uses tighter hover hit/node/time caps and a cursor-centered ROI clip so
    idle warm-ups stay fast. Snapshot ``window`` / boxes stay in screen space
    under the top-level ``hwnd``. Returns ``None`` when UIA cannot be created,
    another FindAll is already in flight (``wait=False``), or the outer walk
    times out; an empty tree is still a snapshot dict.
    """
    return snapshot_uia_screen(
        int(hwnd),
        cursor_xy=(int(x), int(y)),
        budgets=hover_walk_budgets(),
        cursor_roi_half_px=hover_cursor_roi_half_px(),
        wait=False,
    )


def _snapshot_xyxy_list(raw: object) -> list[ScreenXyxy]:
    if not isinstance(raw, list):
        return []
    out: list[ScreenXyxy] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 4:
            out.append((int(item[0]), int(item[1]), int(item[2]), int(item[3])))
    return out


def coerce_uia_input_xywh(item: object) -> tuple[RectXywh, str]:
    """Unpack a bare xywh or labeled input row into ``(box, label)``."""
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        first = item[0]
        if isinstance(first, (list, tuple)) and len(first) == 4:
            box, label, _control_type = unpack_uia_labeled(item)
            return box, str(label or "")
    if isinstance(item, (list, tuple)) and len(item) == 4:
        try:
            return (
                (int(item[0]), int(item[1]), int(item[2]), int(item[3])),
                "",
            )
        except (TypeError, ValueError):
            return (0, 0, 0, 0), ""
    return (0, 0, 0, 0), ""


def uia_snapshot_image_local(
    snapshot: dict[str, object],
    *,
    monitor_offset: tuple[int, int],
    image_w: int,
    image_h: int,
    ocr_roi: RectXywh | None = None,
    ocr_roi_pad: int = 0,
    window_screen_xywh: RectXywh | None = None,
) -> tuple[
    list[LabeledRectXywh] | list[RectXywh] | None,
    list[RectXywh] | None,
    list[LabeledRectXywh],
]:
    """Convert a click-time snapshot to image-local boxes. Does not call FindAll.

    Empty input/scrollbar lists become ``None`` so YOLO/Hough refine still runs.
    Labeled texts stay a list (possibly empty). When ``input_labels`` are present,
    inputs are returned as ``LabeledRectXywh`` rows (control_type ``\"\"``).
    """
    window_raw = snapshot.get("window")
    window = window_screen_xywh
    if isinstance(window_raw, (list, tuple)) and len(window_raw) == 4:
        window = (
            int(window_raw[0]),
            int(window_raw[1]),
            int(window_raw[2]),
            int(window_raw[3]),
        )
    if window is None:
        return None, None, []
    filter_kwargs = dict(
        window_screen_xywh=window,
        monitor_offset=monitor_offset,
        image_w=image_w,
        image_h=image_h,
        ocr_roi=ocr_roi,
        ocr_roi_pad=ocr_roi_pad,
    )
    texts_raw = snapshot.get("texts")
    labeled: list[LabeledScreenXyxy] = []
    if isinstance(texts_raw, list):
        for item in texts_raw:
            if not isinstance(item, dict):
                continue
            box = item.get("bbox")
            text = canonicalize_uia_shell_status_label(item.get("text"))
            control_type = str(item.get("control_type") or "").strip()
            if control_type not in UIA_CONTROL_TYPE_SUFFIX:
                control_type = ""
            if not text or not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            labeled.append(
                (
                    (int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                    text,
                    control_type,
                )
            )
    input_screen = _snapshot_xyxy_list(snapshot.get("inputs"))
    labels_raw = snapshot.get("input_labels")
    input_labels: list[str] = []
    if isinstance(labels_raw, list):
        input_labels = [str(item or "") for item in labels_raw]
    while len(input_labels) < len(input_screen):
        input_labels.append("")
    has_input_labels = any(str(label or "").strip() for label in input_labels)
    labeled_out: list[LabeledRectXywh] = []
    bare_out: list[RectXywh] = []
    for index, screen_box in enumerate(input_screen):
        kept = filter_uia_input_rects(
            [screen_box],
            drop_container_inputs=True,
            **filter_kwargs,
        )
        if not kept:
            continue
        local_box = kept[0]
        bare_out.append(local_box)
        labeled_out.append((local_box, input_labels[index], ""))
    if has_input_labels:
        inputs: list[LabeledRectXywh] | list[RectXywh] | None = (
            labeled_out or None
        )
    else:
        inputs = bare_out or None
    scrollbars = filter_uia_scrollbar_rects(
        _snapshot_xyxy_list(snapshot.get("scrollbars")), **filter_kwargs
    )
    texts = filter_uia_labeled_text_rects(labeled, **filter_kwargs)
    return (inputs, scrollbars or None, texts)
