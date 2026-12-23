"""ElementFromPoint at a press and the press scroll-before latch."""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Any

from cua_mcp.geometry import point_in_rect_xywh
from src.recorder.verify_signals import (
    latest_scroll_host,
    latest_scroll_observation,
    read_scroll_sample,
)
from src.recorder.window_snapshot import (
    ClickWindowInfo,
    resolve_click_window,
)
from src.recorder.capture._constants import (
    _IDLE_EFP_PRESS_MAX_DIST_PX,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
    _QueuedEvent,
)
from src.recorder.capture.scroll_signals import (
    _without_scroll_fields,
    _efp_scroll_axis,
    _normalize_scroll_axes,
    _merge_scroll_into_signals,
)


class PressEfpMixin:
    """ElementFromPoint at a press and the press scroll-before latch."""


    def _click_window_payload_at(self, x: int, y: int) -> ClickWindowInfo | None:
        """Resolve press-time window under the cursor (screen coords)."""
        try:
            return resolve_click_window(int(x), int(y))
        except Exception:
            return None

    def _foreground_hwnd(self) -> int:
        if os.name != "nt":
            return 0
        try:
            return int(ctypes.windll.user32.GetForegroundWindow() or 0)
        except Exception:
            return 0

    def _release_uia_notify_slot(self, event_index: int) -> None:
        """Decrement pending UIA wait; notify vision when the last slot clears."""
        with self._lock:
            left = self._uia_notify_wait.get(event_index, 0) - 1
            if left <= 0:
                self._uia_notify_wait.pop(event_index, None)
                event = next(
                    (ev for ev in self._events if ev.index == event_index),
                    None,
                )
            else:
                self._uia_notify_wait[event_index] = left
                event = None
        if event is not None and event.kind != "text_input":
            self._notify_event(event)

    def _release_drag_uia_notify(self, item: _QueuedEvent) -> None:
        """Clear one notify slot after drag window-step finished (end_uia unused)."""
        if item.kind != "drag":
            return
        self._release_uia_notify_slot(item.event_index)


    def _idle_efp_payload_near_press_locked(
        self,
        x: int,
        y: int,
    ) -> dict[str, Any] | None:
        """Copy idle EFP when probe xy is near press or press is in leaf bbox.

        Caller holds ``_lock``. The 12px probe-distance rule still applies.
        When the idle payload has a screen xywh ``bbox``, a press inside that
        leaf also latches (click stayed on the same control the LED named).
        """
        payload = self._idle_efp_payload
        if not self._efp_payload_usable(payload):
            return None
        cursor = self._idle_efp_cursor_xy
        if cursor is None:
            return None
        assert isinstance(payload, dict)
        dx = int(cursor[0]) - int(x)
        dy = int(cursor[1]) - int(y)
        if (dx * dx + dy * dy) <= (_IDLE_EFP_PRESS_MAX_DIST_PX ** 2):
            return dict(payload)
        # Child-hosting containers (e.g. browser document / pane) and untyped
        # elements (e.g. top-level Window with control_type=None) can span the
        # whole viewport; do not reuse a distant idle hover just because the
        # bbox still contains the press.
        from src.recorder.uia_probe import efp_payload_is_child_hosting_container

        if (
            not str(payload.get("control_type") or "").strip()
            or efp_payload_is_child_hosting_container(payload)
        ):
            return None
        raw_bbox = payload.get("bbox")
        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
            try:
                bbox = (
                    int(raw_bbox[0]),
                    int(raw_bbox[1]),
                    int(raw_bbox[2]),
                    int(raw_bbox[3]),
                )
            except (TypeError, ValueError):
                return None
            if bbox[2] > 0 and bbox[3] > 0 and point_in_rect_xywh(int(x), int(y), bbox):
                return dict(payload)
        return None

    def _resolve_press_element_from_point(
        self,
        live: dict[str, Any] | None,
        idle: dict[str, Any] | None,
        *,
        run_dir: Path | None = None,
        press_seq: int | None = None,
        cursor_xy: tuple[int, int] | None = None,
        uia_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Prefer near-press idle EFP when live Name/Value diverges.

        Live wins when names match or idle was not latched near the press.
        ``uia_snapshot`` is ignored (recording no longer attaches FindAll).
        """
        _ = uia_snapshot
        idle_ok = self._efp_payload_usable(idle)
        live_ok = self._efp_payload_usable(live)
        idle_name, idle_value = self._efp_name_value_pair(idle)
        live_name, live_value = self._efp_name_value_pair(live)
        source = "live"
        chosen: dict[str, Any] | None
        if idle_ok and (not live_ok or (live_name, live_value) != (idle_name, idle_value)):
            source = "idle_only" if not live_ok else "idle_fallback"
            chosen = dict(idle) if isinstance(idle, dict) else None
        elif live_ok:
            source = "live"
            chosen = dict(live) if isinstance(live, dict) else None
        else:
            source = "live"
            chosen = live if isinstance(live, dict) else None
        if run_dir is not None:
            xy = ""
            if cursor_xy is not None:
                xy = f" xy=({int(cursor_xy[0])},{int(cursor_xy[1])})"
            where = f"press_seq={press_seq}" if press_seq is not None else "press"
            self._log(
                run_dir,
                f"element_from_point {where}{xy} source={source} "
                f"live_name={live_name!r} live_value={live_value!r} "
                f"idle_name={idle_name!r} idle_value={idle_value!r}",
            )
        return chosen

    def _probe_element_from_point_at(
        self,
        cursor_xy: tuple[int, int] | None,
        *,
        run_dir: Path | None = None,
        press_seq: int | None = None,
        event_index: int | None = None,
    ) -> dict[str, Any] | None:
        """ElementFromPoint Name/Value (+elapsed) off the hook for tool args."""
        if cursor_xy is None:
            return None
        from src.recorder.uia_probe import element_from_point_name_value

        x = int(cursor_xy[0])
        y = int(cursor_xy[1])
        try:
            payload = element_from_point_name_value(x, y)
        except Exception as exc:
            if run_dir is not None:
                where = (
                    f"event={event_index}"
                    if event_index is not None
                    else f"press_seq={press_seq}"
                )
                self._log(
                    run_dir,
                    f"element_from_point {where} xy=({x},{y}) "
                    f"failed {type(exc).__name__}: {exc}",
                )
            return None
        if run_dir is not None and isinstance(payload, dict):
            where = (
                f"event={event_index}"
                if event_index is not None
                else f"press_seq={press_seq}"
            )
            efp_s = payload.get("element_from_point_s")
            name = payload.get("name")
            value = payload.get("value")
            bbox = payload.get("bbox")
            control_type = payload.get("control_type")
            self._log(
                run_dir,
                f"element_from_point {where} xy=({x},{y}) "
                f"element_from_point_s={efp_s} "
                f"name={name!r} value={value!r} "
                f"bbox={bbox!r} control_type={control_type!r}",
            )
        return payload if isinstance(payload, dict) else None

    def _latch_press_scroll_before(
        self,
        job: _DeferredCaptureJob,
        efp: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Read the pressed scrollbar's value when idle EFP did not latch one.

        The idle probe can miss a fast press (debounce) or land on a groove
        button, and the settle cache then holds another bar's value. A before
        on the wrong axis shares no axis with the after-sample, so no scroll
        assertion is stored. Read the press pin now and replace that stale value.
        """
        if job.press_seq is None or job.cursor_xy is None:
            return efp
        from src.recorder.uia_probe import efp_payload_looks_like_scrollbar

        looks_scrollbar = isinstance(efp, dict) and efp_payload_looks_like_scrollbar(efp)
        # A press whose ElementFromPoint timed out has no name/type at all. The
        # settle cache's scroll then belongs to whatever was hovered earlier.
        unknown_target = not looks_scrollbar and not (
            isinstance(efp, dict)
            and any(
                efp.get(key)
                for key in ("name", "value", "control_type", "parents")
            )
        )
        if not looks_scrollbar and not unknown_target:
            return efp
        axis = _efp_scroll_axis(efp)
        with self._lock:
            held = self._left_press_signals.get(job.press_seq)
        have = _normalize_scroll_axes(
            held.get("scroll") if isinstance(held, dict) else None
        )
        efp_have = _normalize_scroll_axes(efp.get("scroll")) if isinstance(efp, dict) else {}
        efp_matches = bool(efp_have) and (axis is None or axis in efp_have)
        held_matches = bool(have) and looks_scrollbar and (axis is None or axis in have)
        pin = (int(job.cursor_xy[0]), int(job.cursor_xy[1]))
        # Reads that completed before the press cost no UIA call. The press
        # worker can run many seconds late, so bound by the press time.
        press_wall = (
            time.time() - (time.monotonic() - job.action_monotonic)
            if job.action_monotonic is not None
            else None
        )
        # A read taken before the previous release may predate that gesture's
        # drag (the bar has moved since), so only newer reads can be a before.
        prior_release: float | None = None
        if press_wall is not None:
            with self._lock:
                recent_releases = [
                    w
                    for w in self._left_release_walls
                    if press_wall - 30.0 < w < press_wall
                ]
            prior_release = max(recent_releases) if recent_releases else None
        observed = latest_scroll_observation(
            [pin],
            not_before=(
                prior_release
                if prior_release is not None
                else (press_wall - 30.0) if press_wall is not None else None
            ),
            # A read that completes after the mouse-down may have sampled the
            # thumb mid-drag (the UIA queue delays when a read really runs).
            not_after=press_wall,
            axes={axis} if axis else None,
        )
        if observed is None and (efp_matches or held_matches) and prior_release is None:
            # The press payload / settle cache already names this bar, and no
            # completed read is newer. After a recent gesture they may predate it.
            return efp
        if observed is not None:
            # The idle EFP payload and settle cache can predate the previous
            # drag of this bar. Every read records an observation, so the
            # newest one near the press is at least as new as either.
            sample = {"scroll": observed[0]}
            if observed[1]:
                sample["scroll_source"] = observed[1]
            press_host = latest_scroll_host(
                [pin],
                not_before=(
                    prior_release
                    if prior_release is not None
                    else (press_wall - 30.0) if press_wall is not None else None
                ),
                not_after=press_wall,
                axes=set(observed[0]),
            )
            if press_host is not None:
                sample["scroll_host"] = press_host
        elif looks_scrollbar:
            try:
                sample = read_scroll_sample(cursor_xy=pin)
            except Exception:
                sample = {}
        else:
            sample = {}
        axes = _normalize_scroll_axes(
            sample.get("scroll") if isinstance(sample, dict) else None
        )
        usable = bool(axes) and (axis is None or axis in axes)
        if not looks_scrollbar and not usable:
            return efp
        source = sample.get("scroll_source") if isinstance(sample, dict) else None
        sample_host = sample.get("scroll_host") if isinstance(sample, dict) else None
        with self._lock:
            signals = dict(self._left_press_signals.get(job.press_seq) or {})
            # A held value on another axis is stale; drop it either way.
            signals = _without_scroll_fields(signals) or {}
            if usable:
                signals = (
                    _merge_scroll_into_signals(
                        signals,
                        axes,
                        scroll_source=str(source) if isinstance(source, str) else None,
                        scroll_host=(
                            sample_host if isinstance(sample_host, dict) else None
                        ),
                    )
                    or signals
                )
            self._left_press_signals[job.press_seq] = signals
            if self._left_press_seq == job.press_seq:
                self._pending_signals_before = signals
        if not usable:
            return efp
        target = observed[3] if observed is not None else None
        from src.recorder.uia_probe import efp_scrollbar_parent_bbox_xywh

        bar_bbox = (
            efp_scrollbar_parent_bbox_xywh(target) if isinstance(target, dict) else None
        )
        # The read may have been taken elsewhere along the bar (or on another
        # bar); only adopt its target when the press is inside that bar.
        fill_target = (
            unknown_target
            and bar_bbox is not None
            and bar_bbox[0] <= pin[0] <= bar_bbox[0] + bar_bbox[2]
            and bar_bbox[1] <= pin[1] <= bar_bbox[1] + bar_bbox[3]
        )
        if not isinstance(efp, dict) and not fill_target:
            return efp
        out = dict(efp) if isinstance(efp, dict) else {}
        out["scroll"] = axes
        if isinstance(source, str) and source.strip():
            out["scroll_source"] = source.strip()
        if fill_target:
            # The press EFP timed out, but a completed read near the press
            # already found the scrollbar part. Use it as the press target so
            # the step is still a UIA scrollbar drag, not a pixel offset.
            leaf_bbox = target.get("bbox")
            on_leaf = (
                isinstance(leaf_bbox, (list, tuple))
                and len(leaf_bbox) >= 4
                and int(leaf_bbox[0]) <= pin[0] <= int(leaf_bbox[0]) + int(leaf_bbox[2])
                and int(leaf_bbox[1]) <= pin[1] <= int(leaf_bbox[1]) + int(leaf_bbox[3])
            )
            for key in ("name", "value", "control_type", "parents"):
                if target.get(key):
                    out[key] = target[key]
            # The hub gate needs a leaf bbox. A groove press is not on the
            # thumb the read found, so fall back to the bar it sits in.
            out["bbox"] = list(leaf_bbox) if on_leaf else list(bar_bbox)
        return out
