"""Idle ElementFromPoint probes and UIA path readiness."""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any

from cua_mcp.geometry import point_in_rect_xywh
from src.recorder.capture._constants import (
    _IDLE_EFP_DEBOUNCE_S,
    _IDLE_EFP_DEBOUNCE_GREEN_S,
    _EFP_UNSET,
)
from src.recorder.capture.records import (
    _DeferredCaptureJob,
)


class IdleEfpMixin:
    """Idle ElementFromPoint probes and UIA path readiness."""


    def _cancel_idle_efp_timer_locked(self) -> None:
        timer = self._idle_efp_timer
        self._idle_efp_timer = None
        if timer is not None:
            timer.cancel()

    def _bump_idle_efp_generation_locked(self) -> int:
        self._idle_efp_generation += 1
        return int(self._idle_efp_generation)

    def _idle_efp_same_leaf_bbox_locked(self, x: int, y: int) -> bool:
        """True when ``(x, y)`` is still inside the last UIA-hub-openable EFP bbox.

        Caller holds ``_lock``. Used to skip mouse-move re-probes inside an
        Excel cell, File-tab button, or ``Position`` thumb; force-refresh
        bypasses this.

        When the cursor is over a shell/WinUI flyout but idle EFP is the
        content behind it (Explorer Items View punch-through), return False
        so the LED re-probes the popup instead of keeping the huge host bbox.
        """
        from src.recorder.uia_probe import (
            efp_payload_belongs_to_flyout,
            efp_payload_is_behind_flyout_fallthrough,
            efp_payload_is_child_hosting_container,
            efp_payload_opens_uia_hub,
            efp_payload_screen_bbox_xywh,
            flyout_hwnd_at_point,
        )

        payload = self._idle_efp_payload
        if not efp_payload_opens_uia_hub(payload):
            return False
        assert isinstance(payload, dict)
        # Untyped elements (e.g. top-level Window with control_type=None) and
        # child-hosting containers (e.g. browser document / pane) can span the
        # entire viewport; never suppress idle re-probes across them.
        if (
            not str(payload.get("control_type") or "").strip()
            or efp_payload_is_child_hosting_container(payload)
        ):
            return False
        bbox = efp_payload_screen_bbox_xywh(payload)
        if bbox is None:
            return False
        if not point_in_rect_xywh(int(x), int(y), bbox):
            return False
        flyout_hwnd = flyout_hwnd_at_point(int(x), int(y))
        if flyout_hwnd is not None and (
            efp_payload_is_behind_flyout_fallthrough(payload, flyout_hwnd)
            or not efp_payload_belongs_to_flyout(payload)
        ):
            return False
        return True

    def _schedule_idle_efp(self, x: int, y: int, *, force: bool = False) -> None:
        """Debounce ElementFromPoint for the LED label. Hook-safe (timer only).

        When ``force`` is False and the cursor remains inside a UIA-hub-openable
        idle EFP bbox, skip cancel/bump/timer so the LED label does not clear
        to pending and COM is not re-probed.
        """
        with self._lock:
            if not self._accepting_input or self._finalizing:
                return
            if not force and self._idle_efp_same_leaf_bbox_locked(int(x), int(y)):
                return
            self._cancel_idle_efp_timer_locked()
            generation = self._bump_idle_efp_generation_locked()
            self._uia_status_efp_pending = False
            # Prior timer-fire / queued probe is now stale — drop EFP activity.
            clear_efp_bg = "EFP" in self._uia_bg_active
            delay_s = (
                _IDLE_EFP_DEBOUNCE_GREEN_S
                if str(self._uia_status_state) == "green"
                else _IDLE_EFP_DEBOUNCE_S
            )
            timer = threading.Timer(
                float(delay_s),
                self._idle_efp_timer_fired,
                args=(generation, int(x), int(y)),
            )
            timer.daemon = True
            self._idle_efp_timer = timer
        timer.start()
        if clear_efp_bg:
            self._emit_uia_status(bg_remove="EFP")

    def _idle_efp_timer_fired(self, generation: int, x: int, y: int) -> None:
        with self._lock:
            if not self._accepting_input or self._finalizing:
                return
            if int(generation) != int(self._idle_efp_generation):
                return
            self._idle_efp_timer = None
        # Clear stale Name/Value while the worker probe is pending (overlay "…").
        self._emit_uia_status(
            efp_name="",
            efp_value="",
            efp_control_type="",
            efp_scroll="",
            efp_pending=True,
            efp_parent="",
            bg_add="EFP",
        )
        self._enqueue(
            _DeferredCaptureJob(
                action="idle_efp",
                cursor_xy=(int(x), int(y)),
                meta={"generation": int(generation)},
            )
        )

    def _coalesce_idle_efp_job(
        self, first: _DeferredCaptureJob
    ) -> _DeferredCaptureJob:
        """Drain queued idle_efp jobs; keep the newest and requeue the rest."""
        latest = first
        deferred: list[object] = []
        while True:
            try:
                item = self._event_queue.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, _DeferredCaptureJob) and item.action == "idle_efp":
                latest = item
                continue
            deferred.append(item)
        for item in deferred:
            self._event_queue.put(item)
        return latest

    def _uia_path_ready_at_cursor(
        self,
        cursor_xy: tuple[int, int] | None,
        *,
        efp_payload: dict[str, Any] | None | object = _EFP_UNSET,
    ) -> bool:
        """True when idle/press EFP alone can open a UIA hub (LED green).

        Matches analysis ``_press_efp_opens_uia_hub``: labeled leaf / cell, or
        WinForms ``Position`` thumb with bbox — no covering FindAll walk.
        """
        if cursor_xy is None:
            return False
        if efp_payload is _EFP_UNSET:
            with self._lock:
                efp_payload = self._idle_efp_payload
        from src.recorder.uia_probe import efp_payload_opens_uia_hub

        return efp_payload_opens_uia_hub(
            efp_payload if isinstance(efp_payload, dict) else None
        )

    def _emit_uia_path_readiness(
        self,
        *,
        cursor_xy: tuple[int, int] | None = None,
        efp_name: str | None = None,
        efp_value: str | None = None,
        efp_control_type: str | None = None,
        after_index: int | None | object = _EFP_UNSET,
        bg_remove: str | None = None,
        efp_payload: dict[str, Any] | None | object = _EFP_UNSET,
    ) -> None:
        """Paint green when EFP alone can open a UIA hub (hub-openable leaf).

        EFP Name/Value is a live cursor preview on any LED color. Red updates
        the LED only and does not clear a just-probed label.
        """
        with self._lock:
            if cursor_xy is None:
                cursor_xy = self._idle_efp_cursor_xy
            if efp_name is None:
                efp_name = self._idle_efp_probed_name
            if efp_value is None:
                efp_value = self._idle_efp_probed_value
            if efp_control_type is None:
                efp_control_type = self._idle_efp_probed_control_type
            if efp_payload is _EFP_UNSET:
                efp_payload = self._idle_efp_payload

        efp_parent = self._led_efp_parent(
            efp_payload=efp_payload if isinstance(efp_payload, dict) else None
        )
        ready = self._uia_path_ready_at_cursor(
            cursor_xy,
            efp_payload=efp_payload if efp_payload is not _EFP_UNSET else _EFP_UNSET,
        )
        if ready:
            self._emit_uia_status(
                state="green",
                after_index=after_index,
                efp_name=efp_name or "",
                efp_value=efp_value or "",
                efp_control_type=efp_control_type or "",
                efp_pending=False,
                efp_parent=efp_parent,
                bg_remove=bg_remove,
            )
        else:
            self._emit_uia_status(
                state="red",
                after_index=after_index,
                efp_pending=False,
                efp_parent=efp_parent,
                bg_remove=bg_remove,
            )

    def _log_idle_efp_probe(
        self,
        *,
        run_dir: Path | None,
        generation: int,
        cursor_xy: tuple[int, int] | None,
        payload: dict[str, Any] | None,
    ) -> None:
        """Append LED idle-probe Name/Value to record.log (grep ``element_from_point idle``)."""
        if run_dir is None:
            return
        if cursor_xy is None:
            self._log(
                run_dir,
                f"element_from_point idle generation={int(generation)} "
                f"xy=None name='' value='' cleared=1",
            )
            return
        x, y = int(cursor_xy[0]), int(cursor_xy[1])
        name = ""
        value = ""
        bbox = None
        control_type = None
        efp_s = None
        if isinstance(payload, dict):
            name = str(payload.get("name") or "").strip()
            value = str(payload.get("value") or "").strip()
            bbox = payload.get("bbox")
            control_type = payload.get("control_type")
            efp_s = payload.get("element_from_point_s")
        self._log(
            run_dir,
            f"element_from_point idle generation={int(generation)} "
            f"xy=({x},{y}) element_from_point_s={efp_s} "
            f"name={name!r} value={value!r} "
            f"bbox={bbox!r} control_type={control_type!r}",
        )

    def _worker_idle_efp(self, job: _DeferredCaptureJob) -> None:
        """Idle EFP probe for the LED label, then green/red from usable leaf."""
        job = self._coalesce_idle_efp_job(job)
        meta = job.meta if isinstance(job.meta, dict) else {}
        try:
            generation = int(meta.get("generation") or 0)
        except (TypeError, ValueError):
            generation = 0
        cursor = job.cursor_xy
        if cursor is None:
            with self._lock:
                run_dir = self._run_dir
                self._idle_efp_cursor_xy = None
                self._idle_efp_probed_name = ""
                self._idle_efp_probed_value = ""
                self._idle_efp_probed_control_type = ""
                self._idle_efp_payload = None
            self._log_idle_efp_probe(
                run_dir=run_dir,
                generation=generation,
                cursor_xy=None,
                payload=None,
            )
            self._emit_uia_status(
                efp_name="",
                efp_value="",
                efp_control_type="",
                efp_scroll="",
                efp_pending=False,
                efp_parent="",
                bg_remove="EFP",
            )
            return
        with self._lock:
            if generation != int(self._idle_efp_generation):
                stale_before_probe = True
                run_dir = self._run_dir
            else:
                stale_before_probe = False
                run_dir = self._run_dir
        if stale_before_probe:
            self._emit_uia_status(bg_remove="EFP")
            return
        from src.recorder.uia_probe import (
            efp_payload_looks_like_scrollbar,
            element_from_point_name_value,
        )

        payload = element_from_point_name_value(int(cursor[0]), int(cursor[1]))
        with self._lock:
            if generation != int(self._idle_efp_generation):
                stale_after_probe = True
            else:
                stale_after_probe = False
                run_dir = self._run_dir
        if stale_after_probe:
            self._emit_uia_status(bg_remove="EFP")
            return
        name = ""
        value = ""
        control_type = ""
        stored: dict[str, Any] | None = None
        if isinstance(payload, dict):
            name = str(payload.get("name") or "").strip()
            value = str(payload.get("value") or "").strip()
            control_type = str(payload.get("control_type") or "").strip()
            if name or value or self._efp_payload_is_empty_leaf_sidecar(payload):
                stored = dict(payload)
        scroll_label = ""
        scroll_gate = stored if isinstance(stored, dict) else {
            "name": name,
            "value": value,
            "control_type": control_type,
        }
        if efp_payload_looks_like_scrollbar(scroll_gate):
            from src.recorder.verify_signals import (
                format_scroll_percent_label,
                read_uia_fields,
            )

            try:
                fields = read_uia_fields(
                    cursor_xy=(int(cursor[0]), int(cursor[1])),
                    want_control=False,
                    want_focused=False,
                    want_scroll=True,
                )
            except Exception:
                fields = {}
            with self._lock:
                stale_after_scroll = generation != int(self._idle_efp_generation)
            if stale_after_scroll:
                self._emit_uia_status(bg_remove="EFP")
                return
            if isinstance(fields, dict):
                source = fields.get("scroll_source")
                scroll_label = format_scroll_percent_label(
                    fields.get("scroll"),
                    source=str(source) if isinstance(source, str) else None,
                )
                if scroll_label and isinstance(stored, dict):
                    stored = dict(stored)
                    stored["scroll"] = fields.get("scroll")
                    stored["scroll_label"] = scroll_label
                    if isinstance(source, str) and source.strip():
                        stored["scroll_source"] = source.strip()
        with self._lock:
            self._idle_efp_cursor_xy = (int(cursor[0]), int(cursor[1]))
            self._idle_efp_probed_name = name
            self._idle_efp_probed_value = value
            self._idle_efp_probed_control_type = control_type
            self._idle_efp_payload = stored
        self._log_idle_efp_probe(
            run_dir=run_dir,
            generation=generation,
            cursor_xy=(int(cursor[0]), int(cursor[1])),
            payload=payload if isinstance(payload, dict) else None,
        )
        cursor_xy = (int(cursor[0]), int(cursor[1]))
        efp_parent = self._led_efp_parent(efp_payload=stored)
        self._emit_uia_status(
            efp_name=name,
            efp_value=value,
            efp_control_type=control_type,
            efp_scroll=scroll_label,
            efp_pending=False,
            efp_parent=efp_parent,
            bg_remove="EFP",
        )
        with self._lock:
            if generation != int(self._idle_efp_generation):
                return
        self._emit_uia_path_readiness(
            cursor_xy=cursor_xy,
            efp_name=name,
            efp_value=value,
            efp_control_type=control_type,
            efp_payload=stored,
        )
