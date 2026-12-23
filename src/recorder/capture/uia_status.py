"""UIA status LED updates."""

from __future__ import annotations

from typing import Any

from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.capture._constants import (
    _IDLE_EFP_LABEL_MAX_CHARS,
    _EFP_UNSET,
)


class UiaStatusMixin:
    """UIA status LED updates."""


    def _notify_event(self, event: RecordedEvent) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                pass

    @staticmethod
    def _truncate_uia_status_label(text: str) -> str:
        cleaned = " ".join(str(text or "").split())
        if len(cleaned) <= _IDLE_EFP_LABEL_MAX_CHARS:
            return cleaned
        if _IDLE_EFP_LABEL_MAX_CHARS <= 1:
            return "…"
        return cleaned[: _IDLE_EFP_LABEL_MAX_CHARS - 1] + "…"

    def _led_efp_parent(
        self,
        *,
        efp_payload: dict[str, Any] | None = None,
    ) -> str:
        """Compact parent token for the LED from EFP ``parents`` (or legacy ``parent``)."""
        from src.recorder.uia_probe import (
            format_parent_signature_compact,
            format_parents_chain_compact,
        )

        payload = efp_payload
        if payload is None:
            with self._lock:
                stored = self._idle_efp_payload
            payload = stored if isinstance(stored, dict) else None
        if not isinstance(payload, dict):
            return ""
        if "parents" in payload:
            return format_parents_chain_compact(payload.get("parents"))
        return format_parent_signature_compact(payload.get("parent"))

    def _emit_uia_status(
        self,
        *,
        state: str | None = None,
        pulse: str | None = None,
        after_index: int | None | object = _EFP_UNSET,
        efp_name: str | None | object = _EFP_UNSET,
        efp_value: str | None | object = _EFP_UNSET,
        efp_control_type: str | None | object = _EFP_UNSET,
        efp_scroll: str | None | object = _EFP_UNSET,
        efp_pending: bool | None = None,
        efp_parent: str | None | object = _EFP_UNSET,
        bg_add: str | None = None,
        bg_remove: str | None = None,
        bg_clear: bool = False,
    ) -> None:
        """Publish settle-UIA LED + idle EFP labels. Safe from worker threads.

        ``bg_add`` / ``bg_remove`` / ``bg_clear`` maintain the overlay's
        background-work strip (``EFP``). ``efp_scroll`` is a compact
        ScrollPattern/RangeValue percent label (``V37%``) shown only for
        scrollbar-like leaves. ``efp_parent`` is a compact parent token
        (``⌂`` on UI) from the EFP ``parents`` chain.
        """
        with self._lock:
            bg_changed = False
            if bg_clear:
                if self._uia_bg_active:
                    self._uia_bg_active.clear()
                    bg_changed = True
            if bg_remove:
                kind = str(bg_remove).strip()
                if kind and kind in self._uia_bg_active:
                    self._uia_bg_active.pop(kind, None)
                    bg_changed = True
            if bg_add:
                kind = str(bg_add).strip()
                if kind:
                    # Re-insert so the newest activity sorts last when displayed.
                    if kind not in self._uia_bg_active:
                        bg_changed = True
                    else:
                        # Already present; still move to end for display order.
                        bg_changed = True
                    self._uia_bg_active.pop(kind, None)
                    self._uia_bg_active[kind] = True
            status_changed = False
            if state is not None:
                self._uia_status_state = str(state)
                status_changed = True
            if after_index is not _EFP_UNSET:
                self._uia_status_after_index = (
                    None if after_index is None else int(after_index)  # type: ignore[arg-type]
                )
                status_changed = True
            if efp_name is not _EFP_UNSET:
                self._uia_status_efp_name = self._truncate_uia_status_label(
                    "" if efp_name is None else str(efp_name)
                )
                status_changed = True
            if efp_value is not _EFP_UNSET:
                self._uia_status_efp_value = self._truncate_uia_status_label(
                    "" if efp_value is None else str(efp_value)
                )
                status_changed = True
            if efp_control_type is not _EFP_UNSET:
                # UIA suffix tokens are short; strip only (no Name/Value truncator).
                self._uia_status_efp_control_type = str(
                    "" if efp_control_type is None else efp_control_type
                ).strip()
                status_changed = True
            if efp_scroll is not _EFP_UNSET:
                self._uia_status_efp_scroll = self._truncate_uia_status_label(
                    "" if efp_scroll is None else str(efp_scroll)
                )
                status_changed = True
            if efp_pending is not None:
                self._uia_status_efp_pending = bool(efp_pending)
                status_changed = True
            if efp_parent is not _EFP_UNSET:
                next_efp_parent = self._truncate_uia_status_label(
                    "" if efp_parent is None else str(efp_parent)
                )
                if next_efp_parent != self._uia_status_efp_parent:
                    self._uia_status_efp_parent = next_efp_parent
                    status_changed = True
            if pulse is not None:
                status_changed = True
            # finally-guards often call bg_remove alone; skip no-op publishes.
            if not status_changed and not bg_changed:
                return
            payload = {
                "state": self._uia_status_state,
                "pulse": pulse,
                "after_index": self._uia_status_after_index,
                "efp_name": self._uia_status_efp_name,
                "efp_value": self._uia_status_efp_value,
                "efp_control_type": self._uia_status_efp_control_type,
                "efp_scroll": self._uia_status_efp_scroll,
                "efp_pending": self._uia_status_efp_pending,
                "efp_parent": self._uia_status_efp_parent,
                "bg": list(self._uia_bg_active.keys()),
            }
            callback = self._on_uia_status
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            pass
