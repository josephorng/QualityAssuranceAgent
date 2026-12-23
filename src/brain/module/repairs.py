"""Repair a missed verify by setting recorded scroll, combo, or expand state."""

from __future__ import annotations

import asyncio
from typing import Any

from src.common.models import (
    ScriptStepVerifyResult,
)
from src.common.run_control import (
    notify_step_progress,
)
from src.recorder.verify_signals import (
    combo_popup_open_at,
    recorded_scroll_axis_targets,
    set_combo_value,
    set_expand_state,
    set_scroll_percents,
)
from src.recorder.window_snapshot import (
    WindowInfo,
)

from src.brain.module.helpers import (
    _SIGNAL_POLL_MIN_SECONDS,
)


class RepairsMixin:
    """Repair a missed verify by setting recorded scroll, combo, or expand state."""

    async def _retry_set_recorded_scroll(
        self,
        recorded: dict[str, Any],
        *,
        host_only: bool = False,
    ) -> bool:
        """Set UIA scroll percents to the recorded after-values.

        Prefers the last scrollbar-drag pin (track center) so settle/repair
        hits the same scrollable the closed-loop drag used, not a post-release
        arrow/point under the cursor.

        ``host_only`` sets the recorded ``scroll_host`` element only (no pin,
        no pointer); it fails when the host is missing or does not resolve.
        """
        targets = recorded_scroll_axis_targets(recorded.get("scroll"))
        if not targets:
            return False
        if host_only:
            recorded_host = recorded.get("scroll_host")
            if not isinstance(recorded_host, dict) or not recorded_host:
                return False
            try:
                from src.recorder.verify_signals import (
                    scroll_source_uses_absolute_value,
                )

                source = recorded.get("scroll_source")
                return bool(
                    await asyncio.to_thread(
                        set_scroll_percents,
                        vertical=targets.get("vertical"),
                        horizontal=targets.get("horizontal"),
                        absolute_range_value=scroll_source_uses_absolute_value(
                            str(source) if isinstance(source, str) else None
                        ),
                        scroll_host=recorded_host,
                        host_only=True,
                    )
                )
            except Exception as exc:
                self.manager.log_info(f"scroll host-only UIA set failed: {exc}")
                return False
        try:
            from src.recorder.verify_signals import (
                scroll_source_uses_absolute_value,
                scroll_target_xy,
            )

            pin = await asyncio.to_thread(scroll_target_xy)
            source = recorded.get("scroll_source")
            absolute = scroll_source_uses_absolute_value(
                str(source) if isinstance(source, str) else None
            )
            recorded_host = recorded.get("scroll_host")
            # Only passed when recorded, so older predicates call exactly as before.
            host_kwargs: dict[str, Any] = (
                {"scroll_host": recorded_host}
                if isinstance(recorded_host, dict) and recorded_host
                else {}
            )
            return bool(
                await asyncio.to_thread(
                    set_scroll_percents,
                    cursor_xy=pin,
                    vertical=targets.get("vertical"),
                    horizontal=targets.get("horizontal"),
                    absolute_range_value=absolute,
                    **host_kwargs,
                )
            )
        except Exception as exc:
            self.manager.log_info(f"scroll UIA set failed: {exc}")
            return False

    async def _rescue_failed_actor_by_scroll_host(
        self,
        windows_before: list[WindowInfo] | None,
        recorded: dict[str, Any],
        *,
        script_step_index: int,
    ) -> ScriptStepVerifyResult | None:
        """Recover a failed scroll actor by setting the recorded ``scroll_host``.

        The drag/scroll tool could not locate or operate its target (for example
        the scrollbar is hidden or not detected), but the step's recorded
        outcome is a scroll position on a known UIA element. Set that element
        directly, then run the normal recorded verify; the step is rescued only
        when the whole predicate holds. ``None`` means not rescued, and the
        caller falls through to its usual failure handling.
        """
        step_no = script_step_index + 1
        set_ok = await self._retry_set_recorded_scroll(recorded, host_only=True)
        self.manager.log_info(
            f"Script step {step_no} actor failed; scroll_host UIA set "
            f"{'ok' if set_ok else 'failed'}"
        )
        if not set_ok:
            return None
        notify_step_progress("驗證中")
        miss = await self._poll_window_verify(
            windows_before,
            recorded,
            settle_after=float(_SIGNAL_POLL_MIN_SECONDS),
            script_step_index=script_step_index,
        )
        if miss is not None:
            self.manager.log_info(
                f"Script step {step_no} scroll_host rescue not verified: "
                f"{miss.reason}"
            )
            return None
        self.manager.log_info(
            f"Script step {step_no} actor failed but recorded scroll verified "
            "after scroll_host set; advancing"
        )
        return ScriptStepVerifyResult(
            accomplished=True,
            branch="advance",
            target_step=None,
            reason=(
                "Actor failed; recorded scroll position set via scroll_host "
                "and verified."
            ),
        )

    async def _retry_set_recorded_combo(self, recorded: dict[str, Any]) -> bool:
        """Set UIA ComboBox ValuePattern to the recorded after-value.

        Prefers the last combo pin so settle/repair hits the owning host (or
        still-open list item for SelectionItem.Select fallback).
        """
        value = recorded.get("combo_value")
        if not isinstance(value, str):
            return False
        try:
            from src.recorder.verify_signals import last_combo_pin_xy

            pin = last_combo_pin_xy()
            list_item_name = recorded.get("combo_list_item_name")
            _set_result = bool(
                await asyncio.to_thread(
                    set_combo_value,
                    cursor_xy=pin,
                    value=value,
                    list_item_name=(
                        str(list_item_name)
                        if isinstance(list_item_name, str)
                        else None
                    ),
                )
            )
            # ValuePattern.SetValue only changes the text; a WinForms ComboLBox popup
            # stays open and the app never sees a selection. Highlight the list item
            # and press Enter so the popup commits the pick like a real click would.
            if _set_result and combo_popup_open_at(pin):
                await asyncio.to_thread(
                    set_combo_value,
                    cursor_xy=pin,
                    value=value,
                    list_item_name=value,
                    select_only=True,
                )
                if combo_popup_open_at(pin):
                    import pyautogui

                    await asyncio.to_thread(pyautogui.press, "enter")
            return _set_result
        except Exception as exc:
            self.manager.log_info(f"combo UIA set failed: {exc}")
            return False

    async def _retry_set_recorded_expand(self, recorded: dict[str, Any]) -> bool:
        """Set UIA ExpandCollapsePattern to the recorded after-state."""
        target = recorded.get("expand_state")
        if not isinstance(target, str) or target.strip().lower() not in (
            "expanded",
            "collapsed",
        ):
            return False
        try:
            return bool(
                await asyncio.to_thread(
                    set_expand_state,
                    target_state=target.strip().lower(),
                )
            )
        except Exception as exc:
            self.manager.log_info(f"expand_state UIA set failed: {exc}")
            return False
