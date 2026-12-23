"""Verify-miss reason checks, close-retry timing, and chat message helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.recorder.verify_signals import (
    recorded_scroll_axis_targets,
)



def _reason_is_disappeared_miss(reason: str) -> bool:
    return reason.startswith("window verify missed disappeared")


def _reason_is_scroll_miss(reason: str | None) -> bool:
    return isinstance(reason, str) and reason.startswith("window verify missed scroll")


def _scroll_host_rescue_eligible(recorded: dict[str, Any]) -> bool:
    """True when a failed actor may be rescued by setting the recorded scroll host.

    Needs a recorded scroll percent and the recorded ``scroll_host`` element, so
    the position is set on the same UIA element without a pixel target. Steps
    without a host keep the plain actor-failure retry.
    """
    if not isinstance(recorded, dict):
        return False
    host = recorded.get("scroll_host")
    if not isinstance(host, dict) or not host:
        return False
    return bool(recorded_scroll_axis_targets(recorded.get("scroll")))


def _reason_is_combo_value_miss(reason: str | None) -> bool:
    return isinstance(reason, str) and reason.startswith(
        "window verify missed combo_value"
    )


def _reason_is_expand_state_miss(reason: str | None) -> bool:
    return isinstance(reason, str) and reason.startswith(
        "window verify missed expand_state"
    )


def _predicate_has_disappeared(recorded: dict[str, Any]) -> bool:
    disappeared = recorded.get("disappeared")
    return isinstance(disappeared, list) and bool(disappeared)


def _close_retry_due(
    elapsed: float,
    last_close_elapsed: float | None,
    interval: float,
) -> bool:
    """True when no close has been tried, or the last try was ``interval`` ago."""
    if last_close_elapsed is None:
        return True
    return (elapsed - last_close_elapsed) + 1e-9 >= interval
# Signal asserts (foreground, click_window, clipboard, caret, focused, scroll,
# combo_value) share the same short floor: Start/SearchHost and similar focus
# changes often lag the click by tens–hundreds of ms, and a tiny recording
# settle must not collapse to a single immediate sample. Kept under
# ``_SETTLE_POLL_MULTI_MIN_SECONDS`` so the deadline stays 1.0x (1s), not 2.0x (4s).
_SIGNAL_POLL_MIN_SECONDS = 1.0


ROLE_USER = "user"
ROLE_TOOL = "tool"
ROLE_ASSISTANT = "assistant"
ROLE_THINKING = "thinking"


_MAX_INNER_DECIDE_STEPS = 10
# Models sometimes invent these as tool calls when asked to end the step with JSON.
_PSEUDO_END_TOOL_NAMES = frozenset({"finish", "done", "complete", "end", "end_step"})


# Remove key-value pairs with None values in each message
def prune_nulls(d):
    if not isinstance(d, dict):
        return d
    return {k: v for k, v in d.items() if v is not None}


def stamp_message(message: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a chat message with `timestamp_utc` set if missing."""
    stamped = prune_nulls(message)
    if "timestamp_utc" not in stamped:
        stamped["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    return stamped
