"""Remembered scroll/combo pin points and the last committed combo value."""

from __future__ import annotations

from __future__ import annotations

from typing import Any

from src.recorder.verify_signals._constants import (
    _COMBOBOX_WINDOW_CLASS,
)


# Last drag pin (track center) for settle/repair — same ElementFromPoint as act.
_last_scroll_pin_xy: tuple[int, int] | None = None
# Last combo host / list-pick pin for settle/repair SetValue.
_last_combo_pin_xy: tuple[int, int] | None = None
# Last combo ValuePattern sampled outside an open ComboLBox (committed host).
_last_committed_combo_value: str | None = None
# Last thumb click after absolute SetValue (old WinForms refresh).
_last_scroll_thumb_refresh_xy: tuple[int, int] | None = None


def remember_scroll_pin(cursor_xy: tuple[int, int] | None) -> None:
    """Store the screen point used to find the scrollable for this drag."""
    global _last_scroll_pin_xy
    if cursor_xy is None:
        _last_scroll_pin_xy = None
        return
    _last_scroll_pin_xy = (int(cursor_xy[0]), int(cursor_xy[1]))


def last_scroll_pin_xy() -> tuple[int, int] | None:
    """Return the pin from the most recent scrollbar ScrollPercent drag, if any."""
    return _last_scroll_pin_xy


def remember_scroll_thumb_refresh_xy(cursor_xy: tuple[int, int] | None) -> None:
    """Store the thumb point clicked after absolute SetValue, if any."""
    global _last_scroll_thumb_refresh_xy
    if cursor_xy is None:
        _last_scroll_thumb_refresh_xy = None
        return
    _last_scroll_thumb_refresh_xy = (int(cursor_xy[0]), int(cursor_xy[1]))


def last_scroll_thumb_refresh_xy() -> tuple[int, int] | None:
    """Return the thumb refresh click from the most recent absolute SetValue."""
    return _last_scroll_thumb_refresh_xy


def remember_combo_pin(cursor_xy: tuple[int, int] | None) -> None:
    """Store the screen point used to find the owning ComboBox for this pick."""
    global _last_combo_pin_xy
    if cursor_xy is None:
        _last_combo_pin_xy = None
        return
    _last_combo_pin_xy = (int(cursor_xy[0]), int(cursor_xy[1]))


def last_combo_pin_xy() -> tuple[int, int] | None:
    """Return the pin from the most recent combo-owned list pick, if any."""
    return _last_combo_pin_xy


def remember_committed_combo_value(value: str | None) -> None:
    """Store the last combo value sampled on a closed host (not ComboLBox)."""
    global _last_committed_combo_value
    if value is None:
        _last_committed_combo_value = None
        return
    _last_committed_combo_value = str(value)


def last_committed_combo_value() -> str | None:
    """Return the last committed combo value, if any."""
    return _last_committed_combo_value


def point_window_is_combolbox(sample: dict[str, Any] | None) -> bool:
    """True when ``point_window.class_name`` is the Win32 combo dropdown."""
    if not isinstance(sample, dict):
        return False
    point = sample.get("point_window")
    if not isinstance(point, dict):
        return False
    return str(point.get("class_name") or "").strip() == _COMBOBOX_WINDOW_CLASS


def strip_combo_if_combolbox(
    signals: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Drop ``combo_value`` / ``combo_name`` when under an open ComboLBox.

    Hover/highlight under the dropdown must not become a list-pick before or a
    previous step's sealed after.
    """
    if not isinstance(signals, dict):
        return signals
    if not point_window_is_combolbox(signals):
        return signals
    if "combo_value" not in signals and "combo_name" not in signals:
        return signals
    out = dict(signals)
    out.pop("combo_value", None)
    out.pop("combo_name", None)
    return out


def note_committed_combo_from_signals(signals: dict[str, Any] | None) -> None:
    """Update the committed combo cache from a non-ComboLBox sample."""
    if not isinstance(signals, dict) or point_window_is_combolbox(signals):
        return
    value = signals.get("combo_value")
    if isinstance(value, str):
        remember_committed_combo_value(value)
