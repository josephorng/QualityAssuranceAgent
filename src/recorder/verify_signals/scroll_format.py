"""Scroll percent labels, instruction tokens, and scrollbar-drag instructions."""

from __future__ import annotations

from __future__ import annotations

from typing import Any

from src.recorder.verify_signals._constants import (
    _SCROLL_CHANGE_PERCENT,
    _SCROLL_ABSOLUTE_SOURCES,
)


def _is_scroll_percent_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _has_scroll_assertion(value: Any) -> bool:
    """True when ``scroll`` is a legacy percent or a non-empty V/H dict."""
    if _is_scroll_percent_number(value):
        return True
    if not isinstance(value, dict) or not value:
        return False
    return any(
        axis in value and _is_scroll_percent_number(value.get(axis))
        for axis in ("vertical", "horizontal")
    )


def scroll_source_uses_absolute_value(source: str | None) -> bool:
    """True when ``scroll_source`` stores absolute SetValue numbers, not %."""
    if not isinstance(source, str):
        return False
    return source.strip() in _SCROLL_ABSOLUTE_SOURCES


def format_scroll_percent_label(
    scroll: Any,
    *,
    source: str | None = None,
) -> str:
    """Compact LED label for scroll position (``V37%`` or raw ``V1234``)."""
    use_percent_suffix = not scroll_source_uses_absolute_value(source)
    if _is_scroll_percent_number(scroll):
        token = f"{round(float(scroll)):.0f}"
        return f"{token}%" if use_percent_suffix else token
    if not isinstance(scroll, dict) or not scroll:
        return ""
    parts: list[str] = []
    for axis, prefix in (("vertical", "V"), ("horizontal", "H")):
        raw = scroll.get(axis)
        if _is_scroll_percent_number(raw):
            token = f"{prefix}{round(float(raw)):.0f}"
            parts.append(f"{token}%" if use_percent_suffix else token)
    return " ".join(parts)


def recorded_scroll_axis_targets(value: Any) -> dict[str, float]:
    """Normalize a recorded ``scroll`` assertion to ``vertical`` / ``horizontal`` targets.

    A legacy float is treated as vertical only (same as read/verify).
    """
    if _is_scroll_percent_number(value):
        return {"vertical": float(value)}
    if not isinstance(value, dict) or not value:
        return {}
    out: dict[str, float] = {}
    for axis in ("vertical", "horizontal"):
        raw = value.get(axis)
        if _is_scroll_percent_number(raw):
            out[axis] = float(raw)
    return out


def format_scroll_percent_instruction_token(value: float) -> str:
    """Format a ScrollPercent for Chinese instructions (``77.8`` or ``22``)."""
    rounded = round(float(value), 1)
    if abs(rounded - round(rounded)) < 1e-9:
        return str(int(round(rounded)))
    return f"{rounded:.1f}"


def scroll_percent_drag_endpoints(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> tuple[float, float] | None:
    """Return ``(before_pct, after_pct)`` for the axis that changed the most.

    Used to rewrite scrollbar-drag instructions to UIA ScrollPercent instead of
    track-geometry percents. ``None`` when no axis changed enough.
    """
    before_axes = _scroll_axis_percents(before)
    after_axes = _scroll_axis_percents(after)
    best: tuple[float, float] | None = None
    best_delta = 0.0
    for axis in ("vertical", "horizontal"):
        if axis not in before_axes or axis not in after_axes:
            continue
        start = float(before_axes[axis])
        end = float(after_axes[axis])
        delta = abs(start - end)
        if delta > _SCROLL_CHANGE_PERCENT and delta >= best_delta:
            best = (round(start, 1), round(end, 1))
            best_delta = delta
    return best


def _scroll_signal_source(*samples: dict[str, Any] | None) -> str | None:
    """Return ``scroll_source`` from the first sample that defines it."""
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        raw = sample.get("scroll_source")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _scroll_signal_host(
    scroll_field: Any,
    *samples: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """First usable ``scroll_host`` whose axes overlap the asserted scroll axes."""
    from src.recorder.scroll_host import normalize_scroll_host

    asserted = set(_scroll_expected_axes(scroll_field))
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        host = normalize_scroll_host(sample.get("scroll_host"))
        if host is None:
            continue
        axes = set(host.get("axes") or [])
        if axes and asserted and not (axes & asserted):
            continue
        return host
    return None


def scrollbar_drag_scroll_value_instruction(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> str | None:
    """``從滾動條的值{before}處拖到值{after}處`` from absolute Value signals."""
    if not scroll_source_uses_absolute_value(_scroll_signal_source(before, after)):
        return None
    ends = scroll_percent_drag_endpoints(before, after)
    if ends is None:
        return None
    start_tok = format_scroll_percent_instruction_token(ends[0])
    end_tok = format_scroll_percent_instruction_token(ends[1])
    return f"從滾動條的值{start_tok}處拖到值{end_tok}處"


def scrollbar_drag_scroll_percent_instruction(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> str | None:
    """UIA scroll drag phrase: absolute ``值N``, else ScrollPercent ``%``."""
    value_phrase = scrollbar_drag_scroll_value_instruction(before, after)
    if value_phrase:
        return value_phrase
    if scroll_source_uses_absolute_value(_scroll_signal_source(before, after)):
        return None
    ends = scroll_percent_drag_endpoints(before, after)
    if ends is None:
        return None
    start_tok = format_scroll_percent_instruction_token(ends[0])
    end_tok = format_scroll_percent_instruction_token(ends[1])
    return f"從滾動條的{start_tok}%處拖到{end_tok}%處"


def _range_value_absolute_from_percent(
    percent: float,
    minimum: float,
    maximum: float,
) -> float | None:
    """Map 0–100 percent onto a RangeValue ``[minimum, maximum]`` span."""
    span = maximum - minimum
    if span == 0:
        return None
    return minimum + span * (float(percent) / 100.0)


def _scroll_percent(sample: dict[str, Any] | None) -> float | None:
    """Legacy single-axis scroll percent (RangeValue fallback)."""
    if not isinstance(sample, dict) or "scroll" not in sample:
        return None
    value = sample.get("scroll")
    if not _is_scroll_percent_number(value):
        return None
    return float(value)


def _scroll_axis_percents(sample: dict[str, Any] | None) -> dict[str, float]:
    """Return ``vertical`` / ``horizontal`` percents from a signals sample.

    Prefers a ScrollPattern dict. A legacy float ``scroll`` is treated as the
    vertical axis only (RangeValue on a bar does not say which axis it is, but
    most wheel targets are vertical).
    """
    if not isinstance(sample, dict):
        return {}
    value = sample.get("scroll")
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for axis in ("vertical", "horizontal"):
            raw = value.get(axis)
            if _is_scroll_percent_number(raw):
                out[axis] = float(raw)
        return out
    if _is_scroll_percent_number(value):
        return {"vertical": float(value)}
    return {}


def _scroll_expected_axes(recorded_scroll: Any) -> dict[str, float]:
    """Axis → percent from a float or ``{vertical,horizontal}`` assertion."""
    if _is_scroll_percent_number(recorded_scroll):
        return {"vertical": float(recorded_scroll)}
    if not isinstance(recorded_scroll, dict):
        return {}
    out: dict[str, float] = {}
    for axis in ("vertical", "horizontal"):
        value = recorded_scroll.get(axis)
        if _is_scroll_percent_number(value):
            out[axis] = float(value)
    return out
