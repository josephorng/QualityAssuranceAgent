"""Event debug data, press pins, scroll re-reads, and merging scroll/combo data into signals."""

from __future__ import annotations

from typing import Any

from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.verify_signals import (
    CLICK_KINDS,
    SCROLL_POSITION_KINDS,
    canonicalize_scroll_percents,
    latest_scroll_host,
    latest_scroll_observation,
    note_committed_combo_from_signals,
    read_scroll_sample,
    read_uia_fields,
    strip_combo_if_combolbox,
)
from src.recorder.window_snapshot import WindowInfo
from src.recorder.window_snapshot.diff import _windows_debug_list


def _window_resolve_failure_debug(
    reason: str,
    *,
    detail: str | None = None,
) -> dict[str, Any]:
    """Minimal ``window_snapshot_debug`` when the window-step cannot finish."""
    payload: dict[str, Any] = {"resolve_failed": str(reason)}
    if detail:
        payload["resolve_failed_detail"] = str(detail)[:500]
    return payload


def _apply_next_before_to_debug(
    debug: dict[str, Any],
    windows: tuple[WindowInfo, ...] | None,
    signals: dict[str, Any] | None,
) -> None:
    """Replace the after-cache with the next gesture's before-cache.

    ``point_window`` stays from this gesture's own after sample so
    ``click_window`` still names the window that received this click.
    ``scroll`` / ``combo_value`` are kept from the settled after when the seal
    sample has none (stop/settle seals may omit those UIA fields).
    ``opener_combo`` is this gesture's own popup-opener re-read and always stays.
    """
    if windows is not None:
        debug["windows_after"] = _windows_debug_list(list(windows))
        debug["windows_after_count"] = len(windows)
    if signals is None:
        return
    merged = dict(signals)
    merged.pop("point_window", None)
    existing = debug.get("signals_after")
    if isinstance(existing, dict):
        if "point_window" in existing:
            merged["point_window"] = existing["point_window"]
        if "scroll" not in merged and "scroll" in existing:
            merged["scroll"] = existing["scroll"]
            if "scroll_source" not in merged and "scroll_source" in existing:
                merged["scroll_source"] = existing["scroll_source"]
            if "scroll_host" not in merged and "scroll_host" in existing:
                merged["scroll_host"] = existing["scroll_host"]
        if "combo_value" not in merged and "combo_value" in existing:
            merged["combo_value"] = existing["combo_value"]
        if "combo_name" not in merged and "combo_name" in existing:
            merged["combo_name"] = existing["combo_name"]
        if "opener_combo" in existing:
            merged["opener_combo"] = existing["opener_combo"]
        if "opener_date" in existing:
            merged["opener_date"] = existing["opener_date"]
    debug["signals_after"] = merged


def _xy_pair(value: Any) -> tuple[int, int] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and value[0] is not None
        and value[1] is not None
    ):
        return int(value[0]), int(value[1])
    return None


def _without_scroll_fields(signals: dict[str, Any] | None) -> dict[str, Any] | None:
    """Drop ``scroll`` so a later gesture's bar cannot become this step's after."""
    if not isinstance(signals, dict):
        return signals
    if (
        "scroll" not in signals
        and "scroll_source" not in signals
        and "scroll_host" not in signals
    ):
        return signals
    out = dict(signals)
    out.pop("scroll", None)
    out.pop("scroll_source", None)
    out.pop("scroll_host", None)
    return out


def _press_pin_xy_for_control_state(event: RecordedEvent | None) -> tuple[int, int] | None:
    """Press point of a click/hold whose control/expand state is asserted."""
    if event is None or event.kind not in (CLICK_KINDS | {"hold"}):
        return None
    cursor = event.cursor_xy
    if (
        isinstance(cursor, (list, tuple))
        and len(cursor) >= 2
        and cursor[0] is not None
        and cursor[1] is not None
    ):
        return int(cursor[0]), int(cursor[1])
    return None


def _control_state_at_press_pin(
    signals: dict[str, Any] | None,
    pin: tuple[int, int],
) -> dict[str, Any] | None:
    """Replace ``control_state`` / ``expand_state`` with a read at ``pin``.

    The next gesture's before-cache is read under the next pointer, so its
    states belong to whatever element the pointer rests on there.
    """
    out = dict(signals) if isinstance(signals, dict) else {}
    out.pop("control_state", None)
    out.pop("expand_state", None)
    try:
        sample = read_uia_fields(
            cursor_xy=pin,
            want_control=True,
            want_focused=False,
            want_scroll=False,
        )
    except Exception:
        sample = {}
    if isinstance(sample, dict):
        for key in ("control_state", "expand_state"):
            value = sample.get(key)
            if isinstance(value, str) and value:
                out[key] = value
    return out or None


def _known_scroll_axes_for_event(event: Any) -> dict[str, float]:
    """Axis keys sampled on the dragged bar (press EFP, else signals_before)."""
    efp = getattr(event, "element_from_point", None)
    if isinstance(efp, dict):
        axes = _normalize_scroll_axes(efp.get("scroll"))
        if axes:
            return axes
        # The press can land on a groove button ("Page left") with no scroll
        # in the payload. Its scrollbar parent still names the axis; do not
        # fall back to a stale ``signals_before`` from another bar.
        axis = _efp_scroll_axis(efp)
        if axis is not None:
            return {axis: 0.0}
    signals = getattr(event, "signals_before", None)
    if isinstance(signals, dict):
        return _normalize_scroll_axes(signals.get("scroll"))
    return {}


def _efp_scroll_axis(efp: dict[str, Any] | None) -> str | None:
    """Axis of the scrollbar under a press EFP (parent Name, else bbox shape)."""
    if not isinstance(efp, dict):
        return None
    parents = efp.get("parents")
    if not isinstance(parents, list):
        return None
    for parent in parents:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "") != "scrollbar":
            continue
        name = str(parent.get("name") or "").casefold()
        if "vertical" in name:
            return "vertical"
        if "horizontal" in name:
            return "horizontal"
        bbox = parent.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                width, height = int(bbox[2]), int(bbox[3])
            except (TypeError, ValueError):
                continue
            if width > 0 and height > 0:
                return "vertical" if height >= width else "horizontal"
    return None


def _scrollbar_center_from_efp(
    efp: dict[str, Any] | None,
    axes: dict[str, float],
) -> tuple[int, int] | None:
    """Center of the press-time scrollbar bbox, preferring the known axis."""
    if not isinstance(efp, dict):
        return None
    parents = efp.get("parents")
    if not isinstance(parents, list):
        return None
    preferred: tuple[int, int] | None = None
    fallback: tuple[int, int] | None = None
    for parent in parents:
        if not isinstance(parent, dict):
            continue
        if str(parent.get("control_type") or "") != "scrollbar":
            continue
        bbox = parent.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        x, y, width, height = (
            int(bbox[0]),
            int(bbox[1]),
            int(bbox[2]),
            int(bbox[3]),
        )
        if width <= 0 or height <= 0:
            continue
        center = (x + width // 2, y + height // 2)
        name = str(parent.get("name") or "").casefold()
        if "vertical" in axes and "vertical" in name:
            return center
        if "horizontal" in axes and "horizontal" in name:
            return center
        if preferred is None and (
            ("vertical" in axes and height >= width)
            or ("horizontal" in axes and width > height)
        ):
            preferred = center
        if fallback is None:
            fallback = center
    return preferred or fallback


def _event_targets_scrollbar(event: Any) -> bool:
    """True when press ElementFromPoint landed on a scrollbar or its thumb."""
    efp = getattr(event, "element_from_point", None)
    if not isinstance(efp, dict):
        return False
    if str(efp.get("control_type") or "") in {"thumb", "scrollbar"}:
        return True
    parents = efp.get("parents")
    if not isinstance(parents, list):
        return False
    return any(
        isinstance(parent, dict) and str(parent.get("control_type") or "") == "scrollbar"
        for parent in parents
    )


def _needs_scroll_reread(event: Any) -> bool:
    """Drag/wheel, or a click/hold whose press hit the bar (track jump, short thumb drag)."""
    kind = getattr(event, "kind", None)
    if kind in SCROLL_POSITION_KINDS:
        return True
    return (kind in CLICK_KINDS or kind == "hold") and _event_targets_scrollbar(event)


def _scroll_gesture_debug(event: Any) -> dict[str, Any]:
    """Debug keys marking a click/hold whose press hit a scrollbar part.

    The verify builder only sees signals and ``kind``, so it cannot tell a
    scrollbar press from any other click. Wheel ``scroll`` and ``drag`` already
    assert scroll position and are not flagged.
    """
    kind = getattr(event, "kind", None)
    if not (kind in CLICK_KINDS or kind == "hold"):
        return {}
    if not _event_targets_scrollbar(event):
        return {}
    return {
        "scroll_gesture": True,
        "scroll_gesture_axes": sorted(_known_scroll_axes_for_event(event)),
    }


def _scroll_reread_points(event: Any) -> list[tuple[int, int]]:
    """Points that can still hit the dragged bar after the thumb moves.

    Press first (release often leaves the track). Then release, where the
    thumb rests on a completed drag. Then the press-time bar center, for a
    groove hit when neither endpoint is on the thumb.
    """
    if not _needs_scroll_reread(event):
        return []
    points: list[tuple[int, int]] = []
    press = _xy_pair(getattr(event, "cursor_xy", None))
    if press is not None:
        points.append(press)
    release = _xy_pair(getattr(event, "end_xy", None))
    if release is not None and release not in points:
        points.append(release)
    center = _scrollbar_center_from_efp(
        getattr(event, "element_from_point", None)
        if isinstance(getattr(event, "element_from_point", None), dict)
        else None,
        _known_scroll_axes_for_event(event),
    )
    if center is not None and center not in points:
        points.append(center)
    return points


def _signals_scroll_matches_event(
    signals: dict[str, Any] | None,
    event: Any,
) -> bool:
    """True when ``signals`` carries scroll on the bar this gesture dragged."""
    have = _normalize_scroll_axes(
        signals.get("scroll") if isinstance(signals, dict) else None
    )
    if not have:
        return False
    known = _known_scroll_axes_for_event(event)
    if not known:
        return True
    return bool(set(known) & set(have))


def _event_press_epoch(event: Any) -> float | None:
    """Wall-clock press time of ``event`` (its ``timestamp_utc``)."""
    raw = getattr(event, "timestamp_utc", None)
    if not isinstance(raw, str) or not raw:
        return None
    try:
        from datetime import datetime

        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return None


def _efp_known_scroll_axes(event: Any) -> set[str]:
    """Axes named by the press ElementFromPoint itself (not the settle cache)."""
    efp = getattr(event, "element_from_point", None)
    if not isinstance(efp, dict):
        return set()
    axes = _normalize_scroll_axes(efp.get("scroll"))
    if axes:
        return set(axes)
    axis = _efp_scroll_axis(efp)
    return {axis} if axis else set()


_SCROLL_REREAD_MAX_UIA_POINTS = 2


def _event_before_scroll_source(event: Any) -> str | None:
    """``scroll_source`` of this gesture's before sample, when it carries scroll."""
    candidates: list[Any] = [getattr(event, "signals_before", None)]
    debug = getattr(event, "window_snapshot_debug", None)
    if isinstance(debug, dict):
        candidates.append(debug.get("signals_before"))
    for signals in candidates:
        if not isinstance(signals, dict) or "scroll" not in signals:
            continue
        source = signals.get("scroll_source")
        if isinstance(source, str) and source.strip():
            return source.strip()
    return None


def _event_before_scroll_host(event: Any) -> dict[str, Any] | None:
    """``scroll_host`` of this gesture's before sample, when present."""
    from src.recorder.scroll_host import normalize_scroll_host

    candidates: list[Any] = [getattr(event, "signals_before", None)]
    debug = getattr(event, "window_snapshot_debug", None)
    if isinstance(debug, dict):
        candidates.append(debug.get("signals_before"))
    for signals in candidates:
        if not isinstance(signals, dict):
            continue
        host = normalize_scroll_host(signals.get("scroll_host"))
        if host is not None:
            return host
    return None


def _scroll_reread_sample_accepted(
    sample: dict[str, Any] | None,
    event: Any,
) -> bool:
    """True when ``sample`` names an axis that belongs to this gesture's bar."""
    if not isinstance(sample, dict):
        return False
    axes = _normalize_scroll_axes(sample.get("scroll"))
    if not axes:
        return False
    # Only the press target itself says which bar was dragged; the settle
    # cache's axis can belong to whatever the pointer hovered earlier.
    efp_axes = _efp_known_scroll_axes(event)
    return not (efp_axes and not (efp_axes & set(axes)))


def _reread_event_scroll(
    event: Any,
    *,
    allow_uia: bool = True,
    next_event: Any = None,
    not_after: float | None = None,
) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """Read this gesture's bar. Skip samples that only name another axis.

    Completed reads near the press/release points come first: they cost no
    UIA call, and the shared UIA queue can be backlogged for seconds. Only
    then ask UIA again (``allow_uia``): the recorded ``scroll_host`` from
    ``signals_before`` first (same resolve path as replay), then at most two
    press/release points.

    With ``next_event`` (a later recorded gesture), only reads from before its
    press count, and no live UIA call is made: the bar may already have moved.
    If no such read exists, the next gesture's press-time scroll on the same
    axis is this gesture's end value.

    Returns ``(sample, point)``. An empty sample means keep any scroll the
    step already stored, rather than a later gesture's bar.
    """
    from src.recorder.verify_signals.scroll_host import _log_scroll_host

    points = _scroll_reread_points(event)
    next_press = _event_press_epoch(next_event) if next_event is not None else None
    if next_press is not None:
        not_after = next_press if not_after is None else min(not_after, next_press)
    if not_after is not None:
        allow_uia = False
    before_source = _event_before_scroll_source(event)
    before_host = _event_before_scroll_host(event)
    observed = latest_scroll_observation(
        points,
        not_before=_event_press_epoch(event),
        not_after=not_after,
        axes=_efp_known_scroll_axes(event) or None,
        # Same metric as the before value, so the pair is comparable.
        prefer_source=before_source if isinstance(before_source, str) else None,
    )
    if observed is None and not_after is not None:
        next_efp = getattr(next_event, "element_from_point", None)
        next_axes = _normalize_scroll_axes(
            next_efp.get("scroll") if isinstance(next_efp, dict) else None
        )
        wanted = _efp_known_scroll_axes(event)
        if next_axes and (not wanted or wanted & set(next_axes)):
            next_source = next_efp.get("scroll_source")
            observed = (
                {a: v for a, v in next_axes.items() if not wanted or a in wanted},
                next_source if isinstance(next_source, str) else None,
                None,
                None,
            )
    if observed is not None:
        obs_axes, obs_source, obs_xy, _obs_target = observed
        sample: dict[str, Any] = {"scroll": obs_axes}
        if obs_source:
            sample["scroll_source"] = obs_source
        obs_host = latest_scroll_host(
            [obs_xy] if obs_xy is not None else points,
            not_before=_event_press_epoch(event),
            not_after=not_after,
            axes=set(obs_axes),
        )
        if obs_host is not None:
            sample["scroll_host"] = obs_host
        elif before_host is not None:
            sample["scroll_host"] = before_host
        return sample, obs_xy
    if not allow_uia:
        _log_scroll_host(
            "scroll after reread empty: no completed observation near "
            f"press/release; allow_uia=False host="
            f"{'yes' if before_host else 'no'} points={points!r}"
        )
        return {}, None
    # Prefer the recorded host: after a content-area / Chrome side-panel drag
    # the press pixel can land on an overlay or a non-scrollable sibling, while
    # the host chain still resolves the same scrollable element as before.
    if before_host is not None:
        host_point = points[0] if points else None
        try:
            sample = read_scroll_sample(
                cursor_xy=host_point,
                scroll_host=before_host,
            )
        except Exception:
            sample = {}
        if _scroll_reread_sample_accepted(sample, event):
            if "scroll_host" not in sample:
                sample = dict(sample)
                sample["scroll_host"] = before_host
            axes = _normalize_scroll_axes(sample.get("scroll"))
            _log_scroll_host(
                f"scroll after reread via host axes={sorted(axes)}"
            )
            return sample, host_point
        _log_scroll_host(
            "scroll after reread host miss; falling back to point walk"
        )
    points = points[:_SCROLL_REREAD_MAX_UIA_POINTS]
    for point in points:
        try:
            sample = read_scroll_sample(cursor_xy=point)
        except Exception:
            sample = {}
        if not _scroll_reread_sample_accepted(sample, event):
            continue
        return sample, point
    _log_scroll_host(
        "scroll after reread empty: host="
        f"{'yes' if before_host else 'no'} points={points!r}"
    )
    return {}, None

def _replace_scroll_from_reread(
    signals: dict[str, Any] | None,
    event: Any,
    *,
    allow_uia: bool = True,
    next_event: Any = None,
    not_after: float | None = None,
) -> dict[str, Any] | None:
    """Attach a same-bar reread. ``signals`` should already lack foreign scroll."""
    sample, point = _reread_event_scroll(
        event, allow_uia=allow_uia, next_event=next_event, not_after=not_after
    )
    source = sample.get("scroll_source") if isinstance(sample, dict) else None
    host = sample.get("scroll_host") if isinstance(sample, dict) else None
    merged = _merge_scroll_into_signals(
        signals,
        sample.get("scroll") if isinstance(sample, dict) else None,
        scroll_source=str(source) if isinstance(source, str) else None,
        scroll_host=host if isinstance(host, dict) else None,
    )
    if (
        point is not None
        and isinstance(merged, dict)
        and "scroll" in merged
    ):
        merged = _canonicalize_signals_scroll(merged, cursor_xy=point) or merged
    return merged


def _click_pin_xy_for_event(event: RecordedEvent) -> tuple[int, int] | None:
    """Press point for combo-owned click re-sample on seal/stop."""
    if event.kind not in CLICK_KINDS:
        return None
    cursor = event.cursor_xy
    if (
        isinstance(cursor, (list, tuple))
        and len(cursor) >= 2
        and cursor[0] is not None
        and cursor[1] is not None
    ):
        return int(cursor[0]), int(cursor[1])
    return None


def _merge_combo_into_signals(
    signals: dict[str, Any] | None,
    sample: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Attach ``combo_value`` / ``combo_name`` from a combo sample onto signals.

    Never keeps combo fields when ``point_window`` is an open ComboLBox.
    """
    from src.recorder.verify_signals import point_window_is_combolbox

    host = strip_combo_if_combolbox(signals) if isinstance(signals, dict) else signals
    if point_window_is_combolbox(host if isinstance(host, dict) else None):
        return host
    if not isinstance(sample, dict):
        return host
    value = sample.get("combo_value")
    name = sample.get("combo_name")
    if not isinstance(value, str) and not (
        isinstance(name, str) and name.strip()
    ):
        return host
    out = dict(host) if isinstance(host, dict) else {}
    if isinstance(value, str):
        out["combo_value"] = value
    if isinstance(name, str) and name.strip():
        out["combo_name"] = name
    out = strip_combo_if_combolbox(out) or out
    note_committed_combo_from_signals(out)
    return out


def _normalize_scroll_axes(scroll: Any) -> dict[str, float]:
    """Normalize a scroll sample to ``{vertical|horizontal: float}``.

    Accepts an axis dict or a legacy bare number (mapped to ``vertical``).
    """
    if isinstance(scroll, dict):
        out: dict[str, float] = {}
        for axis in ("vertical", "horizontal"):
            raw = scroll.get(axis)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                out[axis] = float(raw)
        return out
    if isinstance(scroll, (int, float)) and not isinstance(scroll, bool):
        return {"vertical": float(scroll)}
    return {}


def _merge_scroll_into_signals(
    signals: dict[str, Any] | None,
    scroll: Any,
    *,
    scroll_source: str | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Attach non-empty axis values onto a fast/seal signal sample.

    ``scroll`` may be an axis dict or a legacy float/int RangeValue sample.
    ``scroll_host`` is the element that supplied it (identity + parent chain).
    """
    axes = _normalize_scroll_axes(scroll)
    if not axes:
        return signals
    out = dict(signals) if isinstance(signals, dict) else {}
    out["scroll"] = axes
    if isinstance(scroll_source, str) and scroll_source.strip():
        out["scroll_source"] = scroll_source.strip()
    if isinstance(scroll_host, dict) and scroll_host:
        out["scroll_host"] = dict(scroll_host)
    else:
        out.pop("scroll_host", None)
    return out


def _signals_have_scroll(signals: dict[str, Any] | None) -> bool:
    """True when ``signals`` already carries a usable scroll before/after sample."""
    if not isinstance(signals, dict):
        return False
    return bool(_normalize_scroll_axes(signals.get("scroll")))


def _merge_idle_efp_scroll_into_signals(
    signals: dict[str, Any] | None,
    idle: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Copy idle-EFP ``scroll`` / ``scroll_source`` into press signals (hook-safe)."""
    if not isinstance(idle, dict):
        return signals
    source = idle.get("scroll_source")
    return _merge_scroll_into_signals(
        signals,
        idle.get("scroll"),
        scroll_source=str(source) if isinstance(source, str) else None,
    )


def _canonicalize_signals_scroll(
    signals: dict[str, Any] | None,
    *,
    cursor_xy: tuple[int, int] | None,
) -> dict[str, Any] | None:
    """Replace scroll with the discrete SetScrollPercent readback when present.

    RangeValue-sourced raw Values are left unchanged (no percent canonicalize).
    """
    if not isinstance(signals, dict) or "scroll" not in signals:
        return signals
    source = signals.get("scroll_source")
    source_s = str(source).strip() if isinstance(source, str) else None
    landed = canonicalize_scroll_percents(
        cursor_xy=cursor_xy,
        scroll=signals.get("scroll") if isinstance(signals.get("scroll"), dict) else None,
        scroll_source=source_s,
    )
    if not landed:
        return signals
    out = dict(signals)
    out["scroll"] = landed
    return out
