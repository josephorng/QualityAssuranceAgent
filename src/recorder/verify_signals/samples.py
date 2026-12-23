"""Public scroll/combo sample readers used by record and replay."""

from __future__ import annotations

from __future__ import annotations

from typing import Any

from src.recorder.window_snapshot import (
    window_at_point,
)
from src.recorder.verify_signals._constants import (
    _COMBOBOX_WINDOW_CLASS,
)
from src.recorder.verify_signals.capture_signals import (
    _cursor_xy,
)
from src.recorder.verify_signals.scroll_format import (
    _is_scroll_percent_number,
    _scroll_axis_percents,
)
from src.recorder.verify_signals.pins import (
    last_scroll_pin_xy,
    last_combo_pin_xy,
)
from src.recorder.verify_signals.uia_read import (
    _read_uia_fields_impl,
    read_uia_fields,
)


def _read_scroll_percents_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Recorded host first, else ElementFromPoint + parent walk (empty on failure)."""
    host_kwargs: dict[str, Any] = {"scroll_host": scroll_host} if scroll_host else {}
    fields = _read_uia_fields_impl(
        cursor_xy=cursor_xy,
        want_control=False,
        want_focused=False,
        want_scroll=True,
        **host_kwargs,
    )
    return _scroll_axis_percents(fields if isinstance(fields, dict) else None)


def _read_scroll_sample_impl(
    *,
    cursor_xy: tuple[int, int] | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``scroll`` + ``scroll_source`` (+ ``scroll_host``).

    With ``scroll_host``, the recorded element is read first (same as replay);
    ``cursor_xy`` is then the ElementFromPoint fallback. Without a host, the
    point walk also discovers and stores a new ``scroll_host``.
    """
    recorded_host = scroll_host if isinstance(scroll_host, dict) and scroll_host else None
    host_kwargs: dict[str, Any] = (
        {"scroll_host": recorded_host} if recorded_host is not None else {}
    )
    fields = _read_uia_fields_impl(
        cursor_xy=cursor_xy,
        want_control=False,
        want_focused=False,
        want_scroll=True,
        # Only discover a host when the caller did not already name one.
        want_scroll_host=recorded_host is None,
        **host_kwargs,
    )
    if not isinstance(fields, dict):
        return {}
    out: dict[str, Any] = {}
    axes = _scroll_axis_percents(fields)
    if axes:
        out["scroll"] = axes
    elif _is_scroll_percent_number(fields.get("scroll")):
        out["scroll"] = float(fields["scroll"])
    source = fields.get("scroll_source")
    if isinstance(source, str) and source.strip():
        out["scroll_source"] = source.strip()
    host = fields.get("scroll_host")
    if "scroll" in out:
        if isinstance(host, dict) and host:
            out["scroll_host"] = host
        elif recorded_host is not None:
            out["scroll_host"] = dict(recorded_host)
    return out


def read_scroll_sample(
    *,
    cursor_xy: tuple[int, int] | None = None,
    timeout_s: float = 1.5,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read scroll axes, ``scroll_source`` and ``scroll_host``.

    ``scroll_host`` (when set) is resolved first, matching replay; ``cursor_xy``
    is the ElementFromPoint fallback. Callers sit on the press path or the
    window-step thread; a timed-out call leaves its job on the shared UIA
    queue, so keep the wait short.
    """
    recorded_host = scroll_host if isinstance(scroll_host, dict) and scroll_host else None
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_scroll_pin_xy() or _cursor_xy())
    )
    if point is None and recorded_host is None:
        return {}
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _read_scroll_sample_impl,
            cursor_xy=point,
            scroll_host=recorded_host,
            timeout_s=timeout_s,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}

def scroll_target_xy() -> tuple[int, int] | None:
    """Point for scroll set/read repair: prefer the closed-loop drag pin.

    The pin is set by scrollbar drag settle. Prefer it even when the cursor sits
    on a different window — track-end releases often land on overlays (Chrome
    PiP, flyouts) while the pin still names the scrollable. Callers without a
    pin fall back to the live pointer themselves.
    """
    return last_scroll_pin_xy()


def combo_popup_open_at(point: tuple[int, int] | None) -> bool | None:
    """True when the window under ``point`` is still the ComboLBox popup."""
    if point is None:
        return None
    try:
        win = window_at_point(int(point[0]), int(point[1]))
    except Exception:
        return None
    return getattr(win, "class_name", None) == _COMBOBOX_WINDOW_CLASS


def read_combo_sample(
    *,
    cursor_xy: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Read ``combo_value`` / ``combo_name`` under ``cursor_xy`` (pin / pointer)."""
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_combo_pin_xy() or _cursor_xy())
    )
    if point is None:
        return {}
    fields = read_uia_fields(
        cursor_xy=point,
        want_control=False,
        want_focused=False,
        want_scroll=False,
        want_combo=True,
    )
    if not isinstance(fields, dict):
        return {}
    out: dict[str, Any] = {}
    value = fields.get("combo_value")
    if isinstance(value, str):
        out["combo_value"] = value
    name = fields.get("combo_name")
    if isinstance(name, str) and name.strip():
        out["combo_name"] = name
    return out


def read_scroll_percents(
    *,
    cursor_xy: tuple[int, int] | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Read V/H scroll under ``cursor_xy`` (pin / pointer). Empty on failure.

    ``scroll_host`` (the recorded host element) is read first when it resolves;
    the point is the fallback.
    """
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_scroll_pin_xy() or _cursor_xy())
    )
    if point is None and not scroll_host:
        return {}
    from src.recorder.uia_thread import uia_call

    host_kwargs: dict[str, Any] = {"scroll_host": scroll_host} if scroll_host else {}
    try:
        result = uia_call(
            _read_scroll_percents_impl,
            cursor_xy=point,
            timeout_s=2.5,
            **host_kwargs,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}
