"""Set scroll percents through UIA (RangeValue, ValuePattern, ScrollPattern)."""

from __future__ import annotations

from __future__ import annotations

import ctypes
import os
from typing import Any

from src.recorder.focus_point import (
    _CLSID_CUIAutomation,
    _CLSCTX_INPROC_SERVER,
    _COINIT_MULTITHREADED,
    _IID_IUIAutomation,
    _S_FALSE,
    _S_OK,
    _com_release,
    _com_vtable,
    _guid_from_string,
)
from src.recorder.verify_signals._constants import (
    _UIA_PARENT_WALK_SCROLL,
    _UIA_GET_RAW_VIEW_WALKER,
)
from src.recorder.verify_signals.capture_signals import (
    _cursor_xy,
)
from src.recorder.verify_signals.scroll_format import (
    format_scroll_percent_instruction_token,
)
from src.recorder.verify_signals.pins import (
    last_scroll_pin_xy,
    remember_scroll_thumb_refresh_xy,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_value_pattern_current,
    _uia_value_pattern_set,
    _uia_scroll_pattern_percents,
    _uia_scroll_pattern_set_percents,
    _uia_range_value_raw,
    _uia_range_value_set_absolute,
    _uia_range_value_set_percent,
    _uia_parent,
)
from src.recorder.verify_signals.scroll_thumb import (
    _log_scroll_thumb_refresh,
    _thumb_refresh_point_for_set_host,
    _resolve_absolute_set_thumb_click,
    _click_scroll_thumb_refresh,
)
from src.recorder.verify_signals.scroll_position import (
    _uia_is_scrollbar_control,
    _uia_scroll_axis_for_element,
    _uia_range_value_axis_value,
)
from src.recorder.verify_signals.scroll_host import (
    _log_scroll_host,
    _resolve_scroll_host_element,
)


def _apply_scroll_percents(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    *,
    vertical: float | None = None,
    horizontal: float | None = None,
    limit: int = _UIA_PARENT_WALK_SCROLL,
    absolute_range_value: bool = False,
    automation: ctypes.c_void_p | None = None,
) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Set requested scroll axes under ``element`` using the same walk as read.

    When ``absolute_range_value`` is True, tries RangeValue.SetValue(absolute)
    then ValuePattern.SetValue on a ScrollBar host (old WinForms bars).
    Otherwise prefers ScrollPattern.SetScrollPercent, then RangeValue
    percent-of-span for legacy callers.

    Returns ``(ok, thumb_xy, track_xywh)``. ``thumb_xy`` / ``track_xywh`` are
    filled only after a successful absolute SetValue (for a follow-up thumb
    refresh click). Percent-path settle leaves them ``None``.
    """
    requested: dict[str, float] = {}
    if vertical is not None:
        requested["vertical"] = float(vertical)
    if horizontal is not None:
        requested["horizontal"] = float(horizontal)
    if not requested:
        return False, None, None

    current: ctypes.c_void_p | None = element
    owned = False
    set_axes: set[str] = set()
    # Snapshot thumb/track while the SetValue host COM pointer is still live.
    thumb_xy_out: tuple[int, int] | None = None
    track_xywh_out: tuple[int, int, int, int] | None = None

    def _result(
        ok: bool,
    ) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
        if not ok or not absolute_range_value:
            return ok, None, None
        return ok, thumb_xy_out, track_xywh_out

    try:
        for _index in range(max(1, limit)):
            if current is None:
                break
            remaining = {
                axis: value
                for axis, value in requested.items()
                if axis not in set_axes
            }
            if not remaining:
                return _result(True)

            if absolute_range_value:
                before_count = len(set_axes)
                oriented = _uia_range_value_axis_value(current)
                if oriented is not None:
                    axis, _current = oriented
                    if axis in remaining and axis not in set_axes:
                        if _uia_range_value_set_absolute(current, remaining[axis]):
                            set_axes.add(axis)
                elif "vertical" in remaining and "vertical" not in set_axes:
                    raw = _uia_range_value_raw(current)
                    if raw is not None:
                        if _uia_range_value_set_absolute(
                            current, remaining["vertical"]
                        ):
                            set_axes.add("vertical")
                # ValuePattern may be present with an empty CurrentValue; still
                # SetValue on ScrollBar hosts that expose the pattern.
                if _uia_is_scrollbar_control(current):
                    axis = _uia_scroll_axis_for_element(current)
                    if (
                        axis is not None
                        and axis in remaining
                        and axis not in set_axes
                        and _uia_value_pattern_current(current) is not None
                    ):
                        token = format_scroll_percent_instruction_token(
                            remaining[axis]
                        )
                        if _uia_value_pattern_set(current, token):
                            set_axes.add(axis)
                if len(set_axes) > before_count:
                    thumb_xy_out, track_xywh_out = _thumb_refresh_point_for_set_host(
                        automation, current
                    )
            else:
                pattern_axes = _uia_scroll_pattern_percents(current)
                if isinstance(pattern_axes, dict) and pattern_axes:
                    h_arg = (
                        remaining["horizontal"]
                        if "horizontal" in remaining and "horizontal" in pattern_axes
                        else None
                    )
                    v_arg = (
                        remaining["vertical"]
                        if "vertical" in remaining and "vertical" in pattern_axes
                        else None
                    )
                    if h_arg is not None or v_arg is not None:
                        if _uia_scroll_pattern_set_percents(
                            current,
                            horizontal=h_arg,
                            vertical=v_arg,
                        ):
                            if h_arg is not None:
                                set_axes.add("horizontal")
                            if v_arg is not None:
                                set_axes.add("vertical")
                    # ScrollPattern owns this scrollable; do not keep walking for
                    # sibling RangeValue bars once a pattern is present.
                    return set_axes.issuperset(requested.keys()), None, None

                oriented = _uia_range_value_axis_value(current)
                if oriented is not None:
                    axis, _current = oriented
                    if axis in remaining and axis not in set_axes:
                        if _uia_range_value_set_percent(current, remaining[axis]):
                            set_axes.add(axis)
                elif "vertical" in remaining and "vertical" not in set_axes:
                    raw = _uia_range_value_raw(current)
                    if raw is not None:
                        if _uia_range_value_set_percent(
                            current, remaining["vertical"]
                        ):
                            set_axes.add("vertical")

            if set_axes.issuperset(requested.keys()):
                return _result(True)
            if walker is None:
                break
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = parent is not None
        return _result(set_axes.issuperset(requested.keys()))
    finally:
        if owned and current is not None:
            _com_release(current)


def _set_scroll_percents_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    vertical: float | None,
    horizontal: float | None,
    absolute_range_value: bool = False,
    scroll_host: dict[str, Any] | None = None,
) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Set scroll on the recorded host, else ElementFromPoint + parent walk.

    With ``scroll_host`` the recorded element is resolved and set directly; a
    miss (or a partial set) falls back to the pinned point.
    """
    if os.name != "nt":
        return False, None, None
    if vertical is None and horizontal is None:
        return False, None, None
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return False, None, None

    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    point_element: ctypes.c_void_p | None = None
    try:
        clsid = _guid_from_string(_CLSID_CUIAutomation)
        iid = _guid_from_string(_IID_IUIAutomation)
        automation_ptr = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(iid),
            ctypes.byref(automation_ptr),
        )
        if hr != _S_OK or not automation_ptr:
            return False, None, None
        automation = automation_ptr

        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
        walker_ptr = ctypes.c_void_p()
        hr = get_walker(automation, ctypes.byref(walker_ptr))
        if hr == _S_OK and walker_ptr:
            walker = walker_ptr

        if scroll_host:
            host_element = _resolve_scroll_host_element(automation, walker, scroll_host)
            if host_element is not None:
                try:
                    host_result = _apply_scroll_percents(
                        host_element,
                        None,
                        vertical=vertical,
                        horizontal=horizontal,
                        limit=1,
                        absolute_range_value=absolute_range_value,
                        automation=automation,
                    )
                finally:
                    _com_release(host_element)
                if host_result[0]:
                    _log_scroll_host("scroll set via host")
                    return host_result
                host_fail_reason = "set_rejected"
            else:
                host_fail_reason = "host_unresolved"
            _log_scroll_host(
                f"scroll host set failed ({host_fail_reason}); "
                + (
                    "falling back to the pinned point"
                    if cursor_xy is not None
                    else "no pinned point to fall back to"
                )
            )

        if cursor_xy is None:
            return False, None, None

        from src.recorder.uia_probe import _element_from_point

        point_element = _element_from_point(
            automation, int(cursor_xy[0]), int(cursor_xy[1])
        )
        if not point_element:
            return False, None, None

        return _apply_scroll_percents(
            point_element,
            walker,
            vertical=vertical,
            horizontal=horizontal,
            limit=_UIA_PARENT_WALK_SCROLL,
            absolute_range_value=absolute_range_value,
            automation=automation,
        )
    except Exception:
        return False, None, None
    finally:
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def _unpack_set_scroll_result(
    result: Any,
) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Normalize uia_call result from bool or ``(ok, thumb, track)``."""
    if isinstance(result, tuple) and result:
        ok = bool(result[0])
        thumb: tuple[int, int] | None = None
        track: tuple[int, int, int, int] | None = None
        if len(result) >= 2 and result[1] is not None:
            raw_thumb = result[1]
            if (
                isinstance(raw_thumb, tuple)
                and len(raw_thumb) == 2
                and all(isinstance(v, (int, float)) for v in raw_thumb)
            ):
                thumb = (int(raw_thumb[0]), int(raw_thumb[1]))
        if len(result) >= 3 and result[2] is not None:
            raw_track = result[2]
            if (
                isinstance(raw_track, tuple)
                and len(raw_track) == 4
                and all(isinstance(v, (int, float)) for v in raw_track)
            ):
                track = (
                    int(raw_track[0]),
                    int(raw_track[1]),
                    int(raw_track[2]),
                    int(raw_track[3]),
                )
        return ok, thumb, track
    return bool(result), None, None


def set_scroll_percents(
    *,
    cursor_xy: tuple[int, int] | None = None,
    vertical: float | None = None,
    horizontal: float | None = None,
    absolute_range_value: bool = False,
    scroll_host: dict[str, Any] | None = None,
    host_only: bool = False,
) -> bool:
    """Set V/H scroll on the scrollable under the cursor (same find as read).

    ``cursor_xy`` defaults to the last scrollbar drag pin, then the current
    pointer. Returns True only when every requested axis was set via
    ScrollPattern or RangeValue. ``absolute_range_value`` uses raw SetValue.
    After a successful absolute SetValue, left-clicks the live thumb once so
    old WinForms hosts refresh (skips the click when the thumb cannot be
    resolved — never falls back to track center).

    ``scroll_host`` (the recorded host element) is tried first; the point
    above is the fallback when it does not resolve or cannot set every axis.

    ``host_only`` never touches a point: it needs ``scroll_host`` and fails when
    the host does not resolve. Used when no mouse action engaged the control, so
    a stale pin or the pointer must not pick the scrollable.
    """
    remember_scroll_thumb_refresh_xy(None)
    if vertical is None and horizontal is None:
        return False
    if host_only:
        if not scroll_host:
            return False
        point = None
    else:
        point = (
            cursor_xy
            if cursor_xy is not None
            else (last_scroll_pin_xy() or _cursor_xy())
        )
    if point is None and not scroll_host:
        return False
    from src.recorder.uia_thread import uia_call

    host_kwargs: dict[str, Any] = {"scroll_host": scroll_host} if scroll_host else {}
    try:
        result = uia_call(
            _set_scroll_percents_impl,
            cursor_xy=point,
            vertical=vertical,
            horizontal=horizontal,
            absolute_range_value=absolute_range_value,
            timeout_s=2.5,
            **host_kwargs,
        )
    except Exception:
        return False
    ok, thumb_xy, track_xywh = _unpack_set_scroll_result(result)
    if not ok or not absolute_range_value:
        return ok

    click_xy = _resolve_absolute_set_thumb_click(thumb_xy, track_xywh)
    if click_xy is None:
        _log_scroll_thumb_refresh(
            "scrollbar SetValue thumb refresh skipped; thumb unresolved"
        )
        return True
    if _click_scroll_thumb_refresh(click_xy):
        remember_scroll_thumb_refresh_xy(click_xy)
        _log_scroll_thumb_refresh(
            f"scrollbar SetValue thumb refresh click at "
            f"({click_xy[0]}, {click_xy[1]})"
        )
    else:
        _log_scroll_thumb_refresh(
            f"scrollbar SetValue thumb refresh click failed at "
            f"({click_xy[0]}, {click_xy[1]})"
        )
    return True
