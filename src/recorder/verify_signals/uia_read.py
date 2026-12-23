"""Read the UIA fields (focus, control state, combo, scroll) for a step."""

from __future__ import annotations

from __future__ import annotations

import ctypes
import os
import time
from typing import Any

from src.recorder.focus_point import (
    _CLSID_CUIAutomation,
    _CLSCTX_INPROC_SERVER,
    _COINIT_MULTITHREADED,
    _IID_IUIAutomation,
    _S_FALSE,
    _S_OK,
    _UIA_GET_FOCUSED_ELEMENT_INDEX,
    _com_release,
    _com_vtable,
    _guid_from_string,
)
from src.recorder.uia_thread import skip_if_caller_gave_up
from src.recorder.window_snapshot import (
    window_at_point,
)
from src.recorder.verify_signals._constants import (
    _UIA_PARENT_WALK_CONTROL,
    _UIA_PARENT_WALK_SCROLL,
    _UIA_GET_RAW_VIEW_WALKER,
)
from src.recorder.verify_signals.scroll_observations import (
    note_scroll_observation,
    _scroll_target_payload,
)
from src.recorder.verify_signals.scroll_format import (
    _is_scroll_percent_number,
)
from src.recorder.verify_signals.pins import (
    remember_combo_pin,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_expand_state,
    _uia_control_state,
    _uia_focused_value,
    _collect_combo_fields,
    _uia_focused_root_hwnd,
    _walk_for,
)
from src.recorder.verify_signals.scroll_position import (
    _collect_scroll_position_host,
)
from src.recorder.verify_signals.scroll_host import (
    note_scroll_host_observation,
    _log_scroll_host,
    _scroll_host_payload,
    _scroll_host_for_point,
    _scroll_child_under_point,
    _read_scroll_via_host,
)


@skip_if_caller_gave_up
def _read_uia_fields_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    want_control: bool,
    want_focused: bool,
    want_scroll: bool,
    want_combo: bool = False,
    want_scroll_host: bool = False,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One automation object for the fields this step asked for. Empty on failure.

    ``want_scroll_host`` (recording) also stores ``scroll_host``: identity and
    parent chain of the element that supplied the scroll value. ``scroll_host``
    (replay) reads the scroll straight from that element first, then falls back
    to the point walk; ``scroll_via`` names the path that answered.
    """
    if os.name != "nt" or not (
        want_control or want_focused or want_scroll or want_combo
    ):
        return {}
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return {}

    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    point_element: ctypes.c_void_p | None = None
    focused: ctypes.c_void_p | None = None
    fields: dict[str, Any] = {}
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
            return {}
        automation = automation_ptr

        need_point = want_control or want_scroll or want_combo
        if need_point and cursor_xy is not None:
            from src.recorder.uia_probe import _element_from_point

            point_element = _element_from_point(
                automation, int(cursor_xy[0]), int(cursor_xy[1])
            )

        if want_focused or want_combo:
            get_focused = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(
                _com_vtable(automation, _UIA_GET_FOCUSED_ELEMENT_INDEX + 1)[
                    _UIA_GET_FOCUSED_ELEMENT_INDEX
                ]
            )
            focused_ptr = ctypes.c_void_p()
            hr = get_focused(automation, ctypes.byref(focused_ptr))
            if hr == _S_OK and focused_ptr:
                focused = focused_ptr

        # Focused children often have no native handle, so the parent walk needs
        # a walker even when the step did not ask for a point-element control.
        use_scroll_host = bool(want_scroll and scroll_host)
        need_walker = (
            want_focused
            or use_scroll_host
            or (
                point_element is not None
                and (want_control or want_scroll or want_combo)
            )
        )
        if need_walker:
            get_walker = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
            walker_ptr = ctypes.c_void_p()
            hr = get_walker(automation, ctypes.byref(walker_ptr))
            if hr == _S_OK and walker_ptr:
                walker = walker_ptr

        if want_control and point_element is not None:
            state = _walk_for(
                point_element,
                walker,
                _UIA_PARENT_WALK_CONTROL,
                _uia_control_state,
            )
            if isinstance(state, str) and state:
                fields["control_state"] = state
            expand_state = _walk_for(
                point_element,
                walker,
                _UIA_PARENT_WALK_CONTROL,
                _uia_expand_state,
            )
            if isinstance(expand_state, str) and expand_state:
                fields["expand_state"] = expand_state
        if want_scroll and (point_element is not None or use_scroll_host):
            # RangeValue.Value first (raw); else ScrollPattern percents.
            scroll_sampled_at = time.time()
            collected: dict[str, float] | float | None = None
            scroll_source: str | None = None
            host_depth: int | None = None
            host_axes: list[str] = []
            scroll_via: str | None = None
            if use_scroll_host:
                collected, scroll_source = _read_scroll_via_host(
                    automation, walker, scroll_host
                )
                if collected is not None:
                    scroll_via = "host"
                else:
                    _log_scroll_host(
                        "scroll host not resolved; "
                        + (
                            "falling back to the pinned point"
                            if point_element is not None
                            else "no pinned point to fall back to"
                        )
                    )
            if collected is None and point_element is not None:
                (
                    collected,
                    scroll_source,
                    host_depth,
                    host_axes,
                ) = _collect_scroll_position_host(
                    point_element,
                    walker,
                    _UIA_PARENT_WALK_SCROLL,
                )
                if use_scroll_host and collected is not None:
                    scroll_via = "point"
            child_host_payload: dict[str, Any] | None = None
            if collected is None and point_element is not None:
                scroll_child = _scroll_child_under_point(walker, point_element, cursor_xy)
                if scroll_child is not None:
                    try:
                        (
                            collected,
                            scroll_source,
                            _child_depth,
                            host_axes,
                        ) = _collect_scroll_position_host(scroll_child, None, 1)
                        if use_scroll_host and collected is not None:
                            scroll_via = "point"
                        if want_scroll_host and scroll_via is None and collected is not None:
                            child_host_payload = _scroll_host_payload(
                                automation,
                                walker,
                                scroll_child,
                                axes=host_axes,
                                source=scroll_source,
                                root=(
                                    window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
                                    if cursor_xy is not None
                                    else None
                                ),
                            )
                    except Exception:
                        pass
                    finally:
                        _com_release(scroll_child)
            if child_host_payload:
                fields["scroll_host"] = child_host_payload
            if use_scroll_host and scroll_via:
                fields["scroll_via"] = scroll_via
                _log_scroll_host(f"scroll read via {scroll_via}")
            if (
                want_scroll_host
                and scroll_via is None
                and collected is not None
                and host_depth is not None
                and point_element is not None
            ):
                host_payload = _scroll_host_for_point(
                    automation,
                    walker,
                    point_element,
                    host_depth,
                    host_axes,
                    scroll_source,
                    cursor_xy,
                )
                if host_payload:
                    fields["scroll_host"] = host_payload
            if isinstance(collected, dict) and collected:
                fields["scroll"] = {
                    axis: round(float(value), 1)
                    for axis, value in collected.items()
                    if axis in {"vertical", "horizontal"}
                    and _is_scroll_percent_number(value)
                }
                if scroll_source:
                    fields["scroll_source"] = scroll_source
            elif isinstance(collected, float):
                fields["scroll"] = collected
                if scroll_source:
                    fields["scroll_source"] = scroll_source
            observed = fields.get("scroll")
            if (
                isinstance(observed, dict)
                and observed
                and cursor_xy is not None
                and point_element is not None
            ):
                note_scroll_observation(
                    cursor_xy,
                    observed,
                    fields.get("scroll_source")
                    if isinstance(fields.get("scroll_source"), str)
                    else None,
                    _scroll_target_payload(automation, point_element),
                    at=scroll_sampled_at,
                )
                if isinstance(fields.get("scroll_host"), dict):
                    note_scroll_host_observation(
                        cursor_xy, fields["scroll_host"], at=scroll_sampled_at
                    )
        if want_combo:
            combo_fields = _collect_combo_fields(point_element, walker, focused)
            if combo_fields:
                fields.update(combo_fields)
                if cursor_xy is not None:
                    remember_combo_pin(cursor_xy)
        if want_focused:
            focused_value = None
            if focused is not None:
                focused_value = _uia_focused_value(focused)
                focused_hwnd = _uia_focused_root_hwnd(focused, walker)
                if focused_hwnd:
                    fields["focused_window_hwnd"] = focused_hwnd
            fields["focused"] = focused_value
        return fields
    except Exception:
        return fields
    finally:
        _com_release(focused)
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def read_uia_fields(
    *,
    cursor_xy: tuple[int, int] | None,
    want_control: bool,
    want_focused: bool,
    want_scroll: bool,
    want_combo: bool = False,
    want_scroll_host: bool = False,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Marshal UIA field reads onto the dedicated UIA worker thread."""
    from src.recorder.uia_thread import uia_call

    host_kwargs: dict[str, Any] = {}
    if want_scroll_host:
        host_kwargs["want_scroll_host"] = True
    if scroll_host:
        host_kwargs["scroll_host"] = scroll_host
    try:
        result = uia_call(
            _read_uia_fields_impl,
            cursor_xy=cursor_xy,
            want_control=want_control,
            want_focused=want_focused,
            want_scroll=want_scroll,
            want_combo=want_combo,
            timeout_s=2.5,
            **host_kwargs,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}
