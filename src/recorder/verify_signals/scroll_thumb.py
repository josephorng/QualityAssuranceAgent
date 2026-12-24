"""Refresh a scrollbar thumb after an absolute set by clicking it."""

from __future__ import annotations

import ctypes
from typing import Any

from src.recorder.focus_point import (
    _S_OK,
    _com_release,
    _com_vtable,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_element_xywh,
)
from src.recorder.verify_signals.scroll_position import (
    _uia_is_scrollbar_control,
)


def _log_scroll_thumb_refresh(message: str) -> None:
    """Best-effort info log for SetValue thumb refresh (no hard dependency)."""
    try:
        from cua_mcp.select_mouse_target import _log_info

        _log_info(message)
    except Exception:
        pass
    try:
        from src.common.run_state import log_info_if_ready

        log_info_if_ready(message)
    except Exception:
        pass


def _uia_thumb_center_under_element(
    automation: ctypes.c_void_p | None,
    element: ctypes.c_void_p,
) -> tuple[int, int] | None:
    """FindAll Thumb descendants under ``element``; return matched center."""
    if automation is None:
        return None
    track = _uia_element_xywh(element)
    if track is None:
        return None
    try:
        from src.recorder.uia_probe import match_scrollbar_thumb_center
        from src.recorder.uia_probe._constants import (
            _UIA_ARRAY_GET_ELEMENT,
            _UIA_ARRAY_GET_LENGTH,
            _UIA_FIND_ALL,
            _UIA_THUMB_CONTROL_TYPE_ID,
            _TREE_SCOPE_DESCENDANTS,
        )
        from src.recorder.uia_probe.conditions import _create_control_type_condition
        from src.recorder.uia_probe.element_props import _element_bounding_xyxy
    except Exception:
        return None

    type_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    thumbs: list[tuple[int, int, int, int]] = []
    try:
        type_cond = _create_control_type_condition(
            automation, int(_UIA_THUMB_CONTROL_TYPE_ID)
        )
        if type_cond is None:
            return None
        find_all = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(element, _UIA_FIND_ALL + 1)[_UIA_FIND_ALL])
        found_ptr = ctypes.c_void_p()
        hr = find_all(
            element,
            int(_TREE_SCOPE_DESCENDANTS),
            type_cond,
            ctypes.byref(found_ptr),
        )
        if hr != _S_OK or not found_ptr:
            return None
        found = found_ptr
        get_length = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(found, _UIA_ARRAY_GET_LENGTH + 1)[_UIA_ARRAY_GET_LENGTH])
        get_element = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(found, _UIA_ARRAY_GET_ELEMENT + 1)[_UIA_ARRAY_GET_ELEMENT])
        length = ctypes.c_int(0)
        if get_length(found, ctypes.byref(length)) != _S_OK:
            return None
        for index in range(min(int(length.value), 32)):
            elem_ptr = ctypes.c_void_p()
            if get_element(found, index, ctypes.byref(elem_ptr)) != _S_OK or not elem_ptr:
                continue
            child = elem_ptr
            try:
                bounds = _element_bounding_xyxy(child)
                if bounds is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in bounds)
                if x2 <= x1 or y2 <= y1:
                    continue
                thumbs.append((x1, y1, x2, y2))
            finally:
                _com_release(child)
        return match_scrollbar_thumb_center(track, thumbs)
    except Exception:
        return None
    finally:
        _com_release(found)
        _com_release(type_cond)


def _thumb_refresh_point_for_set_host(
    automation: ctypes.c_void_p | None,
    host: ctypes.c_void_p,
) -> tuple[tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Thumb click point + track bbox for the element absolute SetValue used."""
    track = _uia_element_xywh(host)
    if _uia_is_scrollbar_control(host):
        thumb = _uia_thumb_center_under_element(automation, host)
        return thumb, track
    # Leaf RangeValue is often the thumb itself — use its center.
    if track is None:
        return None, None
    sx, sy, sw, sh = track
    return (sx + sw // 2, sy + sh // 2), track


def _grab_scrollbar_region_bgr_for_thumb(
    scrollbar_xywh: tuple[int, int, int, int],
) -> tuple[Any, tuple[int, int]] | None:
    """Screen crop covering ``scrollbar_xywh`` as BGR + origin (pixel thumb)."""
    try:
        import mss
        import numpy as np
    except Exception:
        return None
    sx, sy, sw, sh = (int(v) for v in scrollbar_xywh[:4])
    if sw <= 0 or sh <= 0:
        return None
    pad = 2
    left = sx - pad
    top = sy - pad
    width = sw + 2 * pad
    height = sh + 2 * pad
    try:
        with mss.mss() as sct:
            shot = sct.grab(
                {"left": left, "top": top, "width": width, "height": height}
            )
            bgra = np.asarray(shot, dtype=np.uint8)
            if bgra.ndim != 3 or bgra.shape[2] < 3:
                return None
            bgr = bgra[:, :, :3].copy()
            return bgr, (left, top)
    except Exception:
        return None


def _resolve_absolute_set_thumb_click(
    thumb_xy: tuple[int, int] | None,
    track_xywh: tuple[int, int, int, int] | None,
) -> tuple[int, int] | None:
    """Prefer UIA thumb; optional pixel estimate on track. Never use track center."""
    if thumb_xy is not None:
        return int(thumb_xy[0]), int(thumb_xy[1])
    if track_xywh is None:
        return None
    grabbed = _grab_scrollbar_region_bgr_for_thumb(track_xywh)
    if grabbed is None:
        return None
    bgr, origin = grabbed
    try:
        from cua_mcp.scrollbar_arrows import estimate_scrollbar_thumb_center_from_bgr

        estimated = estimate_scrollbar_thumb_center_from_bgr(
            bgr, track_xywh, screen_origin=origin
        )
    except Exception:
        return None
    if estimated is None:
        return None
    return int(estimated[0]), int(estimated[1])


def _click_scroll_thumb_refresh(xy: tuple[int, int]) -> bool:
    """Left-click ``xy`` to refresh old hosts after absolute SetValue."""
    try:
        import pyautogui
    except Exception:
        return False
    rx, ry = int(xy[0]), int(xy[1])
    try:
        from src.common.run_control import notify_pointer_target

        notify_pointer_target(rx, ry)
    except Exception:
        pass
    try:
        pyautogui.click(x=rx, y=ry, button="left")
        return True
    except Exception:
        try:
            # Fail-safe corner: nudge inward then retry once.
            previous = bool(getattr(pyautogui, "FAILSAFE", True))
            pyautogui.FAILSAFE = False
            try:
                pos = pyautogui.position()
                pyautogui.moveTo(
                    x=max(1, int(pos.x)),
                    y=max(1, int(pos.y)),
                    duration=0,
                )
            finally:
                pyautogui.FAILSAFE = previous
            pyautogui.click(x=rx, y=ry, button="left")
            return True
        except Exception:
            return False
