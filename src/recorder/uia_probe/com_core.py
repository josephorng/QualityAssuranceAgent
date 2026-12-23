"""UIA COM setup and element-from-handle/point, parent, and hover-root helpers."""

from __future__ import annotations

import ctypes
import os
import time
from typing import Any, Callable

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
from src.recorder.uia_probe._constants import (
    _UIA_ELEMENT_FROM_HANDLE,
    _UIA_ELEMENT_FROM_POINT,
    _UIA_EFP_RETRYABLE_HRESULTS,
    _UIA_EFP_RETRY_DELAY_S,
    _UIA_EFP_MAX_ATTEMPTS,
    _UIA_GET_CONTROL_VIEW_WALKER,
    _UIA_TREE_WALKER_GET_PARENT_ELEMENT,
    _UIA_DOCUMENT_CONTROL_TYPE_ID,
    _UIA_WINDOW_CONTROL_TYPE_ID,
    _HOVER_SUBTREE_AREA_FRAC,
    _HOVER_SUBTREE_MAX_CLIMB,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
    _element_native_hwnd,
)
from src.recorder.uia_probe.scrollbar_rects import (
    _xyxy_area,
)


def _uia_hr_u32(hr: int) -> int:
    return int(hr) & 0xFFFFFFFF


def _uia_hr_is_retryable(hr: int) -> bool:
    """True for transient COM codes safe to retry on ElementFromPoint."""
    return _uia_hr_u32(hr) in _UIA_EFP_RETRYABLE_HRESULTS


def _call_element_from_point_with_retry(
    call: Callable[[], int],
    *,
    max_attempts: int = _UIA_EFP_MAX_ATTEMPTS,
    delay_s: float = _UIA_EFP_RETRY_DELAY_S,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Invoke ``call`` (returning HRESULT); retry on transient COM codes.

    ``call`` should perform one ElementFromPoint attempt and return its
    HRESULT. Up to ``max_attempts - 1`` retries sleep ``delay_s`` between
    tries. Non-retryable failures and ``S_OK`` return immediately.
    """
    attempts = max(1, int(max_attempts))
    hr = call()
    for _ in range(attempts - 1):
        if hr == _S_OK or not _uia_hr_is_retryable(hr):
            return hr
        sleep(float(delay_s))
        hr = call()
    return hr


def _coinitialize_uia() -> tuple[Any, bool] | tuple[None, bool]:
    """Return ``(ole32, initialized_here)`` or ``(None, False)`` on failure."""
    if os.name != "nt":
        return None, False
    ole32 = ctypes.windll.ole32
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        return ole32, True
    if hr in (_S_OK, _S_FALSE) or (hr & 0xFFFFFFFF) == 0x80010106:
        return ole32, False
    return None, False


def _create_uia_automation() -> ctypes.c_void_p | None:
    ole32 = ctypes.windll.ole32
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
        return None
    return automation_ptr


def _element_from_handle(
    automation: ctypes.c_void_p, hwnd: int
) -> ctypes.c_void_p | None:
    element_from_handle = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_ELEMENT_FROM_HANDLE + 1)[
            _UIA_ELEMENT_FROM_HANDLE
        ]
    )
    root_ptr = ctypes.c_void_p()
    hr = element_from_handle(
        automation,
        ctypes.c_void_p(int(hwnd)),
        ctypes.byref(root_ptr),
    )
    if hr != _S_OK or not root_ptr:
        return None
    return root_ptr


def _element_from_point(
    automation: ctypes.c_void_p, x: int, y: int
) -> ctypes.c_void_p | None:
    """ElementFromPoint with short retries on transient COM HRESULTs."""

    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    element_from_point = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        _POINT,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_ELEMENT_FROM_POINT + 1)[
            _UIA_ELEMENT_FROM_POINT
        ]
    )
    holder: dict[str, ctypes.c_void_p | None] = {"ptr": None}

    def _once() -> int:
        # Drop a prior failed attempt's pointer before retrying.
        prev = holder["ptr"]
        if prev is not None:
            _com_release(prev)
            holder["ptr"] = None
        element_ptr = ctypes.c_void_p()
        hr = element_from_point(
            automation,
            _POINT(int(x), int(y)),
            ctypes.byref(element_ptr),
        )
        if hr == _S_OK and element_ptr:
            holder["ptr"] = element_ptr
        return int(hr)

    hr = _call_element_from_point_with_retry(_once)
    if hr != _S_OK or holder["ptr"] is None:
        return None
    return holder["ptr"]


def _control_view_parent(
    automation: ctypes.c_void_p, element: ctypes.c_void_p
) -> ctypes.c_void_p | None:
    get_walker = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(
        _com_vtable(automation, _UIA_GET_CONTROL_VIEW_WALKER + 1)[
            _UIA_GET_CONTROL_VIEW_WALKER
        ]
    )
    walker_ptr = ctypes.c_void_p()
    hr = get_walker(automation, ctypes.byref(walker_ptr))
    if hr != _S_OK or not walker_ptr:
        return None
    walker = walker_ptr
    try:
        get_parent = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(walker, _UIA_TREE_WALKER_GET_PARENT_ELEMENT + 1)[
                _UIA_TREE_WALKER_GET_PARENT_ELEMENT
            ]
        )
        parent_ptr = ctypes.c_void_p()
        hr = get_parent(walker, element, ctypes.byref(parent_ptr))
        if hr != _S_OK or not parent_ptr:
            return None
        return parent_ptr
    finally:
        _com_release(walker)


def _com_addref(ptr: ctypes.c_void_p | None) -> None:
    if not ptr:
        return
    addref = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(_com_vtable(ptr, 3)[1])
    addref(ptr)


def _hover_container_ready(
    element: ctypes.c_void_p,
    *,
    top_hwnd: int,
    min_area: int,
) -> bool:
    box = _element_bounding_xyxy(element)
    control_type = _element_control_type(element)
    native = _element_native_hwnd(element)
    area = _xyxy_area(box) if box is not None else 0
    if int(top_hwnd) > 0 and native == int(top_hwnd):
        return True
    if area >= int(min_area):
        return True
    return control_type in (
        _UIA_WINDOW_CONTROL_TYPE_ID,
        _UIA_DOCUMENT_CONTROL_TYPE_ID,
    )


def _climb_hover_findall_root(
    automation: ctypes.c_void_p,
    start: ctypes.c_void_p,
    *,
    top_hwnd: int,
    window_area: int,
) -> ctypes.c_void_p | None:
    """Return an AddRef'd container for hover FindAll (caller must release).

    Stops at the first ancestor whose area is >= ``_HOVER_SUBTREE_AREA_FRAC`` of
    the top-level window, or Window/Document, or whose native hwnd is
    ``top_hwnd``. Returns ``None`` when the caller should fall back to
    ``ElementFromHandle(top_hwnd)``.
    """
    min_area = max(1, int(float(window_area) * float(_HOVER_SUBTREE_AREA_FRAC)))
    current = start
    owned = False
    for _ in range(int(_HOVER_SUBTREE_MAX_CLIMB)):
        if _hover_container_ready(
            current, top_hwnd=int(top_hwnd), min_area=min_area
        ):
            if not owned:
                _com_addref(current)
            return current
        parent = _control_view_parent(automation, current)
        if owned:
            _com_release(current)
        if parent is None:
            return None
        current = parent
        owned = True
    if owned:
        _com_release(current)
    return None
