"""VARIANT structure and BSTR/I4 helpers for UIA property conditions."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

from src.recorder.uia_probe._constants import (
    _VT_I4,
    _VT_BSTR,
)


class _VARIANT_UNION(ctypes.Union):
    _fields_ = [
        ("lVal", ctypes.c_long),
        ("llVal", ctypes.c_longlong),
        ("dblVal", ctypes.c_double),
        ("pv", ctypes.c_void_p),
        ("raw", ctypes.c_byte * 16),
    ]


class VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("_", _VARIANT_UNION),
    ]


def _variant_i4(value: int) -> VARIANT:
    var = VARIANT()
    var.vt = _VT_I4
    var._.lVal = int(value)
    return var


def _variant_bstr(value: str) -> tuple[VARIANT, ctypes.c_void_p | None]:
    """Build a VT_BSTR VARIANT; caller must ``SysFreeString`` the returned ptr."""
    oleaut32 = ctypes.windll.oleaut32
    oleaut32.SysAllocString.argtypes = [wintypes.LPCWSTR]
    oleaut32.SysAllocString.restype = ctypes.c_void_p
    bstr = oleaut32.SysAllocString(wintypes.LPCWSTR(str(value)))
    var = VARIANT()
    var.vt = _VT_BSTR
    var._.pv = bstr
    return var, bstr


def _sys_free_string(bstr: ctypes.c_void_p | None) -> None:
    if not bstr:
        return
    try:
        ctypes.windll.oleaut32.SysFreeString(ctypes.c_void_p(int(bstr)))
    except Exception:
        pass
