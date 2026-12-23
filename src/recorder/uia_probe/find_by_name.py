"""Find UIA data items and elements by name/value."""

from __future__ import annotations

import ctypes
import os
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from src.recorder.focus_point import (
    _S_FALSE,
    _S_OK,
    _com_release,
    _com_vtable,
)
from src.recorder.uia_probe._constants import (
    _UIA_FIND_FIRST,
    _UIA_FIND_ALL,
    _UIA_ARRAY_GET_LENGTH,
    _UIA_ARRAY_GET_ELEMENT,
    _UIA_DATAITEM_CONTROL_TYPE_ID,
    _TREE_SCOPE_DESCENDANTS,
    RectXywh,
    _NAME_FINDALL_MAX_HITS,
)
from src.recorder.uia_probe.labels import (
    is_oversized_uia_rect,
    control_type_token_from_id,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
    _element_label_parts,
)
from src.recorder.uia_probe.com_core import (
    _coinitialize_uia,
    _create_uia_automation,
    _element_from_handle,
)
from src.recorder.uia_probe.conditions import (
    _create_control_type_condition,
    _create_name_condition,
    _create_and_condition,
)


# Query keys that Google regenerates per render or browser session. They do not
# change which page a hyperlink opens, so they are ignored when two URL Values
# are compared. Page-identity keys (``q``, ``start``, ``tbm``, ...) are kept, so
# a different results page still mismatches.
_VOLATILE_URL_QUERY_KEYS = frozenset(
    {"sxsrf", "ei", "ved", "sca_esv", "biw", "bih", "gsessionid", "sa"}
)


def _http_url_identity(
    value: str,
) -> tuple[str, str, str, tuple[tuple[str, str], ...], str] | None:
    """Comparable identity for an http(s) URL, or ``None`` for other text."""
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    query = tuple(
        sorted(
            (key, val)
            for key, val in parse_qsl(parts.query, keep_blank_values=True)
            if key.lower() not in _VOLATILE_URL_QUERY_KEYS
        )
    )
    return (
        parts.scheme.lower(),
        parts.netloc.lower(),
        parts.path or "/",
        query,
        parts.fragment,
    )


def uia_value_matches(recorded: Any, live: Any) -> bool:
    """True when a live UIA Value matches the recorded Value.

    Exact strip-equality, except that two http(s) URLs match when they agree on
    scheme, host, path, fragment, and every query parameter outside
    ``_VOLATILE_URL_QUERY_KEYS``. Chrome hyperlinks expose their ``href`` as
    Value, and Google results URLs change ``sxsrf``/``ei``/``ved`` on each
    session, so exact equality rejects the same link on replay. Placeholder
    ``href="#"`` URLs also match across differing path/query when one side is
    the bare same-host root ending in ``#`` (see below).
    """
    rec = str(recorded or "").strip()
    liv = str(live or "").strip()
    if rec == liv:
        return True
    rec_id = _http_url_identity(rec)
    liv_id = _http_url_identity(liv)
    if rec_id is not None and rec_id == liv_id:
        return True
    # Placeholder ``href="#"`` links (e.g. the YouTube guide「更多」toggle):
    # Chrome resolves "#" against the document/base URL, so the same element
    # reports ``https://www.youtube.com/results?search_query=weather#`` in one
    # state and ``https://www.youtube.com/#`` in another. When one side is the
    # bare host root with no query and both raw values end in ``#`` (empty
    # fragment), path/query are resolution artifacts, not page identity.
    if (
        rec_id is not None
        and liv_id is not None
        and rec.endswith("#")
        and liv.endswith("#")
        and rec_id[0] == liv_id[0]
        and rec_id[1] == liv_id[1]
        and (
            (rec_id[2] in ("", "/") and not rec_id[3])
            or (liv_id[2] in ("", "/") and not liv_id[3])
        )
    ):
        return True
    return False


def _unique_data_item_hit_by_value(
    hits: list[tuple[RectXywh, str, str, str]],
    value: str,
) -> tuple[RectXywh, str, str] | None:
    """Pick the unique FindAll Name hit whose live Value strip-equals ``value``.

    COM FindAll is Name (+ ControlType) only; Value is filtered here. Returns
    ``None`` when zero or multiple Value matches.
    """
    target = str(value or "").strip()
    if not target:
        return None
    matched: list[tuple[RectXywh, str, str]] = []
    for item in hits:
        if not (
            isinstance(item, tuple)
            and len(item) >= 3
            and isinstance(item[0], tuple)
            and len(item[0]) == 4
        ):
            continue
        bbox, live_name, live_value = item[0], item[1], item[2]
        if not uia_value_matches(target, live_value):
            continue
        matched.append(
            (
                bbox,  # type: ignore[arg-type]
                str(live_name or ""),
                str(live_value or ""),
            )
        )
    if len(matched) != 1:
        return None
    return matched[0]


def _find_uia_data_item_by_name_impl(
    hwnd: int, name: str
) -> tuple[RectXywh, str, str] | None:
    """Worker-thread FindFirst: DataItem AND Name under ``hwnd``."""
    target = str(name or "").strip()
    if not int(hwnd or 0) or not target:
        return None

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return None

    automation: ctypes.c_void_p | None = None
    root: ctypes.c_void_p | None = None
    type_cond: ctypes.c_void_p | None = None
    name_cond: ctypes.c_void_p | None = None
    and_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    try:
        automation = _create_uia_automation()
        if automation is None:
            return None
        root = _element_from_handle(automation, int(hwnd))
        if root is None:
            return None
        type_cond = _create_control_type_condition(
            automation, _UIA_DATAITEM_CONTROL_TYPE_ID
        )
        if type_cond is None:
            return None
        name_cond = _create_name_condition(automation, target)
        if name_cond is None:
            return None
        and_cond = _create_and_condition(automation, type_cond, name_cond)
        if and_cond is None:
            return None

        find_first = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(root, _UIA_FIND_FIRST + 1)[_UIA_FIND_FIRST])
        found_ptr = ctypes.c_void_p()
        hr = find_first(
            root,
            _TREE_SCOPE_DESCENDANTS,
            and_cond,
            ctypes.byref(found_ptr),
        )
        # S_FALSE / null element = no match.
        if hr not in (_S_OK, _S_FALSE) or not found_ptr:
            return None
        found = found_ptr
        bounds = _element_bounding_xyxy(found)
        if bounds is None:
            return None
        x1, y1, x2, y2 = (int(v) for v in bounds)
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return None
        _label, live_name, live_value = _element_label_parts(found)
        return (
            (x1, y1, w, h),
            str(live_name or ""),
            str(live_value or ""),
        )
    except Exception:
        return None
    finally:
        _com_release(found)
        _com_release(and_cond)
        _com_release(name_cond)
        _com_release(type_cond)
        _com_release(root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def find_uia_data_item_by_name(
    hwnd: int,
    name: str,
    *,
    value: str = "",
    timeout_s: float = 2.5,
) -> tuple[RectXywh, str, str] | None:
    """Find a DataItem under ``hwnd`` by Name, optionally disambiguated by Value.

    When ``value`` is empty: FindFirst with ControlType=DataItem AND Name=``name``
    (Excel-style unique cell Names such as ``N15``).

    When ``value`` is set: FindAll with the same Name+DataItem PropertyCondition
    (Value is **not** a COM search filter), then keep hits whose live ValuePattern
    strip-equals ``value``. Returns the hit only when exactly one Value match
    remains — used for column-named grid cells (e.g. Name=``電腦名稱``,
    Value=``Red-Hat10``).

    Returns ``(screen_xywh, live_name, live_value)`` or ``None``. Does not add
    DataItems to the default budgeted FindAll walk — targeted lookup only.
    Marshals onto the UIA worker thread when not already running there.
    """
    if os.name != "nt" or not int(hwnd or 0) or not str(name or "").strip():
        return None
    target_value = str(value or "").strip()
    if target_value:
        hits = find_uia_elements_by_name(
            int(hwnd),
            str(name),
            control_type_id=_UIA_DATAITEM_CONTROL_TYPE_ID,
            timeout_s=float(timeout_s),
        )
        return _unique_data_item_hit_by_value(hits, target_value)

    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _find_uia_data_item_by_name_impl,
            int(hwnd),
            str(name),
            timeout_s=float(timeout_s),
        )
    except Exception:
        return None
    if (
        isinstance(result, tuple)
        and len(result) == 3
        and isinstance(result[0], tuple)
        and len(result[0]) == 4
    ):
        return result  # type: ignore[return-value]
    return None


def _find_uia_elements_by_name_impl(
    hwnd: int,
    name: str,
    control_type_id: int | None,
) -> list[tuple[RectXywh, str, str, str]]:
    """Worker-thread FindAll: Name=``name`` (optional ControlType AND)."""
    target = str(name or "").strip()
    if not int(hwnd or 0) or not target:
        return []

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return []

    automation: ctypes.c_void_p | None = None
    root: ctypes.c_void_p | None = None
    type_cond: ctypes.c_void_p | None = None
    name_cond: ctypes.c_void_p | None = None
    and_cond: ctypes.c_void_p | None = None
    query_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    out: list[tuple[RectXywh, str, str, str]] = []
    try:
        automation = _create_uia_automation()
        if automation is None:
            return []
        root = _element_from_handle(automation, int(hwnd))
        if root is None:
            return []
        name_cond = _create_name_condition(automation, target)
        if name_cond is None:
            return []
        query_cond = name_cond
        if control_type_id is not None and int(control_type_id) > 0:
            type_cond = _create_control_type_condition(
                automation, int(control_type_id)
            )
            if type_cond is None:
                return []
            and_cond = _create_and_condition(automation, type_cond, name_cond)
            if and_cond is None:
                return []
            query_cond = and_cond

        root_bounds = _element_bounding_xyxy(root)
        window_xywh: RectXywh | None = None
        if root_bounds is not None:
            rx1, ry1, rx2, ry2 = (int(v) for v in root_bounds)
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw > 0 and rh > 0:
                window_xywh = (rx1, ry1, rw, rh)

        find_all = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(root, _UIA_FIND_ALL + 1)[_UIA_FIND_ALL])
        found_ptr = ctypes.c_void_p()
        hr = find_all(
            root,
            _TREE_SCOPE_DESCENDANTS,
            query_cond,
            ctypes.byref(found_ptr),
        )
        if hr != _S_OK or not found_ptr:
            return []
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
            return []
        hit_count = min(int(length.value), _NAME_FINDALL_MAX_HITS)
        for index in range(hit_count):
            elem_ptr = ctypes.c_void_p()
            if get_element(found, index, ctypes.byref(elem_ptr)) != _S_OK or not elem_ptr:
                continue
            element = elem_ptr
            try:
                bounds = _element_bounding_xyxy(element)
                if bounds is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in bounds)
                w = x2 - x1
                h = y2 - y1
                if w <= 0 or h <= 0:
                    continue
                if window_xywh is not None and is_oversized_uia_rect(
                    (x1, y1, w, h), window_xywh
                ):
                    continue
                _label, live_name, live_value = _element_label_parts(element)
                ct = control_type_token_from_id(
                    _element_control_type(element, cached=False)
                )
                out.append(
                    (
                        (x1, y1, w, h),
                        str(live_name or ""),
                        str(live_value or ""),
                        str(ct or ""),
                    )
                )
            finally:
                _com_release(element)
        return out
    except Exception:
        return []
    finally:
        _com_release(found)
        _com_release(and_cond)
        _com_release(name_cond)
        _com_release(type_cond)
        _com_release(root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def find_uia_elements_by_name(
    hwnd: int,
    name: str,
    *,
    control_type_id: int | None = None,
    timeout_s: float = 2.5,
) -> list[tuple[RectXywh, str, str, str]]:
    """FindAll under ``hwnd``: Name=``name`` (optional ControlType AND).

    Returns ``[(screen_xywh, live_name, live_value, control_type_token), ...]``.
    Zero/oversized rects are dropped. Use the **raw** (pre-lookalike-fold) Name
    for the COM PropertyCondition. Marshals onto the UIA worker thread.
    """
    if os.name != "nt" or not int(hwnd or 0) or not str(name or "").strip():
        return []
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _find_uia_elements_by_name_impl,
            int(hwnd),
            str(name),
            int(control_type_id) if control_type_id is not None else None,
            timeout_s=float(timeout_s),
        )
    except Exception:
        return []
    if not isinstance(result, list):
        return []
    cleaned: list[tuple[RectXywh, str, str, str]] = []
    for item in result:
        if (
            isinstance(item, tuple)
            and len(item) == 4
            and isinstance(item[0], tuple)
            and len(item[0]) == 4
        ):
            cleaned.append(item)  # type: ignore[arg-type]
    return cleaned
