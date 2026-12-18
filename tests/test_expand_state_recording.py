"""Unit tests for UIA ExpandCollapsePattern state recording."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

from src.recorder import compile_tool_calls, uia_probe, verify_signals


def _make_fake_pattern_vtable(
    slot: int,
    state_value: int,
    hr: int = 0,
) -> tuple[ctypes.Array, ctypes.CFUNCTYPE]:
    """Build a fake COM vtable array whose ``slot`` writes ``state_value``."""
    fn_type = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    )

    def _get_state(_self: Any, out_ptr: Any) -> int:
        out_ptr[0] = state_value
        return hr

    cb = fn_type(_get_state)
    vtable = (ctypes.c_void_p * (slot + 1))()
    vtable[slot] = ctypes.cast(cb, ctypes.c_void_p).value
    return vtable, cb


def _make_fake_element_vtable(
    slot: int,
    pattern_map: dict[int, int],
) -> tuple[ctypes.Array, ctypes.CFUNCTYPE]:
    """Build a fake IUIAutomationElement vtable returning fake pattern pointers."""
    fn_type = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )

    def _get_pattern(_self: Any, pattern_id: int, out_ptr: Any) -> int:
        ptr = pattern_map.get(int(pattern_id), 0)
        out_ptr[0] = ptr
        return 0 if ptr else -1

    cb = fn_type(_get_pattern)
    vtable = (ctypes.c_void_p * (slot + 1))()
    vtable[slot] = ctypes.cast(cb, ctypes.c_void_p).value
    return vtable, cb


@pytest.mark.parametrize(
    ("raw_state", "expected"),
    [
        (0, "collapsed"),
        (1, "expanded"),
        (2, "partial"),
        (3, None),  # LeafNode
    ],
)
def test_uia_probe_element_expand_state_mapping(
    monkeypatch: pytest.MonkeyPatch,
    raw_state: int,
    expected: str | None,
) -> None:
    fake_elem_addr = 0x1000
    fake_pat_addr = 0x2000
    elem_vt, _elem_cb = _make_fake_element_vtable(
        uia_probe._UIA_GET_CURRENT_PATTERN,
        {uia_probe._UIA_EXPAND_COLLAPSE_PATTERN: fake_pat_addr},
    )
    pat_vt, _pat_cb = _make_fake_pattern_vtable(
        uia_probe._UIA_EXPAND_GET_CURRENT_STATE,
        raw_state,
    )

    def _fake_com_vtable(ptr: Any, _count: int) -> Any:
        addr = ptr.value if isinstance(ptr, ctypes.c_void_p) else int(ptr)
        if addr == fake_elem_addr:
            return elem_vt
        if addr == fake_pat_addr:
            return pat_vt
        raise AssertionError(f"Unexpected COM ptr {addr:#x}")

    monkeypatch.setattr(uia_probe, "_com_vtable", _fake_com_vtable)
    monkeypatch.setattr(uia_probe, "_com_release", lambda _p: None)

    result = uia_probe._element_expand_state(ctypes.c_void_p(fake_elem_addr))
    assert result == expected


def test_apply_efp_leaf_fields_sets_and_clears_expand_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(uia_probe, "_element_label_parts", lambda _e: ("維護", "維護", ""))
    monkeypatch.setattr(uia_probe, "_element_bounding_xyxy", lambda _e: (10, 20, 110, 45))
    monkeypatch.setattr(uia_probe, "_element_control_type", lambda _e: 50024)
    monkeypatch.setattr(uia_probe, "_element_toggle_state", lambda _e: None)
    monkeypatch.setattr(uia_probe, "_element_expand_state", lambda _e: "collapsed")

    out: dict[str, Any] = {}
    uia_probe._apply_efp_leaf_fields(out, ctypes.c_void_p(1), automation=None)
    assert out["expand_state"] == "collapsed"

    # Re-applying when expand_state is None clears stale expand_state.
    monkeypatch.setattr(uia_probe, "_element_expand_state", lambda _e: None)
    uia_probe._apply_efp_leaf_fields(out, ctypes.c_void_p(1), automation=None)
    assert "expand_state" not in out


def test_compile_tool_calls_propagates_efp_expand_state() -> None:
    args_with = compile_tool_calls._element_from_point_args(
        {
            "name": "維護",
            "value": "",
            "control_type": "tree_item",
            "expand_state": "Collapsed",
        }
    )
    assert args_with["efp_expand_state"] == "collapsed"

    args_without = compile_tool_calls._element_from_point_args(
        {
            "name": "維護",
            "value": "",
            "control_type": "tree_item",
        }
    )
    assert "efp_expand_state" not in args_without


@pytest.mark.parametrize(
    ("raw_state", "expected"),
    [
        (0, "collapsed"),
        (1, "expanded"),
        (2, "partial"),
        (3, None),
    ],
)
def test_verify_signals_expand_state_not_shadowed_by_selection(
    monkeypatch: pytest.MonkeyPatch,
    raw_state: int,
    expected: str | None,
) -> None:
    fake_elem = ctypes.c_void_p(0x3000)
    fake_sel_addr = 0x4000
    fake_exp_addr = 0x5000

    sel_fn_type = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.wintypes.BOOL),
    )

    def _get_selected(_self: Any, out_ptr: Any) -> int:
        out_ptr[0] = 1
        return 0

    sel_cb = sel_fn_type(_get_selected)
    sel_slot = verify_signals._UIA_SELECTION_GET_IS_SELECTED
    sel_vt = (ctypes.c_void_p * (sel_slot + 1))()
    sel_vt[sel_slot] = ctypes.cast(sel_cb, ctypes.c_void_p).value

    exp_vt, _exp_cb = _make_fake_pattern_vtable(
        verify_signals._UIA_EXPAND_GET_STATE,
        raw_state,
    )

    def _fake_get_pattern(_elem: Any, pattern_id: int) -> ctypes.c_void_p | None:
        if pattern_id == verify_signals._UIA_SELECTION_ITEM_PATTERN:
            return ctypes.c_void_p(fake_sel_addr)
        if pattern_id == verify_signals._UIA_EXPAND_COLLAPSE_PATTERN:
            return ctypes.c_void_p(fake_exp_addr)
        return None

    def _fake_com_vtable(ptr: Any, _count: int) -> Any:
        addr = ptr.value if isinstance(ptr, ctypes.c_void_p) else int(ptr)
        if addr == fake_sel_addr:
            return sel_vt
        if addr == fake_exp_addr:
            return exp_vt
        raise AssertionError(f"Unexpected COM ptr {addr:#x}")

    monkeypatch.setattr(verify_signals, "_uia_get_pattern", _fake_get_pattern)
    monkeypatch.setattr(verify_signals, "_com_vtable", _fake_com_vtable)
    monkeypatch.setattr(verify_signals, "_com_release", lambda _p: None)

    assert verify_signals._uia_control_state(fake_elem) == "selected"
    assert verify_signals._uia_expand_state(fake_elem) == expected
