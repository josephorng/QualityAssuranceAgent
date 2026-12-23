"""Unit tests for UIA ExpandCollapsePattern state recording."""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

from src.recorder import compile_tool_calls, uia_probe, verify_signals
from package_patch import patch_package_global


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

    patch_package_global(monkeypatch, uia_probe, "_com_vtable", _fake_com_vtable)
    patch_package_global(monkeypatch, uia_probe, "_com_release", lambda _p: None)

    result = uia_probe._element_expand_state(ctypes.c_void_p(fake_elem_addr))
    assert result == expected


def test_apply_efp_leaf_fields_sets_and_clears_expand_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_package_global(monkeypatch, uia_probe, "_element_label_parts", lambda _e: ("維護", "維護", ""))
    patch_package_global(monkeypatch, uia_probe, "_element_bounding_xyxy", lambda _e: (10, 20, 110, 45))
    patch_package_global(monkeypatch, uia_probe, "_element_control_type", lambda _e: 50024)
    patch_package_global(monkeypatch, uia_probe, "_element_toggle_state", lambda _e: None)
    patch_package_global(monkeypatch, uia_probe, "_element_expand_state", lambda _e: "collapsed")

    out: dict[str, Any] = {}
    uia_probe._apply_efp_leaf_fields(out, ctypes.c_void_p(1), automation=None)
    assert out["expand_state"] == "collapsed"

    # Re-applying when expand_state is None clears stale expand_state.
    patch_package_global(monkeypatch, uia_probe, "_element_expand_state", lambda _e: None)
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

    patch_package_global(monkeypatch, verify_signals, "_uia_get_pattern", _fake_get_pattern)
    patch_package_global(monkeypatch, verify_signals, "_com_vtable", _fake_com_vtable)
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda _p: None)

    assert verify_signals._uia_control_state(fake_elem) == "selected"
    assert verify_signals._uia_expand_state(fake_elem) == expected


def test_signal_verify_fields_emits_expand_state_changed_and_unchanged() -> None:
    same_win = {"title": "App", "process_name": "app.exe", "class_name": "Win"}
    # Changed: collapsed -> expanded
    changed = verify_signals.signal_verify_fields(
        {"point_window": same_win, "expand_state": "collapsed"},
        {"point_window": same_win, "expand_state": "expanded"},
        kind="click",
    )
    assert changed["expand_state"] == "expanded"

    # Unchanged: expanded -> expanded (still asserted for replay initial-state drift)
    unchanged = verify_signals.signal_verify_fields(
        {"point_window": same_win, "expand_state": "expanded"},
        {"point_window": same_win, "expand_state": "expanded"},
        kind="hold",
    )
    assert unchanged["expand_state"] == "expanded"

    # Flyout/window closed under cursor: click_window differs -> do not emit expand_state
    other_win = {"title": "Other", "process_name": "other.exe", "class_name": "Other"}
    dismissed = verify_signals.signal_verify_fields(
        {"point_window": same_win, "expand_state": "expanded"},
        {"point_window": other_win, "expand_state": "collapsed"},
        kind="click",
    )
    assert "click_window" in dismissed
    assert "expand_state" not in dismissed


def test_signal_assertions_satisfied_expand_state() -> None:
    recorded = {"expand_state": "expanded"}
    assert verify_signals.predicate_has_signal_assertions(recorded) is True

    ok, reason = verify_signals.signal_assertions_satisfied(
        recorded, {"expand_state": "expanded"}
    )
    assert (ok, reason) == (True, "")

    ok, reason = verify_signals.signal_assertions_satisfied(
        recorded, {"expand_state": "collapsed"}
    )
    assert ok is False
    assert reason == "window verify missed expand_state"

    ok, reason = verify_signals.signal_assertions_satisfied(recorded, {})
    assert ok is False
    assert reason == "window verify missed expand_state"


def test_apply_expand_state_set_invokes_expand_or_collapse_only_when_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_elem = ctypes.c_void_p(0x6000)
    fake_exp_addr = 0x7000
    state_box = [0]  # starts collapsed
    calls: list[str] = []

    action_fn_type = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p)
    get_fn_type = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
    )

    def _do_expand(_self: Any) -> int:
        calls.append("expand")
        state_box[0] = 1
        return 0

    def _do_collapse(_self: Any) -> int:
        calls.append("collapse")
        state_box[0] = 0
        return 0

    def _get_state(_self: Any, out_ptr: Any) -> int:
        out_ptr[0] = state_box[0]
        return 0

    cb_exp = action_fn_type(_do_expand)
    cb_col = action_fn_type(_do_collapse)
    cb_get = get_fn_type(_get_state)

    max_slot = max(
        verify_signals._UIA_EXPAND_DO_EXPAND,
        verify_signals._UIA_EXPAND_DO_COLLAPSE,
        verify_signals._UIA_EXPAND_GET_STATE,
    )
    vt = (ctypes.c_void_p * (max_slot + 1))()
    vt[verify_signals._UIA_EXPAND_DO_EXPAND] = ctypes.cast(cb_exp, ctypes.c_void_p).value
    vt[verify_signals._UIA_EXPAND_DO_COLLAPSE] = ctypes.cast(cb_col, ctypes.c_void_p).value
    vt[verify_signals._UIA_EXPAND_GET_STATE] = ctypes.cast(cb_get, ctypes.c_void_p).value

    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_get_pattern",
        lambda _e, pid: (
            ctypes.c_void_p(fake_exp_addr)
            if pid == verify_signals._UIA_EXPAND_COLLAPSE_PATTERN
            else None
        ),
    )
    patch_package_global(monkeypatch, verify_signals, "_com_vtable", lambda _p, _c: vt)
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda _p: None)

    # Already collapsed -> no COM action needed
    assert verify_signals._apply_expand_state_set(fake_elem, "collapsed") is True
    assert calls == []

    # Collapsed -> expanded invokes Expand()
    assert verify_signals._apply_expand_state_set(fake_elem, "expanded") is True
    assert calls == ["expand"]

    # Expanded -> collapsed invokes Collapse()
    assert verify_signals._apply_expand_state_set(fake_elem, "collapsed") is True
    assert calls == ["expand", "collapse"]

    # LeafNode (3) -> Legacy fallback; absent here -> False without invoking
    state_box[0] = 3
    assert verify_signals._apply_expand_state_set(fake_elem, "expanded") is False
    assert calls == ["expand", "collapse"]


@pytest.mark.parametrize(
    ("raw_bits", "expected"),
    [
        (0x400, "collapsed"),
        (0x200, "expanded"),
        (0x100480, "collapsed"),  # WM7Ldr 維護 before click (Inspect capture)
        (0x100284, "expanded"),  # WM7Ldr 維護 after click (Inspect capture)
        (0x600, None),  # both bits set -> ambiguous
        (0, None),
    ],
)
def test_uia_probe_legacy_expand_state_fallback_mapping(
    monkeypatch: pytest.MonkeyPatch,
    raw_bits: int,
    expected: str | None,
) -> None:
    fake_elem_addr = 0x1100
    fake_pat_addr = 0x1200
    elem_vt, _elem_cb = _make_fake_element_vtable(
        uia_probe._UIA_GET_CURRENT_PATTERN,
        {uia_probe._UIA_LEGACY_IACCESSIBLE_PATTERN: fake_pat_addr},
    )
    pat_vt, _pat_cb = _make_fake_pattern_vtable(
        uia_probe._UIA_LEGACY_GET_CURRENT_STATE,
        raw_bits,
    )

    def _fake_com_vtable(ptr: Any, _count: int) -> Any:
        addr = ptr.value if isinstance(ptr, ctypes.c_void_p) else int(ptr)
        if addr == fake_elem_addr:
            return elem_vt
        if addr == fake_pat_addr:
            return pat_vt
        raise AssertionError(f"Unexpected COM ptr {addr:#x}")

    patch_package_global(monkeypatch, uia_probe, "_com_vtable", _fake_com_vtable)
    patch_package_global(monkeypatch, uia_probe, "_com_release", lambda _p: None)

    result = uia_probe._element_expand_state(ctypes.c_void_p(fake_elem_addr))
    assert result == expected


@pytest.mark.parametrize(
    ("expand_present", "expected"),
    [(False, "expanded"), (True, "collapsed")],
)
def test_verify_signals_legacy_expand_state_fallback(
    monkeypatch: pytest.MonkeyPatch,
    expand_present: bool,
    expected: str,
) -> None:
    fake_elem = ctypes.c_void_p(0x1300)
    fake_exp_addr = 0x1400
    fake_leg_addr = 0x1500

    exp_vt, _exp_cb = _make_fake_pattern_vtable(
        verify_signals._UIA_EXPAND_GET_STATE,
        verify_signals._EXPAND_LEAF,
    )
    leg_vt, _leg_cb = _make_fake_pattern_vtable(
        verify_signals._UIA_LEGACY_GET_STATE,
        0x100284 if expected == "expanded" else 0x100480,
    )

    def _fake_get_pattern(_elem: Any, pattern_id: int) -> ctypes.c_void_p | None:
        if pattern_id == verify_signals._UIA_EXPAND_COLLAPSE_PATTERN:
            return ctypes.c_void_p(fake_exp_addr) if expand_present else None
        if pattern_id == verify_signals._UIA_LEGACY_IACCESSIBLE_PATTERN:
            return ctypes.c_void_p(fake_leg_addr)
        return None

    def _fake_com_vtable(ptr: Any, _count: int) -> Any:
        addr = ptr.value if isinstance(ptr, ctypes.c_void_p) else int(ptr)
        if addr == fake_exp_addr:
            return exp_vt
        if addr == fake_leg_addr:
            return leg_vt
        raise AssertionError(f"Unexpected COM ptr {addr:#x}")

    patch_package_global(monkeypatch, verify_signals, "_uia_get_pattern", _fake_get_pattern)
    patch_package_global(monkeypatch, verify_signals, "_com_vtable", _fake_com_vtable)
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda _p: None)

    assert verify_signals._uia_expand_state(fake_elem) == expected


def test_apply_expand_state_set_legacy_do_default_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_elem = ctypes.c_void_p(0x1600)
    fake_leg_addr = 0x1700
    state_box = [0x100480]  # collapsed (WM7Ldr 維護 before click)
    calls: list[str] = []

    action_fn_type = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p)
    get_fn_type = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
    )

    def _do_default_action(_self: Any) -> int:
        calls.append("default")
        if state_box[0] & verify_signals._STATE_SYSTEM_COLLAPSED:
            state_box[0] = 0x100284
        else:
            state_box[0] = 0x100480
        return 0

    def _get_state(_self: Any, out_ptr: Any) -> int:
        out_ptr[0] = state_box[0]
        return 0

    cb_act = action_fn_type(_do_default_action)
    cb_get = get_fn_type(_get_state)
    max_slot = max(
        verify_signals._UIA_LEGACY_DO_DEFAULT_ACTION,
        verify_signals._UIA_LEGACY_GET_STATE,
    )
    vt = (ctypes.c_void_p * (max_slot + 1))()
    vt[verify_signals._UIA_LEGACY_DO_DEFAULT_ACTION] = ctypes.cast(
        cb_act, ctypes.c_void_p
    ).value
    vt[verify_signals._UIA_LEGACY_GET_STATE] = ctypes.cast(
        cb_get, ctypes.c_void_p
    ).value

    def _fake_get_pattern(_elem: Any, pattern_id: int) -> ctypes.c_void_p | None:
        if pattern_id == verify_signals._UIA_LEGACY_IACCESSIBLE_PATTERN:
            return ctypes.c_void_p(fake_leg_addr)
        return None

    patch_package_global(monkeypatch, verify_signals, "_uia_get_pattern", _fake_get_pattern)
    patch_package_global(monkeypatch, verify_signals, "_com_vtable", lambda _p, _c: vt)
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda _p: None)

    # Already collapsed -> no DoDefaultAction needed
    assert verify_signals._apply_expand_state_set(fake_elem, "collapsed") is True
    assert calls == []

    # Collapsed -> expanded invokes DoDefaultAction once
    assert verify_signals._apply_expand_state_set(fake_elem, "expanded") is True
    assert calls == ["default"]

    # Expanded -> collapsed invokes DoDefaultAction once more
    assert verify_signals._apply_expand_state_set(fake_elem, "collapsed") is True
    assert calls == ["default", "default"]

    # Neither expanded nor collapsed bit -> False without invoking
    state_box[0] = 0x100080
    assert verify_signals._apply_expand_state_set(fake_elem, "expanded") is False
    assert calls == ["default", "default"]
