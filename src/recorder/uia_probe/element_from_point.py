"""ElementFromPoint probes: leaf meta, tree match, point children, name/value."""

from __future__ import annotations

import ctypes
import os
import time
from typing import Any

from src.recorder.uia_thread import skip_if_caller_gave_up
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
    _UIA_FIND_ALL,
    _UIA_ARRAY_GET_LENGTH,
    _UIA_ARRAY_GET_ELEMENT,
    _UIA_COMBOBOX_CONTROL_TYPE_ID,
    _UIA_EDIT_CONTROL_TYPE_ID,
    _UIA_DOCUMENT_CONTROL_TYPE_ID,
    _UIA_PANE_CONTROL_TYPE_ID,
    _TREE_SCOPE_DESCENDANTS,
    _element_from_point_timeout_s,
    RectXywh,
    _NAME_FINDALL_MAX_HITS,
)
from src.recorder.uia_probe._types import (
    WalkBudgets,
    _EFP_POINT_CHILD_LIST_CAP,
    _efp_point_child_budgets,
)
from src.recorder.uia_probe.efp_payload import (
    efp_payload_screen_bbox_xywh,
    efp_payload_is_child_hosting_container,
    efp_payload_is_usable_labeled_leaf,
    promote_efp_same_bbox_named_wrapper,
    efp_payload_opens_uia_hub,
    _FLYOUT_EFP_RETRY_DELAY_S,
    flyout_hwnd_at_point,
    efp_payload_is_behind_flyout_fallthrough,
    _strip_behind_flyout_fallthrough_hub,
    _efp_payload_bbox_area,
    select_efp_point_child_promotee,
    _efp_host_snapshot_from_leaf_payload,
)
from src.recorder.uia_probe.parents import (
    _element_parents_chain,
    _normalize_parents_chain,
    parents_chains_agree,
)
from src.recorder.uia_probe.labels import (
    control_type_token_from_id,
    is_usable_uia_landmark_label,
    is_weak_efp_hub_label,
    resolve_usable_uia_probe_label,
    control_type_id_from_token,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
    _element_toggle_state,
    _element_expand_state,
    _element_label_parts,
)
from src.recorder.uia_probe.timing import (
    _note_element_from_point_elapsed,
)
from src.recorder.uia_probe.snapshot_labels import (
    _point_in_screen_xyxy,
)
from src.recorder.uia_probe.com_core import (
    _coinitialize_uia,
    _create_uia_automation,
    _element_from_handle,
    _element_from_point,
    _control_view_parent,
    _com_addref,
)
from src.recorder.uia_probe.conditions import (
    _create_control_type_condition,
)
from src.recorder.uia_probe.walk import (
    run_budgeted_priority_walk,
)
from src.recorder.uia_probe.enumeration import (
    _get_control_view_walker,
    _walker_children,
)


def uia_text_element_at_point(
    x: int, y: int
) -> tuple[str, RectXywh, str, str, str] | None:
    """Combined Name|Value label, screen xywh, control-type, Name, and Value.

    ``ElementFromPoint`` can see a control that ``FindAll`` on the top-level
    hwnd does not return (Word's start page is one of those). The third value is
    a ``UIA_CONTROL_TYPE_SUFFIX`` token (``button``, ``text``, …) or ``""``.
    Name and Value are the raw UIA strings before composition. When the raw
    leaf cannot open the UIA hub (e.g. weak ``CoreInput``), the same budgeted
    point-child drill as :func:`element_from_point_name_value` may promote a
    usable labeled descendant so replay EFP gates match recorded Names.
    A same-bbox named Textbox/ComboBox wrapper may also supply the hub Name.
    Marshals onto the UIA worker thread.
    """
    from src.recorder.uia_thread import uia_call

    started = time.perf_counter()
    try:
        result = uia_call(
            _uia_text_element_at_point_impl,
            int(x),
            int(y),
            timeout_s=2.5,
        )
    except Exception:
        return None
    finally:
        _note_element_from_point_elapsed(time.perf_counter() - started)
    if (
        isinstance(result, tuple)
        and len(result) == 5
        and isinstance(result[0], str)
        and isinstance(result[1], tuple)
        and len(result[1]) == 4
    ):
        return result  # type: ignore[return-value]
    return None


def _parents_chain_at_point_impl(x: int, y: int) -> list[dict[str, str]]:
    """ElementFromPoint + full parent climb; returns ``[]`` on failure."""
    if os.name != "nt":
        return []
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return []

    automation: ctypes.c_void_p | None = None
    element: ctypes.c_void_p | None = None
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
            return []
        automation = automation_ptr
        element = _element_from_point(automation, int(x), int(y))
        if not element:
            return []
        element = _promote_weak_efp_leaf_element_if_needed(
            automation, element, int(x), int(y)
        )
        return _element_parents_chain(automation, element)
    except Exception:
        return []
    finally:
        _com_release(element)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def parents_chain_at_point(x: int, y: int) -> list[dict[str, str]]:
    """ControlView ancestor chain under a screen point (UIA worker)."""
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _parents_chain_at_point_impl,
            int(x),
            int(y),
            timeout_s=2.5,
        )
    except Exception:
        return []
    return _normalize_parents_chain(result)


def parent_signature_at_point(x: int, y: int) -> dict[str, str]:
    """Immediate ControlView parent fingerprint under a screen point."""
    chain = parents_chain_at_point(x, y)
    return dict(chain[0]) if chain else {}


@skip_if_caller_gave_up
def _efp_leaf_meta_at_point_impl(x: int, y: int) -> dict[str, str]:
    """Read live leaf ``control_type`` and ``toggle_state`` under a screen point."""
    if os.name != "nt":
        return {}
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return {}
    automation: ctypes.c_void_p | None = None
    element: ctypes.c_void_p | None = None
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
        element = _element_from_point(automation, int(x), int(y))
        if not element:
            return {}
        element = _promote_weak_efp_leaf_element_if_needed(
            automation, element, int(x), int(y)
        )
        out: dict[str, str] = {}
        control_type = control_type_token_from_id(_element_control_type(element))
        if control_type:
            out["control_type"] = control_type
        toggle_state = _element_toggle_state(element)
        if toggle_state is not None:
            out["toggle_state"] = toggle_state
        return out
    except Exception:
        return {}
    finally:
        _com_release(element)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def efp_leaf_meta_at_point(x: int, y: int) -> dict[str, str]:
    """Live leaf ``control_type`` and ``toggle_state`` under a screen point (UIA worker)."""
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _efp_leaf_meta_at_point_impl,
            int(x),
            int(y),
            timeout_s=2.5,
        )
    except Exception:
        return {}
    return dict(result) if isinstance(result, dict) else {}


def _efp_tree_match_at_point_impl(
    hwnd: int,
    x: int,
    y: int,
    control_type: str,
    parents: list[dict[str, str]] | None,
    toggle_state: str = "",
) -> bool:
    """Return True if a UIA descendant of ``hwnd`` matching type/parents contains ``(x, y)``."""
    ct_token = str(control_type or "").strip().lower()
    if ct_token == "input":
        ct_ids = [
            _UIA_EDIT_CONTROL_TYPE_ID,
            _UIA_DOCUMENT_CONTROL_TYPE_ID,
            _UIA_COMBOBOX_CONTROL_TYPE_ID,
            _UIA_PANE_CONTROL_TYPE_ID,
        ]
    else:
        single_id = control_type_id_from_token(ct_token)
        ct_ids = [int(single_id)] if single_id is not None and int(single_id) > 0 else []
    if not int(hwnd or 0) or not ct_ids:
        return False

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return False

    automation: ctypes.c_void_p | None = None
    window_root: ctypes.c_void_p | None = None
    try:
        automation = _create_uia_automation()
        if automation is None:
            return False
        window_root = _element_from_handle(automation, int(hwnd))
        if window_root is None:
            return False
        find_all = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(window_root, _UIA_FIND_ALL + 1)[_UIA_FIND_ALL])
        px, py = int(x), int(y)
        rec_toggle = str(toggle_state or "").strip().lower()
        for ct_id in ct_ids:
            type_cond = _create_control_type_condition(automation, int(ct_id))
            if type_cond is None:
                continue
            found: ctypes.c_void_p | None = None
            try:
                found_ptr = ctypes.c_void_p()
                hr = find_all(
                    window_root,
                    _TREE_SCOPE_DESCENDANTS,
                    type_cond,
                    ctypes.byref(found_ptr),
                )
                if hr != _S_OK or not found_ptr:
                    continue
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
                    continue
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
                        left, top, right, bottom = (int(v) for v in bounds)
                        if not (left <= px <= right and top <= py <= bottom):
                            continue
                        if rec_toggle:
                            live_toggle = str(_element_toggle_state(element) or "").strip().lower()
                            if not live_toggle:
                                continue
                        if parents:
                            live_parents = _element_parents_chain(automation, element)
                            p_ok = parents_chains_agree(parents, live_parents)
                            if not p_ok and ct_id == _UIA_PANE_CONTROL_TYPE_ID:
                                _el_lbl, el_name, _el_val = _element_label_parts(element)
                                p0_name = str(parents[0].get("name") or "").strip()
                                if p0_name and str(el_name or "").strip() == p0_name:
                                    p_ok = not parents[1:] or parents_chains_agree(parents[1:], live_parents)
                            if not p_ok:
                                continue
                        return True
                    finally:
                        _com_release(element)
            finally:
                _com_release(found)
                _com_release(type_cond)
        return False
    except Exception:
        return False
    finally:
        _com_release(window_root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def efp_tree_match_at_point(
    hwnd: int,
    x: int,
    y: int,
    *,
    control_type: str,
    parents: list[dict[str, str]] | None = None,
    toggle_state: str = "",
) -> bool:
    """Check UIA tree under ``hwnd`` for a control matching type/parents at ``(x, y)``."""
    from src.recorder.uia_thread import uia_call

    try:
        return bool(
            uia_call(
                _efp_tree_match_at_point_impl,
                int(hwnd),
                int(x),
                int(y),
                str(control_type or ""),
                parents,
                str(toggle_state or ""),
                timeout_s=2.5,
            )
        )
    except Exception:
        return False


def _efp_point_child_hit_dict(
    element: ctypes.c_void_p,
) -> dict[str, Any] | None:
    """Labeled point-child snapshot, or ``None`` when empty/weak/unusable."""
    _label, name, value = _element_label_parts(element)
    name = str(name or "").strip()
    value = str(value or "").strip()
    label = resolve_usable_uia_probe_label(name=name, value=value)
    if (
        not label
        or not is_usable_uia_landmark_label(label)
        or is_weak_efp_hub_label(label)
    ):
        return None
    bounds = _element_bounding_xyxy(element)
    if bounds is None:
        return None
    left, top, right, bottom = bounds
    width = int(right) - int(left)
    height = int(bottom) - int(top)
    if width <= 0 or height <= 0:
        return None
    out: dict[str, Any] = {
        "name": name,
        "value": value,
        "bbox": [int(left), int(top), width, height],
    }
    control_type = control_type_token_from_id(_element_control_type(element))
    if control_type:
        out["control_type"] = control_type
    return out


def _apply_efp_leaf_fields(
    out: dict[str, Any],
    element: ctypes.c_void_p,
    automation: ctypes.c_void_p | None = None,
) -> None:
    """Write name/value/bbox/control_type/toggle_state/expand_state/(parents) from ``element`` onto ``out``."""
    for key in (
        "name",
        "value",
        "bbox",
        "control_type",
        "toggle_state",
        "expand_state",
        "parents",
    ):
        out.pop(key, None)
    _label, name, value = _element_label_parts(element)
    name = str(name or "").strip()
    value = str(value or "").strip()
    if name or value:
        out["name"] = name
        out["value"] = value
    bounds = _element_bounding_xyxy(element)
    if bounds is not None:
        left, top, right, bottom = bounds
        width = int(right) - int(left)
        height = int(bottom) - int(top)
        if width > 0 and height > 0:
            out["bbox"] = [int(left), int(top), width, height]
    control_type = control_type_token_from_id(_element_control_type(element))
    if control_type:
        out["control_type"] = control_type
    toggle_state = _element_toggle_state(element)
    if toggle_state is not None:
        out["toggle_state"] = toggle_state
    expand_state = _element_expand_state(element)
    if expand_state is not None:
        out["expand_state"] = expand_state
    if automation is not None:
        parents = _element_parents_chain(automation, element)
        if parents:
            out["parents"] = parents


def _walk_efp_point_children(
    automation: ctypes.c_void_p,
    root: ctypes.c_void_p,
    x: int,
    y: int,
    *,
    budgets: WalkBudgets | None = None,
) -> list[tuple[ctypes.c_void_p, dict[str, Any]]]:
    """Budgeted ControlView descendants under ``root`` that contain ``(x, y)``.

    Each hit is ``(AddRef'd element, hit dict)``. Caller must ``_com_release``
    every element. Root itself is not a hit (descendant walk only).
    """
    walker = _get_control_view_walker(automation)
    if walker is None:
        return []
    kept: list[tuple[ctypes.c_void_p, dict[str, Any]]] = []
    try:
        clip = _element_bounding_xyxy(root)
        if clip is None:
            return []
        if not _point_in_screen_xyxy(int(x), int(y), clip):
            return []
        seeds = _walker_children(walker, root)
        if not seeds:
            return []

        def _node_matches(node: ctypes.c_void_p) -> bool:
            box = _element_bounding_xyxy(node)
            if box is None or not _point_in_screen_xyxy(int(x), int(y), box):
                return False
            return _efp_point_child_hit_dict(node) is not None

        def _on_match(node: ctypes.c_void_p) -> None:
            hit = _efp_point_child_hit_dict(node)
            if hit is None:
                return
            _com_addref(node)
            kept.append((node, hit))

        run_budgeted_priority_walk(
            seeds,
            node_bbox=_element_bounding_xyxy,
            node_matches=_node_matches,
            on_match=_on_match,
            node_children=lambda node: _walker_children(walker, node),
            release_node=_com_release,
            clip=clip,
            cursor_xy=(int(x), int(y)),
            budgets=budgets or _efp_point_child_budgets(),
        )
        return kept
    finally:
        _com_release(walker)


def _promote_weak_efp_leaf_element_if_needed(
    automation: ctypes.c_void_p,
    element: ctypes.c_void_p,
    x: int,
    y: int,
) -> ctypes.c_void_p:
    """If ``element`` is a weak EFP hub, replace it with a promoted point-child.

    Used by replay ``uia_text_element_at_point`` so live Name/Value matches the
    recording promote path (``CoreInput`` → Search tile). Releases ``element``
    when replaced; caller always owns the returned pointer.
    """
    leaf: dict[str, Any] = {}
    _apply_efp_leaf_fields(leaf, element)
    if efp_payload_opens_uia_hub(leaf):
        return element
    promoted, _children = _efp_point_children_and_promote(
        automation, element, int(x), int(y)
    )
    if promoted is None:
        return element
    _com_release(element)
    return promoted


def _efp_point_children_and_promote(
    automation: ctypes.c_void_p,
    element: ctypes.c_void_p,
    x: int,
    y: int,
) -> tuple[ctypes.c_void_p | None, list[dict[str, Any]]]:
    """Walk point children under ``element``, then one parent if needed.

    Returns ``(promoted_element_or_None, children)``. ``promoted_element`` is
    AddRef'd for the caller to release. ``children`` is sorted by ascending
    bbox area and capped at ``_EFP_POINT_CHILD_LIST_CAP``.
    """
    budgets = _efp_point_child_budgets()
    owned: list[tuple[ctypes.c_void_p, dict[str, Any]]] = []
    try:
        owned.extend(
            _walk_efp_point_children(
                automation, element, int(x), int(y), budgets=budgets
            )
        )
        has_usable = any(
            efp_payload_is_usable_labeled_leaf(hit) for _el, hit in owned
        )
        if not has_usable:
            parent = _control_view_parent(automation, element)
            if parent is not None:
                try:
                    parent_box = _element_bounding_xyxy(parent)
                    if parent_box is not None and _point_in_screen_xyxy(
                        int(x), int(y), parent_box
                    ):
                        owned.extend(
                            _walk_efp_point_children(
                                automation,
                                parent,
                                int(x),
                                int(y),
                                budgets=budgets,
                            )
                        )
                finally:
                    _com_release(parent)

        if not owned:
            return None, []

        owned_sorted = sorted(
            owned,
            key=lambda item: (_efp_payload_bbox_area(item[1]) or 10**18),
        )
        children = [
            dict(hit)
            for _el, hit in owned_sorted[: int(_EFP_POINT_CHILD_LIST_CAP)]
        ]
        promotee = select_efp_point_child_promotee([hit for _el, hit in owned])
        promoted: ctypes.c_void_p | None = None
        if promotee is not None:
            for el, hit in owned:
                if (
                    hit.get("bbox") == promotee.get("bbox")
                    and hit.get("name") == promotee.get("name")
                    and hit.get("value") == promotee.get("value")
                    and hit.get("control_type") == promotee.get("control_type")
                ):
                    _com_addref(el)
                    promoted = el
                    break
        return promoted, children
    finally:
        for el, _hit in owned:
            _com_release(el)


def _element_from_handle_point_leaf(
    automation: ctypes.c_void_p,
    hwnd: int,
    x: int,
    y: int,
) -> tuple[ctypes.c_void_p | None, list[dict[str, Any]]]:
    """HWND-scoped point leaf under a flyout root.

    ``ElementFromHandle(hwnd)`` then the same point-child promote used for weak
    EFP hosts. Returns ``(AddRef'd promotee or None, children snapshots)``.
    Caller must ``_com_release`` the promotee when non-None.
    """
    root = _element_from_handle(automation, int(hwnd))
    if root is None:
        return None, []
    try:
        return _efp_point_children_and_promote(
            automation, root, int(x), int(y)
        )
    finally:
        _com_release(root)


def _try_flyout_hwnd_scoped_leaf(
    automation: ctypes.c_void_p,
    flyout_hwnd: int,
    x: int,
    y: int,
    out: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Prefer a usable labeled leaf under the flyout HWND; one short retry.

    On success writes leaf fields onto ``out`` and returns the AddRef'd
    element for the caller to release. On miss leaves ``out`` unchanged and
    returns ``None``.
    """
    for attempt in range(2):
        promoted, children = _element_from_handle_point_leaf(
            automation, int(flyout_hwnd), int(x), int(y)
        )
        if promoted is not None:
            probe: dict[str, Any] = {}
            _apply_efp_leaf_fields(probe, promoted, automation)
            if children:
                probe["children"] = children
            if efp_payload_is_usable_labeled_leaf(probe) or efp_payload_opens_uia_hub(
                probe
            ):
                out.clear()
                out.update(probe)
                return promoted
            _com_release(promoted)
        if attempt == 0:
            time.sleep(float(_FLYOUT_EFP_RETRY_DELAY_S))
    return None


@skip_if_caller_gave_up
def _element_from_point_name_value_impl(x: int, y: int) -> dict[str, Any]:
    """EFP Name/Value/bbox/type plus optional parents chain (same leaf).

    When the cursor is over a shell/WinUI flyout, prefers
    ``ElementFromHandle(flyout)`` + point-child promote so popup menu items
    are not lost to screen ``ElementFromPoint`` punch-through onto Explorer
    Items View. Otherwise uses screen EFP; when the raw leaf cannot open the
    UIA hub, drills budgeted point-containing ControlView children (then one
    parent) and may promote a usable labeled descendant. Successful drills
    attach ``efp_host`` (original leaf) and ``children`` (capped labeled
    hits). If drill still cannot open the hub, a same-bbox named Textbox /
    ComboBox wrapper parent may promote the leaf to a named input/combo.
    Behind-flyout punch-through results are stripped of hub-opening
    sidecars so idle/press stay on YOLO+OCR instead of a wrong UIA hub.
    """
    started = time.perf_counter()
    out: dict[str, Any] = {}
    if os.name != "nt":
        out["element_from_point_s"] = round(time.perf_counter() - started, 3)
        return out

    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        out["element_from_point_s"] = round(time.perf_counter() - started, 3)
        return out

    automation: ctypes.c_void_p | None = None
    element: ctypes.c_void_p | None = None
    flyout_hwnd = flyout_hwnd_at_point(int(x), int(y))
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
            return out
        automation = automation_ptr
        if flyout_hwnd is not None:
            promoted = _try_flyout_hwnd_scoped_leaf(
                automation, int(flyout_hwnd), int(x), int(y), out
            )
            if promoted is not None:
                element = promoted
                return out
        element = _element_from_point(automation, int(x), int(y))
        if not element:
            return out
        _apply_efp_leaf_fields(out, element, automation)
        if not efp_payload_opens_uia_hub(out):
            host = _efp_host_snapshot_from_leaf_payload(out)
            promoted, children = _efp_point_children_and_promote(
                automation, element, int(x), int(y)
            )
            if children:
                if host:
                    out["efp_host"] = host
                out["children"] = children
            if promoted is not None:
                _com_release(element)
                element = promoted
                _apply_efp_leaf_fields(out, element, automation)
            elif host and efp_payload_is_child_hosting_container(out):
                # No usable child under the point (empty container background).
                # Keep ``efp_host`` so opens_uia_hub can reopen this host leaf.
                out["efp_host"] = host
            if not efp_payload_opens_uia_hub(out):
                promote_efp_same_bbox_named_wrapper(out)
        if efp_payload_is_behind_flyout_fallthrough(out, flyout_hwnd):
            _strip_behind_flyout_fallthrough_hub(out)
        return out
    except Exception:
        return out
    finally:
        out["element_from_point_s"] = round(time.perf_counter() - started, 3)
        _com_release(element)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass
        _note_element_from_point_elapsed(float(out.get("element_from_point_s") or 0.0))


def element_from_point_name_value(x: int, y: int) -> dict[str, Any]:
    """Feasibility probe: raw UIA Name/Value (+ leaf bbox) under a screen point.

    Always returns ``{"element_from_point_s": float}`` for the wall time of
    the probe. When Name and/or Value are non-empty, also includes
    ``"name"`` / ``"value"``. When the live leaf has a box, also includes
    screen ``"bbox"`` xywh and ``"control_type"`` (UIA suffix token). When
    ControlView ancestors are readable, also includes ``"parents"`` — a list of
    ``{control_type?, name?, automation_id?}`` from immediate parent to root.
    When a weak host leaf is drilled, may also include ``efp_host`` (original
    leaf) and ``children`` (capped labeled point-containing descendants).
    Over a shell/WinUI flyout, prefers ``ElementFromHandle`` + point-child
    promote and rejects Items View punch-through hub opens. Analysis uses the
    leaf as the UIA hub; nearby landmarks come from YOLO+OCR. Marshals onto
    the UIA worker.
    """
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _element_from_point_name_value_impl,
            int(x),
            int(y),
            timeout_s=_element_from_point_timeout_s(),
        )
    except Exception:
        return {"element_from_point_s": 0.0}
    if isinstance(result, dict):
        return result
    return {"element_from_point_s": 0.0}


def _uia_text_element_at_point_impl(
    x: int, y: int
) -> tuple[str, RectXywh, str, str, str] | None:
    if os.name != "nt":
        return None
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return None

    automation: ctypes.c_void_p | None = None
    element: ctypes.c_void_p | None = None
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
            return None
        automation = automation_ptr
        element = _element_from_point(automation, int(x), int(y))
        if not element:
            return None
        # Match recording ``element_from_point_name_value``: weak hosts such as
        # Search ``CoreInput`` must drill point-children so replay EFP Name/Value
        # gates see the promoted tile (e.g. ``Launch 檔案總管``), not the host.
        element = _promote_weak_efp_leaf_element_if_needed(
            automation, element, int(x), int(y)
        )
        payload: dict[str, Any] = {}
        _apply_efp_leaf_fields(payload, element, automation)
        if not efp_payload_opens_uia_hub(payload):
            promote_efp_same_bbox_named_wrapper(payload)
        name = str(payload.get("name") or "").strip()
        value = str(payload.get("value") or "").strip()
        label = resolve_usable_uia_probe_label(name=name, value=value)
        label = str(label or "").strip()
        bounds = efp_payload_screen_bbox_xywh(payload)
        if not label or bounds is None:
            return None
        control_type = str(payload.get("control_type") or "").strip()
        return (
            label,
            bounds,
            control_type,
            name,
            value,
        )
    except Exception:
        return None
    finally:
        _com_release(element)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass
