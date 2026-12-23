"""Find a UIA leaf by its recorded ElementFromPoint path and ancestor scope."""

from __future__ import annotations

import ctypes
import os
import time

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
    _TREE_SCOPE_DESCENDANTS,
    RectXywh,
    _NAME_FINDALL_MAX_HITS,
)
from src.recorder.uia_probe.parents import (
    _element_parents_chain,
    _normalize_parents_chain,
    parent_signature_usable,
    parents_chains_agree,
)
from src.recorder.uia_probe.labels import (
    uia_shell_status_names_agree,
    control_type_token_from_id,
    control_type_id_from_token,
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
    _create_automation_id_condition,
    _create_and_condition,
)
from src.recorder.uia_probe.enumeration import (
    _get_raw_view_walker,
    _walker_first_child,
    _walker_next_sibling,
)
from src.recorder.uia_probe.find_by_name import (
    uia_value_matches,
)
from src.recorder.uia_probe.bring_into_view import (
    _element_set_focus,
    _element_realize,
    _item_container_find_by_name,
    _element_scroll_into_view,
    _positive_xywh_from_element,
)


def _find_first_under(
    root: ctypes.c_void_p,
    condition: ctypes.c_void_p,
) -> ctypes.c_void_p | None:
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
        condition,
        ctypes.byref(found_ptr),
    )
    if hr not in (_S_OK, _S_FALSE) or not found_ptr:
        return None
    return found_ptr


def _build_ancestor_scope_condition(
    automation: ctypes.c_void_p, signature: dict[str, str]
) -> ctypes.c_void_p | None:
    """Build FindFirst condition for one recorded ancestor (caller releases)."""
    name = str(signature.get("name") or "").strip()
    automation_id = str(signature.get("automation_id") or "").strip()
    type_token = str(signature.get("control_type") or "").strip()
    type_id = control_type_id_from_token(type_token) if type_token else None

    owned: list[ctypes.c_void_p] = []
    try:
        if name:
            name_cond = _create_name_condition(automation, name)
            if name_cond is None:
                return None
            owned.append(name_cond)
            if type_id is not None and int(type_id) > 0:
                type_cond = _create_control_type_condition(automation, int(type_id))
                if type_cond is None:
                    return None
                owned.append(type_cond)
                and_cond = _create_and_condition(automation, type_cond, name_cond)
                if and_cond is None:
                    return None
                # Caller owns and_cond; release intermediates.
                for ptr in owned:
                    _com_release(ptr)
                owned.clear()
                return and_cond
            owned.clear()
            return name_cond

        if automation_id:
            auto_cond = _create_automation_id_condition(automation, automation_id)
            if auto_cond is None:
                return None
            owned.append(auto_cond)
            if type_id is not None and int(type_id) > 0:
                type_cond = _create_control_type_condition(automation, int(type_id))
                if type_cond is None:
                    return None
                owned.append(type_cond)
                and_cond = _create_and_condition(automation, type_cond, auto_cond)
                if and_cond is None:
                    return None
                for ptr in owned:
                    _com_release(ptr)
                owned.clear()
                return and_cond
            owned.clear()
            return auto_cond

        if type_id is not None and int(type_id) > 0 and parent_signature_usable(
            signature
        ):
            return _create_control_type_condition(automation, int(type_id))
        return None
    finally:
        for ptr in owned:
            _com_release(ptr)


def _parent_signature_is_specific(signature: dict[str, str]) -> bool:
    """True when Name or AutomationId can identify one ancestor among siblings."""
    return bool(
        str(signature.get("name") or "").strip()
        or str(signature.get("automation_id") or "").strip()
    )


def _find_first_matching_ancestor_scope(
    automation: ctypes.c_void_p,
    window_root: ctypes.c_void_p,
    chain: list[dict[str, str]],
    *,
    specific_only: bool,
) -> ctypes.c_void_p | None:
    """FindFirst the first chain node in the requested specificity class."""
    for sig in chain:
        is_specific = _parent_signature_is_specific(sig)
        if specific_only and not is_specific:
            continue
        if not specific_only and is_specific:
            continue
        # Prefer named ancestors; AutomationId+type also scopes (e.g. tree_Control).
        if not parent_signature_usable(sig) and not str(
            sig.get("automation_id") or ""
        ).strip():
            continue
        cond = _build_ancestor_scope_condition(automation, sig)
        if cond is None:
            continue
        try:
            found = _find_first_under(window_root, cond)
        finally:
            _com_release(cond)
        if found is not None:
            return found
    return None


def _resolve_ancestor_scope_element(
    automation: ctypes.c_void_p,
    window_root: ctypes.c_void_p,
    parents: list[dict[str, str]],
) -> tuple[ctypes.c_void_p, bool]:
    """Return ``(scope_element, owned)`` — nearest specific ancestor, else window.

    Named / AutomationId ancestors run first so a nameless inner ComboBox cannot
    FindFirst a sibling field (保管人 vs 放置部門). Type-only scopes stay available
    only when the recorded chain has no specific ancestor. ``owned`` is True
    when the caller must ``_com_release`` the scope. Window root is never owned.
    """
    chain = _normalize_parents_chain(parents)
    found = _find_first_matching_ancestor_scope(
        automation, window_root, chain, specific_only=True
    )
    if found is not None:
        return found, True
    # A recorded field identity was not found live. Falling back to the first
    # type-only ComboBox would scope the wrong sibling, so search the window
    # and let the parent-chain gate keep the unique leaf.
    if any(_parent_signature_is_specific(sig) for sig in chain):
        return window_root, False
    found = _find_first_matching_ancestor_scope(
        automation, window_root, chain, specific_only=False
    )
    if found is not None:
        return found, True
    return window_root, False


def _efp_path_hits_matching(
    hits: list[tuple[RectXywh, str, str, str, list[dict[str, str]]]],
    *,
    target: str,
    target_value: str,
    parents: list[dict[str, str]],
) -> list[tuple[RectXywh, str, str, str]]:
    """Keep Name/Value hits whose live ancestor chain agrees with ``parents``."""
    matched: list[tuple[RectXywh, str, str, str]] = []
    for bbox, live_name, live_value, live_ct, live_parents in hits:
        if not uia_shell_status_names_agree(live_name, target):
            continue
        if target_value and str(live_value or "").strip():
            if not uia_value_matches(target_value, live_value) and not (
                uia_shell_status_names_agree(live_value, target_value)
            ):
                continue
        if not parents_chains_agree(parents, live_parents):
            continue
        matched.append((bbox, live_name, live_value, live_ct))
    return matched


def _collect_name_hits_under_root(
    root: ctypes.c_void_p,
    automation: ctypes.c_void_p,
    name: str,
    control_type_id: int | None,
    *,
    window_xywh: RectXywh | None,
) -> list[tuple[RectXywh, str, str, str, list[dict[str, str]]]]:
    """FindAll Name hits under ``root``; each hit includes its parents chain."""
    target = str(name or "").strip()
    if not target:
        return []
    type_cond: ctypes.c_void_p | None = None
    name_cond: ctypes.c_void_p | None = None
    and_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    out: list[tuple[RectXywh, str, str, str, list[dict[str, str]]]] = []
    try:
        name_cond = _create_name_condition(automation, target)
        if name_cond is None:
            return []
        query_cond: ctypes.c_void_p = name_cond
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
                xywh = _positive_xywh_from_element(element, window_xywh)
                if xywh is None:
                    continue
                _label, live_name, live_value = _element_label_parts(element)
                ct = control_type_token_from_id(
                    _element_control_type(element, cached=False)
                )
                parents = _element_parents_chain(automation, element)
                out.append(
                    (
                        xywh,
                        str(live_name or ""),
                        str(live_value or ""),
                        str(ct or ""),
                        parents,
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


def _collect_typed_hits_under_root(
    root: ctypes.c_void_p,
    automation: ctypes.c_void_p,
    control_type_id: int,
    *,
    window_xywh: RectXywh | None,
) -> list[tuple[RectXywh, str, str, str, list[dict[str, str]]]]:
    """FindAll hits under ``root`` by ControlTypeId alone (e.g. unnamed child in named Pane)."""
    if int(control_type_id or 0) <= 0:
        return []
    type_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    out: list[tuple[RectXywh, str, str, str, list[dict[str, str]]]] = []
    try:
        type_cond = _create_control_type_condition(automation, int(control_type_id))
        if type_cond is None:
            return []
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
            type_cond,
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
                xywh = _positive_xywh_from_element(element, window_xywh)
                if xywh is None:
                    continue
                _label, live_name, live_value = _element_label_parts(element)
                ct = control_type_token_from_id(
                    _element_control_type(element, cached=False)
                )
                parents = _element_parents_chain(automation, element)
                out.append(
                    (
                        xywh,
                        str(live_name or ""),
                        str(live_value or ""),
                        str(ct or ""),
                        parents,
                    )
                )
            finally:
                _com_release(element)
        return out
    except Exception:
        return []
    finally:
        _com_release(found)
        _com_release(type_cond)


def _collect_name_hits_via_raw_walker(
    root: ctypes.c_void_p,
    automation: ctypes.c_void_p,
    name: str,
    control_type_id: int | None,
    *,
    window_xywh: RectXywh | None,
    max_nodes: int = 500,
    max_depth: int = 8,
    budget_s: float = 0.8,
) -> list[tuple[RectXywh, str, str, str, list[dict[str, str]]]]:
    """Bounded RawViewWalker BFS under ``root`` for controls hidden from FindAll."""
    target = str(name or "").strip()
    if not target:
        return []
    walker = _get_raw_view_walker(automation)
    if walker is None:
        return []
    out: list[tuple[RectXywh, str, str, str, list[dict[str, str]]]] = []
    # Queue holds (element_ptr, depth, owned_by_queue)
    queue: list[tuple[ctypes.c_void_p, int, bool]] = [(root, 0, False)]
    visited = 0
    deadline = time.perf_counter() + float(budget_s)
    try:
        while queue and visited < max_nodes and time.perf_counter() < deadline:
            current, depth, owned = queue.pop(0)
            try:
                if depth > 0:
                    visited += 1
                    _label, live_name, live_value = _element_label_parts(current)
                    if uia_shell_status_names_agree(live_name, target):
                        live_ct_id = _element_control_type(current, cached=False)
                        if (
                            control_type_id is None
                            or int(control_type_id) <= 0
                            or int(live_ct_id or 0) == int(control_type_id)
                        ):
                            xywh = _positive_xywh_from_element(
                                current, window_xywh
                            )
                            if xywh is not None:
                                ct = control_type_token_from_id(live_ct_id)
                                parents = _element_parents_chain(
                                    automation, current
                                )
                                out.append(
                                    (
                                        xywh,
                                        str(live_name or ""),
                                        str(live_value or ""),
                                        str(ct or ""),
                                        parents,
                                    )
                                )
                                if len(out) >= _NAME_FINDALL_MAX_HITS:
                                    break
                if depth < max_depth:
                    child = _walker_first_child(walker, current)
                    while child is not None:
                        next_sib = _walker_next_sibling(walker, child)
                        queue.append((child, depth + 1, True))
                        child = next_sib
            finally:
                if owned:
                    _com_release(current)
        return out
    except Exception:
        return out
    finally:
        for elem, _d, owned in queue:
            if owned:
                _com_release(elem)
        _com_release(walker)


def _find_uia_leaf_by_efp_path_impl(
    hwnd: int,
    name: str,
    value: str,
    control_type_id: int | None,
    parents: list[dict[str, str]],
) -> tuple[RectXywh, str, str, str] | None:
    """Ancestor-scoped Name FindAll; keep unique Value/type match."""
    target = str(name or "").strip()
    if not int(hwnd or 0) or not target:
        return None

    ole32, initialized_here = _coinitialize_uia()
    if ole32 is None:
        return None

    automation: ctypes.c_void_p | None = None
    window_root: ctypes.c_void_p | None = None
    scope: ctypes.c_void_p | None = None
    scope_owned = False
    try:
        automation = _create_uia_automation()
        if automation is None:
            return None
        window_root = _element_from_handle(automation, int(hwnd))
        if window_root is None:
            return None
        scope, scope_owned = _resolve_ancestor_scope_element(
            automation, window_root, parents
        )
        root_bounds = _element_bounding_xyxy(window_root)
        window_xywh: RectXywh | None = None
        if root_bounds is not None:
            rx1, ry1, rx2, ry2 = (int(v) for v in root_bounds)
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw > 0 and rh > 0:
                window_xywh = (rx1, ry1, rw, rh)

        hits = _collect_name_hits_under_root(
            scope,
            automation,
            target,
            control_type_id,
            window_xywh=window_xywh,
        )
        if not hits and control_type_id is not None and int(control_type_id) > 0:
            # Exact Name FindAll misses when pin/running tails changed.
            hits = [
                hit
                for hit in _collect_typed_hits_under_root(
                    scope,
                    automation,
                    int(control_type_id),
                    window_xywh=window_xywh,
                )
                if uia_shell_status_names_agree(hit[1], target)
            ]
        if not hits and scope_owned:
            hits = _collect_name_hits_via_raw_walker(
                scope,
                automation,
                target,
                control_type_id,
                window_xywh=window_xywh,
            )
        target_value = str(value or "").strip()
        matched = _efp_path_hits_matching(
            hits,
            target=target,
            target_value=target_value,
            parents=parents,
        )
        if (
            len(matched) == 0
            and scope_owned
            and control_type_id is not None
            and int(control_type_id) > 0
            and parents
            and str(parents[0].get("name") or "").strip() == target
        ):
            typed_hits = _collect_typed_hits_under_root(
                scope,
                automation,
                int(control_type_id),
                window_xywh=window_xywh,
            )
            for bbox, live_name, live_value, live_ct, live_parents in typed_hits:
                live_name_s = str(live_name or "").strip()
                if live_name_s and not uia_shell_status_names_agree(
                    live_name_s, target
                ):
                    continue
                if target_value and str(live_value or "").strip():
                    if not uia_value_matches(target_value, live_value) and not (
                        uia_shell_status_names_agree(live_value, target_value)
                    ):
                        continue
                if not parents_chains_agree(parents, live_parents):
                    continue
                matched.append((bbox, live_name, live_value, live_ct))
            if len(matched) == 0:
                scope_xywh = _positive_xywh_from_element(scope, window_xywh)
                if scope_xywh is not None:
                    _s_label, s_name, s_value = _element_label_parts(scope)
                    if uia_shell_status_names_agree(s_name, target):
                        s_parents = _element_parents_chain(automation, scope)
                        if not parents[1:] or parents_chains_agree(parents[1:], s_parents):
                            s_ct = control_type_token_from_id(
                                _element_control_type(scope, cached=False)
                            )
                            matched.append(
                                (scope_xywh, str(s_name or ""), str(s_value or ""), str(s_ct or ""))
                            )
        if len(matched) == 0 and parents:
            parent_name = str(parents[0].get("name") or "").strip()
            if parent_name:
                virt_item = _item_container_find_by_name(scope, parent_name)
                if virt_item is not None:
                    try:
                        realized = _element_realize(virt_item)
                        scrolled = _element_scroll_into_view(virt_item)
                        if not scrolled:
                            _element_set_focus(virt_item)
                        virt_hits = _collect_name_hits_under_root(
                            virt_item,
                            automation,
                            target,
                            control_type_id,
                            window_xywh=window_xywh,
                        )
                        if (
                            not virt_hits
                            and control_type_id is not None
                            and int(control_type_id) > 0
                        ):
                            virt_hits = [
                                hit
                                for hit in _collect_typed_hits_under_root(
                                    virt_item,
                                    automation,
                                    int(control_type_id),
                                    window_xywh=window_xywh,
                                )
                                if uia_shell_status_names_agree(hit[1], target)
                            ]
                        if not virt_hits:
                            virt_hits = _collect_name_hits_via_raw_walker(
                                virt_item,
                                automation,
                                target,
                                control_type_id,
                                window_xywh=window_xywh,
                            )
                        for bbox, live_name, live_value, live_ct, live_parents in virt_hits:
                            if not uia_shell_status_names_agree(live_name, target):
                                continue
                            if target_value and str(live_value or "").strip():
                                if not uia_value_matches(
                                    target_value, live_value
                                ) and not uia_shell_status_names_agree(
                                    live_value, target_value
                                ):
                                    continue
                            if not parents_chains_agree(parents, live_parents):
                                continue
                            matched.append((bbox, live_name, live_value, live_ct))
                    finally:
                        _com_release(virt_item)
        if len(matched) != 1 and scope_owned and window_root is not None:
            # Scoped FindAll landed on a sibling field, or the named ancestor
            # search missed. Re-run under the window and keep the unique leaf
            # whose parent chain still agrees (保管人 Open vs 放置部門 Open).
            retry_hits = _collect_name_hits_under_root(
                window_root,
                automation,
                target,
                control_type_id,
                window_xywh=window_xywh,
            )
            if (
                not retry_hits
                and control_type_id is not None
                and int(control_type_id) > 0
            ):
                retry_hits = [
                    hit
                    for hit in _collect_typed_hits_under_root(
                        window_root,
                        automation,
                        int(control_type_id),
                        window_xywh=window_xywh,
                    )
                    if uia_shell_status_names_agree(hit[1], target)
                ]
            if not retry_hits:
                retry_hits = _collect_name_hits_via_raw_walker(
                    window_root,
                    automation,
                    target,
                    control_type_id,
                    window_xywh=window_xywh,
                )
            retry_matched = _efp_path_hits_matching(
                retry_hits,
                target=target,
                target_value=target_value,
                parents=parents,
            )
            if len(retry_matched) == 1:
                matched = retry_matched
        if len(matched) != 1:
            return None
        return matched[0]
    except Exception:
        return None
    finally:
        if scope_owned:
            _com_release(scope)
        _com_release(window_root)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


# Slow WinForms providers (esp. in VMs) often need well above the shared 2.5s
# UIA worker default; timing out early false-misses a unique FindAll hit and
# forces full-screen constellation YOLO. Observed VM impl times were ~5–26s.
DEFAULT_EFP_PATH_TIMEOUT_S = 45.0


def find_uia_leaf_by_efp_path(
    hwnd: int,
    name: str,
    *,
    value: str = "",
    control_type_id: int | None = None,
    parents: list[dict[str, str]] | None = None,
    timeout_s: float = DEFAULT_EFP_PATH_TIMEOUT_S,
) -> tuple[RectXywh, str, str, str] | None:
    """Resolve a leaf under ``hwnd`` via ancestor-scoped Name FindAll + chain gate.

    Finds the deepest usable recorded ancestor as search scope (falls back to the
    window root), then Name(+ControlType) FindAll under that scope. When the
    exact Name is gone because a pin/running-window tail changed, a ControlType
    FindAll keeps descendants whose Names agree after shell-status
    canonicalization. Keeps the hit only when exactly one match agrees on Value
    (when both sides expose it) and ``parents_chains_agree`` with the recorded
    chain.

    Returns ``(screen_xywh, live_name, live_value, control_type_token)`` or
    ``None``. Marshals onto the UIA worker thread.
    """
    if os.name != "nt" or not int(hwnd or 0) or not str(name or "").strip():
        return None
    from src.recorder.uia_thread import uia_call

    chain = _normalize_parents_chain(parents)
    try:
        result = uia_call(
            _find_uia_leaf_by_efp_path_impl,
            int(hwnd),
            str(name),
            str(value or ""),
            int(control_type_id) if control_type_id is not None else None,
            chain,
            timeout_s=float(timeout_s),
        )
    except Exception:
        return None
    if (
        isinstance(result, tuple)
        and len(result) == 4
        and isinstance(result[0], tuple)
        and len(result[0]) == 4
    ):
        return result  # type: ignore[return-value]
    return None
