"""Find and remember the scrollable host element for a point or bbox."""

from __future__ import annotations

import ctypes
import os
import threading
import time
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
    _uia_current_bstr,
)
from src.recorder.window_snapshot import (
    WindowInfo,
    snapshot_top_level_windows,
    window_at_point,
)
from src.recorder.window_snapshot.win32 import _process_name_for_pid
from src.recorder.verify_signals._constants import (
    _SCROLL_HOST_BBOX_PARENT_WALK,
    _UIA_GET_RAW_VIEW_WALKER,
    _UIA_GET_CURRENT_NAME,
    _UIA_GET_CURRENT_AUTOMATION_ID,
    _UIA_GET_CURRENT_CLASS_NAME,
    _UIA_COMPARE_ELEMENTS,
)
from src.recorder.verify_signals.scroll_observations import (
    _SCROLL_OBS_MAX,
    SCROLL_OBS_RADIUS_PX,
    _scroll_obs_near,
)
from src.recorder.verify_signals.identity import (
    identity_from_window,
    _is_agent_identity,
    identity_matches_recorded,
)
from src.recorder.verify_signals.uia_patterns import (
    _uia_scroll_pattern_percents,
    _uia_element_xywh,
    _uia_control_type_id,
    _uia_parent,
)
from src.recorder.verify_signals.scroll_position import (
    _collect_scroll_position,
)


_UIA_WINDOW_CONTROL_TYPE_ID = 50032
_SCROLL_HOST_SIBLING_BUDGET = 160
_SCROLL_HOST_MAX_SIBLINGS = 48
_SCROLL_HOST_BEAM = 6
_SCROLL_HOST_CHILDREN_CAP = 200
_SCROLL_HOST_VISIT_BUDGET = 1200
_SCROLL_HOST_MAX_ROOTS = 4
_SCROLL_HOST_DESCENT_SECONDS = 0.8
_SCROLL_HOST_SEARCH_SECONDS = 0.8

# Replay reads scroll_host at after-time; the idle cache only needs recent ones.
_scroll_host_obs: list[tuple[float, tuple[int, int], dict[str, Any]]] = []
_scroll_host_obs_lock = threading.Lock()


def note_scroll_host_observation(
    cursor_xy: tuple[int, int] | None,
    host: dict[str, Any] | None,
    at: float | None = None,
) -> None:
    """Remember the ``scroll_host`` found by a read made at ``cursor_xy``."""
    if cursor_xy is None or not isinstance(host, dict) or not host:
        return
    entry = (
        time.time() if at is None else float(at),
        (int(cursor_xy[0]), int(cursor_xy[1])),
        dict(host),
    )
    with _scroll_host_obs_lock:
        _scroll_host_obs.append(entry)
        if len(_scroll_host_obs) > _SCROLL_OBS_MAX:
            del _scroll_host_obs[: len(_scroll_host_obs) - _SCROLL_OBS_MAX]


def latest_scroll_host(
    points: list[tuple[int, int]],
    *,
    not_before: float | None = None,
    not_after: float | None = None,
    axes: set[str] | None = None,
    radius_px: int = SCROLL_OBS_RADIUS_PX,
) -> dict[str, Any] | None:
    """Newest ``scroll_host`` read near any of ``points`` (same bounds as scroll)."""
    if not points:
        return None
    with _scroll_host_obs_lock:
        entries = list(_scroll_host_obs)
    for stamp, xy, host in reversed(entries):
        if not_after is not None and stamp > not_after:
            continue
        if not_before is not None and stamp < not_before:
            break
        host_axes = [a for a in (host.get("axes") or []) if a in ("vertical", "horizontal")]
        if axes and host_axes and not (axes & set(host_axes)):
            continue
        got = {axis: 0.0 for axis in host_axes}
        if any(_scroll_obs_near(xy, p, got, radius_px) for p in points):
            return dict(host)
    return None


def _log_scroll_host(message: str) -> None:
    try:
        from src.common.run_state import log_info_if_ready

        log_info_if_ready(message)
    except Exception:
        pass


def _uia_control_type_token(element: ctypes.c_void_p) -> str:
    """Stable control type token; unmapped ids fall back to ``type_<id>``."""
    from src.recorder import uia_probe as probe

    type_id = _uia_control_type_id(element)
    if type_id is None:
        return ""
    return probe.control_type_token_from_id(type_id) or f"type_{int(type_id)}"


def _uia_compare_elements(
    automation: ctypes.c_void_p,
    left: ctypes.c_void_p,
    right: ctypes.c_void_p,
) -> bool:
    try:
        compare = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(automation, _UIA_COMPARE_ELEMENTS + 1)[_UIA_COMPARE_ELEMENTS])
        same = ctypes.c_int(0)
        return compare(automation, left, right, ctypes.byref(same)) == _S_OK and bool(
            same.value
        )
    except Exception:
        return False


def _uia_node_signature(
    element: ctypes.c_void_p,
    *,
    control_type: str | None = None,
) -> dict[str, Any]:
    """``{control_type, automation_id, class_name, name}`` of one element."""
    from src.recorder.scroll_host import normalize_scroll_node

    raw: dict[str, Any] = {
        "control_type": (
            control_type if control_type is not None else _uia_control_type_token(element)
        )
    }
    for key, slot in (
        ("automation_id", _UIA_GET_CURRENT_AUTOMATION_ID),
        ("class_name", _UIA_GET_CURRENT_CLASS_NAME),
        ("name", _UIA_GET_CURRENT_NAME),
    ):
        try:
            raw[key] = str(_uia_current_bstr(element, slot) or "").strip()
        except Exception:
            raw[key] = ""
    return normalize_scroll_node(raw)


def _uia_sibling_index(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p,
    parent: ctypes.c_void_p,
    child: ctypes.c_void_p,
    control_type: str,
    budget: list[int],
) -> int | None:
    """Index of ``child`` among ``parent``'s children of the same control type."""
    from src.recorder.uia_probe.enumeration import (
        _walker_first_child,
        _walker_next_sibling,
    )

    count = 0
    visited = 0
    sibling = _walker_first_child(walker, parent)
    try:
        while (
            sibling is not None
            and visited < _SCROLL_HOST_MAX_SIBLINGS
            and budget[0] > 0
        ):
            visited += 1
            budget[0] -= 1
            if _uia_compare_elements(automation, sibling, child):
                return count
            if _uia_control_type_token(sibling) == control_type:
                count += 1
            following = _walker_next_sibling(walker, sibling)
            _com_release(sibling)
            sibling = following
        return None
    finally:
        _com_release(sibling)


def _scroll_host_is_root(
    element: ctypes.c_void_p,
    root: WindowInfo | None,
    root_hwnd: int,
) -> bool:
    """True when ``element`` is the top-level window the host lives in."""
    from src.recorder import uia_probe as probe

    if root_hwnd:
        try:
            if int(probe._element_native_hwnd(element)) == int(root_hwnd):
                return True
        except Exception:
            pass
    if _uia_control_type_id(element) != _UIA_WINDOW_CONTROL_TYPE_ID:
        return False
    if root is None:
        return True
    try:
        class_name = str(_uia_current_bstr(element, _UIA_GET_CURRENT_CLASS_NAME) or "")
    except Exception:
        class_name = ""
    return class_name.strip() == str(root.class_name or "").strip()


def _scroll_host_payload(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    host: ctypes.c_void_p,
    *,
    axes: list[str],
    source: str | None,
    root: WindowInfo | None,
) -> dict[str, Any] | None:
    """Identity and parent chain of the element that supplied the scroll value."""
    from src.recorder.scroll_host import SCROLL_HOST_CHAIN_MAX, normalize_scroll_host

    if walker is None:
        return None
    budget = [_SCROLL_HOST_SIBLING_BUDGET]
    node = _uia_node_signature(host)
    root_hwnd = int(root.hwnd) if root is not None else 0
    chain: list[dict[str, Any]] = []
    complete = False
    child = host
    child_node = node
    child_owned = False
    try:
        for _ in range(SCROLL_HOST_CHAIN_MAX):
            parent = _uia_parent(walker, child)
            if parent is None:
                break
            index = _uia_sibling_index(
                automation,
                walker,
                parent,
                child,
                str(child_node.get("control_type") or ""),
                budget,
            )
            if index is not None:
                child_node["sibling_index"] = int(index)
            if child_owned:
                _com_release(child)
            child, child_owned = parent, True
            child_node = _uia_node_signature(parent)
            chain.append(child_node)
            if _scroll_host_is_root(parent, root, root_hwnd):
                complete = True
                break
    finally:
        if child_owned:
            _com_release(child)
    out: dict[str, Any] = dict(node)
    if axes:
        out["axes"] = list(axes)
    if source:
        out["source"] = source
    host_rect = _uia_element_xywh(host)
    if root is not None:
        process = root.process_name or _process_name_for_pid(root.pid)
        window = {"class_name": str(root.class_name or "")}
        if process:
            window["process_name"] = str(process)
        out["window"] = window
        if host_rect is not None:
            out["rel_bbox"] = [
                int(host_rect[0]) - int(root.left),
                int(host_rect[1]) - int(root.top),
                int(host_rect[2]),
                int(host_rect[3]),
            ]
    out["chain"] = chain
    out["chain_complete"] = complete
    return normalize_scroll_host(out)


def _scroll_host_supports(element: ctypes.c_void_p, host: dict[str, Any]) -> bool:
    """True when ``element`` still exposes the recorded source and axes."""
    chosen, source = _collect_scroll_position(element, None, 1)
    if chosen is None:
        return False
    want_source = str(host.get("source") or "").strip()
    if want_source and source != want_source:
        return False
    axes = [a for a in (host.get("axes") or []) if a in ("vertical", "horizontal")]
    if not axes:
        return True
    if not isinstance(chosen, dict):
        return axes == ["vertical"]
    return all(axis in chosen for axis in axes)


def _scroll_host_children(
    walker: ctypes.c_void_p,
    element: ctypes.c_void_p,
    want_type: str,
    *,
    keep_all: bool = False,
) -> list[tuple[ctypes.c_void_p, dict[str, Any], bool]]:
    """Children of ``element`` as ``(child, node, type_matches)``; caller releases.

    ``sibling_index`` counts same-type siblings, the way recording does. Full
    node properties are read only for children of ``want_type`` (others cannot
    match); ``keep_all`` also returns the rest so a search can descend them.
    """
    from src.recorder.uia_probe.enumeration import (
        _walker_first_child,
        _walker_next_sibling,
    )

    out: list[tuple[ctypes.c_void_p, dict[str, Any], bool]] = []
    counters: dict[str, int] = {}
    child = _walker_first_child(walker, element)
    while child is not None and len(out) < _SCROLL_HOST_CHILDREN_CAP:
        token = _uia_control_type_token(child)
        index = counters.get(token, 0)
        counters[token] = index + 1
        matches = not want_type or token == want_type
        following = _walker_next_sibling(walker, child)
        if matches:
            node = _uia_node_signature(child, control_type=token)
            node["sibling_index"] = index
            out.append((child, node, True))
        elif keep_all:
            out.append((child, {"control_type": token, "sibling_index": index}, False))
        else:
            _com_release(child)
        child = following
    _com_release(child)
    return out


def _scroll_host_candidate_rows(
    candidates: list[tuple[ctypes.c_void_p, dict[str, Any], float]],
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Pick the clear best supported candidate; release every other element."""
    from src.recorder.scroll_host import pick_scroll_candidate

    supported: list[tuple[ctypes.c_void_p, dict[str, Any], float]] = []
    for element, node, path in candidates:
        if _scroll_host_supports(element, host):
            supported.append((element, node, path))
        else:
            _com_release(element)
    if not supported:
        return None
    rows: list[dict[str, Any]] = []
    for element, node, path in supported:
        row = dict(node)
        row["path_score"] = float(path)
        rect = _uia_element_xywh(element) if len(supported) > 1 else None
        if rect is not None and root is not None:
            row["rel_bbox"] = [
                int(rect[0]) - int(root.left),
                int(rect[1]) - int(root.top),
                int(rect[2]),
                int(rect[3]),
            ]
        rows.append(row)
    picked = pick_scroll_candidate(host, rows)
    chosen: ctypes.c_void_p | None = None
    for index, (element, _node, _path) in enumerate(supported):
        if picked is not None and index == picked:
            chosen = element
        else:
            _com_release(element)
    return chosen


def _descend_scroll_host(
    walker: ctypes.c_void_p,
    root_element: ctypes.c_void_p,
    root: WindowInfo | None,
    host: dict[str, Any],
    levels: list[dict[str, Any]],
) -> ctypes.c_void_p | None:
    """Follow the recorded chain from the window root down to the host."""
    from src.recorder.scroll_host import score_scroll_node

    deadline = time.monotonic() + _SCROLL_HOST_DESCENT_SECONDS
    visited = 0
    # (element, node, path_score, owned). The root is owned by the caller.
    frontier: list[tuple[ctypes.c_void_p, dict[str, Any], float, bool]] = [
        (root_element, {}, 0.0, False)
    ]
    try:
        for level in levels:
            want_type = str(level.get("control_type") or "")
            nxt: list[tuple[ctypes.c_void_p, dict[str, Any], float, bool]] = []
            for element, _node, path, owned in frontier:
                if time.monotonic() < deadline and visited < _SCROLL_HOST_VISIT_BUDGET:
                    for child, node, _m in _scroll_host_children(
                        walker, element, want_type
                    ):
                        visited += 1
                        score = score_scroll_node(level, node)
                        if score is None:
                            _com_release(child)
                            continue
                        nxt.append((child, node, path + score, True))
                if owned:
                    _com_release(element)
            frontier = []
            nxt.sort(key=lambda item: -item[2])
            for extra in nxt[_SCROLL_HOST_BEAM:]:
                _com_release(extra[0])
            frontier = nxt[:_SCROLL_HOST_BEAM]
            if not frontier:
                return None
        candidates = [(el, node, path) for el, node, path, _o in frontier]
        frontier = []
        return _scroll_host_candidate_rows(candidates, root, host)
    finally:
        for element, _node, _path, owned in frontier:
            if owned:
                _com_release(element)


def _search_scroll_host(
    walker: ctypes.c_void_p,
    root_element: ctypes.c_void_p,
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Breadth-first search under the window for the host node (short chains)."""
    from collections import deque

    from src.recorder.scroll_host import scroll_host_node, score_scroll_node

    spec = scroll_host_node(host)
    want_type = str(spec.get("control_type") or "")
    deadline = time.monotonic() + _SCROLL_HOST_SEARCH_SECONDS
    visited = 0
    queue: deque[tuple[ctypes.c_void_p, bool]] = deque([(root_element, False)])
    candidates: list[tuple[ctypes.c_void_p, dict[str, Any], float]] = []
    try:
        while queue:
            element, owned = queue.popleft()
            try:
                if time.monotonic() >= deadline or visited >= _SCROLL_HOST_VISIT_BUDGET:
                    continue
                for child, node, matches in _scroll_host_children(
                    walker, element, want_type, keep_all=True
                ):
                    visited += 1
                    score = score_scroll_node(spec, node) if matches else None
                    if score is not None:
                        # A candidate is not searched further down.
                        candidates.append((child, node, score))
                    else:
                        queue.append((child, True))
            finally:
                if owned:
                    _com_release(element)
    finally:
        for element, owned in queue:
            if owned:
                _com_release(element)
    return _scroll_host_candidate_rows(candidates, root, host)


def _scroll_host_root_windows(host: dict[str, Any]) -> list[WindowInfo]:
    """Live top-level windows the recorded host could live in (foreground first)."""
    try:
        windows = snapshot_top_level_windows()
    except Exception:
        return []
    window = host.get("window") if isinstance(host.get("window"), dict) else {}
    try:
        foreground = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        foreground = 0
    matched: list[WindowInfo] = []
    for win in windows:
        identity = identity_from_window(win)
        if _is_agent_identity(identity):
            continue
        if window:
            if not identity_matches_recorded(window, identity):
                continue
        elif int(win.hwnd) != foreground:
            continue
        matched.append(win)
    matched.sort(key=lambda win: 0 if int(win.hwnd) == foreground else 1)
    return matched[:_SCROLL_HOST_MAX_ROOTS]


def _probe_scroll_host_by_bbox(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Fast-path host resolution via ``ElementFromPoint`` at ``rel_bbox`` center."""
    if root is None or automation is None or walker is None:
        return None
    from src.recorder import uia_probe as probe
    from src.recorder.scroll_host import (
        score_scroll_node,
        scroll_host_bbox_center,
        scroll_host_node,
    )

    center = scroll_host_bbox_center(host, int(root.left), int(root.top))
    if center is None:
        return None
    px, py = center
    point_el = probe._element_from_point(automation, px, py)
    if not point_el:
        return None

    spec = scroll_host_node(host)
    chain = host.get("chain") if isinstance(host.get("chain"), list) else []
    candidates: list[tuple[ctypes.c_void_p, dict[str, Any], float]] = []

    def _score_ancestors(el: ctypes.c_void_p) -> float:
        if not chain:
            return 0.0
        total = 0.0
        cur: ctypes.c_void_p | None = el
        owned_cur = False
        try:
            for anc_spec in chain:
                parent = _uia_parent(walker, cur) if cur is not None else None
                if owned_cur and cur is not None:
                    _com_release(cur)
                cur = parent
                owned_cur = parent is not None
                if cur is None:
                    break
                anc_node = _uia_node_signature(cur)
                s = score_scroll_node(anc_spec, anc_node)
                if s is None:
                    break
                total += s
        finally:
            if owned_cur and cur is not None:
                _com_release(cur)
        return total

    current: ctypes.c_void_p | None = point_el
    try:
        for _ in range(_SCROLL_HOST_BBOX_PARENT_WALK):
            if current is None:
                break
            node = _uia_node_signature(current)
            score = score_scroll_node(spec, node)
            if score is not None and _scroll_host_supports(current, host):
                path_score = _score_ancestors(current)
                candidates.append((current, node, path_score))
                current = None
                break
            child = _scroll_child_under_point(walker, current, (px, py))
            if child is not None:
                child_node = _uia_node_signature(child)
                child_score = score_scroll_node(spec, child_node)
                if child_score is not None and _scroll_host_supports(child, host):
                    path_score = _score_ancestors(child)
                    candidates.append((child, child_node, path_score))
                    break
                _com_release(child)
            parent = _uia_parent(walker, current)
            _com_release(current)
            current = parent
    finally:
        if current is not None:
            _com_release(current)

    if not candidates:
        return None
    return _scroll_host_candidate_rows(candidates, root, host)


def _descend_scroll_host_from_subroot(
    walker: ctypes.c_void_p,
    root_element: ctypes.c_void_p,
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Locate a recorded sub-root (e.g. ``RootWebArea``) and descend its chain."""
    from collections import deque

    from src.recorder.scroll_host import score_scroll_node, scroll_host_subroot_levels

    sub = scroll_host_subroot_levels(host)
    if sub is None:
        return None
    subroot_spec, levels = sub
    want_type = str(subroot_spec.get("control_type") or "")
    deadline = time.monotonic() + _SCROLL_HOST_SEARCH_SECONDS
    visited = 0
    queue: deque[tuple[ctypes.c_void_p, bool]] = deque([(root_element, False)])
    subroots: list[tuple[ctypes.c_void_p, float]] = []
    try:
        while queue:
            element, owned = queue.popleft()
            try:
                if time.monotonic() >= deadline or visited >= _SCROLL_HOST_VISIT_BUDGET:
                    continue
                for child, node, matches in _scroll_host_children(
                    walker, element, want_type, keep_all=True
                ):
                    visited += 1
                    score = score_scroll_node(subroot_spec, node) if matches else None
                    if score is not None:
                        subroots.append((child, score))
                    else:
                        queue.append((child, True))
            finally:
                if owned:
                    _com_release(element)
    finally:
        for element, owned in queue:
            if owned:
                _com_release(element)

    subroots.sort(key=lambda item: -item[1])
    chosen: ctypes.c_void_p | None = None
    try:
        for sub_el, _score in subroots:
            if chosen is None:
                chosen = _descend_scroll_host(walker, sub_el, root, host, levels)
            _com_release(sub_el)
    except Exception:
        for sub_el, _score in subroots:
            _com_release(sub_el)
        raise
    return chosen


def _resolve_scroll_host_element(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    scroll_host: Any,
) -> ctypes.c_void_p | None:
    """Find the live element for a recorded ``scroll_host``. Caller releases it."""
    from src.recorder import uia_probe as probe
    from src.recorder.scroll_host import normalize_scroll_host, scroll_host_levels

    host = normalize_scroll_host(scroll_host)
    if host is None or automation is None or walker is None:
        return None
    levels = scroll_host_levels(host)
    for root in _scroll_host_root_windows(host):
        root_element = probe._element_from_handle(automation, int(root.hwnd))
        if not root_element:
            continue
        try:
            found = None
            if levels is not None:
                found = _descend_scroll_host(walker, root_element, root, host, levels)
            if found is None:
                found = _probe_scroll_host_by_bbox(automation, walker, root, host)
            if found is None and levels is None:
                found = _descend_scroll_host_from_subroot(
                    walker, root_element, root, host
                )
            if found is None:
                found = _search_scroll_host(walker, root_element, root, host)
        finally:
            _com_release(root_element)
        if found is not None:
            return found
    return None


def _resolve_scroll_host_bbox_impl(
    scroll_host: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    if os.name != "nt" or not scroll_host:
        return None
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return None
    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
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
        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
        walker_ptr = ctypes.c_void_p()
        hr = get_walker(automation, ctypes.byref(walker_ptr))
        if hr == _S_OK and walker_ptr:
            walker = walker_ptr
        host_element = _resolve_scroll_host_element(automation, walker, scroll_host)
        if host_element is None:
            return None
        try:
            return _uia_element_xywh(host_element)
        finally:
            _com_release(host_element)
    except Exception:
        return None
    finally:
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def resolve_scroll_host_bbox(
    scroll_host: dict[str, Any] | None,
) -> tuple[int, int, int, int] | None:
    """Resolve ``scroll_host`` and return its live screen ``(x, y, w, h)`` bbox."""
    if not isinstance(scroll_host, dict) or not scroll_host:
        return None
    from src.recorder.uia_thread import uia_call

    try:
        return uia_call(
            _resolve_scroll_host_bbox_impl,
            scroll_host=scroll_host,
            timeout_s=2.5,
        )
    except Exception:
        return None


def _scroll_host_for_point(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    point_element: ctypes.c_void_p,
    depth: int,
    axes: list[str],
    source: str | None,
    cursor_xy: tuple[int, int] | None,
) -> dict[str, Any] | None:
    """``scroll_host`` for the element ``depth`` parents above ``point_element``."""
    try:
        root = (
            window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
            if cursor_xy is not None
            else None
        )
        current: ctypes.c_void_p | None = point_element
        owned = False
        try:
            for _ in range(max(0, int(depth))):
                if walker is None or current is None:
                    return None
                parent = _uia_parent(walker, current)
                if owned:
                    _com_release(current)
                current = parent
                owned = parent is not None
                if current is None:
                    return None
            if current is None:
                return None
            return _scroll_host_payload(
                automation,
                walker,
                current,
                axes=axes,
                source=source,
                root=root,
            )
        finally:
            if owned and current is not None:
                _com_release(current)
    except Exception:
        return None


_SCROLL_CHILD_SCAN_MAX = 32


def _scroll_child_under_point(
    walker: ctypes.c_void_p | None,
    element: ctypes.c_void_p,
    cursor_xy: tuple[int, int] | None,
) -> ctypes.c_void_p | None:
    """Direct child of ``element`` under ``cursor_xy`` that scrolls. Caller releases.

    ElementFromPoint on a web scrollbar gutter returns the scroll *container*
    (Gemini's ``chat-history-scroll-container``); the ScrollPattern lives on
    its same-rect child, which the parent walk never visits.
    """
    if walker is None or cursor_xy is None:
        return None
    from src.recorder.uia_probe.enumeration import (
        _walker_first_child,
        _walker_next_sibling,
    )

    px, py = int(cursor_xy[0]), int(cursor_xy[1])
    child = _walker_first_child(walker, element)
    scanned = 0
    while child is not None and scanned < _SCROLL_CHILD_SCAN_MAX:
        scanned += 1
        rect = _uia_element_xywh(child)
        if (
            rect is not None
            and rect[0] <= px < rect[0] + rect[2]
            and rect[1] <= py < rect[1] + rect[3]
            and _uia_scroll_pattern_percents(child)
        ):
            return child
        following = _walker_next_sibling(walker, child)
        _com_release(child)
        child = following
    _com_release(child)
    return None


def _read_scroll_via_host(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    scroll_host: Any,
) -> tuple[dict[str, float] | float | None, str | None]:
    """Read scroll straight from the recorded host element, if it resolves."""
    element = _resolve_scroll_host_element(automation, walker, scroll_host)
    if element is None:
        return None, None
    try:
        return _collect_scroll_position(element, None, 1)
    finally:
        _com_release(element)
