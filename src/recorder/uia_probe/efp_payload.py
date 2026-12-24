"""Classify and rewrite ElementFromPoint payloads (scrollbar, combo, hub, flyout, wrappers)."""

from __future__ import annotations

import os
from typing import Any

from src.recorder.uia_probe._constants import (
    _SCROLLBAR_THUMB_AUTOMATION_ID,
    _SCROLLBAR_LINE_BUTTON_AUTOMATION_IDS,
    _SCROLLBAR_THUMB_NAMES,
    _SCROLLBAR_LINE_BUTTON_NAMES,
)
from src.recorder.uia_probe.parents import (
    _efp_parent_signature_is_scrollbar,
    _efp_parent_signature_is_combo_box,
    _normalize_parent_bbox_xywh,
    is_uia_desktop_root_name,
)
from src.recorder.uia_probe.labels import (
    canonicalize_uia_shell_status_label,
    is_usable_efp_leaf_label,
    is_usable_uia_landmark_label,
    is_weak_efp_hub_label,
    resolve_usable_uia_probe_label,
    _EFP_USABLE_LABELED_LEAF_CONTROL_TYPES,
)


def is_uia_scrollbar_thumb_part(
    *,
    automation_id: str | None = None,
    name: str | None = None,
) -> bool:
    """True for WPF ``ScrollbarThumb`` or Win32/WinForms Name ``Position``."""
    auto = str(automation_id or "").strip()
    if auto == _SCROLLBAR_THUMB_AUTOMATION_ID:
        return True
    return str(name or "").strip().casefold() in _SCROLLBAR_THUMB_NAMES


def is_uia_scrollbar_line_button_part(
    *,
    automation_id: str | None = None,
    name: str | None = None,
) -> bool:
    """True for WPF Up/DownButton or Win32 Line/Column/Page button Names."""
    auto = str(automation_id or "").strip()
    if auto in _SCROLLBAR_LINE_BUTTON_AUTOMATION_IDS:
        return True
    return str(name or "").strip().casefold() in _SCROLLBAR_LINE_BUTTON_NAMES


def is_winforms_scrollbar_thumb_efp_name(name: str | None) -> bool:
    """True when an EFP leaf Name should seed a scrollbar peer (``Position``)."""
    return str(name or "").strip().casefold() in _SCROLLBAR_THUMB_NAMES


def efp_payload_is_scrollbar_part(payload: dict[str, Any] | None) -> bool:
    """True when press/idle EFP is a scrollbar leaf or under a ScrollBar parent.

    Structural only: leaf ``thumb`` / ``scrollbar``, or any ``parents[]`` with
    ``control_type=scrollbar`` or AutomationId ``VerticalScrollBar`` /
    ``HorizontalScrollBar``. Does not use localized leaf Names.
    """
    if not isinstance(payload, dict):
        return False
    control_type = str(payload.get("control_type") or "").strip().casefold()
    if control_type in {"thumb", "scrollbar"}:
        return True
    parents = payload.get("parents")
    if not isinstance(parents, list):
        return False
    return any(_efp_parent_signature_is_scrollbar(item) for item in parents)


def is_input_host_control_type(control_type: str | None) -> bool:
    """True for Edit ``input`` and ComboBox ``combo_box`` field-host tokens.

    FindAll/OCR/YOLO still treat ComboBox as an input host; the recorded EFP
    token stays distinct so parents can detect combo-owned list picks.
    """
    token = str(control_type or "").strip().casefold()
    return token in {"input", "combo_box"}


def efp_payload_is_combo_list_part(payload: dict[str, Any] | None) -> bool:
    """True when press EFP is a list/list_item under a ComboBox ancestor.

    Structural only: leaf ``list`` / ``list_item`` with any ``parents[]``
    ``control_type=combo_box``. Win32 ``ComboLBox`` popups often omit that
    ancestor — callers should also gate on ``click_window.class_name``.
    """
    if not isinstance(payload, dict):
        return False
    control_type = str(payload.get("control_type") or "").strip().casefold()
    if control_type not in {"list", "list_item"}:
        return False
    parents = payload.get("parents")
    if not isinstance(parents, list):
        return False
    return any(_efp_parent_signature_is_combo_box(item) for item in parents)


def efp_payload_looks_like_scrollbar(payload: dict[str, Any] | None) -> bool:
    """True when idle EFP should also probe ScrollPattern / RangeValue percent.

    Gated so ordinary buttons/cells do not pay a second COM parent walk. Covers
    structural scrollbar parts, WinForms ``Position`` thumbs, and Up/Down/Page
    line-button Names.
    """
    if not isinstance(payload, dict):
        return False
    if efp_payload_is_scrollbar_part(payload):
        return True
    name = str(payload.get("name") or "").strip()
    if is_winforms_scrollbar_thumb_efp_name(name):
        return True
    if is_uia_scrollbar_line_button_part(automation_id=None, name=name):
        return True
    control_type = str(payload.get("control_type") or "").strip().casefold()
    return control_type == "scroll_bar"


def efp_payload_screen_bbox_xywh(
    payload: dict[str, Any] | None,
) -> tuple[int, int, int, int] | None:
    """Parse EFP ``bbox`` as screen xywh, or ``None`` when missing/invalid."""
    if not isinstance(payload, dict):
        return None
    raw_bbox = payload.get("bbox")
    if not (isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4):
        return None
    try:
        sx, sy, sw, sh = (int(v) for v in raw_bbox[:4])
    except (TypeError, ValueError):
        return None
    if sw <= 0 or sh <= 0:
        return None
    return (sx, sy, sw, sh)


# Hosts that expose empty background vs discrete children. Kept out of usable
# labeled leaves so clicks force point-child drill first; empty-background
# clicks reopen via :func:`efp_payload_opens_uia_hub` when ``efp_host`` is set.
_CHILD_HOSTING_CONTAINER_CONTROL_TYPES = frozenset(
    {
        "list",
        "pane",
        "group",
        "document",
        "tree",
    }
)


def is_child_hosting_container_control_type(control_type: str | None) -> bool:
    """True for ``list`` / ``pane`` / ``group`` / ``document`` / ``tree`` tokens."""
    return str(control_type or "").strip().lower() in (
        _CHILD_HOSTING_CONTAINER_CONTROL_TYPES
    )


def efp_payload_is_child_hosting_container(
    payload: dict[str, Any] | None,
) -> bool:
    """True when EFP names a child-hosting container host (list/pane/…).

    Raw container types must not open the hub before point-child drill.
    Empty-background clicks keep the leaf after a failed promote and stamp
    ``efp_host`` so analysis/replay can reopen without center-snapping.
    """
    if not isinstance(payload, dict):
        return False
    control_type = str(payload.get("control_type") or "").strip()
    if not is_child_hosting_container_control_type(control_type):
        return False
    label = resolve_usable_uia_probe_label(
        name=str(payload.get("name") or "").strip(),
        value=str(payload.get("value") or "").strip(),
    )
    if (
        not label
        or not is_usable_uia_landmark_label(label)
        or is_weak_efp_hub_label(label)
        or is_uia_desktop_root_name(label)
    ):
        return False
    return efp_payload_screen_bbox_xywh(payload) is not None


def efp_payload_is_explorer_items_view_list(
    payload: dict[str, Any] | None,
) -> bool:
    """Backward-compatible alias for Explorer Items View ``list`` hosts."""
    if not isinstance(payload, dict):
        return False
    if str(payload.get("control_type") or "").strip() != "list":
        return False
    return efp_payload_is_child_hosting_container(payload)


def efp_payload_is_usable_labeled_leaf(payload: dict[str, Any] | None) -> bool:
    """True when idle/press EFP alone is a usable labeled UIA leaf.

    Covers Excel ``data_item`` cells, concrete chrome (button/tab/tree/…), and
    untyped Name|Value leaves (some UltraTree peers omit ControlType) that
    analysis injects as ``uia_efp`` peers. Rejects weak hubs, shell Desktop
    root names (``桌面`` / ``Desktop`` — forces point-child drill onto icon
    list_items), Explorer Items View ``list`` hosts (same drill force), and
    WinForms ``Position`` thumbs (those open the UIA hub as scrollbars via
    :func:`efp_payload_opens_uia_hub`).
    """
    if not isinstance(payload, dict):
        return False
    control_type = str(payload.get("control_type") or "").strip()
    name = str(payload.get("name") or "").strip()
    if is_winforms_scrollbar_thumb_efp_name(name):
        return False
    label = resolve_usable_uia_probe_label(
        name=name,
        value=str(payload.get("value") or "").strip(),
    )
    if (
        not label
        or not is_usable_efp_leaf_label(label)
        or is_weak_efp_hub_label(label)
        or is_uia_desktop_root_name(label)
    ):
        return False
    if control_type and control_type not in _EFP_USABLE_LABELED_LEAF_CONTROL_TYPES:
        return False
    # Empty control_type: still usable when Name|Value + bbox clear the gates
    # (matches analysis peer injection for untyped WinForms tree leaves).
    return efp_payload_screen_bbox_xywh(payload) is not None


# Same-bbox wrapper Pane/Edit: each edge may drift by this many screen pixels.
_EFP_SAME_BBOX_WRAPPER_EDGE_PX = 1


def efp_bboxes_near_equal(
    left: tuple[int, int, int, int] | list[int] | None,
    right: tuple[int, int, int, int] | list[int] | None,
    *,
    edge_px: int = _EFP_SAME_BBOX_WRAPPER_EDGE_PX,
) -> bool:
    """True when two screen xywh boxes match within ``edge_px`` on every edge."""
    a = efp_payload_screen_bbox_xywh({"bbox": left} if left is not None else None)
    b = efp_payload_screen_bbox_xywh({"bbox": right} if right is not None else None)
    if a is None or b is None:
        return False
    tol = max(0, int(edge_px))
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (
        abs(ax - bx) <= tol
        and abs(ay - by) <= tol
        and abs((ax + aw) - (bx + bw)) <= tol
        and abs((ay + ah) - (by + bh)) <= tol
    )


# Field-host wrappers WinForms hover often lands on as an unlabeled child.
_EFP_SAME_BBOX_WRAPPER_PARENT_TYPES = frozenset(
    {
        "",
        "pane",
        "input",
        "combo_box",
        "custom",
        "edit",
    }
)


def _efp_wrapper_field_control_type(parent: dict[str, Any] | None) -> str:
    """``input`` / ``combo_box`` when ``parent`` is a named field wrapper."""
    if not isinstance(parent, dict):
        return ""
    parent_type = str(parent.get("control_type") or "").strip().casefold()
    if parent_type not in _EFP_SAME_BBOX_WRAPPER_PARENT_TYPES:
        return ""
    name = str(parent.get("name") or "")
    if parent_type == "combo_box" or "|ComboBox|" in name:
        return "combo_box"
    if parent_type == "input" or "|Textbox|" in name:
        return "input"
    return ""


def _efp_same_bbox_wrapper_promote_type(parent: dict[str, Any]) -> str:
    """``control_type`` to stamp when promoting a same-bbox named wrapper.

    Field hosts keep their ``input`` / ``combo_box`` token (WinForms
    ``|Textbox|`` / ``|ComboBox|`` names). Otherwise an immediate parent that
    itself qualifies as a usable labeled leaf lends its own token — e.g. a
    Chrome ``hyperlink`` menu row (``設定`` / ``endpoint``) wrapping an
    unlabeled ``group`` leaf at the identical bbox. Returns ``""`` when the
    parent cannot promote the leaf.
    """
    field_type = _efp_wrapper_field_control_type(parent)
    if field_type:
        return field_type
    if efp_payload_is_usable_labeled_leaf(parent):
        return str(parent.get("control_type") or "").strip()
    return ""


def promote_efp_same_bbox_named_wrapper(payload: dict[str, Any] | None) -> bool:
    """Copy a same-bbox named wrapper onto an unlabeled leaf.

    WinForms field hosts often expose the accessibility Name on an immediate
    parent Pane whose bbox matches the hover ``tree_item``. When the leaf
    cannot open the UIA hub, rewrite ``name`` / ``control_type`` so the
    recording LED and analysis treat the field as a named input/combo.
    The same promotion applies when the immediate parent is itself a usable
    labeled leaf (``hyperlink`` / ``button`` / ``menu_item`` / …) wrapping an
    unlabeled ``group`` leaf at the identical bbox — the leaf then lends the
    parent's Name and control type (Chrome menu rows).
    Mutates ``payload`` in place. Returns True when promotion ran.

    Leaves that already open the hub are unchanged. Only the immediate parent
    is considered; larger hosts such as ``EditPanel`` stay closed.
    """
    if not isinstance(payload, dict):
        return False
    if efp_payload_opens_uia_hub(payload):
        return False
    leaf_box = efp_payload_screen_bbox_xywh(payload)
    if leaf_box is None:
        return False
    parents = payload.get("parents")
    if not isinstance(parents, list) or not parents:
        return False
    parent = parents[0] if isinstance(parents[0], dict) else None
    if parent is None:
        return False
    parent_box = _normalize_parent_bbox_xywh(parent.get("bbox"))
    if parent_box is None or not efp_bboxes_near_equal(leaf_box, parent_box):
        return False
    parent_name = canonicalize_uia_shell_status_label(
        str(parent.get("name") or "").strip()
    )
    label = resolve_usable_uia_probe_label(name=parent_name, value="")
    if (
        not label
        or not is_usable_uia_landmark_label(label)
        or is_weak_efp_hub_label(label)
        or is_uia_desktop_root_name(label)
    ):
        return False
    promote_type = _efp_same_bbox_wrapper_promote_type(parent)
    if not promote_type:
        return False
    host = _efp_host_snapshot_from_leaf_payload(payload)
    payload["name"] = parent_name
    payload["value"] = str(payload.get("value") or "").strip()
    payload["control_type"] = promote_type
    if host and not (
        isinstance(payload.get("efp_host"), dict) and payload.get("efp_host")
    ):
        payload["efp_host"] = host
    return True


def rewrite_efp_payload_same_bbox_named_wrapper(
    payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return ``payload`` or a promoted copy when a same-bbox wrapper applies."""
    if not isinstance(payload, dict):
        return payload
    rewritten = dict(payload)
    if promote_efp_same_bbox_named_wrapper(rewritten):
        return rewritten
    return payload


def apply_recorded_efp_same_bbox_wrapper(event: Any) -> None:
    """Rewrite in-memory press EFP so analysis/compile see the wrapper hub."""
    payload = getattr(event, "element_from_point", None)
    rewritten = rewrite_efp_payload_same_bbox_named_wrapper(
        payload if isinstance(payload, dict) else None
    )
    if rewritten is not payload and isinstance(rewritten, dict):
        event.element_from_point = rewritten


def efp_payload_opens_uia_hub(payload: dict[str, Any] | None) -> bool:
    """True when idle/press EFP alone can open a UIA analysis hub (no FindAll).

    Shared by the recording LED green gate and analysis
    ``_press_efp_opens_uia_hub``: usable labeled leaf / ``data_item``, or a
    structural scrollbar part (leaf ``thumb``/``scrollbar`` or ScrollBar
    parent) with a screen bbox. Legacy WinForms Name ``Position`` without
    typed leaf/parents still opens when bbox is present.

    Child-hosting containers (``list``/``pane``/…) alone stay closed (forces
    child drill). After a failed promote, recording stamps ``efp_host`` so
    empty-background clicks can open the hub without center-snapping.
    """
    if efp_payload_is_usable_labeled_leaf(payload):
        return True
    if not isinstance(payload, dict):
        return False
    if efp_payload_screen_bbox_xywh(payload) is None:
        return False
    if efp_payload_is_scrollbar_part(payload):
        return True
    # Legacy WinForms: Name=Position, often no control_type / parents.
    if is_winforms_scrollbar_thumb_efp_name(
        str(payload.get("name") or "").strip()
    ):
        return True
    # Empty-background container: drill already ran (``efp_host`` present).
    # Exclude ``group``: Syncfusion/grid hosts (``Scrolling Region``, ``Data
    # Area``) often miss the real button under the point; reopening them as the
    # UIA hub steals the click from YOLO chrome (checkbox) / OCR text.
    # ``list`` / ``pane`` / ``document`` / ``tree`` still reopen (Explorer
    # Items View and document canvas clicks; ``document`` subtarget misses
    # fall back to YOLO/OCR during replay instead of clicking document center).
    if str(payload.get("control_type") or "").strip().lower() == "group":
        return False
    return (
        isinstance(payload.get("efp_host"), dict)
        and bool(payload.get("efp_host"))
        and efp_payload_is_child_hosting_container(payload)
    )


# WinUI / Explorer popup ancestry markers (success EFP parents under 快顯主機).
_FLYOUT_EFP_PARENT_NAMES = frozenset(
    {
        "快顯",
        "快顯主機",
    }
)
_FLYOUT_EFP_PARENT_AUTOMATION_IDS = frozenset({"OverflowPopup"})
# Screen-EFP punch-through under a flyout cursor (fail event_006 shape).
_BEHIND_FLYOUT_SHELL_PARENT_NAMES = frozenset(
    {
        "Shell 資料夾檢視",
        "Shell Folder View",
    }
)
_BEHIND_FLYOUT_SHELL_PARENT_AUTOMATION_IDS = frozenset({"listview"})
# Brief wait before a second HWND-scoped walk when the popup tree is empty.
_FLYOUT_EFP_RETRY_DELAY_S = 0.05


def flyout_hwnd_at_point(x: int, y: int) -> int | None:
    """Return the flyout HWND under ``(x, y)``, or ``None``.

    Uses :func:`resolve_click_window` (``WindowFromPoint`` + flyout class/title
    gates). Cheap; called on every shared idle/press EFP probe.
    """
    if os.name != "nt":
        return None
    try:
        from src.recorder.window_snapshot import resolve_click_window

        info = resolve_click_window(int(x), int(y))
    except Exception:
        return None
    if info is None or not bool(getattr(info, "is_flyout", False)):
        return None
    hwnd = int(getattr(info, "hwnd", 0) or 0)
    return hwnd if hwnd > 0 else None


def efp_payload_belongs_to_flyout(payload: dict[str, Any] | None) -> bool:
    """True when EFP parents/name look like a shell / WinUI popup tree."""
    if not isinstance(payload, dict):
        return False
    leaf_name = str(payload.get("name") or "").strip()
    if leaf_name in _FLYOUT_EFP_PARENT_NAMES:
        return True
    for raw in payload.get("parents") or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        automation_id = str(raw.get("automation_id") or "").strip()
        if name in _FLYOUT_EFP_PARENT_NAMES:
            return True
        if automation_id in _FLYOUT_EFP_PARENT_AUTOMATION_IDS:
            return True
    return False


def efp_payload_is_behind_flyout_fallthrough(
    payload: dict[str, Any] | None,
    flyout_hwnd: int | None,
) -> bool:
    """True when screen EFP punched through a flyout onto content behind it.

    Cursor is over a flyout HWND, but the leaf belongs to Explorer Items View /
    Shell folder view (or another child-hosting container kept via
    ``efp_host``), not the popup tree (``快顯`` / ``OverflowPopup``).
    """
    if not flyout_hwnd or int(flyout_hwnd) <= 0:
        return False
    if not isinstance(payload, dict):
        return False
    if efp_payload_belongs_to_flyout(payload):
        return False
    if efp_payload_is_explorer_items_view_list(payload):
        return True
    for raw in payload.get("parents") or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        automation_id = str(raw.get("automation_id") or "").strip()
        if name in _BEHIND_FLYOUT_SHELL_PARENT_NAMES:
            return True
        if automation_id in _BEHIND_FLYOUT_SHELL_PARENT_AUTOMATION_IDS:
            return True
    # Empty-container reopen after failed drill behind the popup.
    return (
        isinstance(payload.get("efp_host"), dict)
        and bool(payload.get("efp_host"))
        and efp_payload_is_child_hosting_container(payload)
    )


def _strip_behind_flyout_fallthrough_hub(payload: dict[str, Any]) -> None:
    """Clear hub-opening sidecars so punch-through leaves stay non-openable."""
    payload.pop("efp_host", None)
    payload.pop("children", None)


def _efp_payload_bbox_area(payload: dict[str, Any] | None) -> int | None:
    """Area of EFP ``bbox`` xywh, or ``None`` when missing/invalid."""
    box = efp_payload_screen_bbox_xywh(payload)
    if box is None:
        return None
    return int(box[2]) * int(box[3])


def select_efp_point_child_promotee(
    candidates: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Pick the smallest-area usable labeled leaf among point-child hits.

    Weak hub names (``CoreInput``, …) never win: they fail
    :func:`efp_payload_is_usable_labeled_leaf`. Empty / non-dict entries are
    skipped. Returns a shallow copy of the winning dict, or ``None``.
    """
    best: dict[str, Any] | None = None
    best_area: int | None = None
    for raw in candidates or []:
        if not isinstance(raw, dict):
            continue
        if not efp_payload_is_usable_labeled_leaf(raw):
            continue
        area = _efp_payload_bbox_area(raw)
        if area is None:
            continue
        if best is None or int(area) < int(best_area or 0):
            best = raw
            best_area = int(area)
    return dict(best) if best is not None else None


def _efp_host_snapshot_from_leaf_payload(
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compact original-leaf sidecar for a weak-EFP child drill."""
    if not isinstance(payload, dict):
        return {}
    host: dict[str, Any] = {}
    name = str(payload.get("name") or "").strip()
    value = str(payload.get("value") or "").strip()
    if name or value:
        host["name"] = name
        host["value"] = value
    control_type = str(payload.get("control_type") or "").strip()
    if control_type:
        host["control_type"] = control_type
    bbox = efp_payload_screen_bbox_xywh(payload)
    if bbox is not None:
        host["bbox"] = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]
    return host


def efp_payload_is_usable_data_item(payload: dict[str, Any] | None) -> bool:
    """True when idle/press EFP alone is a usable grid-cell labeled leaf.

    DataItem is excluded from FindAll (Excel cell blow-up); a usable
    ``control_type=data_item`` leaf with bbox is enough for readiness / path.
    Rejects weak hubs and WinForms ``Position`` thumbs.
    """
    if not isinstance(payload, dict):
        return False
    if str(payload.get("control_type") or "").strip() != "data_item":
        return False
    return efp_payload_is_usable_labeled_leaf(payload)
