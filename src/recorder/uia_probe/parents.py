"""Parent chains and signatures: build, normalize, format, and compare."""

from __future__ import annotations

import ctypes
import re
from typing import Any

from src.recorder.focus_point import (
    _com_release,
)
from src.recorder.uia_probe._constants import (
    _UIA_WINDOW_CONTROL_TYPE_ID,
    _EFP_PARENTS_MAX_CLIMB,
    _EFP_PARENTS_BBOX_MAX,
    _SCROLLBAR_PARENT_AUTOMATION_IDS,
)
from src.recorder.uia_probe.labels import (
    canonicalize_uia_shell_status_label,
    control_type_token_from_id,
)
from src.recorder.uia_probe.element_props import (
    _element_bounding_xyxy,
    _element_control_type,
    _element_automation_id,
    _element_current_name,
)
from src.recorder.uia_probe.com_core import (
    _control_view_parent,
)


def _efp_parent_signature_is_scrollbar(signature: Any) -> bool:
    """True when a parent fingerprint is a ScrollBar host (type or AutomationId)."""
    if not isinstance(signature, dict):
        return False
    control_type = str(signature.get("control_type") or "").strip().casefold()
    if control_type == "scrollbar":
        return True
    auto = str(signature.get("automation_id") or "").strip()
    return auto in _SCROLLBAR_PARENT_AUTOMATION_IDS


def _efp_parent_signature_is_combo_box(signature: Any) -> bool:
    """True when a parent fingerprint is a ComboBox host."""
    if not isinstance(signature, dict):
        return False
    return str(signature.get("control_type") or "").strip().casefold() == "combo_box"


def _element_signature(
    element: ctypes.c_void_p,
    *,
    include_scrollbar_bbox: bool = False,
    include_bbox: bool = False,
) -> dict[str, Any]:
    """Lightweight ControlView fingerprint (omit empty keys).

    Shape: ``{control_type?, name?, automation_id?, bbox?}``. ``bbox`` is
    attached for ScrollBar hosts when ``include_scrollbar_bbox`` is True so
    thumb EFP peers can reuse the parent track rectangle for percent geometry,
    and for any host when ``include_bbox`` is True (landmark parent ranking).
    A node with no other fingerprint key never gets a lone ``bbox``.
    """
    out: dict[str, Any] = {}
    control_type = control_type_token_from_id(_element_control_type(element))
    if control_type:
        out["control_type"] = control_type
    name = canonicalize_uia_shell_status_label(
        str(_element_current_name(element) or "").strip()
    )
    if name:
        out["name"] = name
    automation_id = str(_element_automation_id(element) or "").strip()
    if automation_id:
        out["automation_id"] = automation_id
    if out and (
        include_bbox
        or (include_scrollbar_bbox and _efp_parent_signature_is_scrollbar(out))
    ):
        bounds = _element_bounding_xyxy(element)
        if bounds is not None:
            left, top, right, bottom = bounds
            width = int(right) - int(left)
            height = int(bottom) - int(top)
            if width > 0 and height > 0:
                out["bbox"] = [int(left), int(top), width, height]
    return out


def _element_parents_chain(
    automation: ctypes.c_void_p,
    element: ctypes.c_void_p,
    *,
    max_depth: int = _EFP_PARENTS_MAX_CLIMB,
) -> list[dict[str, Any]]:
    """Climb ControlView parents: immediate parent first → root last.

    ScrollBar parents carry screen ``bbox`` xywh for track-percent peers. The
    first ``_EFP_PARENTS_BBOX_MAX`` ancestors (up to the top-level Window) also
    carry ``bbox`` so landmark ranking can use the containing parent.
    """
    chain: list[dict[str, Any]] = []
    current = element
    owned = False
    seen: set[int] = set()
    bbox_budget = max(0, int(_EFP_PARENTS_BBOX_MAX))
    try:
        for _ in range(max(1, int(max_depth))):
            parent = _control_view_parent(automation, current)
            if owned:
                _com_release(current)
                owned = False
            if parent is None:
                break
            addr = int(getattr(parent, "value", 0) or 0)
            if addr and addr in seen:
                _com_release(parent)
                break
            if addr:
                seen.add(addr)
            sig = _element_signature(
                parent,
                include_scrollbar_bbox=True,
                include_bbox=bbox_budget > 0,
            )
            if bbox_budget > 0:
                bbox_budget -= 1
                if _element_control_type(parent) == _UIA_WINDOW_CONTROL_TYPE_ID:
                    bbox_budget = 0
            if sig:
                chain.append(sig)
            current = parent
            owned = True
    finally:
        if owned:
            _com_release(current)
    return chain


def _normalize_parent_bbox_xywh(raw: Any) -> list[int] | None:
    """Return a positive xywh ``bbox`` list, or ``None``."""
    if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
        return None
    try:
        x, y, w, h = (int(v) for v in raw[:4])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return [x, y, w, h]


def _normalize_parent_signature(
    raw: Any,
    *,
    keep_bbox: bool = True,
) -> dict[str, Any]:
    """Copy a parent signature dict, dropping empty keys.

    Preserves ``bbox`` xywh when present (ScrollBar track-percent geometry and
    landmark parent ranking). A lone ``bbox`` never makes a node non-empty.
    Pass ``keep_bbox=False`` to drop it from non-ScrollBar parents (compiled
    tool calls must not embed volatile screen coordinates).
    """
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ("control_type", "name", "automation_id"):
        text = str(raw.get(key) or "").strip()
        if text:
            out[key] = text
    bbox = _normalize_parent_bbox_xywh(raw.get("bbox"))
    if (
        bbox is not None
        and out
        and (keep_bbox or _efp_parent_signature_is_scrollbar(out))
    ):
        out["bbox"] = bbox
    return out


def _normalize_parents_chain(
    raw: Any,
    *,
    keep_bbox: bool = True,
) -> list[dict[str, Any]]:
    """Normalize a parents list; drop empty nodes."""
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        sig = _normalize_parent_signature(item, keep_bbox=keep_bbox)
        if sig:
            out.append(sig)
    return out


def efp_scrollbar_parent_bbox_xywh(
    payload: dict[str, Any] | None,
) -> tuple[int, int, int, int] | None:
    """Return the first ScrollBar parent screen ``bbox`` xywh from EFP parents."""
    if not isinstance(payload, dict):
        return None
    for item in _normalize_parents_chain(payload.get("parents")):
        if not _efp_parent_signature_is_scrollbar(item):
            continue
        bbox = _normalize_parent_bbox_xywh(item.get("bbox"))
        if bbox is not None:
            return bbox[0], bbox[1], bbox[2], bbox[3]
    return None


def format_parent_signature_compact(raw: Any) -> str:
    """Short LED/HTML parent token: name, else AutomationId, else control_type."""
    sig = _normalize_parent_signature(raw)
    if not sig:
        return ""
    for key in ("name", "automation_id", "control_type"):
        text = str(sig.get(key) or "").strip()
        if text:
            return text
    return ""


def format_parents_chain_compact(raw: Any) -> str:
    """LED token from the first usable ancestor, else the first node."""
    chain = _normalize_parents_chain(raw)
    if not chain:
        return ""
    for sig in chain:
        if parent_signature_usable(sig):
            return format_parent_signature_compact(sig)
    return format_parent_signature_compact(chain[0])


# Shell Desktop / root pane names (``桌面 1``, ``Desktop 2``, …). Trailing
# recorded-only hops of this form may be missing from live ControlView climbs.
# Also used to reject Desktop-list EFP leaves so point-child drill can promote
# under-cursor icon list_items (same idea as Explorer「項目檢視」list hosts).
_UIA_DESKTOP_ROOT_PARENT_NAME_RE = re.compile(
    r"^(?:桌面|desktop)(?:\s+\d+)?$",
    re.IGNORECASE,
)


def parent_signature_usable(signature: Any) -> bool:
    """True when a recorded parent fingerprint can gate replay.

    Gate uses ``control_type`` + ``name`` only. ``automation_id`` is kept on
    recorded signatures for LED/debug but is not a gate key — Explorer and
    similar hosts often use unstable positional AutomationIds.

    Weak chrome (empty, or generic pane/group/custom with no name) does not
    unlock the gate or EFP recovery.
    """
    sig = _normalize_parent_signature(signature)
    if not sig:
        return False
    control_type = str(sig.get("control_type") or "").strip().lower()
    name = str(sig.get("name") or "").strip()
    if name:
        return True
    # Type-only: reject generic containers that cannot disambiguate leaves.
    if control_type in ("pane", "group", "custom", "window", "document"):
        return False
    return bool(control_type)


def is_uia_desktop_root_name(text: str | None) -> bool:
    """True when ``text`` is the UIA Desktop / shell root label.

    Matches canonicalized ``桌面`` / ``Desktop`` with an optional monitor
    index (``桌面 1``, ``Desktop 2``). Used for parent-chain soft-agree and
    to keep Desktop-list EFP leaves from opening the hub without a child drill.
    """
    name = canonicalize_uia_shell_status_label(text)
    if not name:
        return False
    return bool(_UIA_DESKTOP_ROOT_PARENT_NAME_RE.match(name))


def is_uia_desktop_root_parent(signature: Any) -> bool:
    """True when ``signature`` names the UIA Desktop / shell root pane.

    Matches canonicalized ``桌面`` / ``Desktop`` with an optional monitor
    index (``桌面 1``, ``Desktop 2``). Does not key on ``control_type`` —
    Desktop is often recorded as ``input`` / ``pane``.
    """
    sig = _normalize_parent_signature(signature)
    return is_uia_desktop_root_name(str(sig.get("name") or ""))

def parent_signatures_agree(recorded: Any, live: Any) -> bool:
    """True when live parent soft-agrees with a usable recorded signature.

    Compares ``control_type`` and ``name`` only; ``automation_id`` is ignored.
    """
    if not parent_signature_usable(recorded):
        return True
    rec = _normalize_parent_signature(recorded)
    liv = _normalize_parent_signature(live)
    if not liv:
        return False
    rec_type = str(rec.get("control_type") or "").strip().lower()
    live_type = str(liv.get("control_type") or "").strip().lower()
    if rec_type and live_type and rec_type != live_type:
        return False
    rec_name = canonicalize_uia_shell_status_label(str(rec.get("name") or ""))
    live_name = canonicalize_uia_shell_status_label(str(liv.get("name") or ""))
    if rec_name and live_name and rec_name.casefold() != live_name.casefold():
        return False
    # Recorded had a usable fingerprint; require at least one overlapping field.
    if rec_type and live_type and rec_type == live_type:
        return True
    if rec_name and live_name and rec_name.casefold() == live_name.casefold():
        return True
    return False


_PARENTS_NO_MISMATCH_CONTROL_TYPES: frozenset[str] = frozenset(
    {
        "tree_item",
        "list_item",
        "data_item",
        "tab_item",
        "menu_item",
        # Sibling combos share the same form panes. A name mismatch here is a
        # different field (保管人 vs 放置部門), not a localized wrapper.
        "combo_box",
    }
)

# Generic WinForms/UltraGrid row wrapper names (e.g. ``清單 row 1`` vs
# ``清單 row 5``). UltraGrid can attach ``Column Headers`` under whichever row
# is currently active/visible, so the row index shifts across scroll/refresh.
_UIA_GENERIC_LIST_ROW_NAME_RE = re.compile(
    r"^清單\s*row\s*\d+$",
    re.IGNORECASE,
)

# Separator between document/tab title and application name in top-level
# Windows window titles (e.g. ``*123456789下午 0150 20261223 - 記事本``).
_UIA_WINDOW_TITLE_APP_SEP_RE = re.compile(r"\s+[-–—]\s+")


def _window_title_app_suffix(name: str) -> str:
    """Return the trailing app name from ``'<doc> - <App>'`` window titles."""
    parts = _UIA_WINDOW_TITLE_APP_SEP_RE.split(name.strip())
    if len(parts) < 2:
        return ""
    return parts[-1].strip()


def _is_top_level_window_app_suffix_match(
    rec: dict[str, Any],
    liv: dict[str, Any],
    *,
    rec_chain: list[dict[str, Any]],
    rec_i: int,
    liv_chain: list[dict[str, Any]],
    live_i: int,
) -> bool:
    """True when both nodes are top-level windows sharing the same app suffix.

    Handles dynamic document titles (e.g. Notepad F5 timestamps
    ``*123456789下午 0150 20261223 - 記事本`` vs
    ``*123456789下午 0154 20261223 - 記事本``) without relaxing non-window
    ancestors or cross-app mismatches.
    """
    rec_type = str(rec.get("control_type") or "").strip().lower()
    live_type = str(liv.get("control_type") or "").strip().lower()
    if rec_type not in ("", "window") or live_type not in ("", "window"):
        return False
    if rec_type and live_type and rec_type != live_type:
        return False
    rec_next_desktop = (
        rec_i + 1 < len(rec_chain)
        and is_uia_desktop_root_parent(rec_chain[rec_i + 1])
    )
    live_next_desktop = (
        live_i + 1 < len(liv_chain)
        and is_uia_desktop_root_parent(liv_chain[live_i + 1])
    )
    if not (
        rec_next_desktop
        or live_next_desktop
        or rec_type == "window"
        or live_type == "window"
    ):
        return False
    rec_name = canonicalize_uia_shell_status_label(str(rec.get("name") or ""))
    live_name = canonicalize_uia_shell_status_label(str(liv.get("name") or ""))
    if not rec_name or not live_name:
        return False
    rec_app = _window_title_app_suffix(rec_name)
    live_app = _window_title_app_suffix(live_name)
    return bool(rec_app and live_app and rec_app.casefold() == live_app.casefold())


def _is_generic_list_row_mismatch(
    rec: dict[str, Any], liv: dict[str, Any]
) -> bool:
    """True when both nodes are generic ``清單 row N`` row wrappers."""
    rec_type = str(rec.get("control_type") or "").strip().lower()
    live_type = str(liv.get("control_type") or "").strip().lower()
    if not rec_type or rec_type != live_type:
        return False
    if rec_type not in ("tree_item", "list_item"):
        return False
    rec_name = canonicalize_uia_shell_status_label(str(rec.get("name") or ""))
    live_name = canonicalize_uia_shell_status_label(str(liv.get("name") or ""))
    if not rec_name or not live_name:
        return False
    return bool(
        _UIA_GENERIC_LIST_ROW_NAME_RE.match(rec_name)
        and _UIA_GENERIC_LIST_ROW_NAME_RE.match(live_name)
    )


def _is_strong_deeper_anchor_pair(
    rec: dict[str, Any], liv: dict[str, Any]
) -> bool:
    """True when ``rec`` and ``liv`` form a strong non-Desktop ancestor anchor."""
    if is_uia_desktop_root_parent(rec) or is_uia_desktop_root_parent(liv):
        return False
    rec_type = str(rec.get("control_type") or "").strip().lower()
    live_type = str(liv.get("control_type") or "").strip().lower()
    rec_aid = str(rec.get("automation_id") or "").strip()
    live_aid = str(liv.get("automation_id") or "").strip()
    if (
        rec_type
        and live_type
        and rec_type == live_type
        and rec_aid
        and live_aid
        and rec_aid.casefold() == live_aid.casefold()
    ):
        return True
    if parent_signature_usable(rec) and parent_signatures_agree(rec, liv):
        rec_name = canonicalize_uia_shell_status_label(
            str(rec.get("name") or "")
        )
        live_name = canonicalize_uia_shell_status_label(
            str(liv.get("name") or "")
        )
        if rec_name and live_name:
            return True
    return False


def _can_tolerate_parent_mismatch(
    rec: dict[str, Any], liv: dict[str, Any]
) -> bool:
    """True when a single volatile wrapper node may be tolerated on type match."""
    rec_type = str(rec.get("control_type") or "").strip().lower()
    live_type = str(liv.get("control_type") or "").strip().lower()
    if not rec_type or rec_type != live_type:
        return False
    if rec_type in _PARENTS_NO_MISMATCH_CONTROL_TYPES:
        return False
    return True


def parents_chains_agree(recorded: Any, live: Any) -> bool:
    """True when the live ancestor chain is a prefix of the recorded chain.

    Walks recorded and live in lockstep (immediate parent first). Unusable
    chrome nodes in the recorded chain are skipped without consuming a live
    node when the live peer is also unusable; otherwise live advances with
    recorded. Empty recorded chain never vetoes. A live node that is present
    and does not soft-agree still rejects; the walk does not skip ahead to a
    later recorded ancestor.

    At most one usable ancestor mismatch is tolerated when both nodes share the
    same non-empty non-item ``control_type`` (e.g. a localized/dynamic-id
    ``hyperlink`` wrapper) AND the remaining lockstep tail agrees with zero
    further mismatches and contains at least one strong deeper anchor (e.g. a
    named non-Desktop ancestor or a matching ``control_type`` + ``automation_id``
    node).

    When a non-empty live chain runs out after agreeing in order, the missing
    recorded tail is not a veto. ControlView climbs often stop early and omit
    later groups or the top-level window. An empty live chain is a failed
    climb (``parents_chain_at_point`` returns ``[]``): remaining usable
    recorded ancestors still agree only when each is a Desktop/shell root
    (``桌面 1``, ``Desktop``, …).
    """
    rec_chain = _normalize_parents_chain(recorded)
    liv_chain = _normalize_parents_chain(live)
    if not rec_chain:
        return True
    live_i = 0
    agreed_usable_before_mismatch = False
    tolerated_mismatch = False
    tolerated_generic_row = False
    strong_anchor_after_mismatch = False
    for rec_i, rec in enumerate(rec_chain):
        if not parent_signature_usable(rec):
            # Skip weak recorded chrome; also skip a matching weak live peer.
            if live_i < len(liv_chain) and not parent_signature_usable(
                liv_chain[live_i]
            ):
                if tolerated_generic_row:
                    rec_aid = str(rec.get("automation_id") or "").strip()
                    live_aid = str(
                        liv_chain[live_i].get("automation_id") or ""
                    ).strip()
                    if (
                        rec_aid
                        and live_aid
                        and rec_aid.casefold() != live_aid.casefold()
                    ):
                        return False
                if tolerated_mismatch and _is_strong_deeper_anchor_pair(
                    rec, liv_chain[live_i]
                ):
                    strong_anchor_after_mismatch = True
                live_i += 1
            continue
        # Skip extra live generic wrappers (unnamed pane/group/...) that the
        # recorded climb omitted: they cannot agree/disagree with a usable
        # recorded node on type, and consuming one would shift every later
        # peer out of lockstep (e.g. expanded YouTube guide inserts
        # header-entry/header/guide groups before the document node).
        skip_from = live_i
        while live_i < len(liv_chain) and not parent_signature_usable(
            liv_chain[live_i]
        ) and not parent_signatures_agree(rec, liv_chain[live_i]):
            live_i += 1
        if live_i >= len(liv_chain):
            # A live chain of only generic wrappers never reached any usable
            # recorded ancestor (e.g. Chrome window 關閉 vs a tab_item 關閉).
            if (
                live_i > skip_from
                and not agreed_usable_before_mismatch
                and not tolerated_mismatch
            ):
                return False
            # Non-empty live prefix: every returned node already agreed.
            if liv_chain:
                if tolerated_mismatch and not tolerated_generic_row:
                    return strong_anchor_after_mismatch
                return True
            # Empty climb: accept only a Desktop/shell-root tail.
            for rest in rec_chain[rec_i:]:
                if not parent_signature_usable(rest):
                    continue
                if not is_uia_desktop_root_parent(rest):
                    return False
            return True
        liv = liv_chain[live_i]
        if not parent_signatures_agree(rec, liv):
            if _is_top_level_window_app_suffix_match(
                rec,
                liv,
                rec_chain=rec_chain,
                rec_i=rec_i,
                liv_chain=liv_chain,
                live_i=live_i,
            ):
                if not tolerated_mismatch:
                    agreed_usable_before_mismatch = True
                live_i += 1
                continue
            if tolerated_mismatch:
                return False
            if (
                agreed_usable_before_mismatch
                and _is_generic_list_row_mismatch(rec, liv)
            ):
                tolerated_mismatch = True
                tolerated_generic_row = True
                live_i += 1
                continue
            if not _can_tolerate_parent_mismatch(rec, liv):
                return False
            tolerated_mismatch = True
            live_i += 1
            continue
        if not tolerated_mismatch:
            agreed_usable_before_mismatch = True
        if tolerated_mismatch and _is_strong_deeper_anchor_pair(rec, liv):
            strong_anchor_after_mismatch = True
        live_i += 1
    if tolerated_mismatch and not tolerated_generic_row:
        return strong_anchor_after_mismatch
    return True
