"""UIA rect checks, control-type tokens, and landmark label helpers."""

from __future__ import annotations

import re

from cua_mcp.icon_map import text_is_pua_only
from src.recorder.uia_probe._constants import (
    DEFAULT_UIA_OVERSIZE_AREA_FRAC,
    DEFAULT_UIA_INPUT_CONTAINER_AREA_FRAC,
    DEFAULT_UIA_INPUT_CONTAINER_WIDTH_FRAC,
    DEFAULT_UIA_INPUT_CONTAINER_HEIGHT_FRAC,
    _UIA_BUTTON_CONTROL_TYPE_ID,
    _UIA_CUSTOM_CONTROL_TYPE_ID,
    _UIA_CHECKBOX_CONTROL_TYPE_ID,
    _UIA_COMBOBOX_CONTROL_TYPE_ID,
    _UIA_EDIT_CONTROL_TYPE_ID,
    _UIA_HYPERLINK_CONTROL_TYPE_ID,
    _UIA_LISTITEM_CONTROL_TYPE_ID,
    _UIA_LIST_CONTROL_TYPE_ID,
    _UIA_MENUITEM_CONTROL_TYPE_ID,
    _UIA_RADIOBUTTON_CONTROL_TYPE_ID,
    _UIA_TABITEM_CONTROL_TYPE_ID,
    _UIA_TEXT_CONTROL_TYPE_ID,
    _UIA_TREE_CONTROL_TYPE_ID,
    _UIA_TREEITEM_CONTROL_TYPE_ID,
    _UIA_GROUP_CONTROL_TYPE_ID,
    _UIA_THUMB_CONTROL_TYPE_ID,
    _UIA_SCROLLBAR_CONTROL_TYPE_ID,
    _UIA_DATAGRID_CONTROL_TYPE_ID,
    _UIA_DATAITEM_CONTROL_TYPE_ID,
    _UIA_DOCUMENT_CONTROL_TYPE_ID,
    _UIA_SPLITBUTTON_CONTROL_TYPE_ID,
    _UIA_PANE_CONTROL_TYPE_ID,
    _UIA_HEADER_CONTROL_TYPE_ID,
    _UIA_HEADERITEM_CONTROL_TYPE_ID,
    RectXywh,
    UIA_CONTROL_TYPE_SUFFIX,
)


def is_oversized_uia_rect(
    rect_xywh: RectXywh,
    window_xywh: RectXywh,
    *,
    max_area_frac: float = DEFAULT_UIA_OVERSIZE_AREA_FRAC,
) -> bool:
    """True when ``rect`` covers nearly the whole window (or has no area)."""
    _x, _y, w, h = (int(v) for v in rect_xywh)
    _wx, _wy, ww, wh = (int(v) for v in window_xywh)
    if w <= 0 or h <= 0:
        return True
    window_area = float(max(0, ww) * max(0, wh))
    if window_area <= 0.0:
        return True
    return (float(w) * float(h)) / window_area >= float(max_area_frac)


def is_uia_input_container_rect(
    rect_xywh: RectXywh,
    window_xywh: RectXywh,
    *,
    max_area_frac: float = DEFAULT_UIA_INPUT_CONTAINER_AREA_FRAC,
    min_width_frac: float = DEFAULT_UIA_INPUT_CONTAINER_WIDTH_FRAC,
    min_height_frac: float = DEFAULT_UIA_INPUT_CONTAINER_HEIGHT_FRAC,
) -> bool:
    """True for tall/huge input hosts that are not single-line fields.

    Wide thin edits (e.g. ``w=1348, h=21``) stay. Full-height scrollbars are
    filtered separately and must not use this helper.
    """
    _x, _y, w, h = (int(v) for v in rect_xywh)
    _wx, _wy, ww, wh = (int(v) for v in window_xywh)
    if w <= 0 or h <= 0 or ww <= 0 or wh <= 0:
        return True
    area_frac = (float(w) * float(h)) / float(ww * wh)
    if area_frac >= float(max_area_frac):
        return True
    return (
        float(w) / float(ww) >= float(min_width_frac)
        and float(h) / float(wh) >= float(min_height_frac)
    )


def compose_uia_input_landmark_label(name: str, automation_id: str) -> str:
    """Combine FindAll Name + AutomationId into a replay landmark label.

    When Name already embeds ``|`` segments (e.g. recorded EFP shape
    ``傳真號碼|Textbox|txt_Fax``), keep it as-is if AutomationId is already
    present. Otherwise append AutomationId via ``Name|AutomationId``.
    """
    name_c = canonicalize_uia_shell_status_label(name)
    auto_c = canonicalize_uia_shell_status_label(automation_id)
    if not auto_c:
        return name_c
    if not name_c:
        return auto_c
    if auto_c == name_c or name_c.endswith("|" + auto_c):
        return name_c
    if auto_c in name_c.split("|"):
        return name_c
    return uia_label_combine_name_value(name_c, auto_c)



MAX_USABLE_UIA_LABEL_LEN = 48

# Windows shell status tails on taskbar / Explorer Names (running count, pinned).
# Applied as trailing suffixes only so app titles like ``日月晶耀 - 晶鑰系統`` stay.
_UIA_SHELL_STATUS_SUFFIX_RE = re.compile(
    r"(?:"
    r"\s*-\s*\d+\s*個執行中視窗"
    r"|\s*-\s*\d+\s*running\s+windows?"
    r"|\s*-\s*已釘選"
    r"|\s*-\s*Pinned"
    r"|\s*[\(（]\s*已釘選\s*[\)）]"
    r"|\s*[\(（]\s*Pinned\s*[\)）]"
    r")+$",
    re.IGNORECASE,
)


def canonicalize_uia_shell_status_label(text: str | None) -> str:
    """Drop variable Windows shell status from a UIA Name/Value.

    Taskbar buttons flip between forms such as ``Excel - 已釘選``,
    ``Chrome - 2 個執行中視窗``, and ``Chrome - 1 個執行中視窗 - 已釘選``.
    Explorer pinned items use ``文件 (已釘選)``. Those tails are not stable
    across sessions, so recording and replay both reduce to the app/item name.

    Trailing dashes left after a suffix strip are dropped (``Excel -`` →
    ``Excel``). A Name that is only dashes, such as the combo placeholder
    ``---``, is kept: wiping it would make a labeled list item look empty
    and close the UIA hub / LED green gate.
    """
    visible = str(text or "").strip()
    if not visible:
        return ""
    previous = None
    while previous != visible:
        previous = visible
        visible = _UIA_SHELL_STATUS_SUFFIX_RE.sub("", visible).strip()
        stripped_dashes = visible.rstrip(" \t-–—－").strip()
        # Dash-only placeholders must survive; rstrip would otherwise empty them.
        visible = stripped_dashes if stripped_dashes else visible
    return visible


def uia_shell_status_names_agree(left: str | None, right: str | None) -> bool:
    """True when Names match after dropping disposable shell-status tails.

    ``Outlook - 已釘選`` and ``Outlook - 1 個執行中視窗 - 已釘選`` are the
    same taskbar control. Exact strip-equal still wins. If either side
    canonicalizes to empty, only the original strings can match.
    """
    a = str(left or "").strip()
    b = str(right or "").strip()
    if a == b:
        return True
    if not a or not b:
        return False
    a_canon = canonicalize_uia_shell_status_label(a)
    b_canon = canonicalize_uia_shell_status_label(b)
    if not a_canon or not b_canon:
        return False
    return a_canon == b_canon


def control_type_token_from_id(control_type_id: int | None) -> str:
    """Stable token for a UIA control type, or ``""`` when unmapped.

    Edit maps to ``\"input\"``; ComboBox maps to ``\"combo_box\"`` (still an
    input host via :func:`is_input_host_control_type` / FindAll ids).
    Pane/Document/Tree/Group/List keep distinct tokens so empty-background
    container clicks can avoid leaf-center snap. FindAll still enumerates
    Pane/Document/ComboBox via ``_UIA_INPUT_CONTROL_TYPE_IDS``.
    """
    if control_type_id is None:
        return ""
    return {
        _UIA_BUTTON_CONTROL_TYPE_ID: "button",
        _UIA_CUSTOM_CONTROL_TYPE_ID: "custom",
        _UIA_CHECKBOX_CONTROL_TYPE_ID: "check_box",
        _UIA_HYPERLINK_CONTROL_TYPE_ID: "hyperlink",
        _UIA_LISTITEM_CONTROL_TYPE_ID: "list_item",
        _UIA_LIST_CONTROL_TYPE_ID: "list",
        _UIA_MENUITEM_CONTROL_TYPE_ID: "menu_item",
        _UIA_RADIOBUTTON_CONTROL_TYPE_ID: "radio_button",
        _UIA_TABITEM_CONTROL_TYPE_ID: "tab_item",
        _UIA_TEXT_CONTROL_TYPE_ID: "text",
        _UIA_TREE_CONTROL_TYPE_ID: "tree",
        _UIA_TREEITEM_CONTROL_TYPE_ID: "tree_item",
        _UIA_GROUP_CONTROL_TYPE_ID: "group",
        _UIA_DATAITEM_CONTROL_TYPE_ID: "data_item",
        _UIA_DATAGRID_CONTROL_TYPE_ID: "data_grid",
        _UIA_SPLITBUTTON_CONTROL_TYPE_ID: "split_button",
        _UIA_HEADER_CONTROL_TYPE_ID: "header",
        _UIA_HEADERITEM_CONTROL_TYPE_ID: "header_item",
        _UIA_EDIT_CONTROL_TYPE_ID: "input",
        _UIA_DOCUMENT_CONTROL_TYPE_ID: "document",
        _UIA_COMBOBOX_CONTROL_TYPE_ID: "combo_box",
        _UIA_PANE_CONTROL_TYPE_ID: "pane",
        _UIA_THUMB_CONTROL_TYPE_ID: "thumb",
        _UIA_SCROLLBAR_CONTROL_TYPE_ID: "scrollbar",
    }.get(int(control_type_id), "")


def control_token_for_suffix(suffix: str | None) -> str | None:
    """Replay filter token for a UIA class suffix.

    ``文字`` is not Text-only: older instructions used that word for every
    labeled control. Non-text suffixes map to their token.
    """
    word = str(suffix or "").strip()
    if not word or word == "文字":
        return None
    for token, suffix_word in UIA_CONTROL_TYPE_SUFFIX.items():
        if token != "text" and suffix_word == word:
            return token
    return None


def unpack_uia_labeled(item: object) -> tuple[tuple[int, int, int, int], str, str]:
    """Split a labeled UIA row. A missing control type stays ``""``."""
    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return (0, 0, 0, 0), "", ""
    box = item[0]
    text = str(item[1] or "")
    control_type = str(item[2] or "").strip() if len(item) >= 3 else ""
    if control_type not in UIA_CONTROL_TYPE_SUFFIX:
        control_type = ""
    if isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            rect = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        except (TypeError, ValueError):
            rect = (0, 0, 0, 0)
    else:
        rect = (0, 0, 0, 0)
    return rect, text, control_type


def is_usable_uia_landmark_label(text: str | None) -> bool:
    """True when a UIA string is short enough to name a control.

    URL-like names and ultra-long AutomationIds are omitted from the UIA
    candidate list and do not count toward the sufficiency gate. Shell status
    tails are stripped before the length check so a long `` - N 個執行中視窗``
    suffix does not hide an otherwise usable app name.
    """
    visible = canonicalize_uia_shell_status_label(text)
    if len(visible) < 2:
        return False
    if len(visible) > MAX_USABLE_UIA_LABEL_LEN:
        return False
    lowered = visible.casefold()
    if "://" in visible or lowered.startswith("www."):
        return False
    if visible.count("/") >= 3 and ("." in visible or "%" in visible):
        return False
    return True


# Longer PUA runs are icon strips / decorative text, not one control.
_MAX_ICON_GLYPH_LABEL_LEN = 2


def is_icon_glyph_uia_label(text: str | None) -> bool:
    """True when a UIA Name/Value is only icon-font Private Use Area glyphs.

    Web icon fonts (Font Awesome bell ``\\uf0f3``, …) expose the glyph as the
    accessibility Name. The glyph is a stable replay identity but unreadable,
    so analysis names it from the overlapping YOLO/OCR icon instead.
    """
    visible = str(text or "").strip()
    return 0 < len(visible) <= _MAX_ICON_GLYPH_LABEL_LEN and text_is_pua_only(
        visible
    )


def is_usable_efp_leaf_label(text: str | None) -> bool:
    """Landmark-usable label, or an icon-glyph Name on an ElementFromPoint leaf.

    FindAll snapshots keep :func:`is_usable_uia_landmark_label` only; glyph
    Names open the hub solely through the press/idle EFP leaf.
    """
    return is_usable_uia_landmark_label(text) or is_icon_glyph_uia_label(text)


# Same floor as replay FindAll OCR-similarity picks (Search list-item Names, …).
OCR_UIA_LABEL_SOFT_AGREE_THRESHOLD = 0.25


def ocr_uia_labels_soft_agree(ocr_text: str | None, uia_text: str | None) -> bool:
    """True when OCR and UIA hub labels are the same target (exact or soft match).

    Soft match uses ``_label_similarity`` so short OCR hubs like ``Google Chrome``
    agree with longer FindAll Accessibility Names such as
    ``Google Chrome, 應用程式, 按右鍵以檢視選項``.
    """
    left = str(ocr_text or "").strip()
    right = str(uia_text or "").strip()
    if not left or not right:
        return False
    if left.casefold() == right.casefold():
        return True
    from cua_mcp.select_mouse_target.similarity import _label_similarity

    return float(_label_similarity(left, right)) >= float(
        OCR_UIA_LABEL_SOFT_AGREE_THRESHOLD
    )


# Host / chrome leaves that must not replace a FindAll hub label (EFP channel
# only). Keep in sync with repair promote gates.
_WEAK_EFP_HUB_LABELS = frozenset(
    {
        "coreinput",
        "core window",
        "corewindow",
    }
)


def is_weak_efp_hub_label(text: str | None) -> bool:
    """True when an EFP leaf name is too generic to become the hub instruction.

    FindAll labels (e.g. ``Launch 檔案總管``) stay the hub; weak EFP names like
    ``CoreInput`` remain on the ``name``/``value`` side-car for verify only.
    """
    visible = canonicalize_uia_shell_status_label(text)
    if not visible:
        return True
    lowered = visible.casefold()
    if lowered in _WEAK_EFP_HUB_LABELS:
        return True
    if lowered.startswith("windows.ui."):
        return True
    return False


def uia_label_combine_name_value(name: str, value: str) -> str:
    """Build a landmark label from UIA Name and ValuePattern CurrentValue.

    Both non-empty and different → ``Name|Value``. Equal → one copy. Only one
    present → that side. Canonicalizes shell status tails on each side first.
    When ``Name`` alone is a usable landmark label but combining ``Value``
    makes it unusable (e.g. a Chrome hyperlink whose ``Value`` is a URL or
    exceeds ``MAX_USABLE_UIA_LABEL_LEN``), keep ``Name`` so the control stays
    on the UIA path.
    """
    name_c = canonicalize_uia_shell_status_label(name)
    value_c = canonicalize_uia_shell_status_label(value)
    if name_c and value_c:
        if name_c == value_c:
            return name_c
        combined = f"{name_c}|{value_c}"
        if (
            is_usable_uia_landmark_label(name_c)
            and not is_usable_uia_landmark_label(combined)
        ):
            return name_c
        return combined
    return name_c or value_c


def split_uia_name_value_label(label: str | None) -> tuple[str, str]:
    """Split a combined ``Name|Value`` landmark into Name and Value.

    Inverse of :func:`uia_label_combine_name_value`: the first ``|`` separates
    Name from Value; Value may contain further ``|`` (e.g.
    ``電腦資產|LeftMenu|Asset_PC``). No ``|`` → ``(label, "")``. Each side is
    shell-status-canonicalized after the split (same as combine's inputs).
    """
    visible = str(label or "").strip()
    if not visible:
        return "", ""
    if "|" not in visible:
        return canonicalize_uia_shell_status_label(visible), ""
    name, _sep, value = visible.partition("|")
    return (
        canonicalize_uia_shell_status_label(name),
        canonicalize_uia_shell_status_label(value),
    )


def uia_label_prefer_value(value: str, name: str) -> str:
    """Prefer non-empty stripped Value over Name.

    Prefer :func:`uia_label_combine_name_value` for new landmark labeling so
    FindAll and ElementFromPoint stay in sync.
    """
    stripped_value = str(value or "").strip()
    if stripped_value:
        return canonicalize_uia_shell_status_label(stripped_value)
    return canonicalize_uia_shell_status_label(name)


def resolve_usable_uia_probe_label(
    *,
    preferred: str = "",
    name: str = "",
    value: str = "",
) -> str:
    """Probe label without the landmark usability gate.

    When ``name`` / ``value`` are present, compose via
    :func:`uia_label_combine_name_value`. Otherwise ``preferred`` is used
    (legacy 2-/3-tuple probes). Empty strings still return ``""``.
    """
    if str(name or "").strip() or str(value or "").strip():
        return str(uia_label_combine_name_value(name, value) or "").strip()
    return str(canonicalize_uia_shell_status_label(preferred) or "").strip()


# EFP leaves that open a labeled UIA hub without a covering FindAll walk
# (cells + concrete labeled chrome / tree). Scrollbar thumbs use
# efp_payload_opens_uia_hub separately.
_EFP_USABLE_LABELED_LEAF_CONTROL_TYPES = frozenset(
    {
        "data_item",
        "button",
        "tab_item",
        "list_item",
        "menu_item",
        "hyperlink",
        "split_button",
        "check_box",
        "radio_button",
        "text",
        "tree_item",
        "custom",
        "header",
        "header_item",
        "input",
        "combo_box",
    }
)


def control_type_id_from_token(token: str | None) -> int | None:
    """Inverse of :func:`control_type_token_from_id` for Name FindAll filters.

    ``\"text\"`` returns ``None`` so TreeItem/ListItem hubs recorded as generic
    文字 are not excluded by a Text-only PropertyCondition.
    """
    key = str(token or "").strip().lower()
    if not key or key == "text":
        return None
    return {
        "button": _UIA_BUTTON_CONTROL_TYPE_ID,
        "custom": _UIA_CUSTOM_CONTROL_TYPE_ID,
        "check_box": _UIA_CHECKBOX_CONTROL_TYPE_ID,
        "hyperlink": _UIA_HYPERLINK_CONTROL_TYPE_ID,
        "list_item": _UIA_LISTITEM_CONTROL_TYPE_ID,
        "list": _UIA_LIST_CONTROL_TYPE_ID,
        "menu_item": _UIA_MENUITEM_CONTROL_TYPE_ID,
        "radio_button": _UIA_RADIOBUTTON_CONTROL_TYPE_ID,
        "tab_item": _UIA_TABITEM_CONTROL_TYPE_ID,
        "tree": _UIA_TREE_CONTROL_TYPE_ID,
        "tree_item": _UIA_TREEITEM_CONTROL_TYPE_ID,
        "group": _UIA_GROUP_CONTROL_TYPE_ID,
        "data_item": _UIA_DATAITEM_CONTROL_TYPE_ID,
        "data_grid": _UIA_DATAGRID_CONTROL_TYPE_ID,
        "split_button": _UIA_SPLITBUTTON_CONTROL_TYPE_ID,
        "header": _UIA_HEADER_CONTROL_TYPE_ID,
        "header_item": _UIA_HEADERITEM_CONTROL_TYPE_ID,
        "document": _UIA_DOCUMENT_CONTROL_TYPE_ID,
        "input": _UIA_EDIT_CONTROL_TYPE_ID,
        "pane": _UIA_PANE_CONTROL_TYPE_ID,
        "combo_box": _UIA_COMBOBOX_CONTROL_TYPE_ID,
        "scrollbar": _UIA_SCROLLBAR_CONTROL_TYPE_ID,
        "thumb": _UIA_THUMB_CONTROL_TYPE_ID,
    }.get(key)


# Cap Thumb FindAll hits so a huge tree cannot blow memory during drag start.
_THUMB_FINDALL_MAX_HITS = 64
