"""UIA method/property/control-type ids, pattern ids, and default thresholds."""

from __future__ import annotations

from typing import Callable



# Fraction of window area at/above which a UIA rect is treated as window-sized.
DEFAULT_UIA_OVERSIZE_AREA_FRAC = 0.8
# Input-only: drop tall/huge Pane/Edit containers that are not near full-window
# but still dominate FindAll (scrollbars use the plain oversize filter only).
DEFAULT_UIA_INPUT_CONTAINER_AREA_FRAC = 0.4
DEFAULT_UIA_INPUT_CONTAINER_WIDTH_FRAC = 0.7
DEFAULT_UIA_INPUT_CONTAINER_HEIGHT_FRAC = 0.25
# Match ``DEFAULT_DEDUPE_OVERLAP_IOU_THRESHOLD`` in select_mouse_target (avoid cycle).
DEFAULT_TEXT_ELEMENT_CLUSTER_IOU_THRESHOLD = 0.5
# YOLO mostly inside UIA when intersection covers at least this fraction of YOLO area.
DEFAULT_UIA_CONTAINMENT_FRAC = 0.5
# Drop a smaller element when this fraction of its area lies inside a larger one
# (duplicate YOLO crops of the same icon).
DEFAULT_NESTED_ELEMENT_CONTAINMENT_FRAC = 0.7
# After monitor clip, drop edge slivers (wrong-monitor projection ghosts).
DEFAULT_UIA_CLIP_MIN_SIDE_PX = 2
DEFAULT_UIA_CLIP_KEEP_AREA_FRAC = 0.5

# IUIAutomation vtable (full slots including IUnknown 0..2).
_UIA_ELEMENT_FROM_HANDLE = 6
_UIA_ELEMENT_FROM_POINT = 7
# Transient COM HRESULTs when the target is mid–input-synchronous SendMessage.
_RPC_E_CALL_REJECTED = 0x80010001
_RPC_E_SERVERCALL_RETRYLATER = 0x8001010A
_RPC_E_CANTCALLOUT_ININPUTSYNCCALL = 0x8001010D
_UIA_EFP_RETRYABLE_HRESULTS = frozenset(
    {
        _RPC_E_CALL_REJECTED,
        _RPC_E_SERVERCALL_RETRYLATER,
        _RPC_E_CANTCALLOUT_ININPUTSYNCCALL,
    }
)
_UIA_EFP_RETRY_DELAY_S = 0.02
_UIA_EFP_MAX_ATTEMPTS = 3  # 1 initial + 2 retries
_UIA_GET_CONTROL_VIEW_WALKER = 14
_UIA_GET_RAW_VIEW_WALKER = 16
_UIA_CREATE_CACHE_REQUEST = 20
_UIA_CREATE_PROPERTY_CONDITION = 23
_UIA_CREATE_AND_CONDITION = 25
_UIA_CREATE_OR_CONDITION = 28

# IUIAutomationElement
_UIA_SET_FOCUS = 3
_UIA_FIND_FIRST = 5
_UIA_FIND_ALL = 6
_UIA_FIND_ALL_BUILD_CACHE = 8
_UIA_GET_CURRENT_PATTERN = 16
_UIA_GET_CURRENT_CONTROL_TYPE = 21
_UIA_GET_CURRENT_NAME = 23
# IUIAutomationElement::get_CurrentAutomationId. Bounding rect is slot 43.
_UIA_GET_CURRENT_AUTOMATION_ID = 29
_UIA_GET_CURRENT_NATIVE_WINDOW_HANDLE = 36
_UIA_GET_CACHED_CONTROL_TYPE = 53
_UIA_GET_CACHED_NAME = 55
_UIA_GET_CACHED_AUTOMATION_ID = 61
_UIA_GET_CACHED_BOUNDING_RECTANGLE = 75

# IUIAutomationCacheRequest
_UIA_CACHE_REQUEST_ADD_PROPERTY = 3
_UIA_CACHE_REQUEST_PUT_TREE_SCOPE = 7

# IUIAutomationTreeWalker (IUnknown 0..2)
_UIA_TREE_WALKER_GET_PARENT_ELEMENT = 3
_UIA_TREE_WALKER_GET_FIRST_CHILD_ELEMENT = 4
_UIA_TREE_WALKER_GET_NEXT_SIBLING_ELEMENT = 6

# IUIAutomationElementArray
_UIA_ARRAY_GET_LENGTH = 3
_UIA_ARRAY_GET_ELEMENT = 4

_UIA_BOUNDING_RECTANGLE_PROPERTY_ID = 30001
_UIA_CONTROL_TYPE_PROPERTY_ID = 30003
_UIA_NAME_PROPERTY_ID = 30005
_UIA_AUTOMATION_ID_PROPERTY_ID = 30011
_UIA_BUTTON_CONTROL_TYPE_ID = 50000
_UIA_CUSTOM_CONTROL_TYPE_ID = 50001
_UIA_CHECKBOX_CONTROL_TYPE_ID = 50002
_UIA_COMBOBOX_CONTROL_TYPE_ID = 50003
_UIA_EDIT_CONTROL_TYPE_ID = 50004
_UIA_HYPERLINK_CONTROL_TYPE_ID = 50005
_UIA_LISTITEM_CONTROL_TYPE_ID = 50007
_UIA_LIST_CONTROL_TYPE_ID = 50008
_UIA_MENUITEM_CONTROL_TYPE_ID = 50011
_UIA_RADIOBUTTON_CONTROL_TYPE_ID = 50013
_UIA_TABITEM_CONTROL_TYPE_ID = 50019
_UIA_TEXT_CONTROL_TYPE_ID = 50020
_UIA_TREE_CONTROL_TYPE_ID = 50023
_UIA_TREEITEM_CONTROL_TYPE_ID = 50025
_UIA_GROUP_CONTROL_TYPE_ID = 50026
_UIA_THUMB_CONTROL_TYPE_ID = 50027
# Official UIA ids: ScrollBar=50014, DataGrid=50028 (not swapped).
_UIA_SCROLLBAR_CONTROL_TYPE_ID = 50014
_UIA_DATAGRID_CONTROL_TYPE_ID = 50028
_UIA_DATAITEM_CONTROL_TYPE_ID = 50029
_UIA_DOCUMENT_CONTROL_TYPE_ID = 50030
_UIA_SPLITBUTTON_CONTROL_TYPE_ID = 50031
_UIA_WINDOW_CONTROL_TYPE_ID = 50032
_UIA_PANE_CONTROL_TYPE_ID = 50033
_UIA_HEADER_CONTROL_TYPE_ID = 50034
_UIA_HEADERITEM_CONTROL_TYPE_ID = 50035
# Live FindAll + OCR-clip field hosts treated as input boxes.
# Pane/Document stay here for geometry FindAll; EFP tokens are pane/document.
_UIA_INPUT_CONTROL_TYPE_IDS = (
    _UIA_EDIT_CONTROL_TYPE_ID,
    _UIA_DOCUMENT_CONTROL_TYPE_ID,
    _UIA_COMBOBOX_CONTROL_TYPE_ID,
    _UIA_PANE_CONTROL_TYPE_ID,
)
# Text hosts used to expand a caret-thin focus into an OCR clip rect.
_OCR_CLIP_FIELD_CONTROL_TYPE_IDS = _UIA_INPUT_CONTROL_TYPE_IDS
_UIA_VALUE_PATTERN = 10002
_UIA_VALUE_GET_CURRENT = 4
# IUIAutomationTogglePattern (UIA_TogglePatternId).
_UIA_TOGGLE_PATTERN = 10015
_UIA_TOGGLE_GET_CURRENT_STATE = 4
_TOGGLE_STATE_NAMES = {
    0: "off",
    1: "on",
    2: "indeterminate",
}
# IUIAutomationExpandCollapsePattern (UIA_ExpandCollapsePatternId).
_UIA_EXPAND_COLLAPSE_PATTERN = 10005
_UIA_EXPAND_GET_CURRENT_STATE = 5
_EXPAND_STATE_NAMES = {
    0: "collapsed",
    1: "expanded",
    2: "partial",
}
# IUIAutomationLegacyIAccessiblePattern fallback for controls that do not
# expose ExpandCollapsePattern (e.g. WM7Ldr.exe tree items).
_UIA_LEGACY_IACCESSIBLE_PATTERN = 10018
_UIA_LEGACY_GET_CURRENT_STATE = 11
_STATE_SYSTEM_EXPANDED = 0x200
_STATE_SYSTEM_COLLAPSED = 0x400
# IUIAutomationScrollItemPattern (UIA_ScrollItemPatternId).
_UIA_SCROLL_ITEM_PATTERN = 10017
_UIA_ITEM_CONTAINER_PATTERN = 10019
_UIA_VIRTUALIZED_ITEM_PATTERN = 10020
_UIA_SCROLL_ITEM_SCROLL_INTO_VIEW = 3
_TREE_SCOPE_ELEMENT = 0x1
_TREE_SCOPE_DESCENDANTS = 0x4
_VT_I4 = 3
_VT_BSTR = 8
# Idle hover FindAll: climb to a container covering at least this fraction of
# the top-level window area (or Window/Document / hwnd root).
_HOVER_SUBTREE_AREA_FRAC = 0.15
_HOVER_SUBTREE_MAX_CLIMB = 12
# EFP ControlView ancestor climb (immediate parent → root).
_EFP_PARENTS_MAX_CLIMB = 32
# Only the first N ancestors carry a screen ``bbox`` (landmark parent ranking);
# one extra bounding-rect COM read per ancestor, so keep this small. Bboxes stop
# after the top-level Window (the chain itself keeps climbing for replay gates).
_EFP_PARENTS_BBOX_MAX = 8
# Hover-only caps (also min'd with agent-settings settle budgets).
_HOVER_WALK_MAX_HITS = 120
_HOVER_WALK_MAX_NODES = 1000
_HOVER_WALK_MAX_SECONDS = 2.0
# Keep / visit leaves inside this half-extent around the cursor (screen px).
_HOVER_CURSOR_ROI_HALF_PX = 400

# Budgeted ControlView walk (replaces unbounded FindAllBuildCache).
_DEFAULT_WALK_MAX_HITS = 500
_DEFAULT_WALK_MAX_NODES = 4000
# VM / slow providers often need more than 2s to finish a local climb walk.
_DEFAULT_WALK_MAX_SECONDS = 5.0
_DEFAULT_WALK_MAX_CHILDREN_PER_PARENT = 80
_WALK_OFFSCREEN_SCORE_BASE = 1_000_000_000.0
_WALK_MISSING_BBOX_SCORE = 1_000_000_000_000.0

# Sparse FindAll label floor (analysis YOLO nearby merge uses the same idea).
_SPARSE_LABELED_TEXT_FLOOR = 8
# Outer uia_call waits (must cover walk budget; cursor enrich may stack a refetch).
_SNAPSHOT_UIA_TIMEOUT_S = 5.5
_SNAPSHOT_UIA_ENRICH_TIMEOUT_S = 15.0
# Idle/press ElementFromPoint Name/Value probe fallback (agent settings override).
_ELEMENT_FROM_POINT_TIMEOUT_S = 10.0


def _element_from_point_timeout_s() -> float:
    """Live ElementFromPoint wait from agent settings; module default on failure."""
    try:
        from src.common.settings import element_from_point_timeout_s

        return float(element_from_point_timeout_s())
    except Exception:
        return float(_ELEMENT_FROM_POINT_TIMEOUT_S)


_SCROLLBAR_THUMB_AUTOMATION_ID = "ScrollbarThumb"
_SCROLLBAR_LINE_BUTTON_AUTOMATION_IDS = frozenset({"UpButton", "DownButton"})
# Win32/WinForms accessible Names when AutomationId is empty / non-WPF.
_SCROLLBAR_THUMB_NAMES = frozenset({"position"})
# Stable scrollbar host AutomationIds (locale-independent; ControlType may be absent).
_SCROLLBAR_PARENT_AUTOMATION_IDS = frozenset(
    {"VerticalScrollBar", "HorizontalScrollBar"}
)
_SCROLLBAR_LINE_BUTTON_NAMES = frozenset(
    {
        "line up",
        "line down",
        "line left",
        "line right",
        "column left",
        "column right",
        "page up",
        "page down",
        "page left",
        "page right",
    }
)
# Same-line when the shared span covers this fraction of the shorter cross-axis side.
_SCROLLBAR_LINE_OVERLAP_FRAC = 0.5
# A thumb-built rect inside a ScrollBar control is a duplicate when the control
# is at most this many times larger than the thumb rect.
_SCROLLBAR_CONTROL_CONTAIN_AREA_RATIO = 4.0


# DataItem (Excel cells, dense grids) is intentionally omitted: FindAll under
# XLMAIN would return every visible cell and block settle/hover for tens of
# seconds. Recording/replay name cells from ElementFromPoint instead
# (``control_type=data_item`` stays in ``UIA_CONTROL_TYPE_SUFFIX``).
_LABELED_TEXT_CONTROL_TYPES = frozenset(
    {
        _UIA_BUTTON_CONTROL_TYPE_ID,
        _UIA_CUSTOM_CONTROL_TYPE_ID,
        _UIA_CHECKBOX_CONTROL_TYPE_ID,
        _UIA_HYPERLINK_CONTROL_TYPE_ID,
        _UIA_LISTITEM_CONTROL_TYPE_ID,
        _UIA_MENUITEM_CONTROL_TYPE_ID,
        _UIA_RADIOBUTTON_CONTROL_TYPE_ID,
        _UIA_TABITEM_CONTROL_TYPE_ID,
        _UIA_TEXT_CONTROL_TYPE_ID,
        _UIA_TREEITEM_CONTROL_TYPE_ID,
        _UIA_SPLITBUTTON_CONTROL_TYPE_ID,
        _UIA_HEADER_CONTROL_TYPE_ID,
        _UIA_HEADERITEM_CONTROL_TYPE_ID,
    }
)

RectXywh = tuple[int, int, int, int]
ScreenXyxy = tuple[int, int, int, int]
# box, visible label, control-type token ("" when the snapshot did not record one).
LabeledScreenXyxy = tuple[ScreenXyxy, str, str]
LabeledRectXywh = tuple[RectXywh, str, str]

# Tokens stored on snapshot texts. Chinese suffixes are the instruction words.
UIA_CONTROL_TYPE_SUFFIX: dict[str, str] = {
    "button": "按鈕",
    "custom": "自訂",
    "check_box": "核取方塊",
    "hyperlink": "超連結",
    "list_item": "清單項目",
    "menu_item": "功能表項目",
    "radio_button": "選項按鈕",
    "tab_item": "索引標籤",
    "text": "文字",
    "tree_item": "樹狀項目",
    "data_item": "資料項目",
    "split_button": "分割按鈕",
    "header": "標頭",
    "header_item": "標頭項目",
}

UiaScreenEnumerator = Callable[[int], list[ScreenXyxy]]
# (inputs, scrollbars, labeled_texts, input_labels)
UiaCombinedScreenEnumerator = Callable[
    [int],
    tuple[list[ScreenXyxy], list[ScreenXyxy], list[LabeledScreenXyxy], list[str]],
]


# Cap Name FindAll hits so a huge duplicate-Name tree cannot blow memory.
_NAME_FINDALL_MAX_HITS = 64
