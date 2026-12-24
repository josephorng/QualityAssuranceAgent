"""UIA pattern/method ids, scroll sources, event kinds, and shared constants."""

from __future__ import annotations

from typing import Any, Callable



_AGENT_APP_WINDOW_TITLE = "電腦使用代理"
_CLIPBOARD_MAX_CHARS = 4000
_SCROLL_TOLERANCE_PERCENT = 0.0
_SCROLL_CHANGE_PERCENT = 0.5
_UIA_PARENT_WALK_CONTROL = 4
# Web page content (calendar cells, nested divs) sits 10+ levels below RootWebArea.
_UIA_PARENT_WALK_SCROLL = 24
# Web content under a recorded host's bbox center can sit far below the host.
_SCROLL_HOST_BBOX_PARENT_WALK = 32
_UIA_PARENT_WALK_COMBO = 12

# IUIAutomation vtable indexes (IUnknown is 0..2).
_UIA_GET_RAW_VIEW_WALKER = 16
# IUIAutomationElement
_UIA_GET_CURRENT_PATTERN = 16
_UIA_GET_CURRENT_NAME = 23
_UIA_GET_CURRENT_AUTOMATION_ID = 29
_UIA_GET_CURRENT_CLASS_NAME = 30
# IUIAutomation.CompareElements (IUnknown is 0..2).
_UIA_COMPARE_ELEMENTS = 3
# IUIAutomationTreeWalker.GetParent
_UIA_WALKER_GET_PARENT = 3
# GetAncestor root. Same value window_at_point uses for the press-time window.
_GA_ROOT = 2
_UIA_PARENT_WALK_FOCUS_WINDOW = 24

_UIA_TOGGLE_PATTERN = 10015
_UIA_SELECTION_ITEM_PATTERN = 10010
_UIA_EXPAND_COLLAPSE_PATTERN = 10005
_UIA_VALUE_PATTERN = 10002
_UIA_RANGE_VALUE_PATTERN = 10003
_UIA_SCROLL_PATTERN = 10004
# Official UIA id (Inspect 0xC35E): ScrollBar control type.
_UIA_SCROLLBAR_CONTROL_TYPE_ID = 50014
_UIA_COMBOBOX_CONTROL_TYPE_ID = 50003
_UIA_LIST_CONTROL_TYPE_ID = 50008
_UIA_LISTITEM_CONTROL_TYPE_ID = 50007
_UIA_GET_CURRENT_CONTROL_TYPE = 21

# Pattern getters sit after the mutating methods on each interface.
_UIA_TOGGLE_GET_STATE = 4
_UIA_SELECTION_SELECT = 3
_UIA_SELECTION_GET_IS_SELECTED = 6
_UIA_EXPAND_DO_EXPAND = 3
_UIA_EXPAND_DO_COLLAPSE = 4
_UIA_EXPAND_GET_STATE = 5
# IUIAutomationLegacyIAccessiblePattern fallback (WM7Ldr.exe tree items).
_UIA_LEGACY_IACCESSIBLE_PATTERN = 10018
_UIA_LEGACY_DO_DEFAULT_ACTION = 4
_UIA_LEGACY_GET_STATE = 11
_STATE_SYSTEM_EXPANDED = 0x200
_STATE_SYSTEM_COLLAPSED = 0x400
_UIA_VALUE_SET_VALUE = 3
_UIA_VALUE_GET_CURRENT = 4
_UIA_RANGE_SET_VALUE = 3
_UIA_RANGE_GET_VALUE = 4
_UIA_RANGE_GET_MAX = 6
_UIA_RANGE_GET_MIN = 7
# IUIAutomationScrollPattern: Scroll, SetScrollPercent, then getters.
_UIA_SCROLL_SET_SCROLL_PERCENT = 4
_UIA_SCROLL_GET_HORIZONTAL_PERCENT = 5
_UIA_SCROLL_GET_VERTICAL_PERCENT = 6
# UIA_ScrollPatternNoScroll — axis is not scrollable.
_UIA_SCROLL_NO_SCROLL = -1.0

SCROLL_SOURCE_RANGE_VALUE = "range_value"
SCROLL_SOURCE_VALUE_PATTERN = "value_pattern"
SCROLL_SOURCE_SCROLL_PATTERN = "scroll_pattern"


# Absolute SetValue sources (not 0–100 ScrollPercent).
_SCROLL_ABSOLUTE_SOURCES = frozenset(
    {SCROLL_SOURCE_RANGE_VALUE, SCROLL_SOURCE_VALUE_PATTERN}
)
_COMBOBOX_WINDOW_CLASS = "ComboLBox"

_TOGGLE_LABELS = {0: "unchecked", 1: "checked", 2: "indeterminate"}
_EXPAND_LABELS = {0: "collapsed", 1: "expanded", 2: "partial"}
_EXPAND_LEAF = 3

CLICK_KINDS = frozenset(
    {"click", "double_click", "triple_click", "right_click", "middle_click"}
)
TYPE_KINDS = frozenset({"text_input"})
SCROLL_KINDS = frozenset({"scroll"})
# Wheel scroll and scrollbar thumb/track drag both need V/H scroll percents.
SCROLL_POSITION_KINDS = frozenset({"scroll", "drag"})
# Press-and-hold on a bar track/arrow auto-repeats and scrolls like a click.
_SCROLL_GESTURE_KINDS = CLICK_KINDS | {"hold"}

_TH32CS_SNAPPROCESS = 0x00000002

UiaReader = Callable[[str | None, tuple[int, int] | None], dict[str, Any]]
