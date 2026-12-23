"""Shared constants: thresholds, settle delays, and window class/title sets."""

from __future__ import annotations



# Windows-only: enumerate top-level windows and diff state around pointer events.
# EnumWindows plus per-hwnd reads; WindowFromPoint improves targeting.

_GA_ROOT = 2
_MAXIMIZE_AREA_GROWTH_RATIO = 1.4
_MINIMIZE_AREA_SHRINK_RATIO = 0.15
_MINIMIZED_COORD_THRESHOLD = -30000
_TITLE_BAR_CLICK_Y_MAX = 80
_DWMWA_CAPTION_BUTTON_BOUNDS = 5
_FALLBACK_CAPTION_BUTTON_WIDTH = 46
_FALLBACK_CAPTION_BUTTON_COUNT = 3
_FALLBACK_CAPTION_HEIGHT = 32
# DWM caption button rects are often a few px short of the real hit target
# (esp. maximized Chrome: recorded clicks land below the reported bottom).
_CAPTION_HIT_SLACK_PX = 12
WINDOW_SETTLE_DELAY_S = 0.25
WINDOW_SETTLE_TITLE_BAR_DELAY_S = 0.45
CLICK_WINDOW_FUZZY_TITLE_MIN_LEN = 6
CLICK_WINDOW_FUZZY_TITLE_MIN_RATIO = 0.85
_SW_RESTORE = 9
_SW_MAXIMIZE = 3
CaptionBounds = tuple[int, int, int, int]
RectXywh = tuple[int, int, int, int]

_TASKBAR_CLASS_NAMES = frozenset(
    {
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "NotifyIconOverflowWindow",
    }
)
# Touch-keyboard / input-pane strips: one per monitor, a few pixels tall, untitled.
# Hwnds flicker when focus changes. A sibling with the same class usually remains,
# so an appear/disappear entry for this class can never pass replay.
_INPUT_PANE_CLASS_NAMES = frozenset({"EdgeUiInputTopWndClass"})
# Hover tooltips and app notification toasts. They appear and auto-dismiss on
# their own timer, independent of the recorded gesture.
_TOOLTIP_TOAST_CLASS_NAMES = frozenset(
    {
        "tooltips_class32",
        "MicrosoftWindowsTooltip",
    }
)
# Qt prefixes the toolkit version, e.g. Qt663QWindowToolTipSaveBits.
_QT_TOOLTIP_CLASS_SUFFIXES = (
    "QWindowToolTipSaveBits",
    "QWindowToolTip",
)
# Shell / Start / search overlays that should keep their own (often untitled) rect.
# Explorer WinUI popups (View/Sort/Filter menus) use PopupWindowSiteBridge.
_FLYOUT_CLASS_NAMES = frozenset(
    {
        "Windows.UI.Core.CoreWindow",
        "XamlExplorerHostIslandWindow",
        "Windows.Internal.Shell.TabProxyWindow",
        "Shell_Flyout",
        "NetUIHWND",
        "Microsoft.UI.Content.PopupWindowSiteBridge",
    }
)
_FLYOUT_TITLES = frozenset({"快顯主機"})
# Desktop icon host: wallpaper may move SHELLDLL_DefView between Progman and WorkerW.
DESKTOP_SHELL_CLASS_NAMES = frozenset({"Progman", "WorkerW"})
