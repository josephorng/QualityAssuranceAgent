"""Decide whether a close click hit a window's title bar."""

from __future__ import annotations

from typing import Any, Sequence
from src.recorder.window_snapshot._constants import (
    _TITLE_BAR_CLICK_Y_MAX,
    _FALLBACK_CAPTION_BUTTON_WIDTH,
    _FALLBACK_CAPTION_BUTTON_COUNT,
    _FALLBACK_CAPTION_HEIGHT,
)
from src.recorder.window_snapshot.types import (
    WindowInfo,
    WindowStateChange,
)
from src.recorder.window_snapshot.win32 import (
    _sm_cycaption,
    _is_flyout_window,
)
from src.recorder.window_snapshot.caption_buttons import (
    caption_button_bounds_for_window,
    click_hits_caption_buttons,
)
from src.recorder.window_snapshot.verify_entries import (
    _window_change_data,
)


def _from_title_bar_close(
    click_xy: tuple[int, int] | None,
    win: WindowInfo,
) -> bool:
    """True when a close was via the title-bar X; always False for flyouts.

    Flyout menus (``快顯主機``, PopupWindowSiteBridge, …) dismiss when the user
    picks an item or clicks away. Their small rects often trip the caption
    hit-test, which must not become ``from_title_bar_close``.
    """
    if _is_flyout_window(class_name=win.class_name or "", title=win.title or ""):
        return False
    return click_hits_caption_buttons(click_xy, win)


_CAPTION_CLOSE_EFP_NAMES = frozenset({"關閉", "關閉視窗", "close"})
_CAPTION_CLOSE_EFP_CONTENT_TYPES = frozenset(
    {"data_item", "edit", "input", "text", "document", "list_item"}
)


def _as_xywh(value: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        x, y, w, h = int(value[0]), int(value[1]), int(value[2]), int(value[3])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def _windows_before_as_info(
    windows_before: Sequence[Any] | None,
) -> list[WindowInfo]:
    if not windows_before:
        return []
    out: list[WindowInfo] = []
    for raw in windows_before:
        if isinstance(raw, WindowInfo):
            out.append(raw)
            continue
        if isinstance(raw, dict) and raw.get("hwnd") is not None:
            try:
                out.append(WindowInfo.from_dict(raw))
            except (TypeError, ValueError, KeyError):
                continue
    return out


def _window_for_close_recovery(
    change: dict[str, Any],
    windows_before: Sequence[Any] | None,
    target_hwnd: int | None,
) -> WindowInfo | None:
    windows = _windows_before_as_info(windows_before)
    if target_hwnd is not None:
        try:
            wanted_hwnd = int(target_hwnd)
        except (TypeError, ValueError):
            wanted_hwnd = 0
        if wanted_hwnd:
            for win in windows:
                if int(win.hwnd) == wanted_hwnd:
                    return win
    title = str(change.get("title") or "").strip()
    if not title:
        return None
    matches = [win for win in windows if str(win.title or "").strip() == title]
    if not matches:
        return None
    return min(matches, key=lambda win: win.area())


def efp_close_click_hits_title_bar(
    click_xy: tuple[int, int] | None,
    element_from_point: dict[str, Any] | None,
    win: WindowInfo | None,
) -> bool:
    """True when the recorded click landed on a title-bar Close button via UIA."""
    if click_xy is None or win is None or not isinstance(element_from_point, dict):
        return False
    if _is_flyout_window(class_name=win.class_name or "", title=win.title or ""):
        return False
    name = str(element_from_point.get("name") or "").strip()
    if name.casefold() not in _CAPTION_CLOSE_EFP_NAMES:
        return False
    control = str(element_from_point.get("control_type") or "").strip().lower()
    if control in _CAPTION_CLOSE_EFP_CONTENT_TYPES:
        return False
    bbox = _as_xywh(element_from_point.get("bbox"))
    if bbox is None:
        return False
    left, top, width, height = bbox
    cx, cy = int(click_xy[0]), int(click_xy[1])
    slack = 2
    if not (
        left - slack <= cx <= left + width + slack
        and top - slack <= cy <= top + height + slack
    ):
        return False
    win_right = int(win.left) + int(win.width)
    cluster_w = max(
        _FALLBACK_CAPTION_BUTTON_WIDTH * _FALLBACK_CAPTION_BUTTON_COUNT,
        width + 8,
    )
    if left + width < win_right - cluster_w:
        return False
    if top > int(win.top) + _TITLE_BAR_CLICK_Y_MAX:
        return False
    if height > max(80, _TITLE_BAR_CLICK_Y_MAX):
        return False
    return True


def close_click_is_title_bar(
    change: WindowStateChange | dict[str, Any] | None,
    *,
    click_xy: tuple[int, int] | None = None,
    element_from_point: dict[str, Any] | None = None,
    windows_before: Sequence[Any] | None = None,
    target_hwnd: int | None = None,
) -> bool:
    """True when a close was the caption X, including tall Office UIA buttons.

    Re-analyze reads the stored ``from_title_bar_close`` flag. After the hwnd is
    gone, a short fallback caption strip can miss the lower half of a 60px
    Office close button, so recover from the recorded Close ElementFromPoint.
    """
    if change is None:
        return False
    data = _window_change_data(change)
    if str(data.get("action") or "") != "close":
        return False
    if data.get("from_title_bar_close"):
        return True
    win = _window_for_close_recovery(data, windows_before, target_hwnd)
    return efp_close_click_hits_title_bar(click_xy, element_from_point, win)


def _title_bar_height(win: WindowInfo) -> int:
    bounds = caption_button_bounds_for_window(win)
    if bounds is not None:
        return max(int(bounds[3]) - win.top, _FALLBACK_CAPTION_HEIGHT)
    return _sm_cycaption() + 8
