from __future__ import annotations

import ctypes
import difflib
import os
import re
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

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


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    pid: int | None
    left: int
    top: int
    width: int
    height: int
    is_minimized: bool
    is_maximized: bool
    # Screen-space caption min/max/close strip when known (DWM); else hit-test falls back.
    caption_button_bounds: CaptionBounds | None = None
    class_name: str = ""
    # Executable file name. A full snapshot fills this from one process list,
    # not an OpenProcess call per hwnd.
    process_name: str | None = None

    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def contains_point(self, x: int, y: int) -> bool:
        if self.width <= 0 or self.height <= 0:
            return False
        return self.left <= x < self.left + self.width and self.top <= y < self.top + self.height

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data.get("caption_button_bounds") is None:
            data.pop("caption_button_bounds", None)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WindowInfo:
        bounds_raw = raw.get("caption_button_bounds")
        bounds: CaptionBounds | None = None
        if isinstance(bounds_raw, (list, tuple)) and len(bounds_raw) == 4:
            bounds = (
                int(bounds_raw[0]),
                int(bounds_raw[1]),
                int(bounds_raw[2]),
                int(bounds_raw[3]),
            )
        return cls(
            hwnd=int(raw["hwnd"]),
            title=str(raw.get("title", "")),
            pid=int(raw["pid"]) if raw.get("pid") is not None else None,
            left=int(raw.get("left", 0)),
            top=int(raw.get("top", 0)),
            width=int(raw.get("width", 0)),
            height=int(raw.get("height", 0)),
            is_minimized=bool(raw.get("is_minimized", False)),
            is_maximized=bool(raw.get("is_maximized", False)),
            caption_button_bounds=bounds,
            class_name=str(raw.get("class_name", "") or ""),
            process_name=(
                str(raw["process_name"]) if raw.get("process_name") else None
            ),
        )


@dataclass(frozen=True)
class ClickWindowInfo:
    """Press-time window under the cursor (screen coords) for ROI gating / replay."""

    hwnd: int
    title: str
    process_name: str | None
    left: int
    top: int
    width: int
    height: int
    is_maximized: bool
    is_taskbar: bool = False
    is_flyout: bool = False
    class_name: str = ""

    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def screen_rect(self) -> RectXywh:
        return (int(self.left), int(self.top), int(self.width), int(self.height))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hwnd": int(self.hwnd),
            "title": self.title,
            "process_name": self.process_name,
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
            "is_maximized": bool(self.is_maximized),
            "is_taskbar": bool(self.is_taskbar),
            "is_flyout": bool(self.is_flyout),
            "class_name": self.class_name,
        }

    def to_local_payload(
        self,
        monitor_offset: tuple[int, int] = (0, 0),
    ) -> dict[str, Any]:
        """Serialize with image-local ``rect`` xywh for the given monitor origin."""
        ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
        return {
            "hwnd": int(self.hwnd),
            "title": self.title,
            "process_name": self.process_name,
            "rect": [
                int(self.left) - ox,
                int(self.top) - oy,
                int(self.width),
                int(self.height),
            ],
            "is_maximized": bool(self.is_maximized),
            "is_taskbar": bool(self.is_taskbar),
            "is_flyout": bool(self.is_flyout),
            "class_name": self.class_name,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ClickWindowInfo | None:
        if not isinstance(raw, dict):
            return None
        rect = raw.get("rect")
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            left, top, width, height = (int(v) for v in rect)
        else:
            try:
                left = int(raw.get("left", 0))
                top = int(raw.get("top", 0))
                width = int(raw.get("width", 0))
                height = int(raw.get("height", 0))
            except (TypeError, ValueError):
                return None
        hwnd_raw = raw.get("hwnd")
        try:
            hwnd = int(hwnd_raw) if hwnd_raw is not None else 0
        except (TypeError, ValueError):
            hwnd = 0
        process_name = raw.get("process_name")
        return cls(
            hwnd=hwnd,
            title=str(raw.get("title", "") or ""),
            process_name=str(process_name) if process_name else None,
            left=left,
            top=top,
            width=width,
            height=height,
            is_maximized=bool(raw.get("is_maximized", False)),
            is_taskbar=bool(raw.get("is_taskbar", False)),
            is_flyout=bool(raw.get("is_flyout", False)),
            class_name=str(raw.get("class_name", "") or ""),
        )


@dataclass(frozen=True)
class WindowStateChange:
    action: str
    title: str
    confidence: str
    # Only set for close: True when click hit the title-bar caption button strip.
    from_title_bar_close: bool | None = None
    process_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "action": self.action,
            "title": self.title,
            "confidence": self.confidence,
        }
        if self.from_title_bar_close is not None:
            data["from_title_bar_close"] = self.from_title_bar_close
        if self.process_name:
            data["process_name"] = self.process_name
        return data


def _state_change(
    action: str,
    win: WindowInfo,
    *,
    confidence: str,
    title: str | None = None,
    from_title_bar_close: bool | None = None,
) -> WindowStateChange:
    resolved_title = title if title is not None else (win.title or f"hwnd:{win.hwnd}")
    process = (win.process_name or "").strip() or None
    return WindowStateChange(
        action=action,
        title=resolved_title,
        confidence=confidence,
        from_title_bar_close=from_title_bar_close,
        process_name=process,
    )


@dataclass(frozen=True)
class WindowDiffResult:
    change: WindowStateChange | None
    debug: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "change": self.change.to_dict() if self.change is not None else None,
            "debug": self.debug,
        }


def _normalize_title(title: str) -> str:
    return " ".join(title.strip().lower().split())


def _window_identity_key(win: WindowInfo) -> tuple[int | None, str]:
    return (win.pid, _normalize_title(win.title))


def _pid_for_hwnd(hwnd: int) -> int | None:
    if os.name != "nt" or hwnd == 0:
        return None
    pid = ctypes.c_ulong()
    ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
    return int(pid.value) if pid.value else None


def _is_zoomed(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    return bool(ctypes.windll.user32.IsZoomed(int(hwnd)))


def _is_iconic(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    return bool(ctypes.windll.user32.IsIconic(int(hwnd)))


def _show_window(hwnd: int, cmd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    try:
        return bool(ctypes.windll.user32.ShowWindow(int(hwnd), int(cmd)))
    except Exception:
        return False


def _sm_cycaption() -> int:
    if os.name != "nt":
        return _FALLBACK_CAPTION_HEIGHT
    try:
        value = int(ctypes.windll.user32.GetSystemMetrics(4))  # SM_CYCAPTION
        return value if value > 0 else _FALLBACK_CAPTION_HEIGHT
    except Exception:
        return _FALLBACK_CAPTION_HEIGHT


def _dwm_caption_button_bounds_screen(
    hwnd: int,
    window_left: int,
    window_top: int,
) -> CaptionBounds | None:
    """Return caption button strip in screen coords, or None if DWM is unavailable."""
    if os.name != "nt" or hwnd == 0:
        return None
    try:
        from ctypes import wintypes

        rect = wintypes.RECT()
        hr = int(
            ctypes.windll.dwmapi.DwmGetWindowAttribute(
                wintypes.HWND(int(hwnd)),
                ctypes.c_uint(_DWMWA_CAPTION_BUTTON_BOUNDS),
                ctypes.byref(rect),
                ctypes.sizeof(rect),
            )
        )
        if hr != 0:
            return None
        # DWM returns window-relative coordinates.
        left = int(rect.left) + int(window_left)
        top = int(rect.top) + int(window_top)
        right = int(rect.right) + int(window_left)
        bottom = int(rect.bottom) + int(window_top)
        if right <= left or bottom <= top:
            return None
        return (left, top, right, bottom)
    except Exception:
        return None


def _fallback_caption_button_bounds(win: WindowInfo) -> CaptionBounds | None:
    """Approximate min/max/close strip from window geometry when DWM bounds are missing."""
    if win.width <= 0 or win.height <= 0:
        return None
    if win.is_minimized or win.left <= _MINIMIZED_COORD_THRESHOLD:
        return None
    # Tiny tool/popup hwnds are not system title bars; inventing a strip for them
    # false-positive OCR caption relabel (e.g. in-app 刪除 → 關閉視窗).
    min_strip_w = _FALLBACK_CAPTION_BUTTON_WIDTH * _FALLBACK_CAPTION_BUTTON_COUNT
    if win.width < min_strip_w or win.height < _FALLBACK_CAPTION_HEIGHT:
        return None
    height = min(_sm_cycaption() + 8, max(win.height // 4, _FALLBACK_CAPTION_HEIGHT))
    strip_w = min(min_strip_w, max(win.width // 2, _FALLBACK_CAPTION_BUTTON_WIDTH))
    left = win.left + win.width - strip_w
    top = win.top
    right = win.left + win.width
    bottom = win.top + height
    return (left, top, right, bottom)


def dwm_caption_button_bounds(win: WindowInfo) -> CaptionBounds | None:
    """DWM caption strip in screen coords, or stored bounds. No geometry guess.

    A missing result means the window has no system caption buttons (custom
    chrome). Callers that need a guess should use
    :func:`caption_button_bounds_for_window`.
    """
    if win.caption_button_bounds is not None:
        return win.caption_button_bounds
    if not _hwnd_still_valid(win.hwnd):
        return None
    return _dwm_caption_button_bounds_screen(win.hwnd, win.left, win.top)


def caption_button_bounds_for_window(win: WindowInfo) -> CaptionBounds | None:
    """Caption strip for a title-bar hit test.

    Stored bounds win. Otherwise query DWM for this hwnd, then approximate
    from the window rectangle. Snapshots leave the field empty so enumeration
    does not call DWM once per window.
    """
    live = dwm_caption_button_bounds(win)
    if live is not None:
        return live
    return _fallback_caption_button_bounds(win)


# WM_NCHITTEST results for the three system caption buttons.
HTMINBUTTON = 8
HTMAXBUTTON = 9
HTCLOSE = 20
_WM_NCHITTEST = 0x0084
_SMTO_ABORTIFHUNG = 0x0002
_NCHITTEST_TIMEOUT_MS = 30
_NCHITTEST_SAMPLE_STEP_PX = 4


def _nchittest_lparam(x: int, y: int) -> int:
    """Pack screen coordinates into the WM_NCHITTEST lParam (two signed shorts)."""
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def _nchittest_coord_fits(x: int, y: int) -> bool:
    """WM_NCHITTEST carries each axis as a signed 16-bit screen coordinate."""
    return -32768 <= int(x) <= 32767 and -32768 <= int(y) <= 32767


def _nchittest_sender():
    """Bound ``SendMessageTimeoutW`` prototype, or None when it cannot be built."""
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        proto = ctypes.WINFUNCTYPE(
            ctypes.c_void_p,
            wintypes.HWND,
            wintypes.UINT,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_size_t),
        )
        return proto(("SendMessageTimeoutW", ctypes.windll.user32))
    except Exception:
        return None


def _send_wm_nchittest(send, hwnd: int, x: int, y: int) -> int | None:
    """Return the hit code, or None when the window does not answer in time."""
    if send is None or hwnd == 0 or not _nchittest_coord_fits(x, y):
        return None
    try:
        from ctypes import wintypes

        result = ctypes.c_size_t(0)
        ok = send(
            wintypes.HWND(int(hwnd)),
            wintypes.UINT(_WM_NCHITTEST),
            ctypes.c_size_t(0),
            ctypes.c_ssize_t(_nchittest_lparam(x, y)),
            wintypes.UINT(_SMTO_ABORTIFHUNG),
            wintypes.UINT(_NCHITTEST_TIMEOUT_MS),
            ctypes.byref(result),
        )
        if not ok:
            return None
        return int(result.value)
    except Exception:
        return None


def sample_caption_nchittest(
    hwnd: int,
    bounds: CaptionBounds,
    *,
    step: int = _NCHITTEST_SAMPLE_STEP_PX,
    slack: int = _CAPTION_HIT_SLACK_PX,
    stop_at_hit: int | None = None,
) -> list[tuple[int, int, int]] | None:
    """Sample WM_NCHITTEST across a caption strip.

    Returns ``(x, y, hit_code)`` rows, or None when hit-testing is unavailable
    (not Windows, coordinates outside the 16-bit screen range, or the window
    does not answer). An empty list means the strip was sampled and no point
    answered. When ``stop_at_hit`` is set, sampling ends after the first row
    that contains that code.
    """
    if os.name != "nt" or hwnd == 0:
        return None
    send = _nchittest_sender()
    if send is None:
        return None
    left, top, right, bottom = (int(v) for v in bounds)
    if right <= left or bottom <= top:
        return []
    stride = max(1, int(step))
    pad = max(0, int(slack))
    height = bottom - top
    y_rows = [(top + bottom) // 2]
    if height >= 8:
        y_rows.append(top + max(1, height // 4))
        y_rows.append(top + max(1, (height * 3) // 4))
    seen_y: set[int] = set()
    samples: list[tuple[int, int, int]] = []
    x_start = left - pad
    x_end = right + pad
    for y in y_rows:
        if y in seen_y:
            continue
        seen_y.add(y)
        if not _nchittest_coord_fits(x_start, y) or not _nchittest_coord_fits(x_end, y):
            return samples or None
        row: list[tuple[int, int, int]] = []
        x = x_start
        while x <= x_end:
            code = _send_wm_nchittest(send, hwnd, x, y)
            if code is None:
                # Keep points that already answered, including this row.
                # A hung window with no samples at all stays on the vision path.
                samples.extend(row)
                return samples or None
            row.append((x, y, code))
            x += stride
        samples.extend(row)
        if stop_at_hit is not None and any(code == int(stop_at_hit) for _, _, code in row):
            return samples
    return samples


def click_hits_caption_buttons(
    click_xy: tuple[int, int] | None,
    win: WindowInfo,
) -> bool:
    """True when click_xy is inside the window's caption button strip (min/max/close)."""
    if click_xy is None:
        return False
    bounds = caption_button_bounds_for_window(win)
    if bounds is None:
        return False
    x, y = int(click_xy[0]), int(click_xy[1])
    left, top, right, bottom = bounds
    slack = _CAPTION_HIT_SLACK_PX
    # Inclusive edges plus slack: DWM rects are tight (and sometimes short of
    # the painted X), so recorded clicks on/just outside the rect still count.
    return (
        left - slack <= x <= right + slack
        and top - slack <= y <= bottom + slack
    )


def _caption_role_from_hit_code(code: int, *, is_maximized: bool) -> str | None:
    """Map WM_NCHITTEST caption codes to chrome labels used in hub scripts."""
    if int(code) == HTMINBUTTON:
        return "最小化視窗"
    if int(code) == HTMAXBUTTON:
        return "縮小視窗" if is_maximized else "最大化視窗"
    if int(code) == HTCLOSE:
        return "關閉視窗"
    return None


def _caption_role_from_strip_cell(
    click_xy: tuple[int, int],
    bounds: CaptionBounds,
    *,
    is_maximized: bool,
) -> str | None:
    """Infer min/max/close from x position inside the DWM caption strip.

    Windows paints minimize, maximize/restore, then close left to right. Used
    when WM_NCHITTEST returns HTCLIENT (common on some Win11 chrome).
    """
    x = int(click_xy[0])
    left, _top, right, _bottom = (int(v) for v in bounds)
    width = right - left
    if width <= 0:
        return None
    cell_w = width // 3
    if cell_w <= 0:
        return None
    if x < left:
        x = left
    if x >= right:
        x = right - 1
    offset = x - left
    if offset < cell_w:
        return "最小化視窗"
    if offset < 2 * cell_w:
        return "縮小視窗" if is_maximized else "最大化視窗"
    return "關閉視窗"


def _point_in_caption_bounds_tight(
    click_xy: tuple[int, int],
    bounds: CaptionBounds,
) -> bool:
    """True when click is inside caption strip bounds with no slack padding."""
    x, y = int(click_xy[0]), int(click_xy[1])
    left, top, right, bottom = (int(v) for v in bounds)
    return left <= x <= right and top <= y <= bottom


def caption_button_role_at_point(
    click_xy: tuple[int, int] | None,
    win: WindowInfo,
) -> str | None:
    """Return 最小化/最大化/縮小/關閉視窗 when ``click_xy`` hits that caption button.

    Prefers a live WM_NCHITTEST on ``win.hwnd``. When the window does not answer
    or reports HTCLIENT, falls back to the DWM strip cell under the click — but
    only when the click is inside the **tight** caption strip (no slack). Slack
    still admits points into this function for settle/title-bar heuristics via
    :func:`click_hits_caption_buttons`; strip-cell fallback must not map those
    near-miss client clicks (e.g. a textbox under a short dialog title bar) to
    minimize/max/close.
    Flyouts always return None.
    """
    if click_xy is None:
        return None
    if _is_flyout_window(class_name=win.class_name or "", title=win.title or ""):
        return None
    if not click_hits_caption_buttons(click_xy, win):
        return None
    x, y = int(click_xy[0]), int(click_xy[1])
    send = _nchittest_sender()
    if send is not None and int(win.hwnd or 0) != 0:
        code = _send_wm_nchittest(send, int(win.hwnd), x, y)
        if code is not None:
            role = _caption_role_from_hit_code(
                code, is_maximized=bool(win.is_maximized)
            )
            if role is not None:
                return role
    bounds = caption_button_bounds_for_window(win)
    if bounds is None:
        return None
    # HTCLIENT / no-hit: geometric cells only for points still in the real strip.
    if not _point_in_caption_bounds_tight((x, y), bounds):
        return None
    return _caption_role_from_strip_cell(
        (x, y), bounds, is_maximized=bool(win.is_maximized)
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


def _make_window_info(
    *,
    hwnd: int,
    title: str,
    pid: int | None,
    left: int,
    top: int,
    width: int,
    height: int,
    is_minimized: bool,
    is_maximized: bool,
    class_name: str = "",
    process_name: str | None = None,
) -> WindowInfo:
    return WindowInfo(
        hwnd=hwnd,
        title=title,
        pid=pid,
        left=left,
        top=top,
        width=width,
        height=height,
        is_minimized=is_minimized,
        is_maximized=is_maximized,
        class_name=class_name,
        process_name=process_name,
    )


def snapshot_top_level_windows() -> list[WindowInfo]:
    """Return visible top-level windows (Windows only).

    Enumerates hwnds and reads each window's title and rectangle directly.
    Caption-button bounds are filled later, only for a title-bar hit test.
    """
    if os.name != "nt":
        return []
    user32 = ctypes.windll.user32
    hwnds: list[int] = []

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    def _collect(hwnd: int, _lparam: int) -> int:
        try:
            hwnds.append(int(hwnd or 0))
        except Exception:
            return 1
        return 1

    try:
        if not user32.EnumWindows(_collect, 0):
            return []
    except Exception:
        return []

    out: list[WindowInfo] = []
    seen: set[int] = set()
    for hwnd in hwnds:
        if hwnd == 0 or hwnd in seen:
            continue
        seen.add(hwnd)
        try:
            visible = bool(user32.IsWindowVisible(hwnd))
        except Exception:
            continue
        if not visible:
            continue
        info = _window_info_from_hwnd(hwnd)
        if info is not None:
            out.append(info)
    return _attach_process_names(out)


def _attach_process_names(windows: list[WindowInfo]) -> list[WindowInfo]:
    """Set each window's executable name from one process snapshot.

    ``appeared``, ``disappeared``, and ``state`` copy this name. A missing pid
    in that snapshot falls back to ``OpenProcess`` for that pid only.
    """
    if not windows:
        return windows
    from src.recorder.verify_signals import _process_names_by_pid

    names = _process_names_by_pid()
    filled: list[WindowInfo] = []
    for win in windows:
        if win.process_name or not win.pid:
            filled.append(win)
            continue
        name = names.get(int(win.pid)) or _process_name_for_pid(win.pid)
        if not name:
            filled.append(win)
            continue
        filled.append(replace(win, process_name=name))
    return filled


def window_at_point(x: int, y: int) -> WindowInfo | None:
    """Return the root top-level window under a desktop point (Windows only).

    Reads that hwnd directly. A full ``getAllWindows`` scan here blocks the
    mouse hook long enough for Windows to drop the matching mouse-up.
    """
    if os.name != "nt":
        return None
    user32 = ctypes.windll.user32

    class POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    pt = POINT(int(x), int(y))
    hwnd = int(user32.WindowFromPoint(pt))
    if hwnd == 0:
        return None
    root = int(user32.GetAncestor(hwnd, _GA_ROOT))
    if root == 0:
        root = hwnd
    return _window_info_from_hwnd(root)


def _index_by_hwnd(windows: list[WindowInfo]) -> dict[int, WindowInfo]:
    return {w.hwnd: w for w in windows}


def _find_match(target: WindowInfo, windows: list[WindowInfo]) -> WindowInfo | None:
    by_hwnd = _index_by_hwnd(windows)
    if target.hwnd in by_hwnd:
        return by_hwnd[target.hwnd]
    key = _window_identity_key(target)
    if key[1]:
        pid_title_matches = [win for win in windows if _window_identity_key(win) == key]
        if len(pid_title_matches) == 1:
            return pid_title_matches[0]
    if target.title:
        ntitle = _normalize_title(target.title)
        title_matches = [win for win in windows if _normalize_title(win.title) == ntitle]
        if len(title_matches) == 1:
            return title_matches[0]
    return None


def _find_successor(
    target: WindowInfo,
    before: list[WindowInfo],
    after: list[WindowInfo],
) -> WindowInfo | None:
    """After-state of ``target``.

    A different hwnd counts only when it is new. A window that was already open
    with the same pid and title is a sibling, not this window minimized, restored,
    or replaced.
    """
    match = _find_match(target, after)
    if match is None or match.hwnd == target.hwnd:
        return match
    if any(win.hwnd == match.hwnd for win in before):
        return None
    return match


def _is_title_bar_click(
    click_xy: tuple[int, int] | None,
    windows: Sequence[WindowInfo] | None = None,
) -> bool:
    """True when the click is in a window title-bar / caption strip."""
    if click_xy is None:
        return False
    x, y = int(click_xy[0]), int(click_xy[1])
    if windows:
        containing = [w for w in windows if w.contains_point(x, y)]
        if containing:
            win = min(containing, key=lambda w: w.area())
            if click_hits_caption_buttons(click_xy, win):
                return True
            # Untitled chrome (taskbar, shell strips) must not count as title-bar.
            if win.title and win.top <= y < win.top + _title_bar_height(win):
                return True
    # Absolute screen fallback (primary-monitor title strip / legacy settle heuristic).
    return y <= _TITLE_BAR_CLICK_Y_MAX


def settle_delay_for_click(
    click_xy: tuple[int, int] | None,
    windows: Sequence[WindowInfo] | None = None,
) -> float:
    """Use a longer settle delay for title-bar clicks where animations are slower."""
    if _is_title_bar_click(click_xy, windows):
        return WINDOW_SETTLE_TITLE_BAR_DELAY_S
    return WINDOW_SETTLE_DELAY_S


def _has_minimized_rect(win: WindowInfo) -> bool:
    if win.is_minimized:
        return True
    if win.left <= _MINIMIZED_COORD_THRESHOLD or win.top <= _MINIMIZED_COORD_THRESHOLD:
        return True
    return False


def _pick_target_from_click(
    before: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowInfo | None:
    if click_xy is None:
        return None
    x, y = int(click_xy[0]), int(click_xy[1])

    candidates = [w for w in before if w.contains_point(x, y)]

    if _is_title_bar_click(click_xy, before):
        live = window_at_point(x, y)
        if live is not None:
            matched = _find_match(live, before)
            if matched is not None:
                return matched
            if candidates:
                matched = _find_match(live, candidates)
                if matched is not None:
                    return matched
            elif live.title:
                # Only invent a live hwnd when the snapshot has no containing window.
                return live

    if not candidates:
        live = window_at_point(x, y)
        if live is not None:
            return _find_match(live, before)
        return None

    if len(candidates) == 1:
        return candidates[0]

    live = window_at_point(x, y)
    if live is not None:
        matched = _find_match(live, candidates)
        if matched is not None:
            titled = [w for w in candidates if w.title]
            # Taskbar/search clicks often hit an untitled shell strip via
            # WindowFromPoint; prefer a real titled window when one also
            # contains the click so transient strips are not treated as the target.
            if matched.title or not titled:
                return matched

    titled = [w for w in candidates if w.title]
    pool = titled or candidates
    return min(pool, key=lambda w: w.area())


def _looks_maximized(before: WindowInfo, after: WindowInfo) -> bool:
    if after.is_maximized and not before.is_maximized:
        return True
    before_area = before.area()
    after_area = after.area()
    if before_area <= 0 or after_area <= 0:
        return False
    if after_area < before_area * _MAXIMIZE_AREA_GROWTH_RATIO:
        return False
    grew_width = after.width >= int(before.width * 1.2)
    grew_height = after.height >= int(before.height * 1.2)
    return grew_width and grew_height


def _minimize_change(before_win: WindowInfo, after_win: WindowInfo) -> WindowStateChange | None:
    if not before_win.is_minimized and after_win.is_minimized:
        return _state_change("minimize", before_win, confidence="high")
    if not _has_minimized_rect(before_win) and _has_minimized_rect(after_win):
        return _state_change("minimize", before_win, confidence="medium")
    before_area = before_win.area()
    after_area = after_win.area()
    if (
        before_area > 10_000
        and after_area > 0
        and after_area < before_area * _MINIMIZE_AREA_SHRINK_RATIO
    ):
        return _state_change("minimize", before_win, confidence="medium")
    return None


def _restore_change(before_win: WindowInfo, after_win: WindowInfo) -> WindowStateChange | None:
    """Detect unminimize (including taskbar restore) or restore-from-maximize."""
    if after_win.is_minimized or _has_minimized_rect(after_win):
        return None

    was_minimized = before_win.is_minimized or _has_minimized_rect(before_win)
    if was_minimized and before_win.area() < after_win.area():
        confidence = "high" if before_win.is_minimized else "medium"
        return _state_change("restored", before_win, confidence=confidence)

    # Maximized → normal (same growth check as the previous target-path logic).
    if (
        before_win.is_maximized
        and not after_win.is_maximized
        and before_win.area() < after_win.area()
    ):
        return _state_change("restored", before_win, confidence="medium")

    return None


def _is_synthetic_window_title(title: str) -> bool:
    """True for fallback titles like hwnd:65934 (not checkable at replay)."""
    return title.startswith("hwnd:")


def _classify_target_change(
    before_win: WindowInfo,
    after_win: WindowInfo | None,
    click_xy: tuple[int, int] | None = None,
) -> WindowStateChange | None:
    title = before_win.title or f"hwnd:{before_win.hwnd}"
    if after_win is None:
        # Untitled shell windows (taskbar strips, etc.) often vanish as a side
        # effect of Start/Search clicks; never treat that as a user close.
        if not before_win.title.strip():
            return None
        # Flyout dismiss (menu item / click-away) is not a close action; replay
        # still asserts disappearance via window_verify when the snapshot diffs.
        if _is_flyout_window(
            class_name=before_win.class_name or "",
            title=before_win.title or "",
        ):
            return None
        return _state_change(
            "close",
            before_win,
            confidence="high",
            title=title,
            from_title_bar_close=_from_title_bar_close(click_xy, before_win),
        )

    minimize = _minimize_change(before_win, after_win)
    if minimize is not None:
        return minimize

    if _looks_maximized(before_win, after_win):
        return _state_change("maximize", before_win, confidence="high", title=title)

    restore = _restore_change(before_win, after_win)
    if restore is not None:
        return restore

    return None


def _titled_windows_without_successor(
    before: list[WindowInfo],
    after: list[WindowInfo],
) -> list[WindowInfo]:
    """Before windows whose hwnd is gone and were not replaced by a new hwnd."""
    gone: list[WindowInfo] = []
    for win in before:
        if not win.title.strip():
            continue
        if _is_flyout_window(class_name=win.class_name or "", title=win.title or ""):
            continue
        if _find_successor(win, before, after) is None:
            gone.append(win)
    return gone


def _pick_vanished_at_click(
    before: list[WindowInfo],
    after: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowInfo | None:
    """The single titled window under the click that left the after list."""
    if click_xy is None:
        return None
    x, y = int(click_xy[0]), int(click_xy[1])
    vanished = [
        win
        for win in _titled_windows_without_successor(before, after)
        if win.contains_point(x, y)
    ]
    if len(vanished) != 1:
        return None
    return vanished[0]


def _pick_sibling_close(
    before: list[WindowInfo],
    after: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowStateChange | None:
    """Close when one hwnd vanishes but another window keeps its pid and title.

    Identity diff sees no removal in that case, and pairing the vanished hwnd
    with the sibling looks like a minimize.
    """
    gone = _titled_windows_without_successor(before, after)
    if len(gone) != 1:
        return None
    win = gone[0]
    after_keys = {_window_identity_key(item) for item in after if item.title}
    if _window_identity_key(win) not in after_keys:
        return None
    before_hwnds = {item.hwnd for item in before}
    if any(item.title.strip() and item.hwnd not in before_hwnds for item in after):
        return None
    return _state_change(
        "close",
        win,
        confidence="medium",
        from_title_bar_close=_from_title_bar_close(click_xy, win),
    )


def _pick_global_minimize(before: list[WindowInfo], after: list[WindowInfo]) -> WindowStateChange | None:
    transitions: list[WindowInfo] = []
    for before_win in before:
        if not before_win.title:
            continue
        after_win = _find_successor(before_win, before, after)
        if after_win is None:
            continue
        if _minimize_change(before_win, after_win) is not None:
            transitions.append(before_win)
    if len(transitions) == 1:
        win = transitions[0]
        return _state_change("minimize", win, confidence="medium")
    return None


def _pick_global_restore(before: list[WindowInfo], after: list[WindowInfo]) -> WindowStateChange | None:
    """Detect a single off-target restore (e.g. taskbar click unminimizes an app)."""
    transitions: list[WindowInfo] = []
    for before_win in before:
        if not before_win.title:
            continue
        after_win = _find_successor(before_win, before, after)
        if after_win is None:
            continue
        if _restore_change(before_win, after_win) is not None:
            transitions.append(after_win)
    if len(transitions) == 1:
        win = transitions[0]
        return _state_change("restored", win, confidence="medium")
    return None


def _pick_opened_at_click(
    before: list[WindowInfo],
    after: list[WindowInfo],
    click_xy: tuple[int, int] | None,
) -> WindowStateChange | None:
    if click_xy is None:
        return None
    x, y = int(click_xy[0]), int(click_xy[1])
    after_candidates = [w for w in after if w.contains_point(x, y) and w.title]
    for win in after_candidates:
        if _find_match(win, before) is None:
            return _state_change("opened", win, confidence="medium")
    return None


def _window_debug_entry(win: WindowInfo) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "hwnd": win.hwnd,
        "title": win.title,
        "pid": win.pid,
        "left": win.left,
        "top": win.top,
        "width": win.width,
        "height": win.height,
        "is_minimized": win.is_minimized,
        "is_maximized": win.is_maximized,
    }
    if win.caption_button_bounds is not None:
        entry["caption_button_bounds"] = list(win.caption_button_bounds)
    if win.class_name:
        entry["class_name"] = win.class_name
    if win.process_name:
        entry["process_name"] = win.process_name
    return entry


def _windows_debug_list(windows: list[WindowInfo]) -> list[dict[str, Any]]:
    """Compact before/after program list for event debug (titled windows first)."""
    titled = [w for w in windows if w.title]
    untitled = [w for w in windows if not w.title]
    return [_window_debug_entry(w) for w in (*titled, *untitled)]


def diff_snapshots(
    before: list[WindowInfo],
    after: list[WindowInfo],
    *,
    click_xy: tuple[int, int] | None = None,
) -> WindowStateChange | None:
    """Compare window lists and return the most likely state change at click_xy."""
    return diff_snapshots_with_debug(before, after, click_xy=click_xy).change


def diff_snapshots_with_debug(
    before: list[WindowInfo],
    after: list[WindowInfo],
    *,
    click_xy: tuple[int, int] | None = None,
) -> WindowDiffResult:
    """Compare window lists and return the detected change plus debug metadata."""
    debug: dict[str, Any] = {
        "windows_before_count": len(before),
        "windows_after_count": len(after),
        "windows_before": _windows_debug_list(before),
        "windows_after": _windows_debug_list(after),
        "target_hwnd": None,
        "title_bar_click": _is_title_bar_click(click_xy, before),
        "settle_delay_s": settle_delay_for_click(click_xy, before),
        "detection_path": None,
    }
    if not before and not after:
        return WindowDiffResult(change=None, debug=debug)

    target = _pick_target_from_click(before, click_xy)
    if target is not None:
        debug["target_hwnd"] = target.hwnd
        caption_role = caption_button_role_at_point(click_xy, target)
        if caption_role is not None:
            debug["caption_button_role"] = caption_role
        after_match = _find_successor(target, before, after)
        change = _classify_target_change(target, after_match, click_xy)
        if change is not None:
            debug["detection_path"] = "target"
            return WindowDiffResult(change=change, debug=debug)

    # WindowFromPoint is sampled after the click. Once the clicked window is
    # gone it returns whatever was behind it, so a title-bar close looks like
    # a click on an unchanged window.
    vanished = _pick_vanished_at_click(before, after, click_xy)
    if vanished is not None and (target is None or target.hwnd != vanished.hwnd):
        change = _classify_target_change(vanished, None, click_xy)
        if change is not None:
            debug["target_hwnd"] = vanished.hwnd
            if "caption_button_role" not in debug:
                caption_role = caption_button_role_at_point(click_xy, vanished)
                if caption_role is not None:
                    debug["caption_button_role"] = caption_role
            debug["detection_path"] = "closed_at_click"
            return WindowDiffResult(change=change, debug=debug)

    opened = _pick_opened_at_click(before, after, click_xy)
    if opened is not None:
        debug["detection_path"] = "opened_at_click"
        return WindowDiffResult(change=opened, debug=debug)

    global_minimize = _pick_global_minimize(before, after)
    if global_minimize is not None:
        debug["detection_path"] = "global_minimize"
        return WindowDiffResult(change=global_minimize, debug=debug)

    global_restore = _pick_global_restore(before, after)
    if global_restore is not None:
        debug["detection_path"] = "global_restore"
        return WindowDiffResult(change=global_restore, debug=debug)

    sibling_close = _pick_sibling_close(before, after, click_xy)
    if sibling_close is not None:
        debug["detection_path"] = "hwnd_close"
        return WindowDiffResult(change=sibling_close, debug=debug)

    before_set = {_window_identity_key(w) for w in before if w.title}
    after_set = {_window_identity_key(w) for w in after if w.title}
    removed = before_set - after_set
    added = after_set - before_set
    # Title/pid identity can flicker (e.g. Explorer navigates and the title
    # briefly clears) while the hwnd is still alive. Only treat as close/open
    # when the window handle itself is gone / new.
    if len(removed) == 1 and not added:
        key = next(iter(removed))
        for win in before:
            if _window_identity_key(win) == key:
                if _find_match(win, after) is None:
                    # Flyout gone ≠ title-bar close; keep disappeared in verify only.
                    if _is_flyout_window(
                        class_name=win.class_name or "",
                        title=win.title or "",
                    ):
                        break
                    debug["detection_path"] = "identity_close"
                    return WindowDiffResult(
                        change=_state_change(
                            "close",
                            win,
                            confidence="medium",
                            from_title_bar_close=_from_title_bar_close(click_xy, win),
                        ),
                        debug=debug,
                    )
                break
    if len(added) == 1 and not removed:
        key = next(iter(added))
        for win in after:
            if _window_identity_key(win) == key:
                if _find_match(win, before) is None:
                    debug["detection_path"] = "identity_opened"
                    return WindowDiffResult(
                        change=_state_change("opened", win, confidence="medium"),
                        debug=debug,
                    )
                break

    return WindowDiffResult(change=None, debug=debug)


# Hub app title; trailing restores are dropped during analysis (stop-recording
# artifact). Hub minimizes are ignored when building instructions / compiling
# window chrome tools (start-recording side effect).
_AGENT_APP_WINDOW_TITLE = "電腦使用代理"


def _window_change_data(
    change: WindowStateChange | dict[str, Any],
) -> dict[str, Any]:
    if isinstance(change, WindowStateChange):
        return change.to_dict()
    return change


def should_ignore_window_change(data: dict[str, Any]) -> bool:
    """True for shell flyouts: not a script close/minimize/maximize action.

    ``快顯主機`` / PopupWindowSiteBridge dismissals stay in ``window_verify``
    as ``disappeared`` / ``appeared``, but must not become ``close_windows``
    or 「關閉…視窗」 instructions.
    """
    title = str(data.get("title", "")).strip()
    class_name = str(data.get("class_name", "") or "").strip()
    return _is_flyout_window(class_name=class_name, title=title)


def _should_ignore_window_change(data: dict[str, Any]) -> bool:
    return should_ignore_window_change(data)


def is_agent_app_restore(change: WindowStateChange | dict[str, Any] | None) -> bool:
    """True when the change restores the Computer Use Agent hub window."""
    if change is None:
        return False
    data = _window_change_data(change)
    return (
        str(data.get("action", "")).strip() == "restored"
        and str(data.get("title", "")).strip() == _AGENT_APP_WINDOW_TITLE
    )


def is_agent_app_minimize(change: WindowStateChange | dict[str, Any] | None) -> bool:
    """True when the change minimizes the Computer Use Agent hub window."""
    if change is None:
        return False
    data = _window_change_data(change)
    return (
        str(data.get("action", "")).strip() == "minimize"
        and str(data.get("title", "")).strip() == _AGENT_APP_WINDOW_TITLE
    )


def _verify_identity(win: WindowInfo) -> tuple[str, str, str]:
    process = win.process_name or ""
    return (
        (win.class_name or "").strip(),
        _normalize_title(win.title),
        process.strip(),
    )


def _verify_entry(win: WindowInfo, *, change: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "class_name": (win.class_name or "").strip(),
        "title": win.title.strip(),
    }
    if win.process_name:
        entry["process_name"] = win.process_name
    if change:
        entry["change"] = change
    return entry


def _is_agent_hub_window(win: WindowInfo) -> bool:
    return win.title.strip() == _AGENT_APP_WINDOW_TITLE


def _verify_noise_class(class_name: str) -> bool:
    if class_name in _TASKBAR_CLASS_NAMES or class_name in _INPUT_PANE_CLASS_NAMES:
        return True
    if class_name in _TOOLTIP_TOAST_CLASS_NAMES:
        return True
    return any(class_name.endswith(suffix) for suffix in _QT_TOOLTIP_CLASS_SUFFIXES)


# Internal Tkinter overlay windows created by src/recorder/stop_overlay.py.
_AGENT_OVERLAY_CLASS_NAME = "TkTopLevel"
_AGENT_OVERLAY_TITLES = frozenset(
    {
        "replay-frame",
        "replay-badge",
        "錄製中",
        "執行中",
        "UIA",
        "UIA cursor",
    }
)


def _is_agent_overlay_window(class_name: str, title: str) -> bool:
    return (
        class_name.strip() == _AGENT_OVERLAY_CLASS_NAME
        and title.strip() in _AGENT_OVERLAY_TITLES
    )


def _is_window_verify_noise(win: WindowInfo | dict[str, Any]) -> bool:
    """Taskbar, input-pane, tooltip, toast, and agent overlay churn is not an assertion."""
    if isinstance(win, WindowInfo):
        class_name = win.class_name or ""
        title = win.title or ""
    else:
        class_name = str(win.get("class_name", "") or "")
        title = str(win.get("title", "") or "")
    return _verify_noise_class(class_name) or _is_agent_overlay_window(
        class_name, title
    )


def _state_change_label(before: WindowInfo, after: WindowInfo) -> str | None:
    if before.is_minimized != after.is_minimized:
        return "minimized" if after.is_minimized else "restored"
    if before.is_maximized != after.is_maximized:
        return "maximized" if after.is_maximized else "unmaximized"
    return None


def _windows_from_raw(raw_list: list[Any]) -> list[WindowInfo]:
    windows: list[WindowInfo] = []
    for raw in raw_list:
        if not isinstance(raw, dict) or "hwnd" not in raw:
            continue
        try:
            windows.append(WindowInfo.from_dict(raw))
        except (KeyError, TypeError, ValueError):
            continue
    return windows


def _same_class_and_process(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """True when both entries name the same non-empty class and executable."""
    left_class = str(left.get("class_name") or "").strip()
    right_class = str(right.get("class_name") or "").strip()
    left_process = str(left.get("process_name") or "").strip()
    right_process = str(right.get("process_name") or "").strip()
    if not left_class or not left_process:
        return False
    return left_class == right_class and left_process == right_process


def _entry_has_title(entry: dict[str, Any]) -> bool:
    return bool(str(entry.get("title") or "").strip())


def _is_titled_replacement(
    disappeared: dict[str, Any],
    appeared: dict[str, Any],
) -> bool:
    """True when a same-app appear can stand in for a close (retitle / swap).

    Both sides must be titled. A blank-titled appear is teardown residue
    (e.g. ``Loading ...`` → untitled WinForms sibling), not a replacement, so
    the titled close stays. An untitled disappear is also residue and must not
    cancel a titled appear (e.g. blank hwnd vanishing when a dialog opens).
    """
    if not _same_class_and_process(disappeared, appeared):
        return False
    if not _entry_has_title(disappeared) or not _entry_has_title(appeared):
        return False
    return True


def build_window_verify_predicate(
    before: list[WindowInfo],
    after: list[WindowInfo],
) -> dict[str, Any]:
    """Stable appear/disappear/state delta for replay. Match key is not hwnd.

    Drops the agent hub window, the taskbar, input-pane strips, tooltip/toast
    windows, and a title change on an hwnd that is still present. Flyouts such
    as 「快顯主機」 are included here; script instructions still ignore them.
    An appeared window
    and a disappeared window that share class and process cancel one-to-one
    only when both entries have titles (retitle / swap). A blank-titled appear
    does not cancel a titled close, and an untitled disappear does not cancel
    a titled appear. Untitled disappeared entries are dropped (same as ignoring
    untitled closes for ``window_change``), and a blank appear beside a titled
    same-class/process sibling is dropped as residue.
    """
    before_wins = [
        win
        for win in before
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    after_wins = [
        win
        for win in after
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    before_by_hwnd = {win.hwnd: win for win in before_wins if win.hwnd}
    after_by_hwnd = {win.hwnd: win for win in after_wins if win.hwnd}
    after_entries = [_verify_entry(win) for win in after_wins]

    disappeared: list[dict[str, Any]] = []
    appeared: list[dict[str, Any]] = []
    state: list[dict[str, Any]] = []

    for win in before_wins:
        match = after_by_hwnd.get(win.hwnd) if win.hwnd else None
        if match is not None:
            if _verify_identity(win) == _verify_identity(match):
                label = _state_change_label(win, match)
                if label is not None:
                    state.append(_verify_entry(match, change=label))
            continue
        disappeared.append(_verify_entry(win))

    for win in after_wins:
        if win.hwnd and win.hwnd in before_by_hwnd:
            continue
        appeared.append(_verify_entry(win))

    # One new titled window of the same class and process replaces one that closed.
    remaining_appeared = list(appeared)
    kept_disappeared: list[dict[str, Any]] = []
    for item in disappeared:
        match_index = next(
            (
                index
                for index, candidate in enumerate(remaining_appeared)
                if _is_titled_replacement(item, candidate)
            ),
            None,
        )
        if match_index is None:
            kept_disappeared.append(item)
        else:
            remaining_appeared.pop(match_index)
    # Untitled closes are not user actions (same as window_change). A blank
    # appear beside a titled same-class/process sibling is teardown residue.
    disappeared = [item for item in kept_disappeared if _entry_has_title(item)]
    appeared = [
        item
        for item in remaining_appeared
        if _entry_has_title(item)
        or not any(
            _same_class_and_process(item, sibling) and _entry_has_title(sibling)
            for sibling in after_entries
        )
    ]

    predicate: dict[str, Any] = {}
    if appeared:
        predicate["appeared"] = appeared
    if disappeared:
        predicate["disappeared"] = disappeared
    if state:
        predicate["state"] = state
    return predicate


def predicate_has_structural_window_assertions(predicate: dict[str, Any] | None) -> bool:
    """True when appeared, disappeared, or state carries at least one window entry."""
    if not isinstance(predicate, dict):
        return False
    for key in ("appeared", "disappeared", "state"):
        items = predicate.get(key)
        if isinstance(items, list) and any(isinstance(item, dict) for item in items):
            return True
    return False


_CHROME_WINDOW_TOOLS = frozenset(
    {"maximize_windows", "minimize_windows", "close_windows"}
)


def analysis_uses_chrome_window_tool(analysis: dict[str, Any] | None) -> bool:
    """True when the step replays via maximize/minimize/close_windows."""
    if not isinstance(analysis, dict):
        return False
    calls = analysis.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if isinstance(call, dict) and call.get("name") in _CHROME_WINDOW_TOOLS:
                return True
    change = analysis.get("window_change")
    if not isinstance(change, dict):
        return False
    action = str(change.get("action") or "").strip()
    if action in {"maximize", "minimize"}:
        return True
    # Title-bar close compiles to close_windows; other closes stay click paths.
    return action == "close" and bool(change.get("from_title_bar_close"))


def omit_click_window_for_chrome_tools(predicate: dict[str, Any]) -> dict[str, Any]:
    """Drop ``click_window`` — chrome tools have no press-point to compare."""
    if not isinstance(predicate, dict) or "click_window" not in predicate:
        return predicate
    trimmed = dict(predicate)
    trimmed.pop("click_window", None)
    return trimmed


def omit_foreground_when_structural(predicate: dict[str, Any]) -> dict[str, Any]:
    """Drop incidental signals when appear/disappear/state assert the UI change.

    Next-focus after close/open/maximize is session noise. A ``click_window`` that
    identity-matches a ``disappeared`` or chrome ``state`` entry is also
    redundant: the structural change is the success signal, and chrome tools
    (``close_windows`` / ``maximize_windows`` / ``minimize_windows``) never
    produce a press-point window for replay. Older recordings may still store
    both; replay strips them the same way. ``focused`` after a close is the
    same incidental next-focus: the operated window is gone, so the control
    that happens to be focused is not part of the close result.
    """
    if not isinstance(predicate, dict):
        return predicate
    trimmed = dict(predicate)
    changed = False
    if predicate_has_structural_window_assertions(trimmed) and "foreground" in trimmed:
        trimmed.pop("foreground", None)
        changed = True
    disappeared = trimmed.get("disappeared")
    if (
        isinstance(disappeared, list)
        and any(isinstance(item, dict) for item in disappeared)
        and "focused" in trimmed
    ):
        trimmed.pop("focused", None)
        changed = True
    click = trimmed.get("click_window")
    if isinstance(click, dict) and click:
        for key in ("disappeared", "state"):
            rows = trimmed.get(key)
            if not isinstance(rows, list):
                continue
            for item in rows:
                # Match with structural entry as recorded so blank class/process
                # still pairs with a fuller click_window identity.
                if isinstance(item, dict) and _entries_match(
                    item, click, match_change=False
                ):
                    trimmed.pop("click_window", None)
                    changed = True
                    break
            if "click_window" not in trimmed:
                break
    return trimmed if changed else predicate


def window_verify_from_debug(
    debug: dict[str, Any] | None,
    *,
    typed_text: str | None = None,
    omit_structural_foreground: bool = True,
) -> dict[str, Any]:
    """Build a replay predicate from stored window lists and changed signals.

    When ``omit_structural_foreground`` is False, keep a changed foreground even
    if appeared/disappeared/state is present. Analysis should filter appeared
    first (``limit_appeared_to_later_foreground``), then call
    ``omit_foreground_when_structural`` so a dropped appear cannot wipe the only
    remaining assertion.
    """
    if not isinstance(debug, dict):
        return {}
    before_windows: list[WindowInfo] = []
    after_windows: list[WindowInfo] = []
    predicate: dict[str, Any] = {}
    before_raw = debug.get("windows_before")
    after_raw = debug.get("windows_after")
    if isinstance(before_raw, list) and isinstance(after_raw, list):
        before_windows = _windows_from_raw(before_raw)
        after_windows = _windows_from_raw(after_raw)
        predicate = build_window_verify_predicate(before_windows, after_windows)
    from src.recorder.verify_signals import (
        omit_focused_value_unrelated_to_typed_text,
        signal_verify_fields,
        text_input_ready_fields,
    )

    before_signals = debug.get("signals_before")
    after_signals = debug.get("signals_after")
    kind = str(debug.get("signal_kind") or "") or None
    predicate.update(
        signal_verify_fields(
            before_signals if isinstance(before_signals, dict) else None,
            after_signals if isinstance(after_signals, dict) else None,
            kind=kind,
            scroll_gesture=bool(debug.get("scroll_gesture")),
            scroll_gesture_axes=(
                debug.get("scroll_gesture_axes")
                if isinstance(debug.get("scroll_gesture_axes"), list)
                else None
            ),
        )
    )
    if kind == "text_input":
        ready = text_input_ready_fields(
            before_signals if isinstance(before_signals, dict) else None
        )
        if ready:
            predicate["ready"] = ready
    predicate = limit_state_to_step_windows(
        predicate, _step_window_identities_from_debug(debug)
    )
    if omit_structural_foreground:
        predicate = omit_foreground_when_structural(predicate)
    return omit_focused_value_unrelated_to_typed_text(predicate, typed_text)


def foreground_identities_from_debug(
    debug: dict[str, Any] | None,
    *,
    include_before: bool = True,
) -> list[dict[str, Any]]:
    """Foreground samples stored on one step's window debug."""
    if not isinstance(debug, dict):
        return []
    keys = ("signals_before", "signals_after") if include_before else ("signals_after",)
    found: list[dict[str, Any]] = []
    for key in keys:
        signals = debug.get(key)
        if not isinstance(signals, dict):
            continue
        foreground = signals.get("foreground")
        if isinstance(foreground, dict) and foreground:
            found.append(foreground)
    return found


def limit_appeared_to_later_foreground(
    predicate: dict[str, Any],
    foregrounds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Drop appeared windows that never become the foreground.

    A window stays when this step's after-foreground, or any later step's
    foreground, has the same class name and executable name. Title is ignored.
    When several appeared entries share that class and process and match the
    same foreground identity, keep only the first — sibling Office chrome
    (dropdown + one-line helper) must not require two live matches.
    """
    appeared = predicate.get("appeared")
    if not isinstance(appeared, list) or not appeared:
        return predicate
    from src.recorder.verify_signals import identity_matches_recorded

    kept: list[dict[str, Any]] = []
    seen_class_process: set[tuple[str, str]] = set()
    for item in appeared:
        if not isinstance(item, dict):
            continue
        if not any(
            isinstance(foreground, dict) and identity_matches_recorded(item, foreground)
            for foreground in foregrounds
        ):
            continue
        class_name = str(item.get("class_name") or "").strip()
        process_name = str(item.get("process_name") or "").strip()
        key = (class_name, process_name)
        if key in seen_class_process:
            continue
        seen_class_process.add(key)
        kept.append(item)
    if kept == appeared:
        return predicate
    trimmed = dict(predicate)
    if kept:
        trimmed["appeared"] = kept
    else:
        trimmed.pop("appeared", None)
    return trimmed


def limit_disappeared_absent_from_next_before(
    predicate: dict[str, Any],
    next_windows_before: list[Any] | None,
) -> dict[str, Any]:
    """Drop a disappeared window that is open again at the next step's start.

    A disappearance is a verification point only when that class, title, and
    process are also absent from the next step's ``windows_before`` list.
    ``None`` means there is no next step, and the entries stay.
    """
    if next_windows_before is None:
        return predicate
    disappeared = predicate.get("disappeared")
    if not isinstance(disappeared, list) or not disappeared:
        return predicate
    if not isinstance(next_windows_before, list):
        return predicate
    next_entries = [
        _verify_entry(win)
        for win in _windows_from_raw(next_windows_before)
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    kept: list[Any] = []
    changed = False
    for item in disappeared:
        if isinstance(item, dict) and any(
            _entries_match(item, candidate, match_change=False)
            for candidate in next_entries
        ):
            changed = True
            continue
        kept.append(item)
    if not changed:
        return predicate
    trimmed = dict(predicate)
    if kept:
        trimmed["disappeared"] = kept
    else:
        trimmed.pop("disappeared", None)
    return trimmed


def _step_window_identities_from_debug(
    debug: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Foreground / point-window identities sampled around one step."""
    if not isinstance(debug, dict):
        return []
    found: list[dict[str, Any]] = []
    for key in ("signals_before", "signals_after"):
        signals = debug.get(key)
        if not isinstance(signals, dict):
            continue
        for field in ("foreground", "point_window"):
            identity = signals.get(field)
            if isinstance(identity, dict) and identity:
                found.append(identity)
    return found


def limit_state_to_step_windows(
    predicate: dict[str, Any],
    identities: list[dict[str, Any]],
) -> dict[str, Any]:
    """Drop minimized/maximized flips of windows unrelated to this step.

    ``build_window_verify_predicate`` records every flag flip in the
    before/after snapshots, including background apps restored or minimized
    by unrelated churn (notifications, taskbar interactions) while the step
    acted on another window. Such flips are not the step's outcome: at replay
    they demand an absolute end state (and an exact volatile title) from a
    window the step never touched. Keep a ``state`` entry only when its
    class/process matches a step window identity (foreground or point window
    at record time; recorded foreground or click window at replay load).
    No identities means no judgement: keep every entry.
    """
    state = predicate.get("state")
    if not isinstance(state, list) or not state or not identities:
        return predicate
    from src.recorder.verify_signals import identity_matches_recorded

    kept: list[Any] = []
    dropped = False
    for item in state:
        if not isinstance(item, dict):
            continue
        if any(
            identity_matches_recorded(item, identity) for identity in identities
        ):
            kept.append(item)
        else:
            dropped = True
    if not dropped:
        return predicate
    trimmed = dict(predicate)
    if kept:
        trimmed["state"] = kept
    else:
        trimmed.pop("state", None)
    return trimmed


def window_verify_has_assertions(predicate: dict[str, Any] | None) -> bool:
    if not isinstance(predicate, dict):
        return False
    if predicate_has_structural_window_assertions(predicate):
        return True
    from src.recorder.verify_signals import (
        predicate_has_ready_assertions,
        predicate_has_signal_assertions,
    )

    if predicate_has_ready_assertions(predicate):
        return True
    return predicate_has_signal_assertions(predicate)


# List fields the recording HTML can toggle one entry at a time.
_ITEMIZED_VERIFY_KEYS = frozenset(
    {
        "appeared",
        "disappeared",
        "state",
    }
)
_VERIFY_SELECTOR_RE = re.compile(r"^([a-z_]+)(?::(\d+))?$")
_CLICK_WINDOW_TOOL_ARG_KEYS = (
    "click_window",
    "start_click_window",
    "destination_click_window",
)


def _selector_sort_key(selector: str) -> tuple[str, int]:
    key, _, index = selector.partition(":")
    return (key, int(index) if index.isdigit() else -1)


def click_window_identity_from_tool_calls(
    tool_calls: Any,
) -> dict[str, Any] | None:
    """First non-empty locate ``click_window`` identity from compiled tool args."""
    if not isinstance(tool_calls, list):
        return None
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments")
        if not isinstance(arguments, dict):
            continue
        for key in _CLICK_WINDOW_TOOL_ARG_KEYS:
            value = arguments.get(key)
            if isinstance(value, dict) and value:
                return dict(value)
    return None


def effective_window_verify_predicate(
    analysis: dict[str, Any] | None,
) -> dict[str, Any]:
    """``window_verify`` plus synthetic ``click_window`` from tool args when missing.

    Display / normalize only — callers must not write this dict back into analysis
    ``window_verify``. When ``window_verify`` already has ``click_window``, that
    value wins.
    """
    if not isinstance(analysis, dict):
        return {}
    raw = analysis.get("window_verify")
    predicate = dict(raw) if isinstance(raw, dict) else {}
    existing = predicate.get("click_window")
    if isinstance(existing, dict) and existing:
        return predicate
    identity = click_window_identity_from_tool_calls(analysis.get("tool_calls"))
    if identity is None:
        return predicate
    out = dict(predicate)
    out["click_window"] = identity
    return out


def omit_click_window_from_tool_calls(
    tool_calls: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Return copies of tool calls without locate ``click_window`` ROI args."""
    if not isinstance(tool_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        arguments = call.get("arguments")
        if not isinstance(arguments, dict):
            out.append(dict(call))
            continue
        if not any(key in arguments for key in _CLICK_WINDOW_TOOL_ARG_KEYS):
            out.append(dict(call))
            continue
        new_args = dict(arguments)
        for key in _CLICK_WINDOW_TOOL_ARG_KEYS:
            new_args.pop(key, None)
        new_call = dict(call)
        new_call["arguments"] = new_args
        out.append(new_call)
    return out


def normalize_window_verify_disabled(
    predicate: dict[str, Any] | None,
    disabled: Any,
    *,
    strict: bool = True,
) -> list[str]:
    """Return sorted ``key`` / ``key:index`` selectors for unchecked conditions.

    Itemized keys (appeared, disappeared, state) use ``key:index``. Other fields
    use the bare key. ``strict`` raises
    ``ValueError`` for a malformed payload; otherwise invalid entries are dropped.
    """
    if not isinstance(disabled, list):
        if strict:
            raise ValueError("disabled must be a list of strings")
        return []
    recorded = predicate if isinstance(predicate, dict) else {}
    seen: set[str] = set()
    normalized: list[str] = []
    for item in disabled:
        if not isinstance(item, str) or not item.strip():
            if strict:
                raise ValueError("disabled entries must be strings")
            continue
        selector = item.strip()
        match = _VERIFY_SELECTOR_RE.fullmatch(selector)
        if match is None:
            if strict:
                raise ValueError(f"invalid verify condition: {selector}")
            continue
        key = match.group(1)
        index_raw = match.group(2)
        if key not in recorded:
            if strict:
                raise ValueError(f"unknown verify condition: {key}")
            continue
        value = recorded.get(key)
        if index_raw is None:
            if key in _ITEMIZED_VERIFY_KEYS:
                if strict:
                    raise ValueError(f"{key} conditions must include an index")
                continue
            stored = key
        else:
            if key not in _ITEMIZED_VERIFY_KEYS or not isinstance(value, list):
                if strict:
                    raise ValueError(f"{key} is not a list condition")
                continue
            index = int(index_raw)
            if index < 0 or index >= len(value):
                if strict:
                    raise ValueError(f"verify condition index out of range: {selector}")
                continue
            stored = f"{key}:{index}"
        if stored not in seen:
            seen.add(stored)
            normalized.append(stored)
    normalized.sort(key=_selector_sort_key)
    return normalized


def window_verify_condition_enabled(
    disabled: Any,
    key: str,
    index: int | None = None,
) -> bool:
    """True when this displayed condition is still checked."""
    selectors = _raw_verify_selectors(disabled)
    if index is None:
        return key not in selectors
    return key not in selectors and f"{key}:{index}" not in selectors


def _raw_verify_selectors(disabled: Any) -> set[str]:
    """Lenient selector set used for display and filtering."""
    if not isinstance(disabled, list):
        return set()
    found: set[str] = set()
    for item in disabled:
        if not isinstance(item, str):
            continue
        selector = item.strip()
        if _VERIFY_SELECTOR_RE.fullmatch(selector):
            found.add(selector)
    return found


def filter_disabled_window_verify(
    predicate: dict[str, Any] | None,
    disabled: Any,
) -> dict[str, Any]:
    """Drop conditions the user unchecked in ``recording_steps.html``."""
    if not isinstance(predicate, dict) or not predicate:
        return {}
    selectors = _raw_verify_selectors(disabled)
    if not selectors:
        return dict(predicate)
    whole = {selector for selector in selectors if ":" not in selector}
    indexed: dict[str, set[int]] = {}
    for selector in selectors:
        if ":" not in selector:
            continue
        key, _, raw_index = selector.partition(":")
        indexed.setdefault(key, set()).add(int(raw_index))
    filtered: dict[str, Any] = {}
    for key, value in predicate.items():
        if key in whole:
            continue
        drop = indexed.get(key)
        if drop and key in _ITEMIZED_VERIFY_KEYS and isinstance(value, list):
            kept = [item for item_index, item in enumerate(value) if item_index not in drop]
            if kept:
                filtered[key] = kept
            continue
        filtered[key] = value
    return filtered


def _entry_identity(entry: dict[str, Any]) -> tuple[str, str, str]:
    process = entry.get("process_name")
    return (
        str(entry.get("class_name", "") or "").strip(),
        _normalize_title(str(entry.get("title", "") or "")),
        str(process).strip() if process else "",
    )


def _entries_match(
    recorded: dict[str, Any],
    candidate: dict[str, Any],
    *,
    match_change: bool,
    match_title: bool = True,
) -> bool:
    recorded_class, recorded_title, recorded_process = _entry_identity(recorded)
    live_class, live_title, live_process = _entry_identity(candidate)
    if match_title:
        if recorded_title != live_title:
            return False
    elif not recorded_class and not recorded_process:
        # Replay ignores title. Class or process is required to identify a window.
        return False
    # Blank recorded fields come from older snapshots that did not store them.
    if recorded_class and recorded_class != live_class:
        return False
    if recorded_process and recorded_process != live_process:
        return False
    if match_change and str(recorded.get("change", "") or "") != str(
        candidate.get("change", "") or ""
    ):
        return False
    return True


def _take_matching_entry(
    available: list[dict[str, Any]],
    item: dict[str, Any],
    *,
    match_change: bool,
    match_title: bool = True,
) -> dict[str, Any] | None:
    for index, candidate in enumerate(available):
        if _entries_match(
            item,
            candidate,
            match_change=match_change,
            match_title=match_title,
        ):
            return available.pop(index)
    return None


def _structural_entry_matches_by_title(item: dict[str, Any]) -> bool:
    """True when an appeared/disappeared entry can be identified by its title.

    Title is paired with class or process. A blank title keeps the class-and-process
    check, and a title with neither class nor process is not an identity.
    """
    class_name, title, process = _entry_identity(item)
    if not title:
        return False
    return bool(class_name or process)


def omit_appeared_for_next_skip_on_fail(
    recorded: dict[str, Any],
    next_windows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Drop ``appeared`` entries that match the next ``skip_on_fail`` step's windows.

    When step ``i + 1`` is marked ``skip_on_fail`` (for example confirming an
    overwrite dialog that may not appear on replay), requiring that dialog to
    appear at the end of step ``i`` would fail step ``i`` before step ``i + 1``
    can be skipped.
    """
    if not isinstance(recorded, dict):
        return recorded
    appeared = recorded.get("appeared")
    if not isinstance(appeared, list) or not appeared or not next_windows:
        return recorded
    candidates = [win for win in next_windows if isinstance(win, dict)]
    if not candidates:
        return recorded
    kept: list[Any] = []
    changed = False
    for item in appeared:
        if isinstance(item, dict) and any(
            _entries_match(
                item,
                candidate,
                match_change=False,
                match_title=_structural_entry_matches_by_title(item),
            )
            for candidate in candidates
        ):
            changed = True
            continue
        kept.append(item)
    if not changed:
        return recorded
    updated = dict(recorded)
    if kept:
        updated["appeared"] = kept
    else:
        updated.pop("appeared", None)
    return updated


def disappeared_windows_still_present(
    recorded: dict[str, Any],
    live_windows: list[WindowInfo],
) -> list[WindowInfo]:
    """Live windows that still match a recorded disappeared entry.

    Uses the same identity rules as ``window_verify_satisfied``: exact title when
    the entry has one, otherwise class and process. A splash title that merely
    contains the recorded title is not a match.
    """
    needed = recorded.get("disappeared")
    if not isinstance(needed, list) or not needed:
        return []
    after = [
        win
        for win in live_windows
        if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
    ]
    matched: list[WindowInfo] = []
    seen: set[int] = set()
    for item in needed:
        if not isinstance(item, dict) or _is_window_verify_noise(item):
            continue
        match_title = _structural_entry_matches_by_title(item)
        for win in after:
            if win.hwnd in seen:
                continue
            if _entries_match(
                item,
                _verify_entry(win),
                match_change=False,
                match_title=match_title,
            ):
                matched.append(win)
                seen.add(win.hwnd)
    return matched


def _after_state_matches(win: WindowInfo, change: str) -> bool:
    """True when ``win`` already holds the absolute end state for a recorded change."""
    label = str(change or "").strip()
    if label == "maximized":
        return bool(win.is_maximized) and not bool(win.is_minimized)
    if label == "unmaximized":
        return not bool(win.is_maximized)
    if label == "minimized":
        return bool(win.is_minimized)
    if label == "restored":
        return not bool(win.is_minimized)
    return False


def window_verify_satisfied(
    recorded: dict[str, Any],
    live: dict[str, Any],
    live_after: dict[str, Any] | None = None,
    live_windows_after: list[WindowInfo] | None = None,
) -> tuple[bool, str]:
    """True when recorded end-state and signal assertions hold.

    ``appeared`` / ``disappeared`` / ``state`` are checked against the live after
    window list when ``live_windows_after`` is provided: appeared must be present,
    disappeared must be absent, and state labels must match absolute after flags
    (for example ``maximized`` requires ``is_maximized``). An appeared or
    disappeared entry with a title matches that title as well as class and
    process, so a same-app sibling (for example a loader vs a login dialog) does
    not satisfy the wrong entry. A blank title still matches class and process
    only. That tolerates a different starting desk (already maximized, or a
    flyout that was never open). Without ``live_windows_after``,
    appear/disappear/state fall back to the live before→after delta. Extra live
    window changes are ignored. Signal fields
    compare the live after sample to the recorded after value; a missing recorded
    field adds no assertion. When appeared/disappeared/state are present,
    recorded ``foreground`` is ignored (incidental next-focus after the change).
    """
    recorded = omit_foreground_when_structural(recorded)
    after_windows: list[WindowInfo] | None = None
    after_entries: list[dict[str, Any]] | None = None
    if live_windows_after is not None:
        after_windows = [
            win
            for win in live_windows_after
            if not _is_agent_hub_window(win) and not _is_window_verify_noise(win)
        ]
        after_entries = [_verify_entry(win) for win in after_windows]

    needed_appeared = recorded.get("appeared")
    if isinstance(needed_appeared, list) and needed_appeared:
        if after_entries is None:
            available = [
                item for item in (live.get("appeared") or []) if isinstance(item, dict)
            ]
            for item in needed_appeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                if _take_matching_entry(
                    available,
                    item,
                    match_change=False,
                    match_title=_structural_entry_matches_by_title(item),
                ) is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed appeared: {title or item}"
        else:
            available = list(after_entries)
            for item in needed_appeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                if _take_matching_entry(
                    available,
                    item,
                    match_change=False,
                    match_title=_structural_entry_matches_by_title(item),
                ) is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed appeared: {title or item}"

    needed_disappeared = recorded.get("disappeared")
    if isinstance(needed_disappeared, list) and needed_disappeared:
        if after_entries is None:
            available = [
                item
                for item in (live.get("disappeared") or [])
                if isinstance(item, dict)
            ]
            for item in needed_disappeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                if _take_matching_entry(
                    available,
                    item,
                    match_change=False,
                    match_title=_structural_entry_matches_by_title(item),
                ) is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed disappeared: {title or item}"
        else:
            for item in needed_disappeared:
                if not isinstance(item, dict) or _is_window_verify_noise(item):
                    continue
                match_title = _structural_entry_matches_by_title(item)
                still_present = any(
                    _entries_match(
                        item,
                        candidate,
                        match_change=False,
                        match_title=match_title,
                    )
                    for candidate in after_entries
                )
                if still_present:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed disappeared: {title or item}"

    needed_state = recorded.get("state")
    if isinstance(needed_state, list) and needed_state:
        if after_windows is not None:
            for item in needed_state:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("title", "") or "").strip()
                change = str(item.get("change", "") or "").strip()
                matched = [
                    win
                    for win in after_windows
                    if _entries_match(
                        item,
                        _verify_entry(win),
                        match_change=False,
                        match_title=False,
                    )
                ]
                if not matched or not any(
                    _after_state_matches(win, change) for win in matched
                ):
                    return False, f"window verify missed state: {title or item}"
        else:
            available = [
                item for item in (live.get("state") or []) if isinstance(item, dict)
            ]
            for item in needed_state:
                if not isinstance(item, dict):
                    continue
                found = _take_matching_entry(
                    available, item, match_change=True, match_title=False
                )
                if found is None:
                    title = str(item.get("title", "") or "").strip()
                    return False, f"window verify missed state: {title or item}"

    from src.recorder.verify_signals import signal_assertions_satisfied

    return signal_assertions_satisfied(recorded, live_after)


def _signal_identity_key(identity: dict[str, Any] | None) -> tuple[str, str, str] | None:
    if not isinstance(identity, dict):
        return None
    title = _normalize_title(str(identity.get("title") or ""))
    class_name = str(identity.get("class_name") or "").strip()
    process = str(identity.get("process_name") or "").strip()
    if not title and not class_name and not process:
        return None
    return (class_name, title, process)


def _titles_same_shell_window(before_title: str, opened_title: str) -> bool:
    """True when Explorer-style titles describe the same window as it finishes loading.

    Launch often goes ``檔案總管`` → ``常用 - 檔案總管`` before the hwnd is stable
    in the top-level list.
    """
    before = _normalize_title(before_title)
    opened = _normalize_title(opened_title)
    if not before or not opened:
        return False
    if before == opened:
        return True
    return opened.endswith(before) or before.endswith(opened)


def _signal_matches_window_entry(
    identity: dict[str, Any],
    entry: dict[str, Any],
) -> bool:
    id_class = str(identity.get("class_name") or "").strip()
    id_process = str(identity.get("process_name") or "").strip()
    id_title = str(identity.get("title") or "")
    entry_class = str(entry.get("class_name") or "").strip()
    entry_process = str(entry.get("process_name") or "").strip()
    entry_title = str(entry.get("title") or "")
    if id_class and entry_class and id_class != entry_class:
        return False
    if id_process and entry_process and id_process != entry_process:
        return False
    if _normalize_title(id_title) == _normalize_title(entry_title):
        return True
    if id_class and entry_class and id_process and entry_process:
        return _titles_same_shell_window(id_title, entry_title)
    return _titles_same_shell_window(id_title, entry_title)


def _signal_in_window_debug_list(
    identity: dict[str, Any] | None,
    windows: list[Any] | None,
) -> bool:
    if not isinstance(identity, dict) or not isinstance(windows, list):
        return False
    for raw in windows:
        if isinstance(raw, dict) and _signal_matches_window_entry(identity, raw):
            return True
    return False


def reconcile_window_change_with_signals(
    change: dict[str, Any] | None,
    debug: dict[str, Any],
    signals_before: dict[str, Any] | None,
    signals_after: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Align list-diff ``opened`` with foreground signals when EnumWindows lags.

    Search/Start launches often make the new app foreground before its hwnd is
    visible in the top-level list. The next click then looks like ``opened`` even
    though the window was already up. Use foreground to promote the open onto the
    launch click and suppress a false open on the follow-up click.
    """
    before_fg = None
    after_fg = None
    if isinstance(signals_before, dict):
        raw = signals_before.get("foreground")
        if isinstance(raw, dict):
            before_fg = raw
    if isinstance(signals_after, dict):
        raw = signals_after.get("foreground")
        if isinstance(raw, dict):
            after_fg = raw

    out_debug = dict(debug)
    if isinstance(change, dict) and str(change.get("action") or "").strip() == "opened":
        opened_title = str(change.get("title") or "").strip()
        before_title = str((before_fg or {}).get("title") or "")
        # Already foreground before this click (title may still be evolving).
        if before_fg is not None and opened_title and _titles_same_shell_window(
            before_title, opened_title
        ):
            out_debug["detection_path"] = "opened_suppressed_already_foreground"
            out_debug["suppressed_opened"] = dict(change)
            return None, out_debug

    if change is None and after_fg is not None:
        after_title = str(after_fg.get("title") or "").strip()
        if after_title and not _should_ignore_window_change({"title": after_title}):
            before_key = _signal_identity_key(before_fg)
            after_key = _signal_identity_key(after_fg)
            if after_key is not None and after_key != before_key:
                before_windows = out_debug.get("windows_before")
                if not _signal_in_window_debug_list(after_fg, before_windows):
                    out_debug["detection_path"] = "foreground_opened"
                    return (
                        {
                            "action": "opened",
                            "title": after_title,
                            "confidence": "medium",
                        },
                        out_debug,
                    )
    return change, out_debug


def resolve_window_change(
    window_change: dict[str, Any] | None,
    window_snapshot_debug: dict[str, Any] | None,
    click_xy: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Prefer captured window_change; otherwise re-diff snapshot debug lists."""
    if isinstance(window_change, dict):
        return window_change
    if not isinstance(window_snapshot_debug, dict):
        return None
    before_raw = window_snapshot_debug.get("windows_before")
    after_raw = window_snapshot_debug.get("windows_after")
    if not isinstance(before_raw, list) or not isinstance(after_raw, list):
        return None
    before: list[WindowInfo] = []
    after: list[WindowInfo] = []
    for raw in before_raw:
        if isinstance(raw, dict) and "hwnd" in raw:
            before.append(WindowInfo.from_dict(raw))
    for raw in after_raw:
        if isinstance(raw, dict) and "hwnd" in raw:
            after.append(WindowInfo.from_dict(raw))
    change = diff_snapshots(before, after, click_xy=click_xy)
    return change.to_dict() if change is not None else None


def expected_outcome_for_window_change(
    change: WindowStateChange | dict[str, Any] | None,
) -> str | None:
    """Build a checkable success criterion from a confident window state change.

    Used when recording key actions such as Enter that open/restore a window, so
    replay verification has a real expected outcome instead of ``(none)``.
    """
    if change is None:
        return None
    data = _window_change_data(change)
    if _should_ignore_window_change(data):
        return None
    if is_agent_app_restore(data):
        return None
    confidence = data.get("confidence")
    if confidence not in {"high", "medium"}:
        return None
    action = str(data.get("action", "")).strip()
    title = str(data.get("title", "")).strip()
    if not title or title == _AGENT_APP_WINDOW_TITLE or _is_synthetic_window_title(title):
        return None
    if action == "opened":
        return f"「{title}」視窗已開啟"
    if action == "restored":
        return f"「{title}」視窗已顯示"
    if action == "maximize":
        return f"「{title}」視窗已最大化並佔滿螢幕"
    if action == "minimize":
        return f"「{title}」視窗已最小化"
    if action == "close":
        return f"「{title}」視窗已關閉"
    return None


def instruction_for_window_change(change: WindowStateChange | dict[str, Any]) -> str | None:
    """Build a hub-script instruction for a confident window state change."""
    data = _window_change_data(change)
    if _should_ignore_window_change(data):
        return None
    if is_agent_app_minimize(data):
        return None
    confidence = data.get("confidence")
    if confidence not in {"high", "medium"}:
        return None
    action = str(data.get("action", ""))
    title = str(data.get("title", "")).strip()
    if not title:
        return None
    if action == "minimize":
        return f"最小化「{title}」視窗"
    if action == "maximize":
        return f"最大化「{title}」視窗"
    if action == "close":
        # Only the title-bar caption X becomes a close instruction; 儲存/取消 stay clicks.
        if not data.get("from_title_bar_close"):
            return None
        return f"關閉「{title}」視窗"
    if action == "restored":
        return f"還原「{title}」視窗"
    return None


def format_window_change_hint(change: WindowStateChange | dict[str, Any] | None) -> str:
    if change is None:
        return "(none)"
    data = _window_change_data(change)
    if _should_ignore_window_change(data):
        return "(none)"
    action = data.get("action", "unknown")
    title = data.get("title", "")
    confidence = data.get("confidence", "unknown")
    if action == "close" and not data.get("from_title_bar_close"):
        return (
            f"action=close (not title-bar X; prefer click label), "
            f"title={title!r}, confidence={confidence}"
        )
    return f"action={action}, title={title!r}, confidence={confidence}"


def _window_class_name(hwnd: int) -> str:
    if os.name != "nt" or hwnd == 0:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetClassNameW(int(hwnd), buf, 256)
        return str(buf.value or "")
    except Exception:
        return ""


def _process_name_for_pid(pid: int | None) -> str | None:
    if os.name != "nt" or pid is None or int(pid) <= 0:
        return None
    try:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            return None
        try:
            size = ctypes.c_ulong(260)
            buf = ctypes.create_unicode_buffer(size.value)
            ok = ctypes.windll.kernel32.QueryFullProcessImageNameW(
                handle, 0, buf, ctypes.byref(size)
            )
            if not ok:
                return None
            path = str(buf.value or "").strip()
            if not path:
                return None
            return os.path.basename(path)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        return None


def _is_taskbar_class(class_name: str) -> bool:
    return class_name in _TASKBAR_CLASS_NAMES


def _is_flyout_window(*, class_name: str, title: str) -> bool:
    if title.strip() in _FLYOUT_TITLES:
        return True
    return class_name in _FLYOUT_CLASS_NAMES


def _is_desktop_shell_class(class_name: str | None) -> bool:
    return str(class_name or "").strip() in DESKTOP_SHELL_CLASS_NAMES


def is_desktop_shell_click_window(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> bool:
    """True when ``click_window`` is Progman / WorkerW (desktop icon host)."""
    info = (
        click_window
        if isinstance(click_window, ClickWindowInfo)
        else ClickWindowInfo.from_dict(click_window) if isinstance(click_window, dict) else None
    )
    if info is None:
        return False
    return _is_desktop_shell_class(info.class_name)


def _hwnd_is_visible(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    try:
        return bool(ctypes.windll.user32.IsWindowVisible(int(hwnd)))
    except Exception:
        return False


def _live_hwnd_usable_for_match(
    live: WindowInfo,
    *,
    require_visible: bool = True,
) -> bool:
    """Reject hidden or zero-size hwnds so matching can fall through.

    ``require_visible`` is for the recorded-hwnd path. Top-level snapshot
    candidates are already ``IsWindowVisible``-filtered.
    """
    if int(live.width) <= 0 or int(live.height) <= 0:
        return False
    if live.is_minimized:
        # Minimized apps still match (on-screen prep restores them); desktop
        # shell should never be iconic for icon FindAll.
        return not _is_desktop_shell_class(live.class_name)
    if require_visible and not _hwnd_is_visible(int(live.hwnd)):
        return False
    return True


def _desktop_shell_process_ok(
    recorded_process: str,
    live_process: str | None,
) -> bool:
    """Explorer desktop hosts share explorer.exe when a process name is known."""
    if not recorded_process:
        return True
    live = (live_process or "").lower()
    if not live:
        # snapshot_top_level_windows may omit process until attach; class match
        # is enough for Progman/WorkerW equivalence.
        return True
    return live == recorded_process


def _click_window_from_window_info(win: WindowInfo) -> ClickWindowInfo:
    class_name = _window_class_name(win.hwnd)
    title = win.title or ""
    return ClickWindowInfo(
        hwnd=int(win.hwnd),
        title=title,
        process_name=_process_name_for_pid(win.pid),
        left=int(win.left),
        top=int(win.top),
        width=int(win.width),
        height=int(win.height),
        is_maximized=bool(win.is_maximized),
        is_taskbar=_is_taskbar_class(class_name),
        is_flyout=_is_flyout_window(class_name=class_name, title=title),
        class_name=class_name,
    )


def _hwnd_still_valid(hwnd: int) -> bool:
    if os.name != "nt" or hwnd == 0:
        return False
    try:
        return bool(ctypes.windll.user32.IsWindow(int(hwnd)))
    except Exception:
        return False


def _window_info_from_hwnd(hwnd: int) -> WindowInfo | None:
    if not _hwnd_still_valid(hwnd):
        return None
    user32 = ctypes.windll.user32
    length = user32.GetWindowTextLengthW(int(hwnd))
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(int(hwnd), buf, length + 1)
    title = buf.value.strip()
    try:
        from ctypes import wintypes

        rect = wintypes.RECT()
        user32.GetWindowRect(int(hwnd), ctypes.byref(rect))
        left, top = int(rect.left), int(rect.top)
        width = int(rect.right - rect.left)
        height = int(rect.bottom - rect.top)
    except Exception:
        return None
    pid = _pid_for_hwnd(int(hwnd))
    class_name = _window_class_name(int(hwnd))
    process_name = (
        _process_name_for_pid(pid)
        if _is_flyout_window(class_name=class_name, title=title)
        else None
    )
    return _make_window_info(
        hwnd=int(hwnd),
        title=title,
        pid=pid,
        left=left,
        top=top,
        width=width,
        height=height,
        is_minimized=_is_iconic(int(hwnd)),
        is_maximized=_is_zoomed(int(hwnd)),
        class_name=class_name,
        process_name=process_name,
    )


def resolve_click_window(x: int, y: int) -> ClickWindowInfo | None:
    """Return the press-time window under ``(x, y)`` for ROI / replay matching.

    Uses :func:`window_at_point` (root under the point). Taskbar and shell flyouts
    keep their own rects — do not replace with a later Explorer/owner window.
    """
    win = window_at_point(int(x), int(y))
    if win is None:
        return None
    return _click_window_from_window_info(win)


def sample_foreground_click_window() -> ClickWindowInfo | None:
    """Best-effort foreground window identity for replay miss diagnostics.

    Always resolves ``process_name`` (unlike the raw hwnd probe used for flyout
    matching). Returns ``None`` off Windows or when the foreground hwnd is gone.
    """
    if os.name != "nt":
        return None
    try:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return None
    if hwnd == 0:
        return None
    win = _window_info_from_hwnd(hwnd)
    if win is None:
        return None
    return _click_window_from_window_info(win)


def find_matching_click_window(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> ClickWindowInfo | None:
    """Prefer a live match for a recorded ``click_window``; else ``None``."""
    info = (
        click_window
        if isinstance(click_window, ClickWindowInfo)
        else ClickWindowInfo.from_dict(click_window) if isinstance(click_window, dict) else None
    )
    if info is None:
        return None

    recorded_desktop = _is_desktop_shell_class(info.class_name)

    if info.hwnd and _hwnd_still_valid(info.hwnd):
        live_info = _window_info_from_hwnd(info.hwnd)
        if live_info is not None and _live_hwnd_usable_for_match(live_info):
            live_desktop = _is_desktop_shell_class(live_info.class_name)
            # Recorded desktop hwnd reused by a non-shell window: search instead.
            if not (recorded_desktop and not live_desktop):
                matched = _click_window_from_window_info(live_info)
                # Keep recorded taskbar/flyout flags when class lookup is noisy.
                if info.is_taskbar or info.is_flyout:
                    matched = ClickWindowInfo(
                        hwnd=matched.hwnd,
                        title=matched.title or info.title,
                        process_name=matched.process_name or info.process_name,
                        left=matched.left,
                        top=matched.top,
                        width=matched.width,
                        height=matched.height,
                        is_maximized=matched.is_maximized,
                        is_taskbar=info.is_taskbar or matched.is_taskbar,
                        is_flyout=info.is_flyout or matched.is_flyout,
                        class_name=matched.class_name or info.class_name,
                    )
                return matched

    # Fall back among top-level windows.
    # Untitled popups (ComboLBox): require class_name + process; never title.
    # Desktop shell (Progman/WorkerW): either class matches explorer hosts.
    # Titled windows: process + title, then closest area (class unused).
    title_key = _normalize_title(info.title)
    process_name = (info.process_name or "").lower()
    class_name = (info.class_name or "").strip()
    use_desktop_shell = recorded_desktop
    use_class_fallback = (not title_key) and bool(class_name) and not use_desktop_shell
    best: ClickWindowInfo | None = None
    best_area_delta: int | None = None
    top_level_windows = snapshot_top_level_windows()
    for win in top_level_windows:
        if not _live_hwnd_usable_for_match(win, require_visible=False):
            continue
        live_class = (win.class_name or "").strip() or (
            _window_class_name(int(win.hwnd or 0)) or ""
        ).strip()
        if use_desktop_shell:
            if not _is_desktop_shell_class(live_class):
                continue
            if not _desktop_shell_process_ok(process_name, win.process_name):
                continue
        elif use_class_fallback:
            # Prefer WindowInfo.class_name (snapshot already filled it); live
            # GetClassName can be empty for ephemeral/test hwnds.
            if live_class != class_name:
                continue
            if process_name:
                live_proc = (win.process_name or "").lower()
                if live_proc and live_proc != process_name:
                    continue
        else:
            if title_key and _normalize_title(win.title) != title_key:
                continue
            if process_name:
                live_proc = (win.process_name or "").lower()
                if live_proc and live_proc != process_name:
                    continue
        live = _click_window_from_window_info(win)
        if (
            (use_class_fallback or use_desktop_shell)
            and not (live.class_name or "").strip()
        ):
            live = ClickWindowInfo(
                hwnd=live.hwnd,
                title=live.title,
                process_name=live.process_name,
                left=live.left,
                top=live.top,
                width=live.width,
                height=live.height,
                is_maximized=live.is_maximized,
                is_taskbar=live.is_taskbar,
                is_flyout=live.is_flyout,
                class_name=live_class or class_name,
            )
        delta = abs(live.area() - info.area())
        if best is None or best_area_delta is None or delta < best_area_delta:
            best = live
            best_area_delta = delta

    if (
        best is None
        and not use_desktop_shell
        and not use_class_fallback
        and process_name
        and len(title_key) >= CLICK_WINDOW_FUZZY_TITLE_MIN_LEN
    ):
        best_fuzzy_rank: tuple[int, float, int] | None = None
        for win in top_level_windows:
            if not _live_hwnd_usable_for_match(win, require_visible=False):
                continue
            live_proc = (win.process_name or "").lower()
            if live_proc != process_name:
                continue
            live_title_key = _normalize_title(win.title)
            if not live_title_key:
                continue
            ratio = difflib.SequenceMatcher(None, title_key, live_title_key).ratio()
            if ratio < CLICK_WINDOW_FUZZY_TITLE_MIN_RATIO:
                continue
            live_class = (win.class_name or "").strip() or (
                _window_class_name(int(win.hwnd or 0)) or ""
            ).strip()
            class_matches = 1 if (class_name and live_class == class_name) else 0
            live = _click_window_from_window_info(win)
            area_delta = abs(live.area() - info.area())
            rank = (class_matches, ratio, -area_delta)
            if best_fuzzy_rank is None or rank > best_fuzzy_rank:
                best = live
                best_fuzzy_rank = rank

    # Search/Start CoreWindows often skip EnumWindows while still being the
    # foreground window (same identity). Accept that foreground when titled
    # identity matches — never process-only, to avoid grabbing a sibling.
    if best is None and not use_desktop_shell and title_key:
        fg = sample_foreground_click_window()
        if fg is not None and _foreground_matches_recorded_click_window(info, fg):
            if info.is_taskbar or info.is_flyout:
                best = ClickWindowInfo(
                    hwnd=fg.hwnd,
                    title=fg.title or info.title,
                    process_name=fg.process_name or info.process_name,
                    left=fg.left,
                    top=fg.top,
                    width=fg.width,
                    height=fg.height,
                    is_maximized=fg.is_maximized,
                    is_taskbar=info.is_taskbar or fg.is_taskbar,
                    is_flyout=info.is_flyout or fg.is_flyout,
                    class_name=fg.class_name or info.class_name,
                )
            else:
                best = fg

    return best


def _foreground_matches_recorded_click_window(
    recorded: ClickWindowInfo,
    foreground: ClickWindowInfo,
) -> bool:
    """True when foreground shares recorded titled identity (EnumWindows gap).

    Requires a non-empty recorded title. Process and class must match when the
    recorded payload has them and the live foreground reports them.
    """
    title_key = _normalize_title(recorded.title)
    if not title_key:
        return False
    if _normalize_title(foreground.title) != title_key:
        return False
    process_name = (recorded.process_name or "").lower()
    if process_name:
        live_proc = (foreground.process_name or "").lower()
        if not live_proc or live_proc != process_name:
            return False
    class_name = (recorded.class_name or "").strip()
    if class_name:
        live_class = (foreground.class_name or "").strip()
        if live_class and live_class != class_name:
            return False
    if int(foreground.width) <= 0 or int(foreground.height) <= 0:
        return False
    return True


def _bring_hwnd_foreground_best_effort(hwnd: int) -> bool:
    """Best-effort BringWindowToTop + SetForegroundWindow; never raises."""
    if os.name != "nt" or hwnd == 0:
        return False
    user32 = ctypes.windll.user32
    changed = False
    try:
        fg = int(user32.GetForegroundWindow() or 0)
    except Exception:
        fg = 0
    if fg == int(hwnd):
        return False
    try:
        if user32.BringWindowToTop(int(hwnd)):
            changed = True
    except Exception:
        pass
    try:
        if user32.SetForegroundWindow(int(hwnd)):
            changed = True
    except Exception:
        pass
    return changed


def ensure_recorded_click_window_on_screen(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Restore a minimized live match so replay can locate inside it.

    Skips desktop shell, taskbar, flyout, ComboLBox dropdowns, and weak
    identity. Does not maximize or move windows across monitors. Best-effort
    foreground only.

    Returns ``None`` when there is nothing to do (missing payload). Otherwise a
    status dict with ``status`` one of ``already_on_screen``, ``restored``,
    ``foregrounded``, ``skipped_no_match``, ``skipped_taskbar``,
    ``skipped_flyout``, ``skipped_desktop``, ``skipped_input_pane``,
    ``skipped_combolbox``.
    """
    info = (
        click_window
        if isinstance(click_window, ClickWindowInfo)
        else ClickWindowInfo.from_dict(click_window) if isinstance(click_window, dict) else None
    )
    if info is None:
        return None
    if info.is_taskbar or _is_taskbar_class(info.class_name):
        return {"status": "skipped_taskbar", "hwnd": int(info.hwnd)}
    if info.is_flyout or _is_flyout_window(
        class_name=str(info.class_name or ""), title=str(info.title or "")
    ):
        return {"status": "skipped_flyout", "hwnd": int(info.hwnd)}
    if _is_desktop_shell_class(info.class_name):
        return {"status": "skipped_desktop", "hwnd": int(info.hwnd)}
    if str(info.class_name or "").strip() in _INPUT_PANE_CLASS_NAMES:
        return {"status": "skipped_input_pane", "hwnd": int(info.hwnd)}
    # ComboLBox is ephemeral: SetForegroundWindow (or a stale HWND match to the
    # owner) dismisses the open dropdown before locate can run.
    if str(info.class_name or "").strip() == "ComboLBox":
        return {"status": "skipped_combolbox", "hwnd": int(info.hwnd)}

    hwnd_ok = bool(info.hwnd) and _hwnd_still_valid(int(info.hwnd))
    if not hwnd_ok and not _normalize_title(info.title) and not (info.class_name or "").strip():
        return {"status": "skipped_no_match"}

    live = find_matching_click_window(info)
    if live is None or not live.hwnd:
        return {"status": "skipped_no_match"}
    if live.is_taskbar or _is_taskbar_class(live.class_name):
        return {"status": "skipped_taskbar", "hwnd": int(live.hwnd)}
    if live.is_flyout or _is_flyout_window(
        class_name=str(live.class_name or ""), title=str(live.title or "")
    ):
        return {"status": "skipped_flyout", "hwnd": int(live.hwnd)}
    if _is_desktop_shell_class(live.class_name):
        return {"status": "skipped_desktop", "hwnd": int(live.hwnd)}
    if str(live.class_name or "").strip() == "ComboLBox":
        return {"status": "skipped_combolbox", "hwnd": int(live.hwnd)}

    hwnd = int(live.hwnd)
    restored = False
    if (
        _is_iconic(hwnd)
        or int(live.left) <= _MINIMIZED_COORD_THRESHOLD
        or int(live.top) <= _MINIMIZED_COORD_THRESHOLD
    ):
        _show_window(hwnd, _SW_RESTORE)
        restored = True
        time.sleep(WINDOW_SETTLE_DELAY_S)

    foregrounded = _bring_hwnd_foreground_best_effort(hwnd)
    if foregrounded and not restored:
        time.sleep(WINDOW_SETTLE_DELAY_S)

    if restored:
        return {"status": "restored", "hwnd": hwnd}
    if foregrounded:
        return {"status": "foregrounded", "hwnd": hwnd}
    return {"status": "already_on_screen", "hwnd": hwnd}


def ensure_recorded_click_window_maximized(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Maximize the live match when recording had ``is_maximized``.

    Replay precondition only: does nothing when the recorded window was not
    maximized. Uses hwnd matching (not title+LLM ``maximize_windows``).

    Returns ``None`` when there is no maximize precondition. Otherwise returns a
    status dict with ``status`` one of ``already_maximized``, ``maximized``,
    ``skipped_no_match``, ``skipped_taskbar``, ``skipped_flyout``.
    """
    info = (
        click_window
        if isinstance(click_window, ClickWindowInfo)
        else ClickWindowInfo.from_dict(click_window) if isinstance(click_window, dict) else None
    )
    if info is None or not info.is_maximized:
        return None
    if info.is_taskbar:
        return {"status": "skipped_taskbar", "hwnd": int(info.hwnd)}
    if info.is_flyout:
        return {"status": "skipped_flyout", "hwnd": int(info.hwnd)}
    if _is_desktop_shell_class(info.class_name):
        return {"status": "skipped_desktop", "hwnd": int(info.hwnd)}

    # find_matching_click_window falls back to nearest area when title and class
    # are both blank; refuse that path so we never maximize a random window.
    hwnd_ok = bool(info.hwnd) and _hwnd_still_valid(int(info.hwnd))
    if not hwnd_ok and not _normalize_title(info.title) and not (info.class_name or "").strip():
        return {"status": "skipped_no_match"}

    live = find_matching_click_window(info)
    if live is None or not live.hwnd:
        return {"status": "skipped_no_match"}
    if live.is_taskbar:
        return {"status": "skipped_taskbar", "hwnd": int(live.hwnd)}
    if live.is_flyout:
        return {"status": "skipped_flyout", "hwnd": int(live.hwnd)}
    if _is_desktop_shell_class(live.class_name):
        return {"status": "skipped_desktop", "hwnd": int(live.hwnd)}

    hwnd = int(live.hwnd)
    if _is_zoomed(hwnd):
        return {"status": "already_maximized", "hwnd": hwnd}

    if _is_iconic(hwnd):
        _show_window(hwnd, _SW_RESTORE)
    _show_window(hwnd, _SW_MAXIMIZE)
    time.sleep(WINDOW_SETTLE_DELAY_S)
    return {"status": "maximized", "hwnd": hwnd}


def _clip_xywh_to_image(
    rect: RectXywh,
    *,
    image_w: int,
    image_h: int,
) -> RectXywh | None:
    x, y, w, h = (int(v) for v in rect)
    x2 = x + w
    y2 = y + h
    x = max(0, min(x, image_w))
    y = max(0, min(y, image_h))
    x2 = max(0, min(x2, image_w))
    y2 = max(0, min(y2, image_h))
    w = x2 - x
    h = y2 - y
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def _click_window_info(
    click_window: ClickWindowInfo | dict[str, Any] | None,
) -> ClickWindowInfo | None:
    if click_window is None:
        return None
    if isinstance(click_window, ClickWindowInfo):
        return click_window
    if isinstance(click_window, dict):
        return ClickWindowInfo.from_dict(click_window)
    return None


def _recorded_click_window_local_xywh(
    click_window: ClickWindowInfo | dict[str, Any],
    info: ClickWindowInfo,
    *,
    monitor_offset: tuple[int, int],
) -> RectXywh:
    """Image-local xywh from the recorded payload only (no live geometry)."""
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    # Recorded payload may already be image-local (``rect``) with offset (0,0),
    # or screen-space left/top when rebuilt without going through to_local_payload.
    if isinstance(click_window, dict) and isinstance(click_window.get("rect"), (list, tuple)):
        return info.screen_rect()
    return (
        int(info.left) - ox,
        int(info.top) - oy,
        int(info.width),
        int(info.height),
    )


def resolve_recorded_ocr_roi_local(
    click_window: ClickWindowInfo | dict[str, Any] | None,
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int] = (0, 0),
) -> RectXywh | None:
    """Image-local xywh from the recorded ``click_window`` only (never live).

    Used to decide whether recorded landmark centers sit outside the window
    before cropping live YOLO. Returns ``None`` when missing or no image overlap.
    """
    if click_window is None or image_w <= 0 or image_h <= 0:
        return None
    info = _click_window_info(click_window)
    if info is None:
        return None
    local = _recorded_click_window_local_xywh(
        click_window, info, monitor_offset=monitor_offset
    )
    return _clip_xywh_to_image(local, image_w=image_w, image_h=image_h)


def resolve_live_ocr_roi_local(
    click_window: ClickWindowInfo | dict[str, Any] | None,
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int] = (0, 0),
) -> RectXywh | None:
    """Image-local xywh from a live window match only (never the recorded rect).

    Returns ``None`` when ``click_window`` is missing, no live match exists, or
    the live window does not intersect the image. Callers that must not YOLO a
    stale recorded rect should use this instead of :func:`resolve_ocr_roi_local`.
    """
    if click_window is None or image_w <= 0 or image_h <= 0:
        return None
    info = _click_window_info(click_window)
    if info is None:
        return None
    live = find_matching_click_window(info)
    if live is None:
        return None
    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    local = (
        int(live.left) - ox,
        int(live.top) - oy,
        int(live.width),
        int(live.height),
    )
    return _clip_xywh_to_image(local, image_w=image_w, image_h=image_h)


def resolve_ocr_roi_local(
    click_window: ClickWindowInfo | dict[str, Any] | None,
    *,
    image_w: int,
    image_h: int,
    monitor_offset: tuple[int, int] = (0, 0),
) -> RectXywh | None:
    """Image-local xywh ROI for OCR/enhance gating, or ``None`` to leave ungated.

    Prefers a live window match (screen rect → local via ``monitor_offset``).
    Falls back to the recorded local ``rect`` / screen fields. Maximized and
    near-full-screen windows still return their clipped rect. Returns ``None``
    only when ``click_window`` is missing or the window does not intersect the image.
    """
    if click_window is None or image_w <= 0 or image_h <= 0:
        return None

    info = _click_window_info(click_window)
    if info is None:
        return None

    ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
    live = find_matching_click_window(info)
    if live is not None:
        local = (
            int(live.left) - ox,
            int(live.top) - oy,
            int(live.width),
            int(live.height),
        )
    else:
        local = _recorded_click_window_local_xywh(
            click_window, info, monitor_offset=monitor_offset
        )

    return _clip_xywh_to_image(local, image_w=image_w, image_h=image_h)
