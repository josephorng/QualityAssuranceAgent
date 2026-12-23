"""Caption button bounds (DWM or fallback) and WM_NCHITTEST sampling."""

from __future__ import annotations

import ctypes
import os
from src.recorder.window_snapshot._constants import (
    _MINIMIZED_COORD_THRESHOLD,
    _DWMWA_CAPTION_BUTTON_BOUNDS,
    _FALLBACK_CAPTION_BUTTON_WIDTH,
    _FALLBACK_CAPTION_BUTTON_COUNT,
    _FALLBACK_CAPTION_HEIGHT,
    _CAPTION_HIT_SLACK_PX,
    CaptionBounds,
)
from src.recorder.window_snapshot.types import (
    WindowInfo,
)
from src.recorder.window_snapshot.win32 import (
    _sm_cycaption,
    _is_flyout_window,
    _hwnd_still_valid,
)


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
