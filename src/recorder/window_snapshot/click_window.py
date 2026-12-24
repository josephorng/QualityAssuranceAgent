"""Match the recorded click window against live windows."""

from __future__ import annotations

import ctypes
import difflib
import os
from typing import Any
from src.recorder.window_snapshot._constants import (
    CLICK_WINDOW_FUZZY_TITLE_MIN_LEN,
    CLICK_WINDOW_FUZZY_TITLE_MIN_RATIO,
)
from src.recorder.window_snapshot.types import (
    WindowInfo,
    ClickWindowInfo,
    _normalize_class_name,
    _normalize_title,
)
from src.recorder.window_snapshot.win32 import (
    _window_class_name,
    _process_name_for_pid,
    _is_taskbar_class,
    _is_flyout_window,
    _is_desktop_shell_class,
    _hwnd_is_visible,
    _hwnd_still_valid,
)
from src.recorder.window_snapshot.snapshot import (
    snapshot_top_level_windows,
    window_at_point,
    _window_info_from_hwnd,
)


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
            if _normalize_class_name(live_class) != _normalize_class_name(class_name):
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
            class_matches = (
                1
                if (
                    class_name
                    and _normalize_class_name(live_class)
                    == _normalize_class_name(class_name)
                )
                else 0
            )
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
    class_name = _normalize_class_name(recorded.class_name or "")
    if class_name:
        live_class = _normalize_class_name(foreground.class_name or "")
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
