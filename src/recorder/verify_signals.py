"""Changed-only signals stored beside the window-list verify predicate.

Light reads (foreground, window under the cursor, clipboard, caret) run with
the window snapshot, off the mouse hook. UI Automation runs only for the click,
type, scroll, or drag step that needs it, and again on replay only when the
recorded predicate contains that field.

Scroll position prefers RangeValue raw ``Value`` on a ScrollBar host (stored
under ``scroll`` with ``scroll_source=range_value``, Min/Max ignored). When no
RangeValue is present, ValuePattern ``CurrentValue`` on the ScrollBar host is
used (``scroll_source=value_pattern``; old WinForms bars store position there).
When neither is present, ScrollPattern ``vertical`` / ``horizontal`` percents
are used (``scroll_source=scroll_pattern``).
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import wintypes
from collections.abc import Sequence
from typing import Any, Callable

from src.recorder.focus_point import (
    _CLSID_CUIAutomation,
    _CLSCTX_INPROC_SERVER,
    _COINIT_MULTITHREADED,
    _IID_IUIAutomation,
    _S_FALSE,
    _S_OK,
    _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX,
    _UIA_GET_FOCUSED_ELEMENT_INDEX,
    _bstr_to_str,
    _com_release,
    _com_vtable,
    _guid_from_string,
    _uia_current_bstr,
)
from src.recorder.uia_thread import skip_if_caller_gave_up
from src.recorder.window_snapshot import (
    ClickWindowInfo,
    WindowInfo,
    _pid_for_hwnd,
    _process_name_for_pid,
    _window_class_name,
    _window_info_from_hwnd,
    snapshot_top_level_windows,
    window_at_point,
)

_AGENT_APP_WINDOW_TITLE = "電腦使用代理"
_CLIPBOARD_MAX_CHARS = 4000
_SCROLL_TOLERANCE_PERCENT = 0.0
_SCROLL_CHANGE_PERCENT = 0.5
_UIA_PARENT_WALK_CONTROL = 4
_UIA_PARENT_WALK_SCROLL = 8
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


# Recent successful scroll reads, by where the pointer was. The shared UIA
# worker can be backlogged for many seconds, so a read issued at the exact
# gesture moment may time out, while idle hover probes keep completing. Any
# completed read near a gesture's press/release point is a valid sample of that
# bar, whoever asked for it.
_SCROLL_OBS_MAX = 48
SCROLL_OBS_RADIUS_PX = 48
_scroll_obs: list[
    tuple[float, tuple[int, int], dict[str, float], str | None, dict[str, Any] | None]
] = []
_scroll_obs_lock = threading.Lock()


def note_scroll_observation(
    cursor_xy: tuple[int, int] | None,
    axes: dict[str, float],
    source: str | None,
    target: dict[str, Any] | None = None,
    at: float | None = None,
) -> None:
    """Remember a completed scroll read made at ``cursor_xy``.

    ``target`` is the scrollbar part's EFP-shaped payload (name, control type,
    bbox, parents with the ScrollBar host bbox) when the read landed on one.
    ``at`` is when the value was sampled; the target climb that follows can
    take hundreds of ms, so stamping afterwards would push a read taken just
    before a press to just after it.
    """
    if cursor_xy is None or not axes:
        return
    entry = (
        time.time() if at is None else float(at),
        (int(cursor_xy[0]), int(cursor_xy[1])),
        dict(axes),
        source,
        dict(target) if isinstance(target, dict) and target else None,
    )
    with _scroll_obs_lock:
        _scroll_obs.append(entry)
        if len(_scroll_obs) > _SCROLL_OBS_MAX:
            del _scroll_obs[: len(_scroll_obs) - _SCROLL_OBS_MAX]


_SCROLL_OBS_BAR_THICKNESS_PX = 8


def _scroll_obs_near(
    xy: tuple[int, int],
    point: tuple[int, int],
    got: dict[str, float],
    radius_px: int,
) -> bool:
    dx = abs(xy[0] - int(point[0]))
    dy = abs(xy[1] - int(point[1]))
    if dx <= radius_px and dy <= radius_px:
        return True
    # A long bar: a horizontal read on the same row (or a vertical read in the
    # same column) is still the same bar, wherever along it the pointer was.
    if set(got) == {"horizontal"} and dy <= _SCROLL_OBS_BAR_THICKNESS_PX:
        return True
    if set(got) == {"vertical"} and dx <= _SCROLL_OBS_BAR_THICKNESS_PX:
        return True
    return False


def latest_scroll_observation(
    points: list[tuple[int, int]],
    *,
    not_before: float | None = None,
    not_after: float | None = None,
    axes: set[str] | None = None,
    radius_px: int = SCROLL_OBS_RADIUS_PX,
    prefer_source: str | None = None,
) -> tuple[dict[str, float], str | None, tuple[int, int], dict[str, Any] | None] | None:
    """Newest completed scroll read near any of ``points``.

    ``not_before`` / ``not_after`` bound the read time (epoch seconds).
    ``axes`` keeps only reads that share an axis.
    ``prefer_source`` first looks for a read taken with that ``scroll_source``
    (so an after value is comparable with the before value), then falls back to
    the newest read of any source.
    Returns ``(axes, source, read_xy, scrollbar_target)``.
    """
    if not points:
        return None
    with _scroll_obs_lock:
        entries = list(_scroll_obs)
    wanted_source = (
        prefer_source.strip() if isinstance(prefer_source, str) and prefer_source.strip() else None
    )
    passes: list[str | None] = [wanted_source, None] if wanted_source else [None]
    for source_filter in passes:
        for stamp, xy, got, source, target in reversed(entries):
            if not_after is not None and stamp > not_after:
                continue
            if not_before is not None and stamp < not_before:
                break
            if axes and not (axes & set(got)):
                continue
            if source_filter is not None and source != source_filter:
                continue
            if any(_scroll_obs_near(xy, p, got, radius_px) for p in points):
                return dict(got), source, xy, (dict(target) if target else None)
    return None


def _scroll_target_payload(
    automation: ctypes.c_void_p,
    element: ctypes.c_void_p,
) -> dict[str, Any] | None:
    """EFP-shaped payload for a scrollbar part under the point, else ``None``.

    Cheap gate first (type / Name), so grid cells pay no parent climb.
    """
    try:
        from src.recorder import uia_probe as probe

        control_type = probe.control_type_token_from_id(
            probe._element_control_type(element)
        )
        name = str(probe._element_current_name(element) or "").strip()
        if not (
            control_type in {"thumb", "scrollbar"}
            or probe.is_winforms_scrollbar_thumb_efp_name(name)
            or probe.is_uia_scrollbar_line_button_part(automation_id=None, name=name)
        ):
            return None
        payload: dict[str, Any] = {}
        probe._apply_efp_leaf_fields(payload, element, automation)
        if not probe.efp_payload_is_scrollbar_part(payload):
            return None
        if probe.efp_scrollbar_parent_bbox_xywh(payload) is None:
            return None
        return payload
    except Exception:
        return None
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


def _normalize_title(title: str) -> str:
    return " ".join(str(title or "").strip().lower().split())


def make_identity(
    class_name: str | None,
    title: str | None,
    process_name: str | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "class_name": str(class_name or "").strip(),
        "title": str(title or "").strip(),
    }
    process = str(process_name or "").strip()
    if process:
        entry["process_name"] = process
    return entry


def identity_from_window(win: WindowInfo | None) -> dict[str, Any] | None:
    if win is None:
        return None
    process = win.process_name or _process_name_for_pid(win.pid)
    return make_identity(win.class_name, win.title, process)


def identity_from_click_window(info: ClickWindowInfo | None) -> dict[str, Any] | None:
    if info is None:
        return None
    return make_identity(info.class_name, info.title, info.process_name)


def _is_agent_identity(identity: dict[str, Any] | None) -> bool:
    if not isinstance(identity, dict):
        return False
    return str(identity.get("title") or "").strip() == _AGENT_APP_WINDOW_TITLE


def identities_equal(left: Any, right: Any) -> bool:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return left is None and right is None
    return (
        str(left.get("class_name") or "").strip() == str(right.get("class_name") or "").strip()
        and _normalize_title(str(left.get("title") or ""))
        == _normalize_title(str(right.get("title") or ""))
        and str(left.get("process_name") or "").strip()
        == str(right.get("process_name") or "").strip()
    )


def identity_matches_recorded(recorded: Any, live: Any) -> bool:
    """Replay match is class and process. Title is not compared.

    A blank recorded class or process matches any live value. An entry with
    neither does not match.
    """
    if not isinstance(recorded, dict) or not isinstance(live, dict):
        return False
    recorded_class = str(recorded.get("class_name") or "").strip()
    live_class = str(live.get("class_name") or "").strip()
    recorded_process = str(recorded.get("process_name") or "").strip()
    live_process = str(live.get("process_name") or "").strip()
    if not recorded_class and not recorded_process:
        return False
    if recorded_class and recorded_class != live_class:
        return False
    if recorded_process and recorded_process != live_process:
        return False
    return True


def _foreground_identity() -> dict[str, Any] | None:
    if os.name != "nt":
        return None
    try:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return None
    if hwnd == 0:
        return None
    return identity_from_window(_window_info_from_hwnd(hwnd))


def _foreground_window_rect() -> list[int] | None:
    """Screen LTRB of the foreground window. Display-only; not a verify field."""
    if os.name != "nt":
        return None
    try:
        hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return None
    if hwnd == 0:
        return None
    win = _window_info_from_hwnd(hwnd)
    if win is None or win.width <= 0 or win.height <= 0:
        return None
    return [
        int(win.left),
        int(win.top),
        int(win.left + win.width),
        int(win.top + win.height),
    ]


def sample_debug_foreground_rect() -> list[int] | None:
    """Screen LTRB of the foreground window for report screenshot overlays only."""
    return _foreground_window_rect()


def _point_identity(cursor_xy: tuple[int, int] | None) -> dict[str, Any] | None:
    if cursor_xy is None:
        return None
    try:
        win = window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
    except Exception:
        return None
    return identity_from_window(win)


def _positive_hwnd(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    try:
        hwnd = int(value)
    except (TypeError, ValueError):
        return 0
    return hwnd if hwnd > 0 else 0


def _root_hwnd(hwnd: Any) -> int:
    """Top-level owner of a native handle. 0 when the handle is missing."""
    native = _positive_hwnd(hwnd)
    if not native or os.name != "nt":
        return native
    try:
        root = int(ctypes.windll.user32.GetAncestor(native, _GA_ROOT))
    except Exception:
        return native
    return root if root else native


def _point_window_hwnd(cursor_xy: tuple[int, int] | None) -> int:
    """Root hwnd of the window under the cursor. 0 when it cannot be read."""
    if cursor_xy is None:
        return 0
    try:
        win = window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
    except Exception:
        return 0
    if win is None:
        return 0
    return _positive_hwnd(getattr(win, "hwnd", 0))


def _store_point_window_hwnd(
    sample: dict[str, Any],
    cursor_xy: tuple[int, int] | None,
) -> None:
    hwnd = _point_window_hwnd(cursor_xy)
    if hwnd:
        sample["point_window_hwnd"] = hwnd


def _read_clipboard() -> str | None:
    """Read clipboard text. A clipboard owner can block, so give up quickly."""
    import threading

    result: list[str | None] = []

    def _read() -> None:
        try:
            import pyperclip

            text = pyperclip.paste()
        except Exception:
            result.append(None)
            return
        if text is None:
            result.append("")
            return
        value = str(text)
        if len(value) > _CLIPBOARD_MAX_CHARS:
            value = value[:_CLIPBOARD_MAX_CHARS]
        result.append(value)

    worker = threading.Thread(target=_read, name="verify-clipboard", daemon=True)
    worker.start()
    worker.join(0.25)
    if not result:
        return None
    return result[0]


def _caret_snapshot() -> dict[str, Any] | None:
    if os.name != "nt":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        thread_id = user32.GetWindowThreadProcessId(hwnd, None)
        if not thread_id:
            return None
        from src.recorder.focus_point import _GUITHREADINFO

        info = _GUITHREADINFO()
        info.cbSize = ctypes.sizeof(_GUITHREADINFO)
        if not user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)):
            return None
        if not info.hwndCaret:
            return None
        client = info.rcCaret
        if client.right <= client.left or client.bottom <= client.top:
            return None
        top_left = wintypes.POINT(client.left, client.top)
        bottom_right = wintypes.POINT(client.right, client.bottom)
        if not user32.ClientToScreen(info.hwndCaret, ctypes.byref(top_left)):
            return None
        if not user32.ClientToScreen(info.hwndCaret, ctypes.byref(bottom_right)):
            return None
        hwnd = int(info.hwndCaret)
        return {
            "rect": [
                int(top_left.x),
                int(top_left.y),
                int(bottom_right.x),
                int(bottom_right.y),
            ],
            "hwnd": hwnd,
            "class_name": _window_class_name(hwnd).strip(),
            "process_name": (_process_name_for_pid(_pid_for_hwnd(hwnd)) or "").strip(),
        }
    except Exception:
        return None


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def _kernel32_fn(name: str, restype: Any, *argtypes: Any) -> Callable[..., Any]:
    # Bind a private prototype. Setting argtypes on the shared kernel32 DLL
    # would change every other caller in the process.
    prototype = ctypes.WINFUNCTYPE(restype, *argtypes)
    return prototype((name, ctypes.windll.kernel32))


def _process_names_by_pid() -> dict[int, str]:
    if os.name != "nt":
        return {}
    create_snapshot = _kernel32_fn(
        "CreateToolhelp32Snapshot",
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
    )
    process_first = _kernel32_fn(
        "Process32FirstW",
        wintypes.BOOL,
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESSENTRY32W),
    )
    process_next = _kernel32_fn(
        "Process32NextW",
        wintypes.BOOL,
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESSENTRY32W),
    )
    close_handle = _kernel32_fn("CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    snapshot = create_snapshot(_TH32CS_SNAPPROCESS, 0)
    invalid = int(wintypes.HANDLE(-1).value)
    if not snapshot or int(snapshot) == invalid:
        return {}
    names: dict[int, str] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if not process_first(snapshot, ctypes.byref(entry)):
            return {}
        while True:
            pid = int(entry.th32ProcessID)
            name = str(entry.szExeFile or "").strip()
            if pid > 0 and name:
                names[pid] = name
            entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            if not process_next(snapshot, ctypes.byref(entry)):
                break
    except Exception:
        return names
    finally:
        close_handle(snapshot)
    return names


def capture_fast_signals(
    *,
    cursor_xy: tuple[int, int] | None = None,
    include_foreground: bool = True,
    include_caret: bool = True,
) -> dict[str, Any]:
    """Foreground, caret, and optional window-under-point.

    No clipboard and no UI Automation. Safe to run on the pre-click thread.
    """
    sample: dict[str, Any] = {}
    if include_foreground:
        sample["foreground"] = _foreground_identity()
        # Sibling of identity. signal_verify_fields never copies this key.
        sample["foreground_rect"] = _foreground_window_rect()
    if cursor_xy is not None:
        sample["point_window"] = _point_identity(cursor_xy)
        _store_point_window_hwnd(sample, cursor_xy)
    if include_caret:
        sample["caret"] = _caret_snapshot()
    return sample


@skip_if_caller_gave_up
def capture_slow_signals(
    cursor_xy: tuple[int, int] | None,
) -> dict[str, Any]:
    """Clipboard and a throttled UI Automation sample.

    Clipboard owners and UI Automation providers can stall, so this stays off
    the mouse hook and off the window-list refresh.

    Open ``ComboLBox`` samples never keep ``combo_value`` (hover would poison
    the next list-pick before and the previous step's sealed after).
    """
    sample: dict[str, Any] = {}
    text = _read_clipboard()
    if text is not None:
        sample["clipboard"] = text
    try:
        sample.update(
            read_uia_fields(
                cursor_xy=cursor_xy,
                want_control=cursor_xy is not None,
                want_focused=True,
                want_scroll=cursor_xy is not None,
                want_combo=cursor_xy is not None,
                want_scroll_host=cursor_xy is not None,
            )
        )
    except Exception:
        pass
    if cursor_xy is not None:
        point = _point_identity(cursor_xy)
        if isinstance(point, dict) and point:
            sample["point_window"] = point
        _store_point_window_hwnd(sample, cursor_xy)
    sample = strip_combo_if_combolbox(sample) or sample
    note_committed_combo_from_signals(sample)
    return sample


def capture_step_signals(
    *,
    cursor_xy: tuple[int, int] | None,
    kind: str | None,
    uia_reader: UiaReader | None = None,
) -> dict[str, Any]:
    """After-settle sample. UI Automation runs only for click, type, or scroll."""
    sample = capture_fast_signals(cursor_xy=cursor_xy)
    text = _read_clipboard()
    if text is not None:
        sample["clipboard"] = text
    if kind in CLICK_KINDS or kind in TYPE_KINDS or kind in SCROLL_POSITION_KINDS:
        reader = uia_reader or read_uia_for_kind
        try:
            extra = reader(kind, cursor_xy)
        except Exception:
            extra = {}
        if isinstance(extra, dict):
            sample.update(extra)
    sample = strip_combo_if_combolbox(sample) or sample
    note_committed_combo_from_signals(sample)
    return sample


def read_uia_for_kind(
    kind: str | None,
    cursor_xy: tuple[int, int] | None,
) -> dict[str, Any]:
    if kind in CLICK_KINDS:
        # Scroll is read after a click too (the before sample already reads it
        # on every press). A bar the EFP walk cannot see (Explorer's own-drawn
        # scrollbar reports as ``list``) is then still verified by outcome:
        # ``signal_verify_fields`` asserts a click's scroll only when it moved.
        return read_uia_fields(
            cursor_xy=cursor_xy,
            want_control=True,
            want_focused=True,
            want_scroll=True,
            want_combo=True,
            want_scroll_host=True,
        )
    if kind in TYPE_KINDS:
        return read_uia_fields(
            cursor_xy=cursor_xy,
            want_control=False,
            want_focused=True,
            want_scroll=False,
        )
    if kind in SCROLL_POSITION_KINDS:
        return read_uia_fields(
            cursor_xy=cursor_xy,
            want_control=False,
            want_focused=False,
            want_scroll=True,
            want_scroll_host=True,
        )
    return {}


def _cursor_xy() -> tuple[int, int] | None:
    try:
        import pyautogui

        pos = pyautogui.position()
        return int(pos.x), int(pos.y)
    except Exception:
        return None


def capture_replay_after_signals(
    recorded: dict[str, Any],
    press_point_window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read only the after-values the recorded predicate actually asserts.

    ``click_window`` is compared to ``press_point_window``, the root window under
    the cursor immediately before the replay click. This does not call
    ``WindowFromPoint`` again after the step settles.
    """
    need_foreground = isinstance(recorded.get("foreground"), dict)
    need_point = isinstance(recorded.get("click_window"), dict)
    need_clipboard = "clipboard" in recorded
    need_caret = _caret_verify_identity(recorded.get("caret")) is not None
    need_focused = isinstance(recorded.get("focused"), dict) and bool(recorded["focused"])
    need_scroll = _has_scroll_assertion(recorded.get("scroll"))
    need_combo = _has_combo_value_assertion(recorded.get("combo_value"))
    need_expand = _has_expand_state_assertion(recorded.get("expand_state"))
    cursor = _cursor_xy() if (need_scroll or need_combo or need_focused or need_expand) else None
    if need_combo and cursor is None:
        cursor = last_combo_pin_xy()
    # Scroll verify must use the drag pin: after a track-end drag the cursor can
    # sit on an overlay (e.g. Chrome PiP) while the pin still names the bar.
    scroll_xy = last_scroll_pin_xy() if need_scroll else None
    # The recorded host element is read first; the pin above is the fallback.
    recorded_host = recorded.get("scroll_host") if need_scroll else None
    scroll_host_kwargs: dict[str, Any] = (
        {"scroll_host": recorded_host}
        if isinstance(recorded_host, dict) and recorded_host
        else {}
    )
    sample: dict[str, Any] = {}
    if need_foreground or need_caret:
        sample.update(
            capture_fast_signals(
                cursor_xy=None,
                include_foreground=need_foreground,
                include_caret=need_caret,
            )
        )
    if need_point and isinstance(press_point_window, dict) and press_point_window:
        sample["point_window"] = press_point_window
    if need_clipboard:
        text = _read_clipboard()
        if text is not None:
            sample["clipboard"] = text
    if need_focused or need_scroll or need_combo or need_expand:
        focused_combo_xy = cursor
        if need_scroll and (need_focused or need_combo or need_expand) and scroll_xy is not None and (
            focused_combo_xy is None or tuple(scroll_xy) != tuple(focused_combo_xy)
        ):
            if need_focused or need_combo or need_expand:
                sample.update(
                    read_uia_fields(
                        cursor_xy=focused_combo_xy,
                        want_control=need_expand,
                        want_focused=need_focused,
                        want_scroll=False,
                        want_combo=need_combo,
                    )
                )
            sample.update(
                read_uia_fields(
                    cursor_xy=scroll_xy,
                    want_control=False,
                    want_focused=False,
                    want_scroll=True,
                    want_combo=False,
                    **scroll_host_kwargs,
                )
            )
        else:
            uia_xy = scroll_xy if need_scroll and scroll_xy is not None else focused_combo_xy
            sample.update(
                read_uia_fields(
                    cursor_xy=uia_xy,
                    want_control=need_expand,
                    want_focused=need_focused,
                    want_scroll=need_scroll,
                    want_combo=need_combo,
                    **(scroll_host_kwargs if need_scroll else {}),
                )
            )
    # Under an open ComboLBox, UIA ValuePattern reflects the hovered item, not the
    # committed value (same reason the recorder strips it). Treat as not committed.
    if need_combo and cursor is not None:
        live_win = window_at_point(int(cursor[0]), int(cursor[1]))
        if getattr(live_win, "class_name", None) == _COMBOBOX_WINDOW_CLASS:
            sample.pop("combo_value", None)
            sample.pop("combo_name", None)
    return sample


def predicate_has_signal_assertions(predicate: dict[str, Any] | None) -> bool:
    if not isinstance(predicate, dict):
        return False
    if isinstance(predicate.get("foreground"), dict) and predicate["foreground"]:
        return True
    if isinstance(predicate.get("click_window"), dict) and predicate["click_window"]:
        return True
    if "clipboard" in predicate:
        return True
    if _caret_verify_identity(predicate.get("caret")) is not None:
        return True
    if isinstance(predicate.get("focused"), dict) and predicate["focused"]:
        return True
    if _has_scroll_assertion(predicate.get("scroll")):
        return True
    if _has_combo_value_assertion(predicate.get("combo_value")):
        return True
    if _has_expand_state_assertion(predicate.get("expand_state")):
        return True
    return False


def predicate_has_ready_assertions(predicate: dict[str, Any] | None) -> bool:
    """True when ``window_verify.ready`` has caret and/or focused readiness checks."""
    if not isinstance(predicate, dict):
        return False
    ready = predicate.get("ready")
    return predicate_has_signal_assertions(ready if isinstance(ready, dict) else None)


def split_window_verify_ready(
    predicate: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split ``ready`` (pre-act) from the post-act remainder of a verify predicate."""
    if not isinstance(predicate, dict) or not predicate:
        return {}, {}
    ready_raw = predicate.get("ready")
    ready = dict(ready_raw) if isinstance(ready_raw, dict) else {}
    post = {key: value for key, value in predicate.items() if key != "ready"}
    return ready, post


#: Set on ``signals_before`` when no live focused read confirmed the field the
#: step types into; ``text_input_ready_fields`` then omits ``ready.focused``.
READY_FOCUSED_UNVERIFIED_KEY = "ready_focused_unverified"


def text_input_ready_fields(before: dict[str, Any] | None) -> dict[str, Any]:
    """Pre-type readiness from ``signals_before`` only.

    Returns a ``ready`` body with optional ``caret`` (class + process) and
    ``focused`` (name only). Empty when neither qualifies.
    """
    if not isinstance(before, dict):
        return {}
    fields: dict[str, Any] = {}
    caret_id = _caret_verify_identity(before.get("caret"))
    if caret_id is not None:
        fields["caret"] = caret_id
    focused = before.get("focused")
    if isinstance(focused, dict) and not before.get(READY_FOCUSED_UNVERIFIED_KEY):
        name = str(focused.get("name") or "").strip()
        if name:
            foreground = before.get("foreground")
            foreground_title = ""
            if isinstance(foreground, dict):
                foreground_title = _normalize_title(
                    str(foreground.get("title") or "")
                )
            if not foreground_title or _normalize_title(name) != foreground_title:
                fields["focused"] = {"name": name}
    return fields


def _caret_verify_identity(caret: Any) -> dict[str, str] | None:
    """Class name and executable of the caret window. Both are required."""
    if not isinstance(caret, dict):
        return None
    class_name = str(caret.get("class_name") or "").strip()
    process_name = str(caret.get("process_name") or "").strip()
    if not class_name or not process_name:
        return None
    return {"class_name": class_name, "process_name": process_name}


def _caret_hwnd(caret: Any) -> int | None:
    if not isinstance(caret, dict):
        return None
    try:
        hwnd = int(caret.get("hwnd") or 0)
    except (TypeError, ValueError):
        return None
    return hwnd or None


def _caret_moved_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, str] | None:
    """After class and executable when the caret window changed.

    Movement inside the same hwnd is not an assertion. Screen position is not
    stored: replay compares class name and executable file name only.
    """
    after_caret = after.get("caret") if isinstance(after, dict) else None
    after_id = _caret_verify_identity(after_caret)
    if after_id is None:
        return None
    before_caret = before.get("caret") if isinstance(before, dict) else None
    before_hwnd = _caret_hwnd(before_caret)
    after_hwnd = _caret_hwnd(after_caret)
    if before_hwnd and after_hwnd and before_hwnd == after_hwnd:
        return None
    if before_hwnd and after_hwnd and before_hwnd != after_hwnd:
        return after_id
    before_id = _caret_verify_identity(before_caret)
    if before_id is None or before_id != after_id:
        return after_id
    return None


def focused_values_match(recorded: str, live: str) -> bool:
    """True when the strings are equal, or one is a prefix of the other.

    An address bar often exposes only the characters the user typed and paints
    the suggestion tail separately. Record and replay can each include or omit
    that tail, so ``nba l`` and ``nba live`` are the same field.
    """
    if recorded == live:
        return True
    if not recorded or not live:
        return False
    return live.startswith(recorded) or recorded.startswith(live)


def omit_focused_value_unrelated_to_typed_text(
    predicate: dict[str, Any] | None,
    typed_text: str | None,
) -> dict[str, Any]:
    """Drop a focused value that is not the text this step types.

    Chrome's address bar can report a fragment such as ``nba l`` while the step
    types ``nbanba live``. That fragment is not a stable end state, so it must
    not become an exact replay assertion.
    """
    if not isinstance(predicate, dict):
        return {}
    focused = predicate.get("focused")
    if not isinstance(focused, dict) or "value" not in focused:
        return predicate
    typed = typed_text if isinstance(typed_text, str) else ""
    if not typed:
        return predicate
    value = str(focused.get("value") or "")
    if not value or focused_values_match(value, typed):
        return predicate
    trimmed = dict(predicate)
    kept = {key: item for key, item in focused.items() if key != "value"}
    if kept:
        trimmed["focused"] = kept
    else:
        trimmed.pop("focused", None)
    return trimmed


def _focused_changed(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, str] | None:
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    if "focused" not in before or "focused" not in after:
        return None
    before_focused = before.get("focused")
    after_focused = after.get("focused")
    if not isinstance(after_focused, dict):
        return None
    before_name = str((before_focused or {}).get("name") or "")
    after_name = str(after_focused.get("name") or "")
    before_value = str((before_focused or {}).get("value") or "")
    after_value = str(after_focused.get("value") or "")
    foreground = after.get("foreground") if isinstance(after, dict) else None
    foreground_title = ""
    if isinstance(foreground, dict):
        foreground_title = _normalize_title(str(foreground.get("title") or ""))
    name_changed = after_name != before_name
    if name_changed and foreground_title and _normalize_title(after_name) == foreground_title:
        name_changed = False
    value_changed = after_value != before_value
    if not name_changed and not value_changed:
        return None
    stored: dict[str, str] = {}
    if name_changed and after_name.strip():
        stored["name"] = after_name
    if value_changed:
        stored["value"] = after_value
    return stored or None


#: Click focus is asserted only when the after-focus is one of these UIA tokens.
#: Edit maps to ``input`` in ``control_type_token_from_id``.
#: Excel cells are ``data_item``; the focused name is the cell address.
_CLICK_FOCUS_CONTROL_TYPES = frozenset(
    {"input", "combo_box", "document", "data_item"}
)


def _click_focused_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, str] | None:
    """Name and control type when a click moved focus onto an editable control.

    Value is omitted: field contents can differ between recording and replay
    for reasons unrelated to the click.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    if "focused" not in before or "focused" not in after:
        return None
    after_focused = after.get("focused")
    if not isinstance(after_focused, dict):
        return None
    control_type = str(after_focused.get("control_type") or "").strip()
    if control_type not in _CLICK_FOCUS_CONTROL_TYPES:
        return None
    after_name = str(after_focused.get("name") or "").strip()
    if not after_name:
        return None
    before_focused = before.get("focused")
    before_name = ""
    before_type = ""
    if isinstance(before_focused, dict):
        before_name = str(before_focused.get("name") or "").strip()
        before_type = str(before_focused.get("control_type") or "").strip()
    if after_name == before_name and control_type == before_type:
        return None
    # The operated window is the press-time root under the cursor, not the
    # window that happens to be foreground after the click settles.
    press_hwnd = _positive_hwnd(before.get("point_window_hwnd"))
    focus_hwnd = _positive_hwnd(after.get("focused_window_hwnd"))
    if not press_hwnd or not focus_hwnd or press_hwnd != focus_hwnd:
        return None
    return {"name": after_name, "control_type": control_type}


def _click_focus_moved(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> bool:
    """True when the focused element differs (name or control type) after a click.

    Unlike :func:`_click_focused_field` this is not limited to editable
    controls: any focus move means the click acted on content, not on a bar.
    A missing focus reading on either side is not a move.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    before_focused = before.get("focused")
    after_focused = after.get("focused")
    if not isinstance(before_focused, dict) or not isinstance(after_focused, dict):
        return False

    def _identity(value: dict[str, Any]) -> tuple[str, str]:
        return (
            str(value.get("name") or "").strip(),
            str(value.get("control_type") or "").strip(),
        )

    return _identity(before_focused) != _identity(after_focused)


def _log_focus_unreadable() -> None:
    try:
        from cua_mcp.select_mouse_target import _log_info

        _log_info("focus unreadable")
    except Exception:
        pass


def _is_scroll_percent_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _has_scroll_assertion(value: Any) -> bool:
    """True when ``scroll`` is a legacy percent or a non-empty V/H dict."""
    if _is_scroll_percent_number(value):
        return True
    if not isinstance(value, dict) or not value:
        return False
    return any(
        axis in value and _is_scroll_percent_number(value.get(axis))
        for axis in ("vertical", "horizontal")
    )


def scroll_source_uses_absolute_value(source: str | None) -> bool:
    """True when ``scroll_source`` stores absolute SetValue numbers, not %."""
    if not isinstance(source, str):
        return False
    return source.strip() in _SCROLL_ABSOLUTE_SOURCES


def format_scroll_percent_label(
    scroll: Any,
    *,
    source: str | None = None,
) -> str:
    """Compact LED label for scroll position (``V37%`` or raw ``V1234``)."""
    use_percent_suffix = not scroll_source_uses_absolute_value(source)
    if _is_scroll_percent_number(scroll):
        token = f"{round(float(scroll)):.0f}"
        return f"{token}%" if use_percent_suffix else token
    if not isinstance(scroll, dict) or not scroll:
        return ""
    parts: list[str] = []
    for axis, prefix in (("vertical", "V"), ("horizontal", "H")):
        raw = scroll.get(axis)
        if _is_scroll_percent_number(raw):
            token = f"{prefix}{round(float(raw)):.0f}"
            parts.append(f"{token}%" if use_percent_suffix else token)
    return " ".join(parts)


def recorded_scroll_axis_targets(value: Any) -> dict[str, float]:
    """Normalize a recorded ``scroll`` assertion to ``vertical`` / ``horizontal`` targets.

    A legacy float is treated as vertical only (same as read/verify).
    """
    if _is_scroll_percent_number(value):
        return {"vertical": float(value)}
    if not isinstance(value, dict) or not value:
        return {}
    out: dict[str, float] = {}
    for axis in ("vertical", "horizontal"):
        raw = value.get(axis)
        if _is_scroll_percent_number(raw):
            out[axis] = float(raw)
    return out


def format_scroll_percent_instruction_token(value: float) -> str:
    """Format a ScrollPercent for Chinese instructions (``77.8`` or ``22``)."""
    rounded = round(float(value), 1)
    if abs(rounded - round(rounded)) < 1e-9:
        return str(int(round(rounded)))
    return f"{rounded:.1f}"


def scroll_percent_drag_endpoints(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> tuple[float, float] | None:
    """Return ``(before_pct, after_pct)`` for the axis that changed the most.

    Used to rewrite scrollbar-drag instructions to UIA ScrollPercent instead of
    track-geometry percents. ``None`` when no axis changed enough.
    """
    before_axes = _scroll_axis_percents(before)
    after_axes = _scroll_axis_percents(after)
    best: tuple[float, float] | None = None
    best_delta = 0.0
    for axis in ("vertical", "horizontal"):
        if axis not in before_axes or axis not in after_axes:
            continue
        start = float(before_axes[axis])
        end = float(after_axes[axis])
        delta = abs(start - end)
        if delta > _SCROLL_CHANGE_PERCENT and delta >= best_delta:
            best = (round(start, 1), round(end, 1))
            best_delta = delta
    return best


def _scroll_signal_source(*samples: dict[str, Any] | None) -> str | None:
    """Return ``scroll_source`` from the first sample that defines it."""
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        raw = sample.get("scroll_source")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _scroll_signal_host(
    scroll_field: Any,
    *samples: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """First usable ``scroll_host`` whose axes overlap the asserted scroll axes."""
    from src.recorder.scroll_host import normalize_scroll_host

    asserted = set(_scroll_expected_axes(scroll_field))
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        host = normalize_scroll_host(sample.get("scroll_host"))
        if host is None:
            continue
        axes = set(host.get("axes") or [])
        if axes and asserted and not (axes & asserted):
            continue
        return host
    return None


def scrollbar_drag_scroll_value_instruction(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> str | None:
    """``從滾動條的值{before}處拖到值{after}處`` from absolute Value signals."""
    if not scroll_source_uses_absolute_value(_scroll_signal_source(before, after)):
        return None
    ends = scroll_percent_drag_endpoints(before, after)
    if ends is None:
        return None
    start_tok = format_scroll_percent_instruction_token(ends[0])
    end_tok = format_scroll_percent_instruction_token(ends[1])
    return f"從滾動條的值{start_tok}處拖到值{end_tok}處"


def scrollbar_drag_scroll_percent_instruction(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> str | None:
    """UIA scroll drag phrase: absolute ``值N``, else ScrollPercent ``%``."""
    value_phrase = scrollbar_drag_scroll_value_instruction(before, after)
    if value_phrase:
        return value_phrase
    if scroll_source_uses_absolute_value(_scroll_signal_source(before, after)):
        return None
    ends = scroll_percent_drag_endpoints(before, after)
    if ends is None:
        return None
    start_tok = format_scroll_percent_instruction_token(ends[0])
    end_tok = format_scroll_percent_instruction_token(ends[1])
    return f"從滾動條的{start_tok}%處拖到{end_tok}%處"


# Last drag pin (track center) for settle/repair — same ElementFromPoint as act.
_last_scroll_pin_xy: tuple[int, int] | None = None
# Last combo host / list-pick pin for settle/repair SetValue.
_last_combo_pin_xy: tuple[int, int] | None = None
# Last combo ValuePattern sampled outside an open ComboLBox (committed host).
_last_committed_combo_value: str | None = None
# Last thumb click after absolute SetValue (old WinForms refresh).
_last_scroll_thumb_refresh_xy: tuple[int, int] | None = None


def remember_scroll_pin(cursor_xy: tuple[int, int] | None) -> None:
    """Store the screen point used to find the scrollable for this drag."""
    global _last_scroll_pin_xy
    if cursor_xy is None:
        _last_scroll_pin_xy = None
        return
    _last_scroll_pin_xy = (int(cursor_xy[0]), int(cursor_xy[1]))


def last_scroll_pin_xy() -> tuple[int, int] | None:
    """Return the pin from the most recent scrollbar ScrollPercent drag, if any."""
    return _last_scroll_pin_xy


def remember_scroll_thumb_refresh_xy(cursor_xy: tuple[int, int] | None) -> None:
    """Store the thumb point clicked after absolute SetValue, if any."""
    global _last_scroll_thumb_refresh_xy
    if cursor_xy is None:
        _last_scroll_thumb_refresh_xy = None
        return
    _last_scroll_thumb_refresh_xy = (int(cursor_xy[0]), int(cursor_xy[1]))


def last_scroll_thumb_refresh_xy() -> tuple[int, int] | None:
    """Return the thumb refresh click from the most recent absolute SetValue."""
    return _last_scroll_thumb_refresh_xy


def remember_combo_pin(cursor_xy: tuple[int, int] | None) -> None:
    """Store the screen point used to find the owning ComboBox for this pick."""
    global _last_combo_pin_xy
    if cursor_xy is None:
        _last_combo_pin_xy = None
        return
    _last_combo_pin_xy = (int(cursor_xy[0]), int(cursor_xy[1]))


def last_combo_pin_xy() -> tuple[int, int] | None:
    """Return the pin from the most recent combo-owned list pick, if any."""
    return _last_combo_pin_xy


def remember_committed_combo_value(value: str | None) -> None:
    """Store the last combo value sampled on a closed host (not ComboLBox)."""
    global _last_committed_combo_value
    if value is None:
        _last_committed_combo_value = None
        return
    _last_committed_combo_value = str(value)


def last_committed_combo_value() -> str | None:
    """Return the last committed combo value, if any."""
    return _last_committed_combo_value


def point_window_is_combolbox(sample: dict[str, Any] | None) -> bool:
    """True when ``point_window.class_name`` is the Win32 combo dropdown."""
    if not isinstance(sample, dict):
        return False
    point = sample.get("point_window")
    if not isinstance(point, dict):
        return False
    return str(point.get("class_name") or "").strip() == _COMBOBOX_WINDOW_CLASS


def strip_combo_if_combolbox(
    signals: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Drop ``combo_value`` / ``combo_name`` when under an open ComboLBox.

    Hover/highlight under the dropdown must not become a list-pick before or a
    previous step's sealed after.
    """
    if not isinstance(signals, dict):
        return signals
    if not point_window_is_combolbox(signals):
        return signals
    if "combo_value" not in signals and "combo_name" not in signals:
        return signals
    out = dict(signals)
    out.pop("combo_value", None)
    out.pop("combo_name", None)
    return out


def note_committed_combo_from_signals(signals: dict[str, Any] | None) -> None:
    """Update the committed combo cache from a non-ComboLBox sample."""
    if not isinstance(signals, dict) or point_window_is_combolbox(signals):
        return
    value = signals.get("combo_value")
    if isinstance(value, str):
        remember_committed_combo_value(value)


def _has_expand_state_assertion(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in ("expanded", "collapsed")


def _expand_verify_field(after: dict[str, Any]) -> str | None:
    """Return post-step ``expand_state`` ('expanded'/'collapsed') when present."""
    raw = after.get("expand_state")
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    if normalized in ("expanded", "collapsed"):
        return normalized
    return None


def _has_combo_value_assertion(value: Any) -> bool:
    return isinstance(value, str)


def _combo_verify_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> str | None:
    """After combo value when a ComboLBox list pick changed the committed host.

    Only combo-owned list picks (before ``point_window`` is ComboLBox) promote.
    When settle omitted before ``combo_value`` (stripped under the open list),
    use :func:`last_committed_combo_value` as the effective before.
    """
    if not isinstance(after, dict) or not isinstance(before, dict):
        return None
    after_value = after.get("combo_value")
    if not isinstance(after_value, str):
        return None
    if not point_window_is_combolbox(before):
        return None
    before_value = before.get("combo_value")
    if not isinstance(before_value, str):
        committed = last_committed_combo_value()
        before_value = committed if isinstance(committed, str) else None
    if isinstance(before_value, str) and before_value == after_value:
        return None
    return after_value


def _range_value_absolute_from_percent(
    percent: float,
    minimum: float,
    maximum: float,
) -> float | None:
    """Map 0–100 percent onto a RangeValue ``[minimum, maximum]`` span."""
    span = maximum - minimum
    if span == 0:
        return None
    return minimum + span * (float(percent) / 100.0)


def _scroll_percent(sample: dict[str, Any] | None) -> float | None:
    """Legacy single-axis scroll percent (RangeValue fallback)."""
    if not isinstance(sample, dict) or "scroll" not in sample:
        return None
    value = sample.get("scroll")
    if not _is_scroll_percent_number(value):
        return None
    return float(value)


def _scroll_axis_percents(sample: dict[str, Any] | None) -> dict[str, float]:
    """Return ``vertical`` / ``horizontal`` percents from a signals sample.

    Prefers a ScrollPattern dict. A legacy float ``scroll`` is treated as the
    vertical axis only (RangeValue on a bar does not say which axis it is, but
    most wheel targets are vertical).
    """
    if not isinstance(sample, dict):
        return {}
    value = sample.get("scroll")
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for axis in ("vertical", "horizontal"):
            raw = value.get(axis)
            if _is_scroll_percent_number(raw):
                out[axis] = float(raw)
        return out
    if _is_scroll_percent_number(value):
        return {"vertical": float(value)}
    return {}


def _scroll_gesture_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    gesture_axes: Sequence[str] | None,
) -> Any | None:
    """After value(s) for a scrollbar click/hold whatever the size of the move.

    Used only when the press hit a scrollbar part. The after value is a direct
    read of that bar, so it is asserted even when it equals the before value.
    No after reading means no assertion: a failed read is not "unchanged".
    """
    after_axes = _scroll_axis_percents(after)
    if not after_axes:
        return None
    known = [axis for axis in (gesture_axes or ()) if axis in ("vertical", "horizontal")]
    if known:
        chosen = [axis for axis in known if axis in after_axes]
    else:
        before_axes = _scroll_axis_percents(before)
        moved = [
            axis
            for axis in ("vertical", "horizontal")
            if axis in before_axes
            and axis in after_axes
            and before_axes[axis] != after_axes[axis]
        ]
        if moved:
            chosen = moved
        elif len(after_axes) == 1:
            chosen = list(after_axes)
        else:
            chosen = []
    if not chosen:
        return None
    out = {axis: round(after_axes[axis], 1) for axis in chosen}
    after_raw = after.get("scroll") if isinstance(after, dict) else None
    if list(out) == ["vertical"] and _is_scroll_percent_number(after_raw):
        return out["vertical"]
    return out


def _scroll_verify_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    scroll_gesture: bool = False,
    gesture_axes: Sequence[str] | None = None,
) -> Any | None:
    """After scroll value(s) that changed enough to assert on replay.

    ``scroll_gesture`` marks a click/hold whose press hit a scrollbar part. It
    asserts the after value even for a sub-threshold or zero change.
    """
    field = _scroll_changed_field(before, after)
    if field is None and scroll_gesture:
        return _scroll_gesture_field(before, after, gesture_axes)
    return field


def _scroll_changed_field(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> Any | None:
    """After scroll value(s) that moved more than ``_SCROLL_CHANGE_PERCENT``."""
    before_axes = _scroll_axis_percents(before)
    after_axes = _scroll_axis_percents(after)
    if before_axes and after_axes:
        changed: dict[str, float] = {}
        for axis in ("vertical", "horizontal"):
            if axis not in before_axes or axis not in after_axes:
                continue
            if abs(before_axes[axis] - after_axes[axis]) > _SCROLL_CHANGE_PERCENT:
                changed[axis] = round(after_axes[axis], 1)
        if not changed:
            return None
        # Keep a plain float when only the legacy vertical mapping changed and
        # the after sample itself was a float (RangeValue path).
        after_raw = after.get("scroll") if isinstance(after, dict) else None
        if (
            list(changed.keys()) == ["vertical"]
            and _is_scroll_percent_number(after_raw)
        ):
            return changed["vertical"]
        return changed

    before_scroll = _scroll_percent(before)
    after_scroll = _scroll_percent(after)
    if (
        before_scroll is not None
        and after_scroll is not None
        and abs(before_scroll - after_scroll) > _SCROLL_CHANGE_PERCENT
    ):
        return round(after_scroll, 1)
    return None


def signal_verify_fields(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    *,
    kind: str | None,
    scroll_gesture: bool = False,
    scroll_gesture_axes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Predicate fields for signals that changed. Omitted fields assert nothing.

    ``scroll_gesture`` (set at capture for a click/hold on a scrollbar part)
    makes the scroll block assert the after value even when it did not change.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return {}
    fields: dict[str, Any] = {}

    before_fg = before.get("foreground") if isinstance(before.get("foreground"), dict) else None
    after_fg = after.get("foreground") if isinstance(after.get("foreground"), dict) else None
    if (
        isinstance(after_fg, dict)
        and after_fg
        and not _is_agent_identity(after_fg)
        and not identities_equal(before_fg, after_fg)
    ):
        fields["foreground"] = after_fg

    if kind in CLICK_KINDS:
        before_point = before.get("point_window")
        after_point = after.get("point_window")
        # The press-time window is the one that received the click. The window
        # under the same point after settle is whatever was revealed when a
        # flyout closed, so it is not the click target.
        if isinstance(before_point, dict) and before_point and not identities_equal(
            before_point, after_point
        ):
            fields["click_window"] = before_point

    if "clipboard" in before and "clipboard" in after:
        before_text = str(before.get("clipboard") or "")
        after_text = str(after.get("clipboard") or "")
        if before_text != after_text:
            fields["clipboard"] = after_text

    if kind in TYPE_KINDS:
        # Caret end-state is not asserted after typing (Excel edit-host churn).
        # Pre-type readiness uses text_input_ready_fields(signals_before) instead.
        focused = _focused_changed(before, after)
        if focused is not None:
            fields["focused"] = focused
    elif kind in CLICK_KINDS:
        focused = _click_focused_field(before, after)
        if focused is not None:
            fields["focused"] = focused

    # control_state is captured for debug in signals_before/after but is not a
    # replay assertion: after a flyout closes, ElementFromPoint often hits a
    # different window under the same cursor and the state is noise.

    if kind in CLICK_KINDS:
        combo_value = _combo_verify_field(before, after)
        if combo_value is not None:
            fields["combo_value"] = combo_value

    if (kind in CLICK_KINDS or kind == "hold") and "click_window" not in fields:
        expand_state = _expand_verify_field(after)
        if expand_state is not None:
            fields["expand_state"] = expand_state

    # A click's scroll is read after every press, so a move can come from the
    # click's own side effects (navigation, a focused item scrolled into view)
    # rather than a scrollbar. Without an EFP-confirmed scrollbar press, only
    # assert it when the click left the window and focus where they were.
    # A before sample taken while the recorder's own window was foreground says
    # nothing about the target app: its foreground and focus differ from the
    # after sample only because the press activated the target window.
    before_is_agent = _is_agent_identity(before_fg)
    scroll_side_effect = (
        kind in CLICK_KINDS
        and not scroll_gesture
        and (
            ("foreground" in fields and not before_is_agent)
            or "click_window" in fields
            or (not before_is_agent and _click_focus_moved(before, after))
        )
    )
    if not scroll_side_effect and (
        kind in SCROLL_POSITION_KINDS or kind in CLICK_KINDS or kind == "hold"
    ):
        scroll_field = _scroll_verify_field(
            before,
            after,
            scroll_gesture=bool(scroll_gesture) and kind in _SCROLL_GESTURE_KINDS,
            gesture_axes=scroll_gesture_axes,
        )
        if scroll_field is not None:
            fields["scroll"] = scroll_field
            source = _scroll_signal_source(after, before)
            if source:
                fields["scroll_source"] = source
            host = _scroll_signal_host(scroll_field, after, before)
            if host is not None:
                fields["scroll_host"] = host

    return fields


def signal_assertions_satisfied(
    recorded: dict[str, Any],
    live_after: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Compare recorded after-values to the live after sample.

    A missing field on the recorded predicate adds no assertion. Rebuilding a
    live delta would drop a foreground that was already correct before the step.
    """
    if not predicate_has_signal_assertions(recorded):
        return True, ""
    if not isinstance(live_after, dict):
        return False, "signal snapshot after the step failed"

    if isinstance(recorded.get("foreground"), dict):
        live_fg = live_after.get("foreground")
        if _is_agent_identity(live_fg if isinstance(live_fg, dict) else None):
            return False, "window verify missed foreground"
        if not identity_matches_recorded(recorded["foreground"], live_fg):
            title = str(recorded["foreground"].get("title") or "").strip()
            return False, f"window verify missed foreground: {title or recorded['foreground']}"

    if isinstance(recorded.get("click_window"), dict):
        if not identity_matches_recorded(recorded["click_window"], live_after.get("point_window")):
            title = str(recorded["click_window"].get("title") or "").strip()
            return False, f"window verify missed click_window: {title or recorded['click_window']}"

    if "clipboard" in recorded:
        if str(live_after.get("clipboard") or "") != str(recorded.get("clipboard") or ""):
            return False, "window verify missed clipboard"

    recorded_caret = _caret_verify_identity(recorded.get("caret"))
    if recorded_caret is not None:
        live_caret = _caret_verify_identity(
            live_after.get("caret") if isinstance(live_after, dict) else None
        )
        if live_caret != recorded_caret:
            return False, (
                "window verify missed caret: "
                f"{recorded_caret['class_name']} / {recorded_caret['process_name']}"
            )

    focused = recorded.get("focused")
    if isinstance(focused, dict) and focused:
        live_focused = live_after.get("focused")
        recorded_type = str(focused.get("control_type") or "").strip()
        recorded_name = str(focused.get("name") or "").strip()
        miss = "window verify missed focused"
        if recorded_name:
            miss = f"{miss}: {recorded_name}"
        live_fg_after = live_after.get("foreground")
        live_fg_title = (
            str(live_fg_after.get("title") or "").strip()
            if isinstance(live_fg_after, dict)
            else ""
        )
        if (
            recorded_type == "document"
            and recorded_name
            and "value" not in focused
            and (
                live_fg_title == recorded_name
                or live_fg_title.startswith(f"{recorded_name} - ")
            )
        ):
            # A browser may keep focus on the clicking link after an in-page
            # navigation; the window title still proves the document loaded.
            pass
        elif not isinstance(live_focused, dict):
            # Click assertions carry control_type. A temporary UIA read failure
            # is not a wrong click; typing assertions still fail closed.
            if recorded_type:
                _log_focus_unreadable()
            else:
                return False, miss
        else:
            if "name" in focused and str(live_focused.get("name") or "") != str(
                focused.get("name") or ""
            ):
                return False, miss
            if recorded_type:
                live_type = str(live_focused.get("control_type") or "").strip()
                if live_type and live_type != recorded_type:
                    return False, miss
            if "value" in focused and not focused_values_match(
                str(focused.get("value") or ""),
                str(live_focused.get("value") or ""),
            ):
                return False, miss

    recorded_scroll = recorded.get("scroll")
    if _has_scroll_assertion(recorded_scroll):
        source = recorded.get("scroll_source")
        recorded_host = recorded.get("scroll_host")
        if not _scroll_assertion_satisfied(
            recorded_scroll,
            live_after,
            scroll_source=str(source) if isinstance(source, str) else None,
            scroll_host=recorded_host if isinstance(recorded_host, dict) else None,
        ):
            return False, "window verify missed scroll"

    if _has_combo_value_assertion(recorded.get("combo_value")):
        live_combo = live_after.get("combo_value")
        if not isinstance(live_combo, str) or not focused_values_match(
            str(recorded.get("combo_value") or ""),
            live_combo,
        ):
            return False, "window verify missed combo_value"

    if _has_expand_state_assertion(recorded.get("expand_state")):
        live_expand = live_after.get("expand_state")
        if (
            not isinstance(live_expand, str)
            or live_expand.strip().lower()
            != str(recorded.get("expand_state") or "").strip().lower()
        ):
            return False, "window verify missed expand_state"

    return True, ""


def _scroll_expected_axes(recorded_scroll: Any) -> dict[str, float]:
    """Axis → percent from a float or ``{vertical,horizontal}`` assertion."""
    if _is_scroll_percent_number(recorded_scroll):
        return {"vertical": float(recorded_scroll)}
    if not isinstance(recorded_scroll, dict):
        return {}
    out: dict[str, float] = {}
    for axis in ("vertical", "horizontal"):
        value = recorded_scroll.get(axis)
        if _is_scroll_percent_number(value):
            out[axis] = float(value)
    return out


def _scroll_axes_match(
    expected: dict[str, float],
    live_axes: dict[str, float],
) -> bool:
    if not expected:
        return False
    for axis, want in expected.items():
        live_value = live_axes.get(axis)
        if live_value is None:
            return False
        if abs(float(live_value) - float(want)) > _SCROLL_TOLERANCE_PERCENT:
            return False
    return True


def _scroll_assertion_satisfied(
    recorded_scroll: Any,
    live_after: dict[str, Any] | None,
    *,
    scroll_source: str | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> bool:
    """True when live scroll matches recorded, or the discrete snap of recorded.

    Explorer/Win32 often cannot rest on the exact SetScrollPercent request
    (e.g. ask 16.8 → readback 16.0). Tol stays 0 against the resting value:
    if live already equals what Set(recorded) lands on, the assertion holds.
    Absolute Value sources (RangeValue / ValuePattern) use SetValue, not %.

    ``scroll_host`` is the recorded host element: the snap probe reads and sets
    it directly before falling back to the pinned point.
    """
    expected = _scroll_expected_axes(recorded_scroll)
    if not expected:
        return False
    live_axes = _scroll_axis_percents(live_after)
    if _is_scroll_percent_number(recorded_scroll) and "vertical" not in live_axes:
        # Legacy float live sample.
        legacy = _scroll_percent(live_after)
        if legacy is not None:
            live_axes = {**live_axes, "vertical": float(legacy)}
    if _scroll_axes_match(expected, live_axes):
        return True

    pin = scroll_target_xy()
    host_kwargs: dict[str, Any] = (
        {"scroll_host": scroll_host} if isinstance(scroll_host, dict) and scroll_host else {}
    )
    if pin is None and not host_kwargs:
        return False
    absolute = scroll_source_uses_absolute_value(scroll_source)
    if not set_scroll_percents(
        cursor_xy=pin,
        vertical=expected.get("vertical"),
        horizontal=expected.get("horizontal"),
        absolute_range_value=absolute,
        **host_kwargs,
    ):
        return False
    snapped = read_scroll_percents(cursor_xy=pin, **host_kwargs)
    # Pass when live already sits on the discrete resting point of recorded.
    if isinstance(snapped, dict) and _scroll_axes_match(
        {axis: float(live_axes[axis]) for axis in expected if axis in live_axes},
        snapped,
    ):
        return True
    # Restore pre-probe position best-effort so a miss does not leave the pane moved.
    set_scroll_percents(
        cursor_xy=pin,
        vertical=live_axes.get("vertical"),
        horizontal=live_axes.get("horizontal"),
        absolute_range_value=absolute,
        **host_kwargs,
    )
    return False


def canonicalize_scroll_percents(
    *,
    cursor_xy: tuple[int, int] | None,
    scroll: dict[str, Any] | None,
    scroll_source: str | None = None,
) -> dict[str, float]:
    """Set ``scroll`` then return the stable UIA readback (discrete resting %).

    Used while recording after-samples so window_verify stores a percent the
    control can actually hold under SetScrollPercent. Absolute Value sources
    (RangeValue / ValuePattern) are returned unchanged.
    """
    if not isinstance(scroll, dict) or not scroll:
        return {}
    expected = _scroll_expected_axes(scroll)
    if not expected:
        return {}
    if scroll_source_uses_absolute_value(scroll_source):
        return {axis: float(value) for axis, value in expected.items()}
    point = cursor_xy if cursor_xy is not None else last_scroll_pin_xy()
    if point is None:
        return {axis: float(value) for axis, value in expected.items()}
    set_scroll_percents(
        cursor_xy=point,
        vertical=expected.get("vertical"),
        horizontal=expected.get("horizontal"),
    )
    landed = read_scroll_percents(cursor_xy=point)
    if not landed:
        return {axis: float(value) for axis, value in expected.items()}
    # Keep only axes we asked for (read may add the other axis).
    out: dict[str, float] = {}
    for axis in expected:
        if axis in landed:
            out[axis] = float(landed[axis])
        else:
            out[axis] = float(expected[axis])
    return out


def _uia_get_pattern(element: ctypes.c_void_p, pattern_id: int) -> ctypes.c_void_p | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(element, _UIA_GET_CURRENT_PATTERN + 1)[_UIA_GET_CURRENT_PATTERN])
    pattern = ctypes.c_void_p()
    hr = getter(element, int(pattern_id), ctypes.byref(pattern))
    if hr != _S_OK or not pattern:
        return None
    return pattern


def _legacy_expand_state_from_bits(state_value: int) -> str | None:
    expanded = bool(state_value & _STATE_SYSTEM_EXPANDED)
    collapsed = bool(state_value & _STATE_SYSTEM_COLLAPSED)
    if expanded and not collapsed:
        return "expanded"
    if collapsed and not expanded:
        return "collapsed"
    return None


def _uia_legacy_expand_state(element: ctypes.c_void_p) -> str | None:
    try:
        legacy = _uia_get_pattern(element, _UIA_LEGACY_IACCESSIBLE_PATTERN)
    except Exception:
        return None
    if legacy:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(_com_vtable(legacy, _UIA_LEGACY_GET_STATE + 1)[_UIA_LEGACY_GET_STATE])
            state = ctypes.c_int(0)
            if getter(legacy, ctypes.byref(state)) == _S_OK:
                return _legacy_expand_state_from_bits(int(state.value))
        finally:
            _com_release(legacy)
    return None


def _uia_expand_state(element: ctypes.c_void_p) -> str | None:
    try:
        expand = _uia_get_pattern(element, _UIA_EXPAND_COLLAPSE_PATTERN)
    except Exception:
        expand = None
    if expand:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(_com_vtable(expand, _UIA_EXPAND_GET_STATE + 1)[_UIA_EXPAND_GET_STATE])
            state = ctypes.c_int()
            if getter(expand, ctypes.byref(state)) == _S_OK:
                if int(state.value) != _EXPAND_LEAF:
                    result = _EXPAND_LABELS.get(int(state.value))
                    if result is not None:
                        return result
        finally:
            _com_release(expand)
    return _uia_legacy_expand_state(element)


def _uia_control_state(element: ctypes.c_void_p) -> str | None:
    selection = _uia_get_pattern(element, _UIA_SELECTION_ITEM_PATTERN)
    if selection:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(wintypes.BOOL),
            )(_com_vtable(selection, _UIA_SELECTION_GET_IS_SELECTED + 1)[_UIA_SELECTION_GET_IS_SELECTED])
            selected = wintypes.BOOL()
            if getter(selection, ctypes.byref(selected)) == _S_OK:
                return "selected" if bool(selected.value) else "unselected"
        finally:
            _com_release(selection)
    toggle = _uia_get_pattern(element, _UIA_TOGGLE_PATTERN)
    if toggle:
        try:
            getter = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(_com_vtable(toggle, _UIA_TOGGLE_GET_STATE + 1)[_UIA_TOGGLE_GET_STATE])
            state = ctypes.c_int()
            if getter(toggle, ctypes.byref(state)) == _S_OK:
                return _TOGGLE_LABELS.get(int(state.value))
        finally:
            _com_release(toggle)
    return _uia_expand_state(element)


def _uia_value_pattern_current(element: ctypes.c_void_p) -> str | None:
    """Read ValuePattern CurrentValue, or ``None`` when the pattern is absent."""
    pattern = _uia_get_pattern(element, _UIA_VALUE_PATTERN)
    if not pattern:
        return None
    try:
        getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(pattern, _UIA_VALUE_GET_CURRENT + 1)[_UIA_VALUE_GET_CURRENT])
        bstr = ctypes.c_void_p()
        if getter(pattern, ctypes.byref(bstr)) != _S_OK:
            return ""
        return _bstr_to_str(bstr)
    finally:
        _com_release(pattern)


def _uia_value_pattern_set(element: ctypes.c_void_p, value: str) -> bool:
    """Call ValuePattern.SetValue with a BSTR."""
    pattern = _uia_get_pattern(element, _UIA_VALUE_PATTERN)
    if not pattern:
        return False
    oleaut32 = ctypes.windll.oleaut32
    oleaut32.SysAllocString.argtypes = [wintypes.LPCWSTR]
    oleaut32.SysAllocString.restype = ctypes.c_void_p
    bstr = oleaut32.SysAllocString(wintypes.LPCWSTR(str(value)))
    if not bstr:
        _com_release(pattern)
        return False
    try:
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )(_com_vtable(pattern, _UIA_VALUE_SET_VALUE + 1)[_UIA_VALUE_SET_VALUE])
        return setter(pattern, bstr) == _S_OK
    finally:
        try:
            oleaut32.SysFreeString(ctypes.c_void_p(int(bstr)))
        except Exception:
            pass
        _com_release(pattern)


def _uia_selection_item_select(element: ctypes.c_void_p) -> bool:
    """Call SelectionItem.Select on ``element``."""
    pattern = _uia_get_pattern(element, _UIA_SELECTION_ITEM_PATTERN)
    if not pattern:
        return False
    try:
        select = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(_com_vtable(pattern, _UIA_SELECTION_SELECT + 1)[_UIA_SELECTION_SELECT])
        return select(pattern) == _S_OK
    finally:
        _com_release(pattern)


def _uia_focused_control_type(element: ctypes.c_void_p) -> str:
    """UIA control-type token (for example ``document``) for ``element``, or ``""``."""
    try:
        from src.recorder.uia_probe import control_type_token_from_id

        return control_type_token_from_id(_uia_control_type_id(element))
    except Exception:
        return ""


def _uia_focused_value(element: ctypes.c_void_p) -> dict[str, str] | None:
    try:
        name = _uia_current_bstr(element, _UIA_GET_CURRENT_NAME)
    except Exception:
        name = ""
    value = _uia_value_pattern_current(element)
    if value is None:
        value = ""
    if not name and not value:
        return None
    focused: dict[str, str] = {"name": name, "value": value}
    control_type = _uia_focused_control_type(element)
    if control_type:
        focused["control_type"] = control_type
    return focused


def _combo_fields_from_element(element: ctypes.c_void_p) -> dict[str, str]:
    """Read ``combo_value`` / ``combo_name`` from a ComboBox element."""
    if _uia_control_type_id(element) != _UIA_COMBOBOX_CONTROL_TYPE_ID:
        return {}
    value = _uia_value_pattern_current(element)
    if value is None:
        return {}
    out: dict[str, str] = {"combo_value": value}
    try:
        name = _uia_current_bstr(element, _UIA_GET_CURRENT_NAME)
    except Exception:
        name = ""
    if name:
        out["combo_name"] = name
    return out


def _collect_combo_fields(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    focused: ctypes.c_void_p | None,
) -> dict[str, str]:
    """Find owning ComboBox ValuePattern fields from point walk and/or focus.

    Nested ComboBox under the point wins. Win32 ``ComboLBox`` popups and
    post-close settle fall back to a focused ComboBox. ``signal_verify_fields``
    still gates promotion on before-context so unrelated focused combos do not
    become assertions.
    """
    if point_element is not None:
        current: ctypes.c_void_p | None = point_element
        owned = False
        try:
            for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
                if current is None:
                    break
                fields = _combo_fields_from_element(current)
                if fields:
                    return fields
                parent = _uia_parent(walker, current) if walker is not None else None
                if owned:
                    _com_release(current)
                current = parent
                owned = True
        finally:
            if owned and current is not None:
                _com_release(current)

    if focused is not None:
        return _combo_fields_from_element(focused)
    return {}


def _uia_pattern_double(
    pattern: ctypes.c_void_p,
    index: int,
) -> float | None:
    """Read a double property getter at vtable ``index`` on a UIA pattern."""
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
    )(_com_vtable(pattern, index + 1)[index])
    number = ctypes.c_double()
    if getter(pattern, ctypes.byref(number)) != _S_OK:
        return None
    return float(number.value)


def _uia_scroll_pattern_percents(element: ctypes.c_void_p) -> dict[str, float] | None:
    """Return ScrollPattern vertical/horizontal percents (omit non-scrollable axes)."""
    pattern = _uia_get_pattern(element, _UIA_SCROLL_PATTERN)
    if not pattern:
        return None
    try:
        horizontal = _uia_pattern_double(pattern, _UIA_SCROLL_GET_HORIZONTAL_PERCENT)
        vertical = _uia_pattern_double(pattern, _UIA_SCROLL_GET_VERTICAL_PERCENT)
        out: dict[str, float] = {}
        if vertical is not None and vertical != _UIA_SCROLL_NO_SCROLL and vertical >= 0.0:
            out["vertical"] = vertical
        if (
            horizontal is not None
            and horizontal != _UIA_SCROLL_NO_SCROLL
            and horizontal >= 0.0
        ):
            out["horizontal"] = horizontal
        return out or None
    finally:
        _com_release(pattern)


def _uia_scroll_pattern_set_percents(
    element: ctypes.c_void_p,
    *,
    horizontal: float | None,
    vertical: float | None,
) -> bool:
    """Call ScrollPattern.SetScrollPercent; ``None`` axes use NoScroll (-1)."""
    pattern = _uia_get_pattern(element, _UIA_SCROLL_PATTERN)
    if not pattern:
        return False
    try:
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
        )(
            _com_vtable(pattern, _UIA_SCROLL_SET_SCROLL_PERCENT + 1)[
                _UIA_SCROLL_SET_SCROLL_PERCENT
            ]
        )
        h_arg = (
            float(horizontal)
            if horizontal is not None
            else float(_UIA_SCROLL_NO_SCROLL)
        )
        v_arg = (
            float(vertical)
            if vertical is not None
            else float(_UIA_SCROLL_NO_SCROLL)
        )
        return setter(pattern, h_arg, v_arg) == _S_OK
    finally:
        _com_release(pattern)


def _uia_range_value_raw(element: ctypes.c_void_p) -> float | None:
    """Read RangeValue.Value only (ignore Minimum / Maximum)."""
    pattern = _uia_get_pattern(element, _UIA_RANGE_VALUE_PATTERN)
    if not pattern:
        return None
    try:
        value = _uia_pattern_double(pattern, _UIA_RANGE_GET_VALUE)
        if value is None:
            return None
        return float(value)
    finally:
        _com_release(pattern)


def _uia_scroll_percent(element: ctypes.c_void_p) -> float | None:
    """Compatibility alias: raw RangeValue.Value (no Min/Max normalize)."""
    return _uia_range_value_raw(element)


def _uia_range_value_set_absolute(element: ctypes.c_void_p, value: float) -> bool:
    """Set RangeValue to an absolute ``Value`` (not a 0–100 percent)."""
    pattern = _uia_get_pattern(element, _UIA_RANGE_VALUE_PATTERN)
    if not pattern:
        return False
    try:
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_double,
        )(_com_vtable(pattern, _UIA_RANGE_SET_VALUE + 1)[_UIA_RANGE_SET_VALUE])
        return setter(pattern, float(value)) == _S_OK
    finally:
        _com_release(pattern)


def _uia_range_value_set_percent(element: ctypes.c_void_p, percent: float) -> bool:
    """Set a RangeValue control from a 0–100 percent of its min/max span.

    Kept for ScrollPattern-era callers that still map percent onto Min/Max.
    RangeValue-sourced verify uses :func:`_uia_range_value_set_absolute`.
    """
    pattern = _uia_get_pattern(element, _UIA_RANGE_VALUE_PATTERN)
    if not pattern:
        return False
    try:
        maximum = _uia_pattern_double(pattern, _UIA_RANGE_GET_MAX)
        minimum = _uia_pattern_double(pattern, _UIA_RANGE_GET_MIN)
        if maximum is None or minimum is None:
            return False
        absolute = _range_value_absolute_from_percent(percent, minimum, maximum)
        if absolute is None:
            return False
        setter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_double,
        )(_com_vtable(pattern, _UIA_RANGE_SET_VALUE + 1)[_UIA_RANGE_SET_VALUE])
        return setter(pattern, float(absolute)) == _S_OK
    finally:
        _com_release(pattern)


def _uia_element_bbox_wh(
    element: ctypes.c_void_p,
) -> tuple[int, int] | None:
    """Return ``(width, height)`` from CurrentBoundingRectangle, if valid."""
    xywh = _uia_element_xywh(element)
    if xywh is None:
        return None
    return xywh[2], xywh[3]


def _uia_element_xywh(
    element: ctypes.c_void_p,
) -> tuple[int, int, int, int] | None:
    """Return ``(x, y, w, h)`` from CurrentBoundingRectangle, if valid."""
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.RECT),
    )(
        _com_vtable(element, _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX + 1)[
            _UIA_GET_CURRENT_BOUNDING_RECTANGLE_INDEX
        ]
    )
    rect = wintypes.RECT()
    if getter(element, ctypes.byref(rect)) != _S_OK:
        return None
    left = int(rect.left)
    top = int(rect.top)
    width = int(rect.right) - left
    height = int(rect.bottom) - top
    if width <= 0 or height <= 0:
        return None
    return left, top, width, height


def _log_scroll_thumb_refresh(message: str) -> None:
    """Best-effort info log for SetValue thumb refresh (no hard dependency)."""
    try:
        from cua_mcp.select_mouse_target import _log_info

        _log_info(message)
    except Exception:
        pass
    try:
        from src.common.run_state import log_info_if_ready

        log_info_if_ready(message)
    except Exception:
        pass


def _uia_thumb_center_under_element(
    automation: ctypes.c_void_p | None,
    element: ctypes.c_void_p,
) -> tuple[int, int] | None:
    """FindAll Thumb descendants under ``element``; return matched center."""
    if automation is None:
        return None
    track = _uia_element_xywh(element)
    if track is None:
        return None
    try:
        from src.recorder.uia_probe import (
            _UIA_ARRAY_GET_ELEMENT,
            _UIA_ARRAY_GET_LENGTH,
            _UIA_FIND_ALL,
            _UIA_THUMB_CONTROL_TYPE_ID,
            _TREE_SCOPE_DESCENDANTS,
            _create_control_type_condition,
            _element_bounding_xyxy,
            match_scrollbar_thumb_center,
        )
    except Exception:
        return None

    type_cond: ctypes.c_void_p | None = None
    found: ctypes.c_void_p | None = None
    thumbs: list[tuple[int, int, int, int]] = []
    try:
        type_cond = _create_control_type_condition(
            automation, int(_UIA_THUMB_CONTROL_TYPE_ID)
        )
        if type_cond is None:
            return None
        find_all = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(element, _UIA_FIND_ALL + 1)[_UIA_FIND_ALL])
        found_ptr = ctypes.c_void_p()
        hr = find_all(
            element,
            int(_TREE_SCOPE_DESCENDANTS),
            type_cond,
            ctypes.byref(found_ptr),
        )
        if hr != _S_OK or not found_ptr:
            return None
        found = found_ptr
        get_length = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(found, _UIA_ARRAY_GET_LENGTH + 1)[_UIA_ARRAY_GET_LENGTH])
        get_element = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(found, _UIA_ARRAY_GET_ELEMENT + 1)[_UIA_ARRAY_GET_ELEMENT])
        length = ctypes.c_int(0)
        if get_length(found, ctypes.byref(length)) != _S_OK:
            return None
        for index in range(min(int(length.value), 32)):
            elem_ptr = ctypes.c_void_p()
            if get_element(found, index, ctypes.byref(elem_ptr)) != _S_OK or not elem_ptr:
                continue
            child = elem_ptr
            try:
                bounds = _element_bounding_xyxy(child)
                if bounds is None:
                    continue
                x1, y1, x2, y2 = (int(v) for v in bounds)
                if x2 <= x1 or y2 <= y1:
                    continue
                thumbs.append((x1, y1, x2, y2))
            finally:
                _com_release(child)
        return match_scrollbar_thumb_center(track, thumbs)
    except Exception:
        return None
    finally:
        _com_release(found)
        _com_release(type_cond)


def _thumb_refresh_point_for_set_host(
    automation: ctypes.c_void_p | None,
    host: ctypes.c_void_p,
) -> tuple[tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Thumb click point + track bbox for the element absolute SetValue used."""
    track = _uia_element_xywh(host)
    if _uia_is_scrollbar_control(host):
        thumb = _uia_thumb_center_under_element(automation, host)
        return thumb, track
    # Leaf RangeValue is often the thumb itself — use its center.
    if track is None:
        return None, None
    sx, sy, sw, sh = track
    return (sx + sw // 2, sy + sh // 2), track


def _grab_scrollbar_region_bgr_for_thumb(
    scrollbar_xywh: tuple[int, int, int, int],
) -> tuple[Any, tuple[int, int]] | None:
    """Screen crop covering ``scrollbar_xywh`` as BGR + origin (pixel thumb)."""
    try:
        import mss
        import numpy as np
    except Exception:
        return None
    sx, sy, sw, sh = (int(v) for v in scrollbar_xywh[:4])
    if sw <= 0 or sh <= 0:
        return None
    pad = 2
    left = sx - pad
    top = sy - pad
    width = sw + 2 * pad
    height = sh + 2 * pad
    try:
        with mss.mss() as sct:
            shot = sct.grab(
                {"left": left, "top": top, "width": width, "height": height}
            )
            bgra = np.asarray(shot, dtype=np.uint8)
            if bgra.ndim != 3 or bgra.shape[2] < 3:
                return None
            bgr = bgra[:, :, :3].copy()
            return bgr, (left, top)
    except Exception:
        return None


def _resolve_absolute_set_thumb_click(
    thumb_xy: tuple[int, int] | None,
    track_xywh: tuple[int, int, int, int] | None,
) -> tuple[int, int] | None:
    """Prefer UIA thumb; optional pixel estimate on track. Never use track center."""
    if thumb_xy is not None:
        return int(thumb_xy[0]), int(thumb_xy[1])
    if track_xywh is None:
        return None
    grabbed = _grab_scrollbar_region_bgr_for_thumb(track_xywh)
    if grabbed is None:
        return None
    bgr, origin = grabbed
    try:
        from cua_mcp.scrollbar_arrows import estimate_scrollbar_thumb_center_from_bgr

        estimated = estimate_scrollbar_thumb_center_from_bgr(
            bgr, track_xywh, screen_origin=origin
        )
    except Exception:
        return None
    if estimated is None:
        return None
    return int(estimated[0]), int(estimated[1])


def _click_scroll_thumb_refresh(xy: tuple[int, int]) -> bool:
    """Left-click ``xy`` to refresh old hosts after absolute SetValue."""
    try:
        import pyautogui
    except Exception:
        return False
    rx, ry = int(xy[0]), int(xy[1])
    try:
        from src.common.run_control import notify_pointer_target

        notify_pointer_target(rx, ry)
    except Exception:
        pass
    try:
        pyautogui.click(x=rx, y=ry, button="left")
        return True
    except Exception:
        try:
            # Fail-safe corner: nudge inward then retry once.
            previous = bool(getattr(pyautogui, "FAILSAFE", True))
            pyautogui.FAILSAFE = False
            try:
                pos = pyautogui.position()
                pyautogui.moveTo(
                    x=max(1, int(pos.x)),
                    y=max(1, int(pos.y)),
                    duration=0,
                )
            finally:
                pyautogui.FAILSAFE = previous
            pyautogui.click(x=rx, y=ry, button="left")
            return True
        except Exception:
            return False


def _uia_control_type_id(element: ctypes.c_void_p) -> int | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    )(
        _com_vtable(element, _UIA_GET_CURRENT_CONTROL_TYPE + 1)[
            _UIA_GET_CURRENT_CONTROL_TYPE
        ]
    )
    value = ctypes.c_int()
    if getter(element, ctypes.byref(value)) != _S_OK:
        return None
    return int(value.value)


def _uia_is_scrollbar_control(element: ctypes.c_void_p) -> bool:
    return _uia_control_type_id(element) == _UIA_SCROLLBAR_CONTROL_TYPE_ID


# RangeValue controls that are not a scroll position (Chrome's side-panel
# resize handle is a Slider with RangeValue 0).
_UIA_NON_SCROLL_RANGE_CONTROL_TYPE_IDS = frozenset(
    {
        50012,  # ProgressBar
        50015,  # Slider
        50016,  # Spinner
    }
)


def _uia_is_non_scroll_range_control(element: ctypes.c_void_p) -> bool:
    try:
        return _uia_control_type_id(element) in _UIA_NON_SCROLL_RANGE_CONTROL_TYPE_IDS
    except Exception:
        return False


def _uia_scroll_axis_for_element(element: ctypes.c_void_p) -> str | None:
    """Prefer Name (Vertical/Horizontal), else bbox orientation."""
    try:
        name = str(_uia_current_bstr(element, _UIA_GET_CURRENT_NAME) or "").casefold()
    except Exception:
        name = ""
    if "vertical" in name:
        return "vertical"
    if "horizontal" in name:
        return "horizontal"
    size = _uia_element_bbox_wh(element)
    if size is None:
        return None
    width, height = size
    return "vertical" if height >= width else "horizontal"


def _uia_range_value_axis_value(
    element: ctypes.c_void_p,
) -> tuple[str, float] | None:
    """Map a RangeValue control to ``(vertical|horizontal, raw Value)``."""
    value = _uia_range_value_raw(element)
    if value is None:
        return None
    axis = _uia_scroll_axis_for_element(element)
    if axis is None:
        return None
    return axis, value


def _uia_range_value_axis_percent(
    element: ctypes.c_void_p,
) -> tuple[str, float] | None:
    """Compatibility alias for :func:`_uia_range_value_axis_value`."""
    return _uia_range_value_axis_value(element)


def _parse_value_pattern_number(raw: str | None) -> float | None:
    """Parse a ValuePattern CurrentValue string as a scroll position number."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not _is_scroll_percent_number(value):
        return None
    return float(value)


def _uia_value_pattern_axis_value(
    element: ctypes.c_void_p,
) -> tuple[str, float] | None:
    """Map ScrollBar ValuePattern CurrentValue to ``(axis, number)``."""
    if not _uia_is_scrollbar_control(element):
        return None
    parsed = _parse_value_pattern_number(_uia_value_pattern_current(element))
    if parsed is None:
        return None
    axis = _uia_scroll_axis_for_element(element)
    if axis is None:
        return None
    return axis, parsed


def _collect_scroll_position(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    limit: int,
) -> tuple[dict[str, float] | float | None, str | None]:
    """Walk parents for absolute Value, else ScrollPattern percents.

    Prefers RangeValue on a ScrollBar host, then ValuePattern CurrentValue on
    that host (old WinForms bars), then RangeValue on a thumb leaf. Returns
    ``(axes_or_legacy_float, source)`` where source is
    ``range_value`` / ``value_pattern`` / ``scroll_pattern`` / ``None``.
    """
    chosen, source, _depth, _axes = _collect_scroll_position_host(
        element, walker, limit
    )
    return chosen, source


def _collect_scroll_position_host(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    limit: int,
) -> tuple[
    dict[str, float] | float | None,
    str | None,
    int | None,
    list[str],
]:
    """Like :func:`_collect_scroll_position`, plus which element supplied it.

    Returns ``(value, source, host_depth, host_axes)``. ``host_depth`` counts
    parents above ``element`` (0 is ``element`` itself); with several axes from
    different elements it is the nearest one. ``host_axes`` are the axes that
    element supplied.
    """
    current: ctypes.c_void_p | None = element
    owned = False
    scrollbar_axes: dict[str, float] = {}
    scrollbar_value_axes: dict[str, float] = {}
    leaf_axes: dict[str, float] = {}
    # axis -> walk depth of the element that supplied it, per bucket.
    scrollbar_depth: dict[str, int] = {}
    scrollbar_value_depth: dict[str, int] = {}
    leaf_depth: dict[str, int] = {}
    legacy: float | None = None
    legacy_depth: int | None = None
    pattern_axes: dict[str, float] | None = None
    pattern_depth: int | None = None
    try:
        for index in range(max(1, limit)):
            if current is None:
                break
            range_ok = not _uia_is_non_scroll_range_control(current)
            oriented = _uia_range_value_axis_value(current) if range_ok else None
            if oriented is not None:
                axis, value = oriented
                if _uia_is_scrollbar_control(current):
                    if axis not in scrollbar_axes:
                        scrollbar_depth[axis] = index
                    scrollbar_axes.setdefault(axis, float(value))
                else:
                    if axis not in leaf_axes:
                        leaf_depth[axis] = index
                    leaf_axes.setdefault(axis, float(value))
            elif range_ok:
                raw = _uia_range_value_raw(current)
                if raw is not None and legacy is None:
                    legacy = float(raw)
                    legacy_depth = index
            value_oriented = _uia_value_pattern_axis_value(current)
            if value_oriented is not None:
                axis, value = value_oriented
                if axis not in scrollbar_value_axes:
                    scrollbar_value_depth[axis] = index
                scrollbar_value_axes.setdefault(axis, float(value))
            if pattern_axes is None:
                found = _uia_scroll_pattern_percents(current)
                if isinstance(found, dict) and found:
                    pattern_axes = {
                        axis: float(value)
                        for axis, value in found.items()
                        if axis in {"vertical", "horizontal"}
                    }
                    pattern_depth = index
            if walker is None:
                break
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = parent is not None
        host_depth: int | None = None
        host_axes: list[str] = []
        depth_map: dict[str, int] = {}
        if scrollbar_axes:
            chosen, source = scrollbar_axes, SCROLL_SOURCE_RANGE_VALUE
            depth_map = scrollbar_depth
        elif scrollbar_value_axes:
            chosen, source = scrollbar_value_axes, SCROLL_SOURCE_VALUE_PATTERN
            depth_map = scrollbar_value_depth
        elif leaf_axes:
            chosen, source = leaf_axes, SCROLL_SOURCE_RANGE_VALUE
            depth_map = leaf_depth
        elif legacy is not None:
            chosen, source = legacy, SCROLL_SOURCE_RANGE_VALUE
            host_depth, host_axes = legacy_depth, ["vertical"]
        elif pattern_axes:
            chosen, source = pattern_axes, SCROLL_SOURCE_SCROLL_PATTERN
            host_depth = pattern_depth
            host_axes = [a for a in ("vertical", "horizontal") if a in pattern_axes]
        else:
            chosen, source = None, None
        if depth_map:
            host_depth = min(depth_map.values())
            host_axes = [
                a
                for a in ("vertical", "horizontal")
                if depth_map.get(a) == host_depth
            ]
        return chosen, source, host_depth, host_axes
    finally:
        if owned and current is not None:
            _com_release(current)


_UIA_WINDOW_CONTROL_TYPE_ID = 50032
_SCROLL_HOST_SIBLING_BUDGET = 160
_SCROLL_HOST_MAX_SIBLINGS = 48
_SCROLL_HOST_BEAM = 6
_SCROLL_HOST_CHILDREN_CAP = 200
_SCROLL_HOST_VISIT_BUDGET = 1200
_SCROLL_HOST_MAX_ROOTS = 4
_SCROLL_HOST_DESCENT_SECONDS = 0.8
_SCROLL_HOST_SEARCH_SECONDS = 0.8

# Replay reads scroll_host at after-time; the idle cache only needs recent ones.
_scroll_host_obs: list[tuple[float, tuple[int, int], dict[str, Any]]] = []
_scroll_host_obs_lock = threading.Lock()


def note_scroll_host_observation(
    cursor_xy: tuple[int, int] | None,
    host: dict[str, Any] | None,
    at: float | None = None,
) -> None:
    """Remember the ``scroll_host`` found by a read made at ``cursor_xy``."""
    if cursor_xy is None or not isinstance(host, dict) or not host:
        return
    entry = (
        time.time() if at is None else float(at),
        (int(cursor_xy[0]), int(cursor_xy[1])),
        dict(host),
    )
    with _scroll_host_obs_lock:
        _scroll_host_obs.append(entry)
        if len(_scroll_host_obs) > _SCROLL_OBS_MAX:
            del _scroll_host_obs[: len(_scroll_host_obs) - _SCROLL_OBS_MAX]


def latest_scroll_host(
    points: list[tuple[int, int]],
    *,
    not_before: float | None = None,
    not_after: float | None = None,
    axes: set[str] | None = None,
    radius_px: int = SCROLL_OBS_RADIUS_PX,
) -> dict[str, Any] | None:
    """Newest ``scroll_host`` read near any of ``points`` (same bounds as scroll)."""
    if not points:
        return None
    with _scroll_host_obs_lock:
        entries = list(_scroll_host_obs)
    for stamp, xy, host in reversed(entries):
        if not_after is not None and stamp > not_after:
            continue
        if not_before is not None and stamp < not_before:
            break
        host_axes = [a for a in (host.get("axes") or []) if a in ("vertical", "horizontal")]
        if axes and host_axes and not (axes & set(host_axes)):
            continue
        got = {axis: 0.0 for axis in host_axes}
        if any(_scroll_obs_near(xy, p, got, radius_px) for p in points):
            return dict(host)
    return None


def _log_scroll_host(message: str) -> None:
    try:
        from src.common.run_state import log_info_if_ready

        log_info_if_ready(message)
    except Exception:
        pass


def _uia_control_type_token(element: ctypes.c_void_p) -> str:
    """Stable control type token; unmapped ids fall back to ``type_<id>``."""
    from src.recorder import uia_probe as probe

    type_id = _uia_control_type_id(element)
    if type_id is None:
        return ""
    return probe.control_type_token_from_id(type_id) or f"type_{int(type_id)}"


def _uia_compare_elements(
    automation: ctypes.c_void_p,
    left: ctypes.c_void_p,
    right: ctypes.c_void_p,
) -> bool:
    try:
        compare = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(automation, _UIA_COMPARE_ELEMENTS + 1)[_UIA_COMPARE_ELEMENTS])
        same = ctypes.c_int(0)
        return compare(automation, left, right, ctypes.byref(same)) == _S_OK and bool(
            same.value
        )
    except Exception:
        return False


def _uia_node_signature(
    element: ctypes.c_void_p,
    *,
    control_type: str | None = None,
) -> dict[str, Any]:
    """``{control_type, automation_id, class_name, name}`` of one element."""
    from src.recorder.scroll_host import normalize_scroll_node

    raw: dict[str, Any] = {
        "control_type": (
            control_type if control_type is not None else _uia_control_type_token(element)
        )
    }
    for key, slot in (
        ("automation_id", _UIA_GET_CURRENT_AUTOMATION_ID),
        ("class_name", _UIA_GET_CURRENT_CLASS_NAME),
        ("name", _UIA_GET_CURRENT_NAME),
    ):
        try:
            raw[key] = str(_uia_current_bstr(element, slot) or "").strip()
        except Exception:
            raw[key] = ""
    return normalize_scroll_node(raw)


def _uia_sibling_index(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p,
    parent: ctypes.c_void_p,
    child: ctypes.c_void_p,
    control_type: str,
    budget: list[int],
) -> int | None:
    """Index of ``child`` among ``parent``'s children of the same control type."""
    from src.recorder.uia_probe import _walker_first_child, _walker_next_sibling

    count = 0
    visited = 0
    sibling = _walker_first_child(walker, parent)
    try:
        while (
            sibling is not None
            and visited < _SCROLL_HOST_MAX_SIBLINGS
            and budget[0] > 0
        ):
            visited += 1
            budget[0] -= 1
            if _uia_compare_elements(automation, sibling, child):
                return count
            if _uia_control_type_token(sibling) == control_type:
                count += 1
            following = _walker_next_sibling(walker, sibling)
            _com_release(sibling)
            sibling = following
        return None
    finally:
        _com_release(sibling)


def _scroll_host_is_root(
    element: ctypes.c_void_p,
    root: WindowInfo | None,
    root_hwnd: int,
) -> bool:
    """True when ``element`` is the top-level window the host lives in."""
    from src.recorder import uia_probe as probe

    if root_hwnd:
        try:
            if int(probe._element_native_hwnd(element)) == int(root_hwnd):
                return True
        except Exception:
            pass
    if _uia_control_type_id(element) != _UIA_WINDOW_CONTROL_TYPE_ID:
        return False
    if root is None:
        return True
    try:
        class_name = str(_uia_current_bstr(element, _UIA_GET_CURRENT_CLASS_NAME) or "")
    except Exception:
        class_name = ""
    return class_name.strip() == str(root.class_name or "").strip()


def _scroll_host_payload(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    host: ctypes.c_void_p,
    *,
    axes: list[str],
    source: str | None,
    root: WindowInfo | None,
) -> dict[str, Any] | None:
    """Identity and parent chain of the element that supplied the scroll value."""
    from src.recorder.scroll_host import SCROLL_HOST_CHAIN_MAX, normalize_scroll_host

    if walker is None:
        return None
    budget = [_SCROLL_HOST_SIBLING_BUDGET]
    node = _uia_node_signature(host)
    root_hwnd = int(root.hwnd) if root is not None else 0
    chain: list[dict[str, Any]] = []
    complete = False
    child = host
    child_node = node
    child_owned = False
    try:
        for _ in range(SCROLL_HOST_CHAIN_MAX):
            parent = _uia_parent(walker, child)
            if parent is None:
                break
            index = _uia_sibling_index(
                automation,
                walker,
                parent,
                child,
                str(child_node.get("control_type") or ""),
                budget,
            )
            if index is not None:
                child_node["sibling_index"] = int(index)
            if child_owned:
                _com_release(child)
            child, child_owned = parent, True
            child_node = _uia_node_signature(parent)
            chain.append(child_node)
            if _scroll_host_is_root(parent, root, root_hwnd):
                complete = True
                break
    finally:
        if child_owned:
            _com_release(child)
    out: dict[str, Any] = dict(node)
    if axes:
        out["axes"] = list(axes)
    if source:
        out["source"] = source
    host_rect = _uia_element_xywh(host)
    if root is not None:
        process = root.process_name or _process_name_for_pid(root.pid)
        window = {"class_name": str(root.class_name or "")}
        if process:
            window["process_name"] = str(process)
        out["window"] = window
        if host_rect is not None:
            out["rel_bbox"] = [
                int(host_rect[0]) - int(root.left),
                int(host_rect[1]) - int(root.top),
                int(host_rect[2]),
                int(host_rect[3]),
            ]
    out["chain"] = chain
    out["chain_complete"] = complete
    return normalize_scroll_host(out)


def _scroll_host_supports(element: ctypes.c_void_p, host: dict[str, Any]) -> bool:
    """True when ``element`` still exposes the recorded source and axes."""
    chosen, source = _collect_scroll_position(element, None, 1)
    if chosen is None:
        return False
    want_source = str(host.get("source") or "").strip()
    if want_source and source != want_source:
        return False
    axes = [a for a in (host.get("axes") or []) if a in ("vertical", "horizontal")]
    if not axes:
        return True
    if not isinstance(chosen, dict):
        return axes == ["vertical"]
    return all(axis in chosen for axis in axes)


def _scroll_host_children(
    walker: ctypes.c_void_p,
    element: ctypes.c_void_p,
    want_type: str,
    *,
    keep_all: bool = False,
) -> list[tuple[ctypes.c_void_p, dict[str, Any], bool]]:
    """Children of ``element`` as ``(child, node, type_matches)``; caller releases.

    ``sibling_index`` counts same-type siblings, the way recording does. Full
    node properties are read only for children of ``want_type`` (others cannot
    match); ``keep_all`` also returns the rest so a search can descend them.
    """
    from src.recorder.uia_probe import _walker_first_child, _walker_next_sibling

    out: list[tuple[ctypes.c_void_p, dict[str, Any], bool]] = []
    counters: dict[str, int] = {}
    child = _walker_first_child(walker, element)
    while child is not None and len(out) < _SCROLL_HOST_CHILDREN_CAP:
        token = _uia_control_type_token(child)
        index = counters.get(token, 0)
        counters[token] = index + 1
        matches = not want_type or token == want_type
        following = _walker_next_sibling(walker, child)
        if matches:
            node = _uia_node_signature(child, control_type=token)
            node["sibling_index"] = index
            out.append((child, node, True))
        elif keep_all:
            out.append((child, {"control_type": token, "sibling_index": index}, False))
        else:
            _com_release(child)
        child = following
    _com_release(child)
    return out


def _scroll_host_candidate_rows(
    candidates: list[tuple[ctypes.c_void_p, dict[str, Any], float]],
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Pick the clear best supported candidate; release every other element."""
    from src.recorder.scroll_host import pick_scroll_candidate

    supported: list[tuple[ctypes.c_void_p, dict[str, Any], float]] = []
    for element, node, path in candidates:
        if _scroll_host_supports(element, host):
            supported.append((element, node, path))
        else:
            _com_release(element)
    if not supported:
        return None
    rows: list[dict[str, Any]] = []
    for element, node, path in supported:
        row = dict(node)
        row["path_score"] = float(path)
        rect = _uia_element_xywh(element) if len(supported) > 1 else None
        if rect is not None and root is not None:
            row["rel_bbox"] = [
                int(rect[0]) - int(root.left),
                int(rect[1]) - int(root.top),
                int(rect[2]),
                int(rect[3]),
            ]
        rows.append(row)
    picked = pick_scroll_candidate(host, rows)
    chosen: ctypes.c_void_p | None = None
    for index, (element, _node, _path) in enumerate(supported):
        if picked is not None and index == picked:
            chosen = element
        else:
            _com_release(element)
    return chosen


def _descend_scroll_host(
    walker: ctypes.c_void_p,
    root_element: ctypes.c_void_p,
    root: WindowInfo | None,
    host: dict[str, Any],
    levels: list[dict[str, Any]],
) -> ctypes.c_void_p | None:
    """Follow the recorded chain from the window root down to the host."""
    from src.recorder.scroll_host import score_scroll_node

    deadline = time.monotonic() + _SCROLL_HOST_DESCENT_SECONDS
    visited = 0
    # (element, node, path_score, owned). The root is owned by the caller.
    frontier: list[tuple[ctypes.c_void_p, dict[str, Any], float, bool]] = [
        (root_element, {}, 0.0, False)
    ]
    try:
        for level in levels:
            want_type = str(level.get("control_type") or "")
            nxt: list[tuple[ctypes.c_void_p, dict[str, Any], float, bool]] = []
            for element, _node, path, owned in frontier:
                if time.monotonic() < deadline and visited < _SCROLL_HOST_VISIT_BUDGET:
                    for child, node, _m in _scroll_host_children(
                        walker, element, want_type
                    ):
                        visited += 1
                        score = score_scroll_node(level, node)
                        if score is None:
                            _com_release(child)
                            continue
                        nxt.append((child, node, path + score, True))
                if owned:
                    _com_release(element)
            frontier = []
            nxt.sort(key=lambda item: -item[2])
            for extra in nxt[_SCROLL_HOST_BEAM:]:
                _com_release(extra[0])
            frontier = nxt[:_SCROLL_HOST_BEAM]
            if not frontier:
                return None
        candidates = [(el, node, path) for el, node, path, _o in frontier]
        frontier = []
        return _scroll_host_candidate_rows(candidates, root, host)
    finally:
        for element, _node, _path, owned in frontier:
            if owned:
                _com_release(element)


def _search_scroll_host(
    walker: ctypes.c_void_p,
    root_element: ctypes.c_void_p,
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Breadth-first search under the window for the host node (short chains)."""
    from collections import deque

    from src.recorder.scroll_host import scroll_host_node, score_scroll_node

    spec = scroll_host_node(host)
    want_type = str(spec.get("control_type") or "")
    deadline = time.monotonic() + _SCROLL_HOST_SEARCH_SECONDS
    visited = 0
    queue: deque[tuple[ctypes.c_void_p, bool]] = deque([(root_element, False)])
    candidates: list[tuple[ctypes.c_void_p, dict[str, Any], float]] = []
    try:
        while queue:
            element, owned = queue.popleft()
            try:
                if time.monotonic() >= deadline or visited >= _SCROLL_HOST_VISIT_BUDGET:
                    continue
                for child, node, matches in _scroll_host_children(
                    walker, element, want_type, keep_all=True
                ):
                    visited += 1
                    score = score_scroll_node(spec, node) if matches else None
                    if score is not None:
                        # A candidate is not searched further down.
                        candidates.append((child, node, score))
                    else:
                        queue.append((child, True))
            finally:
                if owned:
                    _com_release(element)
    finally:
        for element, owned in queue:
            if owned:
                _com_release(element)
    return _scroll_host_candidate_rows(candidates, root, host)


def _scroll_host_root_windows(host: dict[str, Any]) -> list[WindowInfo]:
    """Live top-level windows the recorded host could live in (foreground first)."""
    try:
        windows = snapshot_top_level_windows()
    except Exception:
        return []
    window = host.get("window") if isinstance(host.get("window"), dict) else {}
    try:
        foreground = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        foreground = 0
    matched: list[WindowInfo] = []
    for win in windows:
        identity = identity_from_window(win)
        if _is_agent_identity(identity):
            continue
        if window:
            if not identity_matches_recorded(window, identity):
                continue
        elif int(win.hwnd) != foreground:
            continue
        matched.append(win)
    matched.sort(key=lambda win: 0 if int(win.hwnd) == foreground else 1)
    return matched[:_SCROLL_HOST_MAX_ROOTS]


def _probe_scroll_host_by_bbox(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Fast-path host resolution via ``ElementFromPoint`` at ``rel_bbox`` center."""
    if root is None or automation is None or walker is None:
        return None
    from src.recorder import uia_probe as probe
    from src.recorder.scroll_host import (
        score_scroll_node,
        scroll_host_bbox_center,
        scroll_host_node,
    )

    center = scroll_host_bbox_center(host, int(root.left), int(root.top))
    if center is None:
        return None
    px, py = center
    point_el = probe._element_from_point(automation, px, py)
    if not point_el:
        return None

    spec = scroll_host_node(host)
    chain = host.get("chain") if isinstance(host.get("chain"), list) else []
    candidates: list[tuple[ctypes.c_void_p, dict[str, Any], float]] = []

    def _score_ancestors(el: ctypes.c_void_p) -> float:
        if not chain:
            return 0.0
        total = 0.0
        cur: ctypes.c_void_p | None = el
        owned_cur = False
        try:
            for anc_spec in chain:
                parent = _uia_parent(walker, cur) if cur is not None else None
                if owned_cur and cur is not None:
                    _com_release(cur)
                cur = parent
                owned_cur = parent is not None
                if cur is None:
                    break
                anc_node = _uia_node_signature(cur)
                s = score_scroll_node(anc_spec, anc_node)
                if s is None:
                    break
                total += s
        finally:
            if owned_cur and cur is not None:
                _com_release(cur)
        return total

    current: ctypes.c_void_p | None = point_el
    try:
        for _ in range(_SCROLL_HOST_BBOX_PARENT_WALK):
            if current is None:
                break
            node = _uia_node_signature(current)
            score = score_scroll_node(spec, node)
            if score is not None and _scroll_host_supports(current, host):
                path_score = _score_ancestors(current)
                candidates.append((current, node, path_score))
                current = None
                break
            child = _scroll_child_under_point(walker, current, (px, py))
            if child is not None:
                child_node = _uia_node_signature(child)
                child_score = score_scroll_node(spec, child_node)
                if child_score is not None and _scroll_host_supports(child, host):
                    path_score = _score_ancestors(child)
                    candidates.append((child, child_node, path_score))
                    break
                _com_release(child)
            parent = _uia_parent(walker, current)
            _com_release(current)
            current = parent
    finally:
        if current is not None:
            _com_release(current)

    if not candidates:
        return None
    return _scroll_host_candidate_rows(candidates, root, host)


def _descend_scroll_host_from_subroot(
    walker: ctypes.c_void_p,
    root_element: ctypes.c_void_p,
    root: WindowInfo | None,
    host: dict[str, Any],
) -> ctypes.c_void_p | None:
    """Locate a recorded sub-root (e.g. ``RootWebArea``) and descend its chain."""
    from collections import deque

    from src.recorder.scroll_host import score_scroll_node, scroll_host_subroot_levels

    sub = scroll_host_subroot_levels(host)
    if sub is None:
        return None
    subroot_spec, levels = sub
    want_type = str(subroot_spec.get("control_type") or "")
    deadline = time.monotonic() + _SCROLL_HOST_SEARCH_SECONDS
    visited = 0
    queue: deque[tuple[ctypes.c_void_p, bool]] = deque([(root_element, False)])
    subroots: list[tuple[ctypes.c_void_p, float]] = []
    try:
        while queue:
            element, owned = queue.popleft()
            try:
                if time.monotonic() >= deadline or visited >= _SCROLL_HOST_VISIT_BUDGET:
                    continue
                for child, node, matches in _scroll_host_children(
                    walker, element, want_type, keep_all=True
                ):
                    visited += 1
                    score = score_scroll_node(subroot_spec, node) if matches else None
                    if score is not None:
                        subroots.append((child, score))
                    else:
                        queue.append((child, True))
            finally:
                if owned:
                    _com_release(element)
    finally:
        for element, owned in queue:
            if owned:
                _com_release(element)

    subroots.sort(key=lambda item: -item[1])
    chosen: ctypes.c_void_p | None = None
    try:
        for sub_el, _score in subroots:
            if chosen is None:
                chosen = _descend_scroll_host(walker, sub_el, root, host, levels)
            _com_release(sub_el)
    except Exception:
        for sub_el, _score in subroots:
            _com_release(sub_el)
        raise
    return chosen


def _resolve_scroll_host_element(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    scroll_host: Any,
) -> ctypes.c_void_p | None:
    """Find the live element for a recorded ``scroll_host``. Caller releases it."""
    from src.recorder import uia_probe as probe
    from src.recorder.scroll_host import normalize_scroll_host, scroll_host_levels

    host = normalize_scroll_host(scroll_host)
    if host is None or automation is None or walker is None:
        return None
    levels = scroll_host_levels(host)
    for root in _scroll_host_root_windows(host):
        root_element = probe._element_from_handle(automation, int(root.hwnd))
        if not root_element:
            continue
        try:
            found = None
            if levels is not None:
                found = _descend_scroll_host(walker, root_element, root, host, levels)
            if found is None:
                found = _probe_scroll_host_by_bbox(automation, walker, root, host)
            if found is None and levels is None:
                found = _descend_scroll_host_from_subroot(
                    walker, root_element, root, host
                )
            if found is None:
                found = _search_scroll_host(walker, root_element, root, host)
        finally:
            _com_release(root_element)
        if found is not None:
            return found
    return None


def _resolve_scroll_host_bbox_impl(
    scroll_host: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    if os.name != "nt" or not scroll_host:
        return None
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return None
    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    try:
        clsid = _guid_from_string(_CLSID_CUIAutomation)
        iid = _guid_from_string(_IID_IUIAutomation)
        automation_ptr = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(iid),
            ctypes.byref(automation_ptr),
        )
        if hr != _S_OK or not automation_ptr:
            return None
        automation = automation_ptr
        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
        walker_ptr = ctypes.c_void_p()
        hr = get_walker(automation, ctypes.byref(walker_ptr))
        if hr == _S_OK and walker_ptr:
            walker = walker_ptr
        host_element = _resolve_scroll_host_element(automation, walker, scroll_host)
        if host_element is None:
            return None
        try:
            return _uia_element_xywh(host_element)
        finally:
            _com_release(host_element)
    except Exception:
        return None
    finally:
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def resolve_scroll_host_bbox(
    scroll_host: dict[str, Any] | None,
) -> tuple[int, int, int, int] | None:
    """Resolve ``scroll_host`` and return its live screen ``(x, y, w, h)`` bbox."""
    if not isinstance(scroll_host, dict) or not scroll_host:
        return None
    from src.recorder.uia_thread import uia_call

    try:
        return uia_call(
            _resolve_scroll_host_bbox_impl,
            scroll_host=scroll_host,
            timeout_s=2.5,
        )
    except Exception:
        return None


def _scroll_host_for_point(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    point_element: ctypes.c_void_p,
    depth: int,
    axes: list[str],
    source: str | None,
    cursor_xy: tuple[int, int] | None,
) -> dict[str, Any] | None:
    """``scroll_host`` for the element ``depth`` parents above ``point_element``."""
    try:
        root = (
            window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
            if cursor_xy is not None
            else None
        )
        current: ctypes.c_void_p | None = point_element
        owned = False
        try:
            for _ in range(max(0, int(depth))):
                if walker is None or current is None:
                    return None
                parent = _uia_parent(walker, current)
                if owned:
                    _com_release(current)
                current = parent
                owned = parent is not None
                if current is None:
                    return None
            if current is None:
                return None
            return _scroll_host_payload(
                automation,
                walker,
                current,
                axes=axes,
                source=source,
                root=root,
            )
        finally:
            if owned and current is not None:
                _com_release(current)
    except Exception:
        return None


_SCROLL_CHILD_SCAN_MAX = 32


def _scroll_child_under_point(
    walker: ctypes.c_void_p | None,
    element: ctypes.c_void_p,
    cursor_xy: tuple[int, int] | None,
) -> ctypes.c_void_p | None:
    """Direct child of ``element`` under ``cursor_xy`` that scrolls. Caller releases.

    ElementFromPoint on a web scrollbar gutter returns the scroll *container*
    (Gemini's ``chat-history-scroll-container``); the ScrollPattern lives on
    its same-rect child, which the parent walk never visits.
    """
    if walker is None or cursor_xy is None:
        return None
    from src.recorder.uia_probe import _walker_first_child, _walker_next_sibling

    px, py = int(cursor_xy[0]), int(cursor_xy[1])
    child = _walker_first_child(walker, element)
    scanned = 0
    while child is not None and scanned < _SCROLL_CHILD_SCAN_MAX:
        scanned += 1
        rect = _uia_element_xywh(child)
        if (
            rect is not None
            and rect[0] <= px < rect[0] + rect[2]
            and rect[1] <= py < rect[1] + rect[3]
            and _uia_scroll_pattern_percents(child)
        ):
            return child
        following = _walker_next_sibling(walker, child)
        _com_release(child)
        child = following
    _com_release(child)
    return None


def _read_scroll_via_host(
    automation: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    scroll_host: Any,
) -> tuple[dict[str, float] | float | None, str | None]:
    """Read scroll straight from the recorded host element, if it resolves."""
    element = _resolve_scroll_host_element(automation, walker, scroll_host)
    if element is None:
        return None, None
    try:
        return _collect_scroll_position(element, None, 1)
    finally:
        _com_release(element)


def _apply_scroll_percents(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    *,
    vertical: float | None = None,
    horizontal: float | None = None,
    limit: int = _UIA_PARENT_WALK_SCROLL,
    absolute_range_value: bool = False,
    automation: ctypes.c_void_p | None = None,
) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Set requested scroll axes under ``element`` using the same walk as read.

    When ``absolute_range_value`` is True, tries RangeValue.SetValue(absolute)
    then ValuePattern.SetValue on a ScrollBar host (old WinForms bars).
    Otherwise prefers ScrollPattern.SetScrollPercent, then RangeValue
    percent-of-span for legacy callers.

    Returns ``(ok, thumb_xy, track_xywh)``. ``thumb_xy`` / ``track_xywh`` are
    filled only after a successful absolute SetValue (for a follow-up thumb
    refresh click). Percent-path settle leaves them ``None``.
    """
    requested: dict[str, float] = {}
    if vertical is not None:
        requested["vertical"] = float(vertical)
    if horizontal is not None:
        requested["horizontal"] = float(horizontal)
    if not requested:
        return False, None, None

    current: ctypes.c_void_p | None = element
    owned = False
    set_axes: set[str] = set()
    # Snapshot thumb/track while the SetValue host COM pointer is still live.
    thumb_xy_out: tuple[int, int] | None = None
    track_xywh_out: tuple[int, int, int, int] | None = None

    def _result(
        ok: bool,
    ) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
        if not ok or not absolute_range_value:
            return ok, None, None
        return ok, thumb_xy_out, track_xywh_out

    try:
        for _index in range(max(1, limit)):
            if current is None:
                break
            remaining = {
                axis: value
                for axis, value in requested.items()
                if axis not in set_axes
            }
            if not remaining:
                return _result(True)

            if absolute_range_value:
                before_count = len(set_axes)
                oriented = _uia_range_value_axis_value(current)
                if oriented is not None:
                    axis, _current = oriented
                    if axis in remaining and axis not in set_axes:
                        if _uia_range_value_set_absolute(current, remaining[axis]):
                            set_axes.add(axis)
                elif "vertical" in remaining and "vertical" not in set_axes:
                    raw = _uia_range_value_raw(current)
                    if raw is not None:
                        if _uia_range_value_set_absolute(
                            current, remaining["vertical"]
                        ):
                            set_axes.add("vertical")
                # ValuePattern may be present with an empty CurrentValue; still
                # SetValue on ScrollBar hosts that expose the pattern.
                if _uia_is_scrollbar_control(current):
                    axis = _uia_scroll_axis_for_element(current)
                    if (
                        axis is not None
                        and axis in remaining
                        and axis not in set_axes
                        and _uia_value_pattern_current(current) is not None
                    ):
                        token = format_scroll_percent_instruction_token(
                            remaining[axis]
                        )
                        if _uia_value_pattern_set(current, token):
                            set_axes.add(axis)
                if len(set_axes) > before_count:
                    thumb_xy_out, track_xywh_out = _thumb_refresh_point_for_set_host(
                        automation, current
                    )
            else:
                pattern_axes = _uia_scroll_pattern_percents(current)
                if isinstance(pattern_axes, dict) and pattern_axes:
                    h_arg = (
                        remaining["horizontal"]
                        if "horizontal" in remaining and "horizontal" in pattern_axes
                        else None
                    )
                    v_arg = (
                        remaining["vertical"]
                        if "vertical" in remaining and "vertical" in pattern_axes
                        else None
                    )
                    if h_arg is not None or v_arg is not None:
                        if _uia_scroll_pattern_set_percents(
                            current,
                            horizontal=h_arg,
                            vertical=v_arg,
                        ):
                            if h_arg is not None:
                                set_axes.add("horizontal")
                            if v_arg is not None:
                                set_axes.add("vertical")
                    # ScrollPattern owns this scrollable; do not keep walking for
                    # sibling RangeValue bars once a pattern is present.
                    return set_axes.issuperset(requested.keys()), None, None

                oriented = _uia_range_value_axis_value(current)
                if oriented is not None:
                    axis, _current = oriented
                    if axis in remaining and axis not in set_axes:
                        if _uia_range_value_set_percent(current, remaining[axis]):
                            set_axes.add(axis)
                elif "vertical" in remaining and "vertical" not in set_axes:
                    raw = _uia_range_value_raw(current)
                    if raw is not None:
                        if _uia_range_value_set_percent(
                            current, remaining["vertical"]
                        ):
                            set_axes.add("vertical")

            if set_axes.issuperset(requested.keys()):
                return _result(True)
            if walker is None:
                break
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = parent is not None
        return _result(set_axes.issuperset(requested.keys()))
    finally:
        if owned and current is not None:
            _com_release(current)


def _uia_parent(walker: ctypes.c_void_p, element: ctypes.c_void_p) -> ctypes.c_void_p | None:
    getter = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(walker, _UIA_WALKER_GET_PARENT + 1)[_UIA_WALKER_GET_PARENT])
    parent = ctypes.c_void_p()
    hr = getter(walker, element, ctypes.byref(parent))
    if hr != _S_OK or not parent:
        return None
    return parent


def _uia_focused_root_hwnd(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
) -> int:
    """Root hwnd of the focused control. Child elements often have no handle."""
    from src.recorder.uia_probe import _element_native_hwnd

    current: ctypes.c_void_p | None = element
    owned = False
    try:
        for _index in range(_UIA_PARENT_WALK_FOCUS_WINDOW):
            if current is None:
                return 0
            try:
                native = _element_native_hwnd(current)
            except Exception:
                native = 0
            root = _root_hwnd(native)
            if root:
                return root
            if walker is None:
                return 0
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = True
        return 0
    finally:
        if owned and current is not None:
            _com_release(current)


def _walk_for(
    element: ctypes.c_void_p,
    walker: ctypes.c_void_p | None,
    limit: int,
    reader: Callable[[ctypes.c_void_p], Any],
) -> Any:
    current: ctypes.c_void_p | None = element
    owned = False
    for _index in range(max(1, limit)):
        if current is None:
            return None
        try:
            found = reader(current)
        except Exception:
            found = None
        if found is not None:
            if owned:
                _com_release(current)
            return found
        if walker is None:
            break
        parent = _uia_parent(walker, current)
        if owned:
            _com_release(current)
        current = parent
        owned = True
    if owned and current is not None:
        _com_release(current)
    return None


@skip_if_caller_gave_up
def _read_uia_fields_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    want_control: bool,
    want_focused: bool,
    want_scroll: bool,
    want_combo: bool = False,
    want_scroll_host: bool = False,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One automation object for the fields this step asked for. Empty on failure.

    ``want_scroll_host`` (recording) also stores ``scroll_host``: identity and
    parent chain of the element that supplied the scroll value. ``scroll_host``
    (replay) reads the scroll straight from that element first, then falls back
    to the point walk; ``scroll_via`` names the path that answered.
    """
    if os.name != "nt" or not (
        want_control or want_focused or want_scroll or want_combo
    ):
        return {}
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return {}

    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    point_element: ctypes.c_void_p | None = None
    focused: ctypes.c_void_p | None = None
    fields: dict[str, Any] = {}
    try:
        clsid = _guid_from_string(_CLSID_CUIAutomation)
        iid = _guid_from_string(_IID_IUIAutomation)
        automation_ptr = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(iid),
            ctypes.byref(automation_ptr),
        )
        if hr != _S_OK or not automation_ptr:
            return {}
        automation = automation_ptr

        need_point = want_control or want_scroll or want_combo
        if need_point and cursor_xy is not None:
            from src.recorder.uia_probe import _element_from_point

            point_element = _element_from_point(
                automation, int(cursor_xy[0]), int(cursor_xy[1])
            )

        if want_focused or want_combo:
            get_focused = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(
                _com_vtable(automation, _UIA_GET_FOCUSED_ELEMENT_INDEX + 1)[
                    _UIA_GET_FOCUSED_ELEMENT_INDEX
                ]
            )
            focused_ptr = ctypes.c_void_p()
            hr = get_focused(automation, ctypes.byref(focused_ptr))
            if hr == _S_OK and focused_ptr:
                focused = focused_ptr

        # Focused children often have no native handle, so the parent walk needs
        # a walker even when the step did not ask for a point-element control.
        use_scroll_host = bool(want_scroll and scroll_host)
        need_walker = (
            want_focused
            or use_scroll_host
            or (
                point_element is not None
                and (want_control or want_scroll or want_combo)
            )
        )
        if need_walker:
            get_walker = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
            walker_ptr = ctypes.c_void_p()
            hr = get_walker(automation, ctypes.byref(walker_ptr))
            if hr == _S_OK and walker_ptr:
                walker = walker_ptr

        if want_control and point_element is not None:
            state = _walk_for(
                point_element,
                walker,
                _UIA_PARENT_WALK_CONTROL,
                _uia_control_state,
            )
            if isinstance(state, str) and state:
                fields["control_state"] = state
            expand_state = _walk_for(
                point_element,
                walker,
                _UIA_PARENT_WALK_CONTROL,
                _uia_expand_state,
            )
            if isinstance(expand_state, str) and expand_state:
                fields["expand_state"] = expand_state
        if want_scroll and (point_element is not None or use_scroll_host):
            # RangeValue.Value first (raw); else ScrollPattern percents.
            scroll_sampled_at = time.time()
            collected: dict[str, float] | float | None = None
            scroll_source: str | None = None
            host_depth: int | None = None
            host_axes: list[str] = []
            scroll_via: str | None = None
            if use_scroll_host:
                collected, scroll_source = _read_scroll_via_host(
                    automation, walker, scroll_host
                )
                if collected is not None:
                    scroll_via = "host"
                else:
                    _log_scroll_host(
                        "scroll host not resolved; "
                        + (
                            "falling back to the pinned point"
                            if point_element is not None
                            else "no pinned point to fall back to"
                        )
                    )
            if collected is None and point_element is not None:
                (
                    collected,
                    scroll_source,
                    host_depth,
                    host_axes,
                ) = _collect_scroll_position_host(
                    point_element,
                    walker,
                    _UIA_PARENT_WALK_SCROLL,
                )
                if use_scroll_host and collected is not None:
                    scroll_via = "point"
            child_host_payload: dict[str, Any] | None = None
            if collected is None and point_element is not None:
                scroll_child = _scroll_child_under_point(walker, point_element, cursor_xy)
                if scroll_child is not None:
                    try:
                        (
                            collected,
                            scroll_source,
                            _child_depth,
                            host_axes,
                        ) = _collect_scroll_position_host(scroll_child, None, 1)
                        if use_scroll_host and collected is not None:
                            scroll_via = "point"
                        if want_scroll_host and scroll_via is None and collected is not None:
                            child_host_payload = _scroll_host_payload(
                                automation,
                                walker,
                                scroll_child,
                                axes=host_axes,
                                source=scroll_source,
                                root=(
                                    window_at_point(int(cursor_xy[0]), int(cursor_xy[1]))
                                    if cursor_xy is not None
                                    else None
                                ),
                            )
                    except Exception:
                        pass
                    finally:
                        _com_release(scroll_child)
            if child_host_payload:
                fields["scroll_host"] = child_host_payload
            if use_scroll_host and scroll_via:
                fields["scroll_via"] = scroll_via
                _log_scroll_host(f"scroll read via {scroll_via}")
            if (
                want_scroll_host
                and scroll_via is None
                and collected is not None
                and host_depth is not None
                and point_element is not None
            ):
                host_payload = _scroll_host_for_point(
                    automation,
                    walker,
                    point_element,
                    host_depth,
                    host_axes,
                    scroll_source,
                    cursor_xy,
                )
                if host_payload:
                    fields["scroll_host"] = host_payload
            if isinstance(collected, dict) and collected:
                fields["scroll"] = {
                    axis: round(float(value), 1)
                    for axis, value in collected.items()
                    if axis in {"vertical", "horizontal"}
                    and _is_scroll_percent_number(value)
                }
                if scroll_source:
                    fields["scroll_source"] = scroll_source
            elif isinstance(collected, float):
                fields["scroll"] = collected
                if scroll_source:
                    fields["scroll_source"] = scroll_source
            observed = fields.get("scroll")
            if (
                isinstance(observed, dict)
                and observed
                and cursor_xy is not None
                and point_element is not None
            ):
                note_scroll_observation(
                    cursor_xy,
                    observed,
                    fields.get("scroll_source")
                    if isinstance(fields.get("scroll_source"), str)
                    else None,
                    _scroll_target_payload(automation, point_element),
                    at=scroll_sampled_at,
                )
                if isinstance(fields.get("scroll_host"), dict):
                    note_scroll_host_observation(
                        cursor_xy, fields["scroll_host"], at=scroll_sampled_at
                    )
        if want_combo:
            combo_fields = _collect_combo_fields(point_element, walker, focused)
            if combo_fields:
                fields.update(combo_fields)
                if cursor_xy is not None:
                    remember_combo_pin(cursor_xy)
        if want_focused:
            focused_value = None
            if focused is not None:
                focused_value = _uia_focused_value(focused)
                focused_hwnd = _uia_focused_root_hwnd(focused, walker)
                if focused_hwnd:
                    fields["focused_window_hwnd"] = focused_hwnd
            fields["focused"] = focused_value
        return fields
    except Exception:
        return fields
    finally:
        _com_release(focused)
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def read_uia_fields(
    *,
    cursor_xy: tuple[int, int] | None,
    want_control: bool,
    want_focused: bool,
    want_scroll: bool,
    want_combo: bool = False,
    want_scroll_host: bool = False,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Marshal UIA field reads onto the dedicated UIA worker thread."""
    from src.recorder.uia_thread import uia_call

    host_kwargs: dict[str, Any] = {}
    if want_scroll_host:
        host_kwargs["want_scroll_host"] = True
    if scroll_host:
        host_kwargs["scroll_host"] = scroll_host
    try:
        result = uia_call(
            _read_uia_fields_impl,
            cursor_xy=cursor_xy,
            want_control=want_control,
            want_focused=want_focused,
            want_scroll=want_scroll,
            want_combo=want_combo,
            timeout_s=2.5,
            **host_kwargs,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}


def _set_scroll_percents_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    vertical: float | None,
    horizontal: float | None,
    absolute_range_value: bool = False,
    scroll_host: dict[str, Any] | None = None,
) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Set scroll on the recorded host, else ElementFromPoint + parent walk.

    With ``scroll_host`` the recorded element is resolved and set directly; a
    miss (or a partial set) falls back to the pinned point.
    """
    if os.name != "nt":
        return False, None, None
    if vertical is None and horizontal is None:
        return False, None, None
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return False, None, None

    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    point_element: ctypes.c_void_p | None = None
    try:
        clsid = _guid_from_string(_CLSID_CUIAutomation)
        iid = _guid_from_string(_IID_IUIAutomation)
        automation_ptr = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(iid),
            ctypes.byref(automation_ptr),
        )
        if hr != _S_OK or not automation_ptr:
            return False, None, None
        automation = automation_ptr

        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
        walker_ptr = ctypes.c_void_p()
        hr = get_walker(automation, ctypes.byref(walker_ptr))
        if hr == _S_OK and walker_ptr:
            walker = walker_ptr

        if scroll_host:
            host_element = _resolve_scroll_host_element(automation, walker, scroll_host)
            if host_element is not None:
                try:
                    host_result = _apply_scroll_percents(
                        host_element,
                        None,
                        vertical=vertical,
                        horizontal=horizontal,
                        limit=1,
                        absolute_range_value=absolute_range_value,
                        automation=automation,
                    )
                finally:
                    _com_release(host_element)
                if host_result[0]:
                    _log_scroll_host("scroll set via host")
                    return host_result
                host_fail_reason = "set_rejected"
            else:
                host_fail_reason = "host_unresolved"
            _log_scroll_host(
                f"scroll host set failed ({host_fail_reason}); "
                + (
                    "falling back to the pinned point"
                    if cursor_xy is not None
                    else "no pinned point to fall back to"
                )
            )

        if cursor_xy is None:
            return False, None, None

        from src.recorder.uia_probe import _element_from_point

        point_element = _element_from_point(
            automation, int(cursor_xy[0]), int(cursor_xy[1])
        )
        if not point_element:
            return False, None, None

        return _apply_scroll_percents(
            point_element,
            walker,
            vertical=vertical,
            horizontal=horizontal,
            limit=_UIA_PARENT_WALK_SCROLL,
            absolute_range_value=absolute_range_value,
            automation=automation,
        )
    except Exception:
        return False, None, None
    finally:
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def _unpack_set_scroll_result(
    result: Any,
) -> tuple[bool, tuple[int, int] | None, tuple[int, int, int, int] | None]:
    """Normalize uia_call result from bool or ``(ok, thumb, track)``."""
    if isinstance(result, tuple) and result:
        ok = bool(result[0])
        thumb: tuple[int, int] | None = None
        track: tuple[int, int, int, int] | None = None
        if len(result) >= 2 and result[1] is not None:
            raw_thumb = result[1]
            if (
                isinstance(raw_thumb, tuple)
                and len(raw_thumb) == 2
                and all(isinstance(v, (int, float)) for v in raw_thumb)
            ):
                thumb = (int(raw_thumb[0]), int(raw_thumb[1]))
        if len(result) >= 3 and result[2] is not None:
            raw_track = result[2]
            if (
                isinstance(raw_track, tuple)
                and len(raw_track) == 4
                and all(isinstance(v, (int, float)) for v in raw_track)
            ):
                track = (
                    int(raw_track[0]),
                    int(raw_track[1]),
                    int(raw_track[2]),
                    int(raw_track[3]),
                )
        return ok, thumb, track
    return bool(result), None, None


def set_scroll_percents(
    *,
    cursor_xy: tuple[int, int] | None = None,
    vertical: float | None = None,
    horizontal: float | None = None,
    absolute_range_value: bool = False,
    scroll_host: dict[str, Any] | None = None,
    host_only: bool = False,
) -> bool:
    """Set V/H scroll on the scrollable under the cursor (same find as read).

    ``cursor_xy`` defaults to the last scrollbar drag pin, then the current
    pointer. Returns True only when every requested axis was set via
    ScrollPattern or RangeValue. ``absolute_range_value`` uses raw SetValue.
    After a successful absolute SetValue, left-clicks the live thumb once so
    old WinForms hosts refresh (skips the click when the thumb cannot be
    resolved — never falls back to track center).

    ``scroll_host`` (the recorded host element) is tried first; the point
    above is the fallback when it does not resolve or cannot set every axis.

    ``host_only`` never touches a point: it needs ``scroll_host`` and fails when
    the host does not resolve. Used when no mouse action engaged the control, so
    a stale pin or the pointer must not pick the scrollable.
    """
    remember_scroll_thumb_refresh_xy(None)
    if vertical is None and horizontal is None:
        return False
    if host_only:
        if not scroll_host:
            return False
        point = None
    else:
        point = (
            cursor_xy
            if cursor_xy is not None
            else (last_scroll_pin_xy() or _cursor_xy())
        )
    if point is None and not scroll_host:
        return False
    from src.recorder.uia_thread import uia_call

    host_kwargs: dict[str, Any] = {"scroll_host": scroll_host} if scroll_host else {}
    try:
        result = uia_call(
            _set_scroll_percents_impl,
            cursor_xy=point,
            vertical=vertical,
            horizontal=horizontal,
            absolute_range_value=absolute_range_value,
            timeout_s=2.5,
            **host_kwargs,
        )
    except Exception:
        return False
    ok, thumb_xy, track_xywh = _unpack_set_scroll_result(result)
    if not ok or not absolute_range_value:
        return ok

    click_xy = _resolve_absolute_set_thumb_click(thumb_xy, track_xywh)
    if click_xy is None:
        _log_scroll_thumb_refresh(
            "scrollbar SetValue thumb refresh skipped; thumb unresolved"
        )
        return True
    if _click_scroll_thumb_refresh(click_xy):
        remember_scroll_thumb_refresh_xy(click_xy)
        _log_scroll_thumb_refresh(
            f"scrollbar SetValue thumb refresh click at "
            f"({click_xy[0]}, {click_xy[1]})"
        )
    else:
        _log_scroll_thumb_refresh(
            f"scrollbar SetValue thumb refresh click failed at "
            f"({click_xy[0]}, {click_xy[1]})"
        )
    return True


def _apply_combo_value_set(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    focused: ctypes.c_void_p | None,
    value: str,
    focus: bool = False,
) -> bool:
    """Walk point/focus for a ComboBox and call ValuePattern.SetValue."""
    if point_element is not None:
        current: ctypes.c_void_p | None = point_element
        owned = False
        try:
            for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
                if current is None:
                    break
                if _uia_control_type_id(current) == _UIA_COMBOBOX_CONTROL_TYPE_ID:
                    if focus:
                        from src.recorder.uia_probe import _element_set_focus

                        _element_set_focus(current)
                    if _uia_value_pattern_set(current, value):
                        return True
                parent = _uia_parent(walker, current) if walker is not None else None
                if owned:
                    _com_release(current)
                current = parent
                owned = True
        finally:
            if owned and current is not None:
                _com_release(current)
    if focused is not None and (
        _uia_control_type_id(focused) == _UIA_COMBOBOX_CONTROL_TYPE_ID
    ):
        return _uia_value_pattern_set(focused, value)
    return False


def _select_list_item_by_name(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    list_item_name: str,
) -> bool:
    """SelectionItem.Select on a list_item under the point whose Name matches."""
    target = str(list_item_name or "").strip()
    if not target or point_element is None:
        return False
    current: ctypes.c_void_p | None = point_element
    owned = False
    try:
        for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
            if current is None:
                break
            if _uia_control_type_id(current) == _UIA_LISTITEM_CONTROL_TYPE_ID:
                try:
                    name = str(
                        _uia_current_bstr(current, _UIA_GET_CURRENT_NAME) or ""
                    ).strip()
                except Exception:
                    name = ""
                if name == target or focused_values_match(target, name):
                    return _uia_selection_item_select(current)
            parent = _uia_parent(walker, current) if walker is not None else None
            if owned:
                _com_release(current)
            current = parent
            owned = True
    finally:
        if owned and current is not None:
            _com_release(current)
    return False


def _walk_combo_list_item(
    walker: ctypes.c_void_p,
    node: ctypes.c_void_p,
    target: str,
    depth: int = 0,
) -> bool:
    """Find a descendant ``list_item`` matching ``target`` and call Select."""
    if depth > 4:
        return False
    first_child = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(walker, 7)[4])
    next_sib = ctypes.WINFUNCTYPE(
        ctypes.HRESULT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    )(_com_vtable(walker, 7)[6])
    child = ctypes.c_void_p()
    if first_child(walker, node, ctypes.byref(child)) != _S_OK or not child:
        return False
    while child:
        matched = False
        try:
            ct = _uia_control_type_id(child)
            if ct == _UIA_LISTITEM_CONTROL_TYPE_ID:
                try:
                    name = str(
                        _uia_current_bstr(child, _UIA_GET_CURRENT_NAME) or ""
                    ).strip()
                except Exception:
                    name = ""
                if name == target or focused_values_match(target, name):
                    matched = _uia_selection_item_select(child)
            else:
                matched = _walk_combo_list_item(walker, child, target, depth + 1)
        except Exception:
            matched = False
        if matched:
            _com_release(child)
            return True
        nxt = ctypes.c_void_p()
        has_next = next_sib(walker, child, ctypes.byref(nxt)) == _S_OK and bool(nxt)
        _com_release(child)
        child = nxt if has_next else None
    return False


def _select_combo_descendant_by_name(
    point_element: ctypes.c_void_p | None,
    walker: ctypes.c_void_p | None,
    list_item_name: str,
    *,
    focus: bool = False,
) -> bool:
    """Find the owning ComboBox, expand if needed, and Select its matching option."""
    target = str(list_item_name or "").strip()
    if not target or point_element is None or walker is None:
        return False
    current: ctypes.c_void_p | None = point_element
    owned = False
    try:
        for _ in range(max(1, _UIA_PARENT_WALK_COMBO)):
            if current is None:
                break
            if _uia_control_type_id(current) == _UIA_COMBOBOX_CONTROL_TYPE_ID:
                if focus:
                    from src.recorder.uia_probe import _element_set_focus

                    _element_set_focus(current)
                if _walk_combo_list_item(walker, current, target):
                    return True
                # Chrome <select> materializes <option> children asynchronously on Expand().
                _apply_expand_state_set(current, "expanded")
                selected = False
                deadline = time.monotonic() + 0.5
                while time.monotonic() < deadline:
                    if _walk_combo_list_item(walker, current, target):
                        selected = True
                        break
                    time.sleep(0.05)
                _apply_expand_state_set(current, "collapsed")
                return selected
            parent = _uia_parent(walker, current)
            if owned:
                _com_release(current)
            current = parent
            owned = True
    finally:
        if owned and current is not None:
            _com_release(current)
    return False


def _set_combo_value_impl(
    *,
    cursor_xy: tuple[int, int],
    value: str,
    list_item_name: str | None = None,
    select_only: bool = False,
    focus: bool = False,
) -> bool:
    """ElementFromPoint + parent/focus walk, then ValuePattern.SetValue / Select."""
    if os.name != "nt":
        return False
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return False

    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    point_element: ctypes.c_void_p | None = None
    focused: ctypes.c_void_p | None = None
    try:
        clsid = _guid_from_string(_CLSID_CUIAutomation)
        iid = _guid_from_string(_IID_IUIAutomation)
        automation_ptr = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(iid),
            ctypes.byref(automation_ptr),
        )
        if hr != _S_OK or not automation_ptr:
            return False
        automation = automation_ptr

        from src.recorder.uia_probe import _element_from_point

        point_element = _element_from_point(
            automation, int(cursor_xy[0]), int(cursor_xy[1])
        )

        get_focused = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(automation, _UIA_GET_FOCUSED_ELEMENT_INDEX + 1)[
                _UIA_GET_FOCUSED_ELEMENT_INDEX
            ]
        )
        focused_ptr = ctypes.c_void_p()
        hr = get_focused(automation, ctypes.byref(focused_ptr))
        if hr == _S_OK and focused_ptr:
            focused = focused_ptr

        if point_element is not None:
            get_walker = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(
                _com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[
                    _UIA_GET_RAW_VIEW_WALKER
                ]
            )
            walker_ptr = ctypes.c_void_p()
            hr = get_walker(automation, ctypes.byref(walker_ptr))
            if hr == _S_OK and walker_ptr:
                walker = walker_ptr

        if select_only:
            return bool(
                list_item_name
                and (
                    _select_list_item_by_name(point_element, walker, str(list_item_name))
                    or _select_combo_descendant_by_name(
                        point_element, walker, str(list_item_name), focus=focus
                    )
                )
            )
        if _apply_combo_value_set(point_element, walker, focused, value, focus=focus):
            return True
        if list_item_name:
            return _select_list_item_by_name(
                point_element, walker, str(list_item_name)
            )
        return False
    except Exception:
        return False
    finally:
        _com_release(focused)
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def set_combo_value(
    *,
    cursor_xy: tuple[int, int] | None = None,
    value: str | None = None,
    list_item_name: str | None = None,
    select_only: bool = False,
    focus: bool = False,
) -> bool:
    """Set the owning ComboBox ValuePattern value (Select fallback).

    ``cursor_xy`` defaults to the last combo pin, then the current pointer.
    Prefers ValuePattern.SetValue on the ComboBox host; on failure tries
    SelectionItem.Select on a matching list_item under the pin when
    ``list_item_name`` is provided. ``focus`` focuses the ComboBox first.
    """
    if value is None:
        return False
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_combo_pin_xy() or _cursor_xy())
    )
    if point is None:
        return False
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _set_combo_value_impl,
            cursor_xy=point,
            value=str(value),
            list_item_name=list_item_name,
            select_only=select_only,
            focus=focus,
            timeout_s=2.5,
        )
    except Exception:
        return False
    return bool(result)


_UIA_EDIT_CONTROL_TYPE_ID = 50004
_UIA_SPINNER_CONTROL_TYPE_ID = 50016
_SPIN_SEGMENT_MAX_DEPTH = 3
_SPIN_SEGMENT_MAX = 16


def _spin_segments(walker: ctypes.c_void_p, root: ctypes.c_void_p) -> list[dict[str, Any]]:
    """Spinner descendants of ``root`` in tree order: ``{name, value, bbox}``."""
    from src.recorder.uia_probe import _element_bounding_xyxy

    vtable = _com_vtable(walker, 7)
    first_child = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )(vtable[4])
    next_sib = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )(vtable[6])
    out: list[dict[str, Any]] = []

    def _walk(node: ctypes.c_void_p, depth: int) -> None:
        child = ctypes.c_void_p()
        if depth > _SPIN_SEGMENT_MAX_DEPTH:
            return
        if first_child(walker, node, ctypes.byref(child)) != _S_OK or not child:
            return
        while child and len(out) < _SPIN_SEGMENT_MAX:
            try:
                if _uia_control_type_id(child) == _UIA_SPINNER_CONTROL_TYPE_ID:
                    bounds = _element_bounding_xyxy(child)
                    if bounds is not None:
                        out.append(
                            {
                                "name": str(_uia_current_bstr(child, _UIA_GET_CURRENT_NAME) or "").strip(),
                                "value": str(_uia_value_pattern_current(child) or "").strip(),
                                "bbox": [int(v) for v in bounds],
                            }
                        )
                else:
                    _walk(child, depth + 1)
            except Exception:
                pass
            nxt = ctypes.c_void_p()
            has_next = next_sib(walker, child, ctypes.byref(nxt)) == _S_OK and bool(nxt)
            _com_release(child)
            child = nxt if has_next else None
        _com_release(child)

    _walk(root, 1)
    return out


def _edit_value_at_impl(
    *,
    cursor_xy: tuple[int, int],
    value: str | None = None,
    focus: bool = False,
    segments: bool = False,
) -> dict[str, Any]:
    """Nearest Edit at/above ``cursor_xy``: optional focus + SetValue, then its name/value."""
    if os.name != "nt":
        return {}
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return {}
    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    current: ctypes.c_void_p | None = None
    try:
        from src.recorder.uia_probe import (
            _create_uia_automation,
            _element_from_point,
            _element_set_focus,
        )

        automation = _create_uia_automation()
        if automation is None:
            return {}
        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(_com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[_UIA_GET_RAW_VIEW_WALKER])
        walker_ptr = ctypes.c_void_p()
        if get_walker(automation, ctypes.byref(walker_ptr)) == _S_OK and walker_ptr:
            walker = walker_ptr
        current = _element_from_point(automation, int(cursor_xy[0]), int(cursor_xy[1]))
        for _ in range(_UIA_PARENT_WALK_COMBO):
            if current is None:
                break
            if _uia_control_type_id(current) == _UIA_EDIT_CONTROL_TYPE_ID:
                break
            parent = _uia_parent(walker, current) if walker is not None else None
            _com_release(current)
            current = parent
        if current is None or _uia_control_type_id(current) != _UIA_EDIT_CONTROL_TYPE_ID:
            return {}
        out: dict[str, Any] = {}
        if value is not None:
            if focus:
                _element_set_focus(current)
            out["set_ok"] = _uia_value_pattern_set(current, str(value))
        out["name"] = str(_uia_current_bstr(current, _UIA_GET_CURRENT_NAME) or "").strip()
        out["value"] = str(_uia_value_pattern_current(current) or "").strip()
        if segments and walker is not None:
            out["segments"] = _spin_segments(walker, current)
        return out
    except Exception:
        return {}
    finally:
        _com_release(current)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def edit_value_at(
    *,
    cursor_xy: tuple[int, int],
    value: str | None = None,
    focus: bool = False,
    segments: bool = False,
) -> dict[str, Any]:
    """``{name, value}`` of the Edit under ``cursor_xy``; sets ``value`` first when given (``set_ok``).

    ``segments`` adds the spinner fields (Chrome date/time parts) under it as
    ``[{name, value, bbox}]`` with screen ``bbox`` ``(x1, y1, x2, y2)``.
    """
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _edit_value_at_impl,
            cursor_xy=(int(cursor_xy[0]), int(cursor_xy[1])),
            value=value,
            focus=focus,
            segments=segments,
            timeout_s=2.5,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}


def _apply_legacy_expand_state_set(
    element: ctypes.c_void_p,
    target_state: str,
) -> bool:
    """Invoke LegacyIAccessiblePattern.DoDefaultAction() when state differs."""
    try:
        legacy = _uia_get_pattern(element, _UIA_LEGACY_IACCESSIBLE_PATTERN)
    except Exception:
        return False
    if not legacy:
        return False
    try:
        state_getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(legacy, _UIA_LEGACY_GET_STATE + 1)[_UIA_LEGACY_GET_STATE])
        state = ctypes.c_int(0)
        if state_getter(legacy, ctypes.byref(state)) != _S_OK:
            return False
        current = _legacy_expand_state_from_bits(int(state.value))
        if current is None:
            return False
        if current == target_state:
            return True
        action = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(
            _com_vtable(legacy, _UIA_LEGACY_DO_DEFAULT_ACTION + 1)[
                _UIA_LEGACY_DO_DEFAULT_ACTION
            ]
        )
        if action(legacy) != _S_OK:
            return False
        after_state = ctypes.c_int(0)
        if state_getter(legacy, ctypes.byref(after_state)) == _S_OK:
            return _legacy_expand_state_from_bits(int(after_state.value)) == target_state
        return True
    except Exception:
        return False
    finally:
        _com_release(legacy)


def _apply_expand_state_set(
    element: ctypes.c_void_p,
    target_state: str,
) -> bool:
    """Invoke ExpandCollapsePattern.Expand()/.Collapse(), LegacyIAccessible fallback."""
    try:
        expand = _uia_get_pattern(element, _UIA_EXPAND_COLLAPSE_PATTERN)
    except Exception:
        expand = None
    if not expand:
        return _apply_legacy_expand_state_set(element, target_state)
    try:
        state_getter = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(_com_vtable(expand, _UIA_EXPAND_GET_STATE + 1)[_UIA_EXPAND_GET_STATE])
        state = ctypes.c_int(-1)
        if state_getter(expand, ctypes.byref(state)) == _S_OK:
            if int(state.value) == _EXPAND_LEAF:
                return _apply_legacy_expand_state_set(element, target_state)
            if _EXPAND_LABELS.get(int(state.value)) == target_state:
                return True
        slot = (
            _UIA_EXPAND_DO_EXPAND
            if target_state == "expanded"
            else _UIA_EXPAND_DO_COLLAPSE
        )
        action = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
        )(_com_vtable(expand, slot + 1)[slot])
        if action(expand) != _S_OK:
            return False
        after_state = ctypes.c_int(-1)
        if state_getter(expand, ctypes.byref(after_state)) == _S_OK:
            return _EXPAND_LABELS.get(int(after_state.value)) == target_state
        return True
    except Exception:
        return False
    finally:
        _com_release(expand)


def _set_expand_state_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    target_state: str,
) -> bool:
    """Set UIA expand state (ExpandCollapsePattern, LegacyIAccessible fallback)."""
    if os.name != "nt" or cursor_xy is None:
        return False
    normalized = str(target_state or "").strip().lower()
    if normalized not in ("expanded", "collapsed"):
        return False
    ole32 = ctypes.windll.ole32
    initialized_here = False
    hr = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    if hr == _S_OK:
        initialized_here = True
    elif hr not in (_S_OK, _S_FALSE) and (hr & 0xFFFFFFFF) != 0x80010106:
        return False

    automation: ctypes.c_void_p | None = None
    walker: ctypes.c_void_p | None = None
    point_element: ctypes.c_void_p | None = None
    try:
        clsid = _guid_from_string(_CLSID_CUIAutomation)
        iid = _guid_from_string(_IID_IUIAutomation)
        automation_ptr = ctypes.c_void_p()
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid),
            None,
            _CLSCTX_INPROC_SERVER,
            ctypes.byref(iid),
            ctypes.byref(automation_ptr),
        )
        if hr != _S_OK or not automation_ptr:
            return False
        automation = automation_ptr
        from src.recorder.uia_probe import _element_from_point

        point_element = _element_from_point(
            automation, int(cursor_xy[0]), int(cursor_xy[1])
        )
        if not point_element:
            return False
        get_walker = ctypes.WINFUNCTYPE(
            ctypes.HRESULT,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        )(
            _com_vtable(automation, _UIA_GET_RAW_VIEW_WALKER + 1)[
                _UIA_GET_RAW_VIEW_WALKER
            ]
        )
        walker_ptr = ctypes.c_void_p()
        if get_walker(automation, ctypes.byref(walker_ptr)) == _S_OK and walker_ptr:
            walker = walker_ptr
        res = _walk_for(
            point_element,
            walker,
            _UIA_PARENT_WALK_CONTROL,
            lambda el: True if _apply_expand_state_set(el, normalized) else None,
        )
        return bool(res)
    except Exception:
        return False
    finally:
        _com_release(point_element)
        _com_release(walker)
        _com_release(automation)
        if initialized_here:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


def set_expand_state(
    *,
    cursor_xy: tuple[int, int] | None = None,
    target_state: str | None = None,
) -> bool:
    """Set UIA ExpandCollapsePattern to ``'expanded'`` or ``'collapsed'``."""
    normalized = str(target_state or "").strip().lower()
    if normalized not in ("expanded", "collapsed"):
        return False
    point = cursor_xy if cursor_xy is not None else _cursor_xy()
    if point is None:
        return False
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _set_expand_state_impl,
            cursor_xy=point,
            target_state=normalized,
            timeout_s=2.5,
        )
    except Exception:
        return False
    return bool(result)


def _read_scroll_percents_impl(
    *,
    cursor_xy: tuple[int, int] | None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Recorded host first, else ElementFromPoint + parent walk (empty on failure)."""
    host_kwargs: dict[str, Any] = {"scroll_host": scroll_host} if scroll_host else {}
    fields = _read_uia_fields_impl(
        cursor_xy=cursor_xy,
        want_control=False,
        want_focused=False,
        want_scroll=True,
        **host_kwargs,
    )
    return _scroll_axis_percents(fields if isinstance(fields, dict) else None)


def _read_scroll_sample_impl(
    *,
    cursor_xy: tuple[int, int] | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``scroll`` + ``scroll_source`` (+ ``scroll_host``).

    With ``scroll_host``, the recorded element is read first (same as replay);
    ``cursor_xy`` is then the ElementFromPoint fallback. Without a host, the
    point walk also discovers and stores a new ``scroll_host``.
    """
    recorded_host = scroll_host if isinstance(scroll_host, dict) and scroll_host else None
    host_kwargs: dict[str, Any] = (
        {"scroll_host": recorded_host} if recorded_host is not None else {}
    )
    fields = _read_uia_fields_impl(
        cursor_xy=cursor_xy,
        want_control=False,
        want_focused=False,
        want_scroll=True,
        # Only discover a host when the caller did not already name one.
        want_scroll_host=recorded_host is None,
        **host_kwargs,
    )
    if not isinstance(fields, dict):
        return {}
    out: dict[str, Any] = {}
    axes = _scroll_axis_percents(fields)
    if axes:
        out["scroll"] = axes
    elif _is_scroll_percent_number(fields.get("scroll")):
        out["scroll"] = float(fields["scroll"])
    source = fields.get("scroll_source")
    if isinstance(source, str) and source.strip():
        out["scroll_source"] = source.strip()
    host = fields.get("scroll_host")
    if "scroll" in out:
        if isinstance(host, dict) and host:
            out["scroll_host"] = host
        elif recorded_host is not None:
            out["scroll_host"] = dict(recorded_host)
    return out


def read_scroll_sample(
    *,
    cursor_xy: tuple[int, int] | None = None,
    timeout_s: float = 1.5,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read scroll axes, ``scroll_source`` and ``scroll_host``.

    ``scroll_host`` (when set) is resolved first, matching replay; ``cursor_xy``
    is the ElementFromPoint fallback. Callers sit on the press path or the
    window-step thread; a timed-out call leaves its job on the shared UIA
    queue, so keep the wait short.
    """
    recorded_host = scroll_host if isinstance(scroll_host, dict) and scroll_host else None
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_scroll_pin_xy() or _cursor_xy())
    )
    if point is None and recorded_host is None:
        return {}
    from src.recorder.uia_thread import uia_call

    try:
        result = uia_call(
            _read_scroll_sample_impl,
            cursor_xy=point,
            scroll_host=recorded_host,
            timeout_s=timeout_s,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}

def scroll_target_xy() -> tuple[int, int] | None:
    """Point for scroll set/read repair: prefer the closed-loop drag pin.

    The pin is set by scrollbar drag settle. Prefer it even when the cursor sits
    on a different window — track-end releases often land on overlays (Chrome
    PiP, flyouts) while the pin still names the scrollable. Callers without a
    pin fall back to the live pointer themselves.
    """
    return last_scroll_pin_xy()


def combo_popup_open_at(point: tuple[int, int] | None) -> bool | None:
    """True when the window under ``point`` is still the ComboLBox popup."""
    if point is None:
        return None
    try:
        win = window_at_point(int(point[0]), int(point[1]))
    except Exception:
        return None
    return getattr(win, "class_name", None) == _COMBOBOX_WINDOW_CLASS


def read_combo_sample(
    *,
    cursor_xy: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Read ``combo_value`` / ``combo_name`` under ``cursor_xy`` (pin / pointer)."""
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_combo_pin_xy() or _cursor_xy())
    )
    if point is None:
        return {}
    fields = read_uia_fields(
        cursor_xy=point,
        want_control=False,
        want_focused=False,
        want_scroll=False,
        want_combo=True,
    )
    if not isinstance(fields, dict):
        return {}
    out: dict[str, Any] = {}
    value = fields.get("combo_value")
    if isinstance(value, str):
        out["combo_value"] = value
    name = fields.get("combo_name")
    if isinstance(name, str) and name.strip():
        out["combo_name"] = name
    return out


def read_scroll_percents(
    *,
    cursor_xy: tuple[int, int] | None = None,
    scroll_host: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Read V/H scroll under ``cursor_xy`` (pin / pointer). Empty on failure.

    ``scroll_host`` (the recorded host element) is read first when it resolves;
    the point is the fallback.
    """
    point = (
        cursor_xy
        if cursor_xy is not None
        else (last_scroll_pin_xy() or _cursor_xy())
    )
    if point is None and not scroll_host:
        return {}
    from src.recorder.uia_thread import uia_call

    host_kwargs: dict[str, Any] = {"scroll_host": scroll_host} if scroll_host else {}
    try:
        result = uia_call(
            _read_scroll_percents_impl,
            cursor_xy=point,
            timeout_s=2.5,
            **host_kwargs,
        )
    except Exception:
        return {}
    return result if isinstance(result, dict) else {}
