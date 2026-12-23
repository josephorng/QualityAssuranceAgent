"""Capture fast/slow/step signals at record time and after a replay step."""

from __future__ import annotations

from __future__ import annotations

from typing import Any

from src.recorder.uia_thread import skip_if_caller_gave_up
from src.recorder.window_snapshot import (
    window_at_point,
)
from src.recorder.verify_signals._constants import (
    _COMBOBOX_WINDOW_CLASS,
    CLICK_KINDS,
    TYPE_KINDS,
    SCROLL_POSITION_KINDS,
    UiaReader,
)
from src.recorder.verify_signals.identity import (
    _foreground_identity,
    _foreground_window_rect,
    _point_identity,
    _store_point_window_hwnd,
)
from src.recorder.verify_signals.win32_reads import (
    _read_clipboard,
    _caret_snapshot,
)
from src.recorder.verify_signals.verify_fields import (
    _caret_verify_identity,
    _has_expand_state_assertion,
    _has_combo_value_assertion,
)
from src.recorder.verify_signals.scroll_format import (
    _has_scroll_assertion,
)
from src.recorder.verify_signals.pins import (
    last_scroll_pin_xy,
    last_combo_pin_xy,
    strip_combo_if_combolbox,
    note_committed_combo_from_signals,
)
from src.recorder.verify_signals.uia_read import (
    read_uia_fields,
)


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
