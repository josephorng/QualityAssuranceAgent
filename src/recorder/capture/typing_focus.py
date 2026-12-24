"""Typing focus from focused-element signals and missed typing from UIA deltas."""

from __future__ import annotations

from typing import Any

from src.recorder.focus_point import (
    TypingFocus,
)
from src.recorder.text_choose import is_masked_ocr_text


def _focused_signals_snapshot(
    signals: dict[str, Any] | None,
) -> tuple[str, str, int | None]:
    """Return ``(focused_name, focused_value, caret_hwnd)`` from a signals dict."""
    if not isinstance(signals, dict):
        return "", "", None
    focused = signals.get("focused")
    name = ""
    value = ""
    if isinstance(focused, dict):
        name = str(focused.get("name") or "").strip()
        value = str(focused.get("value") or "")
    caret = signals.get("caret")
    hwnd: int | None = None
    if isinstance(caret, dict) and caret.get("hwnd") is not None:
        try:
            hwnd = int(caret["hwnd"])
        except (TypeError, ValueError):
            hwnd = None
    return name, value, hwnd


_BROWSER_PROCESSES = frozenset(
    {"msedge.exe", "chrome.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe"}
)


def _looks_like_url(value: str) -> bool:
    """True for ``scheme://...`` strings such as a browser page URL."""
    scheme, sep, _rest = value.strip().partition("://")
    return bool(sep) and scheme.isascii() and scheme.isalpha()


def _focused_is_browser_page_document(signals: dict[str, Any] | None) -> bool:
    """True when UIA focus is the browser's top-level page document.

    Chromium exposes the page as a ``Document`` control whose ``name`` is the
    page title and whose ``value`` is the page URL. That URL changes on
    navigation (link clicks, pagination, history), never from keyboard input,
    so a change there must not be recovered as typed text.

    ``Document`` alone is not enough: rich-text editors also report it, and
    their value is typed text. So when ``control_type`` is present it must be
    ``document``, and the name/URL/title pattern must match too. Without
    ``control_type`` (older signals), the pattern alone decides.
    """
    if not isinstance(signals, dict):
        return False
    name, value, _hwnd = _focused_signals_snapshot(signals)
    if not name or not _looks_like_url(value):
        return False
    foreground = signals.get("foreground")
    title = ""
    process = ""
    if isinstance(foreground, dict):
        title = str(foreground.get("title") or "").strip()
        process = str(foreground.get("process_name") or "").strip().lower()
    focused = signals.get("focused")
    control_type = ""
    if isinstance(focused, dict):
        control_type = str(focused.get("control_type") or "").strip()
    # App windows (Edge/Chrome PWAs) show the app name as the window title, and
    # it lags the page title during navigation, so the title check can miss.
    if control_type == "document" and process in _BROWSER_PROCESSES:
        return True
    # Window title is "<page title> - Google Chrome" (or another browser suffix).
    if not title or not (title == name or title.startswith(f"{name} - ")):
        return False
    return control_type in ("", "document")


def _typing_focus_from_settle_caret(before: Any) -> TypingFocus | None:
    """Caret focus from the pre-recovery settle sample, if the rect is usable."""
    if not isinstance(before, dict):
        return None
    caret = before.get("caret")
    if not isinstance(caret, dict):
        return None
    raw = caret.get("rect")
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        left, top, right, bottom = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    except (TypeError, ValueError):
        return None
    if right <= left or bottom <= top:
        return None
    return TypingFocus(
        point=((left + right) // 2, (top + bottom) // 2),
        rect=(left, top, right, bottom),
    )


def _missed_typing_from_uia_delta(
    baseline: dict[str, Any] | None,
    sealed_signals: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Derive missed typed text from a UIA focused-value delta.

    Returns ``(recovered_text, skip_reason)``:
    - ``(text, None)`` when recoverable typed text was found
    - ``(None, reason)`` when a miss was detected but text is unrecoverable
      (empty/masked password-style values)
    - ``(None, None)`` when there is no evidence of missed typing
    """
    if not isinstance(baseline, dict) or not isinstance(sealed_signals, dict):
        return None, None
    old_name, old_value, old_hwnd = _focused_signals_snapshot(baseline)
    new_name, new_value, new_hwnd = _focused_signals_snapshot(sealed_signals)
    same_name = bool(old_name and new_name and old_name == new_name)
    same_hwnd = old_hwnd is not None and new_hwnd is not None and old_hwnd == new_hwnd
    if not (same_name or same_hwnd):
        return None, None
    if new_value == old_value:
        return None, None
    if _focused_is_browser_page_document(sealed_signals):
        # Link clicks and in-page navigation change the page URL; not typed text.
        return None, None
    if is_masked_ocr_text(new_value):
        return None, "masked"
    if not str(new_value).strip():
        # Password / protected fields often expose empty UIA values after typing.
        return None, "empty"
    if old_value and new_value.startswith(old_value):
        typed = new_value[len(old_value) :]
    else:
        typed = new_value
    typed = str(typed)
    if not typed:
        return None, None
    return typed, None
