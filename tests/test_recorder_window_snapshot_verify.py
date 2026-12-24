"""Window snapshot tests: window-verify predicates and selectors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.recorder.window_snapshot import (
    WindowInfo,
    build_window_verify_predicate,
    click_window_identity_from_tool_calls,
    effective_window_verify_predicate,
    omit_click_window_from_tool_calls,
    filter_disabled_window_verify,
    normalize_window_verify_disabled,
    window_verify_condition_enabled,
    window_verify_has_assertions,
    window_verify_satisfied,
    window_verify_from_debug,
)
from package_patch import patch_package_global
from recorder_window_snapshot_support import (
    _chrome_foreground,
    _explorer_foreground,
    _win,
)
from recorder_window_snapshot_support import _no_live_window_at_point  # noqa: F401, F811


def test_window_verify_title_alone_does_not_match() -> None:
    """A recorded entry with no class and no process is not identified by title."""
    recorded = {"disappeared": [{"class_name": "", "title": "快顯主機"}]}
    ok, _reason = window_verify_satisfied(recorded, {}, live_windows_after=[])
    assert ok is True
    still_open = [
        _win(
            9,
            "快顯主機",
            class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
            process_name="explorer.exe",
        )
    ]
    ok, _reason = window_verify_satisfied(
        recorded,
        {},
        live_windows_after=still_open,
    )
    assert ok is True


def test_window_verify_ignores_input_pane_appear_disappear() -> None:
    """A flickering EdgeUi strip must not block replay while a sibling remains."""
    strip = dict(class_name="EdgeUiInputTopWndClass", height=4, width=1905)
    before = [
        _win(1, "", left=15, top=0, **strip),
        _win(2, "", left=1935, top=-1, **strip),
    ]
    after = [
        _win(2, "", left=1935, top=-1, **strip),
        _win(3, "Google Chrome", class_name="Chrome_WidgetWin_1"),
    ]
    predicate = build_window_verify_predicate(before, after)
    assert predicate == {
        "appeared": [{"class_name": "Chrome_WidgetWin_1", "title": "Google Chrome"}]
    }
    recorded = {
        "appeared": [{"class_name": "Chrome_WidgetWin_1", "title": "Google Chrome"}],
        "disappeared": [{"class_name": "EdgeUiInputTopWndClass", "title": ""}],
    }
    ok, _reason = window_verify_satisfied(recorded, {}, live_windows_after=after)
    assert ok is True
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_windows_after=[_win(2, "", left=1935, top=-1, **strip)],
    )
    assert ok is False
    assert "Google Chrome" in reason


def test_window_verify_ignores_taskbar_appear_disappear() -> None:
    before = [_win(1, "", class_name="Shell_TrayWnd", process_name="explorer.exe")]
    after = [_win(2, "", class_name="Shell_TrayWnd", process_name="explorer.exe")]
    assert build_window_verify_predicate(before, after) == {}
    recorded = {
        "disappeared": [{"class_name": "Shell_TrayWnd", "title": ""}],
    }
    ok, _reason = window_verify_satisfied(
        recorded,
        {},
        live_windows_after=after,
    )
    assert ok is True


def test_window_verify_ignores_tooltip_toast_appear_disappear() -> None:
    """LINE toasts and hover tooltips must not become appear/disappear asserts."""
    toast = _win(
        1,
        "LINE",
        class_name="Qt663QWindowToolTipSaveBits",
        process_name="LINE.exe",
        width=246,
        height=60,
    )
    chrome = _win(
        2,
        "天氣 - Google 搜尋 - Google Chrome",
        class_name="Chrome_WidgetWin_1",
        process_name="chrome.exe",
    )
    line_main = _win(
        3,
        "LINE",
        class_name="Qt663QWindowIcon",
        process_name="LINE.exe",
    )
    hover = _win(
        4,
        "",
        class_name="tooltips_class32",
        process_name="explorer.exe",
        width=80,
        height=24,
    )
    wpf_tip = _win(
        5,
        "",
        class_name="MicrosoftWindowsTooltip",
        process_name="ApplicationFrameHost.exe",
        width=120,
        height=28,
    )
    qt_tip = _win(
        6,
        "",
        class_name="Qt6121QWindowToolTip",
        process_name="LINE.exe",
        width=90,
        height=22,
    )
    before = [toast, chrome, line_main, hover, wpf_tip, qt_tip]
    after = [chrome, line_main]
    assert build_window_verify_predicate(before, after) == {}
    recorded = {
        "disappeared": [
            {
                "class_name": "Qt663QWindowToolTipSaveBits",
                "title": "LINE",
                "process_name": "LINE.exe",
            }
        ],
        "scroll": {"vertical": 100.0},
        "scroll_source": "scroll_pattern",
    }
    ok, _reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"scroll": {"vertical": 100.0}},
        live_windows_after=[toast, chrome, line_main],
    )
    assert ok is True
    closed_main = build_window_verify_predicate([chrome, line_main], [chrome])
    assert closed_main.get("disappeared") == [
        {
            "class_name": "Qt663QWindowIcon",
            "title": "LINE",
            "process_name": "LINE.exe",
        }
    ]


def test_window_verify_drops_agent_hub_restore() -> None:
    before = [
        _win(
            1,
            "電腦使用代理",
            is_minimized=True,
            left=-32000,
            top=-32000,
            width=160,
            height=28,
        )
    ]
    after = [_win(1, "電腦使用代理", is_minimized=False)]
    assert build_window_verify_predicate(before, after) == {}


def test_window_verify_cancels_retitled_window_of_same_class_and_process() -> None:
    """A Chrome profile picker replaced by a guest window is not a close."""
    youtube = _win(
        1,
        "YouTube - Google Chrome",
        class_name="Chrome_WidgetWin_1",
        process_name="chrome.exe",
    )
    picker = _win(
        2,
        "Google Chrome",
        class_name="Chrome_WidgetWin_1",
        process_name="chrome.exe",
    )
    cursor = _win(
        3,
        "main.py - Cursor",
        class_name="Chrome_WidgetWin_1",
        process_name="Cursor.exe",
    )
    guest = _win(
        4,
        "新分頁 - Google Chrome",
        class_name="Chrome_WidgetWin_1",
        process_name="chrome.exe",
    )
    assert build_window_verify_predicate(
        [youtube, picker, cursor],
        [youtube, guest, cursor],
    ) == {}

    cursor_only = _win(
        5,
        "main.py - Cursor",
        class_name="Chrome_WidgetWin_1",
        process_name="Cursor.exe",
    )
    swapped_process = build_window_verify_predicate([picker], [cursor_only])
    assert swapped_process["disappeared"][0]["title"] == "Google Chrome"
    assert swapped_process["appeared"][0]["process_name"] == "Cursor.exe"

    extra_close = build_window_verify_predicate([picker, youtube], [guest])
    assert "appeared" not in extra_close
    assert extra_close["disappeared"] == [
        {
            "class_name": "Chrome_WidgetWin_1",
            "title": "YouTube - Google Chrome",
            "process_name": "chrome.exe",
        }
    ]


def test_window_verify_keeps_titled_close_when_blank_sibling_appears() -> None:
    """Loading ... → untitled WinForms residue is not a retitle; keep the close."""
    form_class = "WindowsForms10.Window.8.app.0.141b42a_r8_ad1"
    main = _win(
        1,
        "神網7 (Ver: 2026/10/15 | Cert:2034/04/25)   Joseph(Joseph)",
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    loading = _win(
        2,
        "Loading ...",
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    blank = _win(3, "", class_name=form_class, process_name="WM7Ldr.exe")
    predicate = build_window_verify_predicate([main, loading], [main, blank])
    assert predicate == {
        "disappeared": [
            {
                "class_name": form_class,
                "title": "Loading ...",
                "process_name": "WM7Ldr.exe",
            }
        ]
    }


def test_window_verify_keeps_titled_appear_when_blank_sibling_disappears() -> None:
    """Untitled WinForms residue close must not cancel a real dialog open."""
    form_class = "WindowsForms10.Window.8.app.0.141b42a_r6_ad1"
    main = _win(
        1,
        "神網7 (Ver: 2026/12/02 | Cert:2034/04/25)   Joseph(Joseph)",
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    blank = _win(2, "", class_name=form_class, process_name="WM7Ldr.exe")
    dialog = _win(3, "資產回報設定", class_name=form_class, process_name="WM7Ldr.exe")
    predicate = build_window_verify_predicate([main, blank], [main, dialog])
    assert predicate == {
        "appeared": [
            {
                "class_name": form_class,
                "title": "資產回報設定",
                "process_name": "WM7Ldr.exe",
            }
        ]
    }


def test_window_verify_drops_blank_sibling_teardown() -> None:
    """Untitled hwnd vanish is never a disappeared assertion."""
    form_class = "WindowsForms10.Window.8.app.0.141b42a_r8_ad1"
    main = _win(
        1,
        "神網7 (Ver: 2026/10/15 | Cert:2034/04/25)   Joseph(Joseph)",
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    blank = _win(2, "", class_name=form_class, process_name="WM7Ldr.exe")
    assert build_window_verify_predicate([main, blank], [main]) == {}
    # Related WinForms class under the same process (e.g. Window.808 helper).
    helper = _win(
        3,
        "",
        class_name="WindowsForms10.Window.808.app.0.141b42a_r8_ad1",
        process_name="WM7Ldr.exe",
    )
    assert build_window_verify_predicate([main, helper], [main]) == {}
    assert build_window_verify_predicate([blank], []) == {}


def test_window_verify_drops_same_hwnd_title_flicker() -> None:
    before = [_win(5, "資料夾", class_name="CabinetWClass")]
    after = [_win(5, "資料夾 - 檔案總管", class_name="CabinetWClass")]
    assert build_window_verify_predicate(before, after) == {}


def test_signal_verify_fields_ignores_foreground_rect_sibling() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    explorer = _explorer_foreground()
    chrome = _chrome_foreground()
    fields = signal_verify_fields(
        {
            "foreground": explorer,
            "foreground_rect": [0, 0, 100, 80],
        },
        {
            "foreground": chrome,
            "foreground_rect": [10, 10, 200, 160],
        },
        kind="click",
    )
    assert fields["foreground"] == chrome
    assert "foreground_rect" not in fields
    # Unchanged identity still omits foreground; rect sibling never becomes a predicate.
    unchanged = signal_verify_fields(
        {
            "foreground": explorer,
            "foreground_rect": [0, 0, 100, 80],
        },
        {
            "foreground": explorer,
            "foreground_rect": [50, 50, 150, 120],
        },
        kind="click",
    )
    assert "foreground" not in unchanged
    assert "foreground_rect" not in unchanged


def test_window_verify_stores_foreground_only_when_it_changes() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    explorer = _explorer_foreground()
    chrome = _chrome_foreground()
    assert "foreground" not in signal_verify_fields(
        {"foreground": explorer},
        {"foreground": explorer},
        kind="click",
    )
    changed = signal_verify_fields(
        {"foreground": explorer},
        {"foreground": chrome},
        kind="click",
    )
    assert changed["foreground"] == chrome
    agent = {
        "class_name": "Chrome_WidgetWin_1",
        "title": "電腦使用代理",
        "process_name": "python.exe",
    }
    assert "foreground" not in signal_verify_fields(
        {"foreground": explorer},
        {"foreground": agent},
        kind="click",
    )
    ok, reason = window_verify_satisfied(
        changed,
        {},
        live_after={"foreground": explorer},
    )
    assert ok is False
    assert "foreground" in reason
    ok, _reason = window_verify_satisfied(
        changed,
        {},
        live_after={"foreground": chrome},
    )
    assert ok is True


def test_window_verify_flyout_disappear_keeps_stable_foreground() -> None:
    explorer = _win(1, "檔案總管", class_name="CabinetWClass", process_name="explorer.exe")
    flyout = _win(
        9,
        "快顯主機",
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        process_name="explorer.exe",
    )
    foreground = _explorer_foreground()
    predicate = window_verify_from_debug(
        {
            "windows_before": [explorer.to_dict(), flyout.to_dict()],
            "windows_after": [explorer.to_dict()],
            "signals_before": {"foreground": foreground},
            "signals_after": {"foreground": foreground},
            "signal_kind": "click",
        }
    )
    assert "foreground" not in predicate
    assert predicate["disappeared"][0]["title"] == "快顯主機"


def test_window_verify_omits_foreground_when_disappeared_present() -> None:
    explorer = _win(1, "常用 - 檔案總管", class_name="CabinetWClass", process_name="explorer.exe")
    chrome = _win(2, "Google Chrome", class_name="Chrome_WidgetWin_1", process_name="chrome.exe")
    predicate = window_verify_from_debug(
        {
            "windows_before": [explorer.to_dict(), chrome.to_dict()],
            "windows_after": [chrome.to_dict()],
            "signals_before": {"foreground": _explorer_foreground()},
            "signals_after": {"foreground": _chrome_foreground()},
            "signal_kind": "click",
        }
    )
    assert predicate["disappeared"][0]["title"] == "常用 - 檔案總管"
    assert "foreground" not in predicate


def test_window_verify_omits_foreground_when_appeared_present() -> None:
    chrome = _win(2, "Google Chrome", class_name="Chrome_WidgetWin_1", process_name="chrome.exe")
    explorer = _win(1, "檔案總管", class_name="CabinetWClass", process_name="explorer.exe")
    predicate = window_verify_from_debug(
        {
            "windows_before": [chrome.to_dict()],
            "windows_after": [chrome.to_dict(), explorer.to_dict()],
            "signals_before": {"foreground": _chrome_foreground()},
            "signals_after": {"foreground": _explorer_foreground()},
            "signal_kind": "click",
        }
    )
    assert predicate["appeared"][0]["title"] == "檔案總管"
    assert "foreground" not in predicate


def test_window_verify_omits_foreground_when_state_present() -> None:
    before = _win(
        1,
        "檔案總管",
        class_name="CabinetWClass",
        process_name="explorer.exe",
        is_maximized=False,
        width=800,
        height=600,
    )
    after = _win(
        1,
        "檔案總管",
        class_name="CabinetWClass",
        process_name="explorer.exe",
        is_maximized=True,
        width=1920,
        height=1080,
    )
    predicate = window_verify_from_debug(
        {
            "windows_before": [before.to_dict()],
            "windows_after": [after.to_dict()],
            "signals_before": {"foreground": _chrome_foreground()},
            "signals_after": {"foreground": _explorer_foreground()},
            "signal_kind": "click",
        }
    )
    assert any(item.get("change") == "maximized" for item in predicate.get("state", []))
    assert "foreground" not in predicate


def test_window_verify_drops_state_flip_of_unrelated_background_window() -> None:
    notepad = _win(
        1, "記事本", class_name="Notepad", process_name="Notepad.exe"
    )
    flyout = _win(
        2,
        "快顯主機",
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        process_name="Notepad.exe",
    )
    telegram_before = _win(
        3,
        "大團隊 – (623)",
        class_name="Qt6121QWindowIcon",
        process_name="Telegram.exe",
        is_minimized=True,
        left=-32000,
        top=-32000,
        width=160,
        height=28,
    )
    telegram_after = _win(
        3,
        "大團隊 – (623)",
        class_name="Qt6121QWindowIcon",
        process_name="Telegram.exe",
        is_minimized=False,
        left=100,
        top=100,
        width=1200,
        height=800,
    )
    foreground = {
        "class_name": "Notepad",
        "title": "記事本",
        "process_name": "Notepad.exe",
    }
    predicate = window_verify_from_debug(
        {
            "windows_before": [
                notepad.to_dict(),
                flyout.to_dict(),
                telegram_before.to_dict(),
            ],
            "windows_after": [notepad.to_dict(), telegram_after.to_dict()],
            "signals_before": {"foreground": foreground},
            "signals_after": {"foreground": foreground},
            "signal_kind": "click",
        }
    )
    assert not predicate.get("state")
    assert predicate.get("disappeared")


def test_replay_load_drops_state_unrelated_to_click_window() -> None:
    from src.common.script_helper import _window_verify_from_analysis

    analysis = {
        "window_verify": {
            "disappeared": [
                {
                    "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
                    "title": "快顯主機",
                    "process_name": "Notepad.exe",
                }
            ],
            "state": [
                {
                    "class_name": "Qt6121QWindowIcon",
                    "title": "大團隊 – (623)",
                    "process_name": "Telegram.exe",
                    "change": "restored",
                }
            ],
        },
        "tool_calls": [
            {
                "name": "move_mouse",
                "arguments": {
                    "click_window": {
                        "title": "快顯主機",
                        "process_name": "Notepad.exe",
                        "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
                    }
                },
            }
        ],
    }
    active = _window_verify_from_analysis(analysis)
    assert "state" not in active
    assert active.get("disappeared")


def test_replay_load_keeps_state_matching_click_window() -> None:
    from src.common.script_helper import _window_verify_from_analysis

    win = {
        "class_name": "Notepad",
        "title": "記事本",
        "process_name": "Notepad.exe",
    }
    analysis = {
        "window_verify": {"state": [{**win, "change": "maximized"}]},
        "tool_calls": [{"name": "click", "arguments": {"click_window": win}}],
    }
    active = _window_verify_from_analysis(analysis)
    assert active.get("state") == [{**win, "change": "maximized"}]


def test_window_verify_ignores_legacy_foreground_when_disappeared_present() -> None:
    """Old analyses that stored both still pass when only disappeared holds."""
    explorer = _win(1, "常用 - 檔案總管", class_name="CabinetWClass", process_name="explorer.exe")
    chrome = _win(2, "YouTube", class_name="Chrome_WidgetWin_1", process_name="chrome.exe")
    recorded = {
        "disappeared": [
            {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
                "process_name": "explorer.exe",
            }
        ],
        "foreground": {
            "class_name": "Chrome_WidgetWin_1",
            "title": "main.py - QualityAssuranceAgent - Cursor",
            "process_name": "Cursor.exe",
        },
    }
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"foreground": _chrome_foreground()},
        live_windows_after=[chrome],
    )
    assert ok is True
    assert reason == ""
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"foreground": _chrome_foreground()},
        live_windows_after=[explorer, chrome],
    )
    assert ok is False
    assert "disappeared" in reason


def test_window_verify_keeps_foreground_without_structural_assertions() -> None:
    changed = {
        "foreground": _chrome_foreground(),
    }
    ok, reason = window_verify_satisfied(
        changed,
        {},
        live_after={"foreground": _explorer_foreground()},
    )
    assert ok is False
    assert "foreground" in reason
    ok, _reason = window_verify_satisfied(
        changed,
        {},
        live_after={"foreground": _chrome_foreground()},
    )
    assert ok is True


def test_window_verify_omits_unchanged_light_signals_and_requires_changes() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    point = _explorer_foreground()
    same = {
        "point_window": point,
        "clipboard": "old",
        "pid_names": {},
        "orphan_processes": [],
        "caret": {
            "rect": [10, 10, 12, 26],
            "hwnd": 4,
            "class_name": "Edit",
            "process_name": "notepad.exe",
        },
    }
    assert signal_verify_fields(same, dict(same), kind="click") == {}
    moved_caret = dict(same)
    moved_caret["caret"] = {
        "rect": [80, 10, 82, 26],
        "hwnd": 4,
        "class_name": "Edit",
        "process_name": "notepad.exe",
    }
    assert "caret" not in signal_verify_fields(same, moved_caret, kind="text_input")

    copied = dict(same)
    copied["clipboard"] = "copied text"
    clipboard_fields = signal_verify_fields(same, copied, kind="hotkey")
    assert clipboard_fields == {"clipboard": "copied text"}
    ok, _reason = window_verify_satisfied(
        clipboard_fields,
        {},
        live_after={"clipboard": "copied text"},
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        clipboard_fields,
        {},
        live_after={"clipboard": "old"},
    )
    assert ok is False
    assert "clipboard" in reason

    process_noise = signal_verify_fields(
        {"orphan_processes": [], "pid_names": {}},
        {"orphan_processes": ["git.exe"], "pid_names": {"9": "notepad.exe"}},
        kind="click",
    )
    assert "process_started" not in process_noise
    assert "process_exited" not in process_noise
    ok, reason = window_verify_satisfied(
        {"process_started": ["git.exe"], "process_exited": ["helper.exe"]},
        {},
        live_after={"pid_names": {}, "orphan_processes": []},
    )
    assert ok is True
    assert reason == ""

    other_field = dict(same)
    other_field["caret"] = {
        "rect": [10, 80, 12, 96],
        "hwnd": 8,
        "class_name": "Chrome_WidgetWin_1",
        "process_name": "chrome.exe",
    }
    # Post-type caret is never asserted; readiness uses signals_before via ready.
    assert "caret" not in signal_verify_fields(same, other_field, kind="text_input")
    assert "caret" not in signal_verify_fields(same, other_field, kind="click")
    incomplete = dict(same)
    incomplete["caret"] = {"rect": [10, 80, 12, 96], "hwnd": 8, "class_name": "Edit"}
    assert "caret" not in signal_verify_fields(same, incomplete, kind="text_input")

    other_point = {
        "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
        "title": "快顯主機",
        "process_name": "explorer.exe",
    }
    click_fields = signal_verify_fields(
        {"point_window": point},
        {"point_window": other_point},
        kind="click",
    )
    assert click_fields["click_window"] == point
    assert "click_window" not in signal_verify_fields(
        {"point_window": point},
        {"point_window": point},
        kind="click",
    )


def test_window_verify_omits_click_window_when_it_matches_disappeared() -> None:
    """Close-button click: press-time window is the one that disappeared."""
    explorer = _win(1, "常用 - 檔案總管", class_name="CabinetWClass", process_name="explorer.exe")
    chrome = _win(2, "Google Chrome", class_name="Chrome_WidgetWin_1", process_name="chrome.exe")
    explorer_id = {
        "class_name": "CabinetWClass",
        "title": "常用 - 檔案總管",
        "process_name": "explorer.exe",
    }
    predicate = window_verify_from_debug(
        {
            "windows_before": [explorer.to_dict(), chrome.to_dict()],
            "windows_after": [chrome.to_dict()],
            "signals_before": {"point_window": explorer_id},
            "signals_after": {
                "point_window": {
                    "class_name": "Chrome_WidgetWin_1",
                    "title": "Google Chrome",
                    "process_name": "chrome.exe",
                }
            },
            "signal_kind": "click",
        }
    )
    assert predicate["disappeared"][0]["title"] == "常用 - 檔案總管"
    assert "click_window" not in predicate


def test_window_verify_keeps_click_window_when_disappeared_is_different() -> None:
    """Flyout dismiss: click landed on explorer, not on the flyout that closed."""
    explorer = _win(1, "常用 - 檔案總管", class_name="CabinetWClass", process_name="explorer.exe")
    flyout = _win(
        9,
        "快顯主機",
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        process_name="explorer.exe",
    )
    explorer_id = {
        "class_name": "CabinetWClass",
        "title": "常用 - 檔案總管",
        "process_name": "explorer.exe",
    }
    predicate = window_verify_from_debug(
        {
            "windows_before": [explorer.to_dict(), flyout.to_dict()],
            "windows_after": [explorer.to_dict()],
            "signals_before": {"point_window": explorer_id},
            "signals_after": {
                "point_window": {
                    "class_name": "Shell_TrayWnd",
                    "title": "",
                    "process_name": "explorer.exe",
                }
            },
            "signal_kind": "click",
        }
    )
    assert predicate["disappeared"][0]["title"] == "快顯主機"
    assert predicate["click_window"] == explorer_id


def test_window_verify_ignores_legacy_click_window_matching_disappeared() -> None:
    """close_windows replay has no press point; matching click_window must not fail."""
    chrome = _win(2, "YouTube", class_name="Chrome_WidgetWin_1", process_name="chrome.exe")
    recorded = {
        "disappeared": [
            {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
            }
        ],
        "click_window": {
            "class_name": "CabinetWClass",
            "title": "常用 - 檔案總管",
            "process_name": "explorer.exe",
        },
    }
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={},
        live_windows_after=[chrome],
    )
    assert ok is True
    assert reason == ""


def test_window_verify_omits_focused_when_window_disappeared() -> None:
    """Close: next-focus is session noise once the operated window is gone."""
    from src.recorder.window_snapshot import omit_foreground_when_structural

    predicate = omit_foreground_when_structural(
        {
            "disappeared": [
                {
                    "class_name": "OpusApp",
                    "title": "測試.docx - Word",
                    "process_name": "WINWORD.EXE",
                }
            ],
            "focused": {"name": "Prompt", "control_type": "input"},
        }
    )
    assert "focused" not in predicate
    assert predicate["disappeared"][0]["title"] == "測試.docx - Word"

    kept = omit_foreground_when_structural(
        {"focused": {"name": "檔案名稱:", "control_type": "input"}}
    )
    assert kept["focused"]["name"] == "檔案名稱:"


def test_window_verify_omits_click_window_when_it_matches_state() -> None:
    """Maximize/minimize: press-time window is the one that changed state."""
    from src.recorder.window_snapshot import omit_foreground_when_structural

    notepad_id = {
        "class_name": "Notepad",
        "title": "記事本",
        "process_name": "Notepad.exe",
    }
    predicate = omit_foreground_when_structural(
        {
            "state": [{**notepad_id, "change": "maximized"}],
            "click_window": notepad_id,
        }
    )
    assert "click_window" not in predicate
    assert predicate["state"][0]["change"] == "maximized"


def test_omit_click_window_for_chrome_tools() -> None:
    from src.recorder.window_snapshot import (
        analysis_uses_chrome_window_tool,
        omit_click_window_for_chrome_tools,
    )

    assert analysis_uses_chrome_window_tool(
        {
            "tool_calls": [
                {
                    "name": "maximize_windows",
                    "arguments": {"window_title_contains": "記事本"},
                }
            ]
        }
    )
    assert analysis_uses_chrome_window_tool(
        {
            "window_change": {
                "action": "close",
                "title": "記事本",
                "from_title_bar_close": True,
            }
        }
    )
    assert not analysis_uses_chrome_window_tool(
        {"window_change": {"action": "close", "title": "記事本"}}
    )
    assert omit_click_window_for_chrome_tools(
        {
            "click_window": {
                "class_name": "Notepad",
                "title": "記事本",
                "process_name": "Notepad.exe",
            }
        }
    ) == {}


def test_replay_click_window_uses_press_time_window_not_the_settled_cursor(
    monkeypatch,
) -> None:
    from src.recorder.verify_signals import capture_replay_after_signals

    def _cursor_must_not_run() -> tuple[int, int]:
        raise AssertionError("settled cursor")

    patch_package_global(monkeypatch, "src.recorder.verify_signals._cursor_xy", _cursor_must_not_run)
    search = {
        "class_name": "Windows.UI.Core.CoreWindow",
        "title": "搜尋",
        "process_name": "SearchHost.exe",
    }
    sample = capture_replay_after_signals(
        {"click_window": search},
        search,
    )
    assert sample["point_window"] == search
    ok, _reason = window_verify_satisfied(
        {"click_window": search},
        {},
        live_after=sample,
    )
    assert ok is True
    missed = capture_replay_after_signals({"click_window": search}, None)
    ok, reason = window_verify_satisfied(
        {"click_window": search},
        {},
        live_after=missed,
    )
    assert ok is False
    assert "搜尋" in reason


def test_window_verify_uia_signals_only_when_the_step_changed_them(monkeypatch) -> None:
    from src.recorder.verify_signals import (
        capture_step_signals,
        read_uia_for_kind,
        signal_verify_fields,
    )

    def _boom(**_kwargs: object) -> dict[str, object]:
        raise AssertionError("automation object")

    patch_package_global(monkeypatch, "src.recorder.verify_signals.read_uia_fields", _boom)
    assert read_uia_for_kind("key_press", (1, 1)) == {}

    calls: list[str] = []

    def _reader(kind: str | None, _cursor: tuple[int, int] | None) -> dict[str, object]:
        calls.append(str(kind))
        if kind == "text_input":
            return {"focused": {"name": "Name", "value": "Ada"}}
        if kind == "scroll":
            return {"scroll": 40.0}
        if kind == "drag":
            return {
                "scroll": {"vertical": 55.0, "horizontal": 12.0},
            }
        return {"control_state": "selected"}

    capture_step_signals(cursor_xy=(1, 1), kind="text_input", uia_reader=_reader)
    capture_step_signals(cursor_xy=(1, 1), kind="scroll", uia_reader=_reader)
    capture_step_signals(cursor_xy=(1, 1), kind="click", uia_reader=_reader)
    capture_step_signals(cursor_xy=(1, 1), kind="drag", uia_reader=_reader)
    assert calls == ["text_input", "scroll", "click", "drag"]

    assert "control_state" not in signal_verify_fields(
        {"foreground": _explorer_foreground()},
        {"foreground": _explorer_foreground()},
        kind="click",
    )
    selected = signal_verify_fields(
        {"control_state": "unselected"},
        {"control_state": "selected"},
        kind="click",
    )
    assert selected == {}
    ok, _reason = window_verify_satisfied(
        {"control_state": "selected"},
        {},
        live_after={"control_state": "unselected"},
    )
    assert ok is True

    focused = signal_verify_fields(
        {
            "foreground": _chrome_foreground(),
            "focused": {"name": "Google Chrome", "value": ""},
        },
        {
            "foreground": _chrome_foreground(),
            "focused": {"name": "Google Chrome", "value": "hello"},
        },
        kind="text_input",
    )
    assert focused == {"focused": {"value": "hello"}}
    scrolled = signal_verify_fields({"scroll": 10.0}, {"scroll": 40.0}, kind="scroll")
    assert scrolled == {"scroll": 40.0}
    assert "scroll" not in signal_verify_fields({"scroll": 10.0}, {"scroll": 10.2}, kind="scroll")
    # A click that moved the bar asserts its after value; unchanged does not.
    assert signal_verify_fields({"scroll": 10.0}, {"scroll": 40.0}, kind="click")["scroll"] == 40.0
    assert "scroll" not in signal_verify_fields({"scroll": 10.0}, {"scroll": 10.0}, kind="click")
    ok, _reason = window_verify_satisfied(scrolled, {}, live_after={"scroll": 40.0})
    assert ok is True
    ok, reason = window_verify_satisfied(scrolled, {}, live_after={"scroll": 40.1})
    assert ok is False
    assert "scroll" in reason

    both_axes = signal_verify_fields(
        {"scroll": {"vertical": 10.0, "horizontal": 5.0}},
        {"scroll": {"vertical": 40.0, "horizontal": 5.0}},
        kind="drag",
    )
    assert both_axes == {"scroll": {"vertical": 40.0}}
    both_changed = signal_verify_fields(
        {"scroll": {"vertical": 10.0, "horizontal": 5.0}},
        {"scroll": {"vertical": 40.0, "horizontal": 25.0}},
        kind="scroll",
    )
    assert both_changed == {"scroll": {"vertical": 40.0, "horizontal": 25.0}}
    ok, _reason = window_verify_satisfied(
        both_changed,
        {},
        live_after={"scroll": {"vertical": 40.0, "horizontal": 25.0}},
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        both_changed,
        {},
        live_after={"scroll": {"vertical": 40.0, "horizontal": 25.1}},
    )
    assert ok is False
    assert "scroll" in reason


def test_window_verify_focused_value_allows_autocomplete_tail() -> None:
    recorded = {"focused": {"value": "nba l"}}
    ok, _reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"focused": {"name": "網址與搜尋列", "value": "nba live"}},
    )
    assert ok is True
    ok, _reason = window_verify_satisfied(
        {"focused": {"value": "nba live"}},
        {},
        live_after={"focused": {"value": "nba l"}},
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"focused": {"value": "nbanba live"}},
    )
    assert ok is False
    assert "focused" in reason
    ok, reason = window_verify_satisfied(
        {"focused": {"name": "網址與搜尋列", "value": "nba l"}},
        {},
        live_after={"focused": {"name": "搜尋", "value": "nba l"}},
    )
    assert ok is False
    assert "focused" in reason


def test_window_verify_drops_focused_value_unrelated_to_typed_text() -> None:
    debug = {
        "signal_kind": "text_input",
        "signals_before": {"focused": {"name": "網址與搜尋列", "value": ""}},
        "signals_after": {"focused": {"name": "網址與搜尋列", "value": "nba l"}},
    }
    ready = {"ready": {"focused": {"name": "網址與搜尋列"}}}
    assert window_verify_from_debug(debug, typed_text="nbanba live") == ready
    assert window_verify_from_debug(debug, typed_text="nba live") == {
        "focused": {"value": "nba l"},
        **ready,
    }
    assert window_verify_from_debug(debug, typed_text="nba l") == {
        "focused": {"value": "nba l"},
        **ready,
    }


def test_text_input_ready_fields_from_signals_before() -> None:
    from src.recorder.verify_signals import (
        signal_assertions_satisfied,
        text_input_ready_fields,
    )

    before = {
        "foreground": {
            "class_name": "XLMAIN",
            "title": "活頁簿1 - Excel",
            "process_name": "EXCEL.EXE",
        },
        "caret": {
            "rect": [2170, 344, 2243, 367],
            "hwnd": 42603584,
            "class_name": "EXCEL7",
            "process_name": "EXCEL.EXE",
        },
        "focused": {"name": "D2", "value": ""},
    }
    ready = text_input_ready_fields(before)
    assert ready == {
        "caret": {"class_name": "EXCEL7", "process_name": "EXCEL.EXE"},
        "focused": {"name": "D2"},
    }
    predicate = window_verify_from_debug(
        {
            "signal_kind": "text_input",
            "signals_before": before,
            "signals_after": {
                **before,
                "caret": {
                    "rect": [2220, 346, 2221, 366],
                    "hwnd": 296159718,
                    "class_name": "EXCEL6",
                    "process_name": "EXCEL.EXE",
                },
                "focused": None,
            },
        }
    )
    assert "caret" not in predicate
    assert predicate["ready"] == ready
    assert window_verify_has_assertions(predicate) is True

    ok, _reason = signal_assertions_satisfied(
        ready,
        {
            "caret": {"class_name": "EXCEL7", "process_name": "EXCEL.EXE"},
            "focused": {"name": "D2", "value": ""},
        },
    )
    assert ok is True
    ok, reason = signal_assertions_satisfied(
        ready,
        {
            "caret": {"class_name": "EXCEL6", "process_name": "EXCEL.EXE"},
            "focused": {"name": "D2"},
        },
    )
    assert ok is False
    assert "caret" in reason

    # Name equal to foreground title is not a readiness signal.
    assert text_input_ready_fields(
        {
            "foreground": {
                "title": "Notepad",
                "class_name": "Notepad",
                "process_name": "notepad.exe",
            },
            "focused": {"name": "Notepad", "value": ""},
        }
    ) == {}


def test_collect_strips_legacy_top_level_caret_keeps_ready(tmp_path: Path) -> None:
    from src.common.script_helper import collect_recording_window_verifies

    run_dir = tmp_path / "rec_ready"
    (run_dir / "events").mkdir(parents=True)
    (run_dir / "analysis").mkdir()
    (run_dir / "events" / "event_004.json").write_text(
        json.dumps(
            {
                "index": 4,
                "timestamp_utc": "2026-11-17T00:00:00+00:00",
                "kind": "text_input",
                "text": "123456",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (run_dir / "analysis" / "event_004.json").write_text(
        json.dumps(
            {
                "instruction": "輸入「123456」",
                "window_verify": {
                    "caret": {"class_name": "EXCEL6", "process_name": "EXCEL.EXE"},
                    "ready": {
                        "caret": {"class_name": "EXCEL7", "process_name": "EXCEL.EXE"},
                        "focused": {"name": "D2"},
                    },
                },
                "tool_calls": [
                    {
                        "name": "type_text",
                        "arguments": {"text": "123456", "instruction": "輸入「123456」"},
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    verifies = collect_recording_window_verifies(run_dir)
    assert verifies == [
        {
            "ready": {
                "caret": {"class_name": "EXCEL7", "process_name": "EXCEL.EXE"},
                "focused": {"name": "D2"},
            }
        }
    ]


def test_filter_disabled_window_verify_drops_unchecked_entries() -> None:
    predicate = {
        "disappeared": [
            {"title": "快顯主機", "class_name": "Popup", "process_name": "explorer.exe"},
            {"title": "檔案總管", "class_name": "CabinetWClass", "process_name": "explorer.exe"},
        ],
        "click_window": {
            "title": "檔案總管",
            "class_name": "CabinetWClass",
            "process_name": "explorer.exe",
        },
        "clipboard": "copied",
    }
    assert normalize_window_verify_disabled(
        predicate, ["click_window", "disappeared:0", "disappeared:0"]
    ) == ["click_window", "disappeared:0"]
    assert window_verify_condition_enabled(["disappeared:0"], "disappeared", 0) is False
    assert window_verify_condition_enabled(["disappeared:0"], "disappeared", 1) is True
    filtered = filter_disabled_window_verify(
        predicate, ["disappeared:0", "click_window"]
    )
    assert filtered == {
        "disappeared": [
            {"title": "檔案總管", "class_name": "CabinetWClass", "process_name": "explorer.exe"}
        ],
        "clipboard": "copied",
    }
    assert (
        filter_disabled_window_verify(
            predicate,
            ["clipboard", "disappeared:0", "disappeared:1", "click_window"],
        )
        == {}
    )
    with pytest.raises(ValueError):
        normalize_window_verify_disabled(predicate, ["disappeared"])
    with pytest.raises(ValueError):
        normalize_window_verify_disabled(predicate, ["disappeared:9"])
    assert normalize_window_verify_disabled(predicate, ["missing", "disappeared:9"], strict=False) == []


def test_click_window_identity_from_tool_calls_and_effective_predicate() -> None:
    identity = {
        "title": "神網7",
        "class_name": "WinForms",
        "process_name": "WM7Ldr.exe",
        "hwnd": 7,
    }
    tool_calls = [
        {
            "name": "move_mouse",
            "arguments": {"instruction": "「確定」文字", "click_window": identity},
        }
    ]
    assert click_window_identity_from_tool_calls(tool_calls) == identity
    assert click_window_identity_from_tool_calls(
        [
            {
                "name": "drag",
                "arguments": {
                    "start_click_window": identity,
                    "destination_click_window": {"title": "Other"},
                },
            }
        ]
    ) == identity
    assert click_window_identity_from_tool_calls([]) is None

    analysis = {
        "window_verify": {
            "foreground": {
                "title": "神網7",
                "class_name": "WinForms",
                "process_name": "WM7Ldr.exe",
            }
        },
        "tool_calls": tool_calls,
    }
    effective = effective_window_verify_predicate(analysis)
    assert effective["foreground"]["title"] == "神網7"
    assert effective["click_window"] == identity
    assert "click_window" not in analysis["window_verify"]

    with_verify = {
        "window_verify": {"click_window": {"title": "FromVerify"}},
        "tool_calls": tool_calls,
    }
    assert effective_window_verify_predicate(with_verify)["click_window"] == {
        "title": "FromVerify"
    }

    assert normalize_window_verify_disabled(effective, ["click_window"]) == [
        "click_window"
    ]


def test_omit_click_window_from_tool_calls_strips_roi_args() -> None:
    calls = [
        {
            "name": "move_mouse",
            "arguments": {
                "instruction": "「確定」文字",
                "click_window": {"title": "A"},
            },
        },
        {
            "name": "drag",
            "arguments": {
                "start_click_window": {"title": "A"},
                "destination_click_window": {"title": "B"},
                "start_instruction": "a",
            },
        },
        {"name": "click", "arguments": {"button": "left"}},
    ]
    stripped = omit_click_window_from_tool_calls(calls)
    assert stripped[0]["arguments"] == {"instruction": "「確定」文字"}
    assert stripped[1]["arguments"] == {"start_instruction": "a"}
    assert stripped[2]["arguments"] == {"button": "left"}
    assert calls[0]["arguments"]["click_window"]["title"] == "A"


def test_click_records_focused_input_without_value(monkeypatch) -> None:
    from src.recorder.verify_signals import (
        capture_fast_signals,
        read_uia_for_kind,
        signal_verify_fields,
    )

    calls: list[dict[str, object]] = []

    def _fields(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        return {}

    patch_package_global(monkeypatch, "src.recorder.verify_signals.read_uia_fields", _fields)
    assert read_uia_for_kind("click", (4, 8)) == {}
    assert calls and calls[0].get("want_focused") is True
    assert calls[0].get("want_control") is True

    excel = WindowInfo(
        hwnd=100,
        title="Book1",
        pid=1,
        left=0,
        top=0,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
        class_name="XLMAIN",
        process_name="EXCEL.EXE",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.window_at_point",
        lambda _x, _y: excel,
    )
    press = capture_fast_signals(
        cursor_xy=(4, 8),
        include_foreground=False,
        include_caret=False,
    )
    assert press["point_window_hwnd"] == 100
    assert "hwnd" not in (press.get("point_window") or {})

    from src.recorder.verify_signals import capture_slow_signals

    patch_package_global(monkeypatch, "src.recorder.verify_signals._read_clipboard", lambda: None)
    slow = capture_slow_signals((4, 8))
    assert slow["point_window_hwnd"] == 100

    recorded = signal_verify_fields(
        {
            "point_window_hwnd": 100,
            "focused": {
                "name": "尺寸",
                "value": "",
                "control_type": "input",
            },
        },
        {
            "focused_window_hwnd": 100,
            "focused": {
                "name": "財產編號",
                "value": "secret",
                "control_type": "input",
            },
        },
        kind="click",
    )
    assert recorded == {
        "focused": {"name": "財產編號", "control_type": "input"}
    }
    assert "value" not in recorded["focused"]
    assert "point_window_hwnd" not in recorded
    assert "focused_window_hwnd" not in recorded


def test_click_records_focused_data_item_without_value() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    recorded = signal_verify_fields(
        {
            "point_window_hwnd": 100,
            "focused": {
                "name": "A1",
                "value": "",
                "control_type": "data_item",
            },
        },
        {
            "focused_window_hwnd": 100,
            "focused": {
                "name": "H15",
                "value": "123",
                "control_type": "data_item",
            },
        },
        kind="click",
    )
    assert recorded == {"focused": {"name": "H15", "control_type": "data_item"}}
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"focused": {"name": "H16", "control_type": "data_item"}},
    )
    assert ok is False
    assert reason == "window verify missed focused: H15"


def test_click_on_button_or_unchanged_focus_records_no_focused() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    same = {"point_window_hwnd": 100, "focused_window_hwnd": 100}
    button = signal_verify_fields(
        {**same, "focused": {"name": "財產編號", "control_type": "input"}},
        {**same, "focused": {"name": "確定", "control_type": "button"}},
        kind="click",
    )
    assert "focused" not in button

    list_item = signal_verify_fields(
        {**same, "focused": {"name": "空白活頁簿", "control_type": "list_item"}},
        {**same, "focused": {"name": "常用", "control_type": "list_item"}},
        kind="click",
    )
    assert "focused" not in list_item

    unchanged = signal_verify_fields(
        {
            **same,
            "focused": {"name": "財產編號", "control_type": "input", "value": ""},
        },
        {
            **same,
            "focused": {"name": "財產編號", "control_type": "input", "value": "typed"},
        },
        kind="click",
    )
    assert "focused" not in unchanged


def test_click_foreign_or_unknown_focus_window_records_no_focused() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    foreign = signal_verify_fields(
        {
            "point_window_hwnd": 100,
            "focused": {"name": "K13", "control_type": "data_item"},
        },
        {
            "focused_window_hwnd": 200,
            "focused": {
                "name": "工作階段報告列表",
                "control_type": "document",
            },
        },
        kind="click",
    )
    assert "focused" not in foreign

    missing_press = signal_verify_fields(
        {"focused": {"name": "K13", "control_type": "data_item"}},
        {
            "focused_window_hwnd": 100,
            "focused": {"name": "K12", "control_type": "data_item"},
        },
        kind="click",
    )
    assert "focused" not in missing_press

    missing_focus = signal_verify_fields(
        {
            "point_window_hwnd": 100,
            "focused": {"name": "K13", "control_type": "data_item"},
        },
        {"focused": {"name": "K12", "control_type": "data_item"}},
        kind="click",
    )
    assert "focused" not in missing_focus


def test_focused_root_hwnd_walks_to_parent_handle(monkeypatch) -> None:
    from src.recorder.verify_signals import _uia_focused_root_hwnd

    child = object()
    parent = object()
    handles = {child: 0, parent: 100}

    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe._element_native_hwnd",
        lambda element: handles.get(element, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals._uia_parent",
        lambda _walker, element: parent if element is child else None,
    )
    patch_package_global(monkeypatch, "src.recorder.verify_signals._com_release", lambda _ptr: None)
    patch_package_global(monkeypatch, "src.recorder.verify_signals._root_hwnd", lambda hwnd: int(hwnd or 0))

    assert _uia_focused_root_hwnd(child, object()) == 100
    assert _uia_focused_root_hwnd(child, None) == 0


def test_click_focus_replay_matches_misses_and_skips_unreadable(monkeypatch) -> None:
    from src.recorder.verify_signals import signal_verify_fields

    recorded = signal_verify_fields(
        {
            "point_window_hwnd": 100,
            "focused": {"name": "尺寸", "control_type": "input"},
        },
        {
            "focused_window_hwnd": 100,
            "focused": {"name": "財產編號", "control_type": "input"},
        },
        kind="click",
    )
    ok, _reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"focused": {"name": "財產編號", "control_type": "input"}},
    )
    assert ok is True

    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"focused": {"name": "尺寸", "control_type": "input"}},
    )
    assert ok is False
    assert reason == "window verify missed focused: 財產編號"

    logs: list[str] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._log_info",
        lambda message: logs.append(str(message)),
    )
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"focused": None},
    )
    assert ok is True
    assert reason == ""
    assert any("focus unreadable" in line for line in logs)


def test_legacy_click_without_focused_ignores_live_focus() -> None:
    ok, reason = window_verify_satisfied(
        {"click_window": _explorer_foreground()},
        {},
        live_after={
            "point_window": _explorer_foreground(),
            "focused": {"name": "尺寸", "control_type": "input"},
        },
    )
    assert ok is True
    assert reason == ""


def test_agent_overlay_windows_are_filtered_from_window_verify() -> None:
    before = [
        _win(
            hwnd=101,
            title="replay-frame",
            pid=900,
            class_name="TkTopLevel",
            process_name="python.exe",
        ),
        _win(
            hwnd=102,
            title="replay-badge",
            pid=900,
            class_name="TkTopLevel",
            process_name="python.exe",
        ),
    ]
    after = [
        _win(
            hwnd=201,
            title="常用 - 檔案總管",
            pid=200,
            class_name="CabinetWClass",
            process_name="explorer.exe",
        ),
    ]
    predicate = build_window_verify_predicate(before, after)
    assert "disappeared" not in predicate
    assert predicate["appeared"] == [
        {
            "class_name": "CabinetWClass",
            "title": "常用 - 檔案總管",
            "process_name": "explorer.exe",
        }
    ]

    # Legacy recorded predicates that already captured replay-frame/replay-badge
    # still pass even if those overlay windows are present at replay time.
    legacy_recorded = {
        "disappeared": [
            {
                "class_name": "TkTopLevel",
                "title": "replay-frame",
                "process_name": "python.exe",
            },
            {
                "class_name": "TkTopLevel",
                "title": "replay-badge",
                "process_name": "python.exe",
            },
        ]
    }
    ok, reason = window_verify_satisfied(
        legacy_recorded,
        {},
        live_windows_after=before,
    )
    assert ok is True
    assert reason == ""
