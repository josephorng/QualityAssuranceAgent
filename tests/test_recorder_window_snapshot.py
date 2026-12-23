from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.recorder.window_snapshot import (
    ClickWindowInfo,
    WindowInfo,
    WindowStateChange,
    build_window_verify_predicate,
    click_hits_caption_buttons,
    close_click_is_title_bar,
    click_window_identity_from_tool_calls,
    diff_snapshots,
    diff_snapshots_with_debug,
    effective_window_verify_predicate,
    ensure_recorded_click_window_maximized,
    ensure_recorded_click_window_on_screen,
    expected_outcome_for_window_change,
    find_matching_click_window,
    format_window_change_hint,
    instruction_for_window_change,
    is_agent_app_minimize,
    is_agent_app_restore,
    is_desktop_shell_click_window,
    omit_click_window_from_tool_calls,
    resolve_window_change,
    sample_foreground_click_window,
    settle_delay_for_click,
    filter_disabled_window_verify,
    normalize_window_verify_disabled,
    window_verify_condition_enabled,
    window_verify_has_assertions,
    window_verify_satisfied,
    window_verify_from_debug,
    snapshot_top_level_windows,
    window_at_point as _window_at_point_impl,
)
from package_patch import patch_package_global
from package_patch import patch_package


@pytest.fixture(autouse=True)
def _no_live_window_at_point():
    with patch_package("src.recorder.window_snapshot.window_at_point", return_value=None):
        yield


def test_window_at_point_reads_hwnd_without_full_scan() -> None:
    """Press-time lookup must not call getAllWindows (that scan stalls the mouse hook)."""
    import builtins

    info = _win(9, "Excel")
    user32 = type("User32", (), {})()
    user32.WindowFromPoint = lambda pt: 7
    user32.GetAncestor = lambda hwnd, ga: 9
    real_import = builtins.__import__

    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pygetwindow":
            raise AssertionError("window_at_point enumerated every top-level window")
        return real_import(name, globals, locals, fromlist, level)

    with patch("ctypes.windll.user32", user32), patch_package(
        "src.recorder.window_snapshot._window_info_from_hwnd",
        return_value=info,
    ) as from_hwnd, patch("builtins.__import__", side_effect=_import):
        got = _window_at_point_impl(3, 4)

    assert got == info
    from_hwnd.assert_called_once_with(9)


def test_snapshot_top_level_windows_skips_library_scan_and_caption_query() -> None:
    """Enumeration must not call getAllWindows or DWM once per window."""
    import builtins

    dwm_calls = {"n": 0}
    read_hwnds: list[int] = []

    def _enum(proc, lparam) -> bool:
        proc(11, lparam)
        proc(22, lparam)
        return True

    def _visible(hwnd: int) -> bool:
        return int(hwnd) != 22

    def _from_hwnd(hwnd: int) -> WindowInfo:
        read_hwnds.append(int(hwnd))
        return _win(int(hwnd), "App")

    def _dwm(*_args, **_kwargs):
        dwm_calls["n"] += 1
        return None

    user32 = type(
        "User32",
        (),
        {"EnumWindows": staticmethod(_enum), "IsWindowVisible": staticmethod(_visible)},
    )()
    real_import = builtins.__import__

    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pygetwindow":
            raise AssertionError("snapshot enumerated windows via pygetwindow")
        return real_import(name, globals, locals, fromlist, level)

    with patch("ctypes.windll.user32", user32), patch_package(
        "src.recorder.window_snapshot._window_info_from_hwnd",
        side_effect=_from_hwnd,
    ), patch_package(
        "src.recorder.window_snapshot._dwm_caption_button_bounds_screen",
        side_effect=_dwm,
    ), patch("builtins.__import__", side_effect=_import):
        windows = snapshot_top_level_windows()

    assert [win.hwnd for win in windows] == [11]
    assert read_hwnds == [11]
    assert dwm_calls["n"] == 0
    assert windows[0].caption_button_bounds is None


def test_caption_bounds_query_dwm_only_when_missing() -> None:
    from src.recorder.window_snapshot import caption_button_bounds_for_window

    missing = _win(5, "App", left=0, top=0, width=800, height=600)
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=True,
    ), patch_package(
        "src.recorder.window_snapshot._dwm_caption_button_bounds_screen",
        return_value=(700, 0, 800, 32),
    ) as dwm:
        assert caption_button_bounds_for_window(missing) == (700, 0, 800, 32)
    dwm.assert_called_once_with(5, 0, 0)

    stored = _win(5, "App", caption_button_bounds=(1, 2, 3, 4))
    with patch_package(
        "src.recorder.window_snapshot._dwm_caption_button_bounds_screen",
        side_effect=AssertionError("stored bounds should skip DWM"),
    ):
        assert caption_button_bounds_for_window(stored) == (1, 2, 3, 4)


def _win(
    hwnd: int,
    title: str,
    *,
    left: int = 0,
    top: int = 0,
    width: int = 800,
    height: int = 600,
    is_minimized: bool = False,
    is_maximized: bool = False,
    pid: int | None = 1,
    caption_button_bounds: tuple[int, int, int, int] | None = None,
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
        caption_button_bounds=caption_button_bounds,
        class_name=class_name,
        process_name=process_name,
    )


def test_attach_process_names_fills_executable_for_every_window(monkeypatch) -> None:
    from src.recorder.window_snapshot import _attach_process_names

    chrome = _win(2, "Google Chrome", class_name="Chrome_WidgetWin_1", pid=42)
    notepad = _win(3, "Untitled - Notepad", class_name="Notepad", pid=9)
    named = _win(
        4,
        "快顯主機",
        class_name="Popup",
        pid=7,
        process_name="explorer.exe",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals._process_names_by_pid",
        lambda: {42: "chrome.exe"},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._process_name_for_pid",
        lambda pid: "notepad.exe" if pid == 9 else None,
    )
    filled = _attach_process_names([chrome, notepad, named])
    assert [win.process_name for win in filled] == [
        "chrome.exe",
        "notepad.exe",
        "explorer.exe",
    ]
    predicate = build_window_verify_predicate([], [filled[0]])
    assert predicate["appeared"] == [
        {
            "class_name": "Chrome_WidgetWin_1",
            "title": "Google Chrome",
            "process_name": "chrome.exe",
        }
    ]


def test_diff_detects_minimize_at_click_target() -> None:
    before = [_win(100, "Google Chrome", left=100, top=100, width=800, height=600)]
    after = [
        _win(
            100,
            "Google Chrome",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
        )
    ]
    change = diff_snapshots(before, after, click_xy=(400, 120))
    assert change == WindowStateChange(action="minimize", title="Google Chrome", confidence="high")


def test_diff_detects_close_when_window_missing() -> None:
    before = [_win(200, "Notepad", left=50, top=50, width=600, height=400)]
    after: list[WindowInfo] = []
    change = diff_snapshots(before, after, click_xy=(300, 70))
    assert change == WindowStateChange(
        action="close",
        title="Notepad",
        confidence="high",
        from_title_bar_close=False,
    )


def test_diff_close_marks_title_bar_caption_hit() -> None:
    before = [
        _win(
            200,
            "Notepad",
            left=50,
            top=50,
            width=600,
            height=400,
            caption_button_bounds=(512, 50, 650, 82),
        )
    ]
    after: list[WindowInfo] = []
    change = diff_snapshots(before, after, click_xy=(630, 60))
    assert change == WindowStateChange(
        action="close",
        title="Notepad",
        confidence="high",
        from_title_bar_close=True,
    )


def test_diff_close_save_button_is_not_title_bar_close() -> None:
    before = [
        _win(
            200,
            "另存新檔",
            left=100,
            top=200,
            width=500,
            height=300,
            caption_button_bounds=(462, 200, 600, 232),
        )
    ]
    after: list[WindowInfo] = []
    # Center/bottom dialog button area (儲存), not caption X
    change = diff_snapshots(before, after, click_xy=(280, 420))
    assert change == WindowStateChange(
        action="close",
        title="另存新檔",
        confidence="high",
        from_title_bar_close=False,
    )


def test_diff_detects_maximize_by_flag() -> None:
    before = [_win(300, "Excel", left=100, top=100, width=600, height=400)]
    after = [_win(300, "Excel", left=0, top=0, width=1920, height=1040, is_maximized=True)]
    change = diff_snapshots(before, after, click_xy=(150, 110))
    assert change == WindowStateChange(action="maximize", title="Excel", confidence="high")


def test_diff_detects_maximize_by_area_growth() -> None:
    before = [_win(400, "Word", left=200, top=200, width=500, height=400)]
    after = [_win(400, "Word", left=0, top=0, width=1800, height=1000)]
    change = diff_snapshots(before, after, click_xy=(250, 210))
    assert change == WindowStateChange(action="maximize", title="Word", confidence="high")


def test_diff_matches_by_pid_and_title_when_hwnd_changes() -> None:
    before = [_win(500, "Slack", left=10, top=10, width=700, height=500, pid=42)]
    after = [
        _win(
            999,
            "Slack",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
            pid=42,
        )
    ]
    change = diff_snapshots(before, after, click_xy=(100, 20))
    assert change == WindowStateChange(action="minimize", title="Slack", confidence="high")


def test_diff_medium_confidence_single_removed_window() -> None:
    before = [
        _win(1, "App A", left=0, top=0, width=400, height=300),
        _win(2, "App B", left=500, top=0, width=400, height=300),
    ]
    after = [_win(1, "App A", left=0, top=0, width=400, height=300)]
    result = diff_snapshots_with_debug(before, after, click_xy=(900, 900))
    assert result.change == WindowStateChange(
        action="close",
        title="App B",
        confidence="medium",
        from_title_bar_close=False,
    )
    assert result.debug["detection_path"] == "identity_close"
    assert [w["title"] for w in result.debug["windows_before"]] == ["App A", "App B"]
    assert [w["title"] for w in result.debug["windows_after"]] == ["App A"]


def test_diff_ignores_title_flicker_when_hwnd_still_present() -> None:
    """Explorer-style navigation can clear/change the title while hwnd stays alive."""
    before = [
        _win(1, "VS Code", left=0, top=0, width=400, height=300),
        _win(7934096, "常用 - 檔案總管", left=0, top=0, width=1920, height=1040, pid=42),
    ]
    after = [
        _win(1, "VS Code", left=0, top=0, width=400, height=300),
        # Same hwnd/pid; title briefly empty or changed during navigation.
        _win(7934096, "", left=0, top=0, width=1920, height=1040, pid=42),
    ]
    result = diff_snapshots_with_debug(before, after, click_xy=(72, 307))
    assert result.change is None
    assert result.debug["detection_path"] is None
    assert result.debug["windows_before_count"] == 2
    assert result.debug["windows_after_count"] == 2
    assert any(w["hwnd"] == 7934096 and w["title"] == "常用 - 檔案總管" for w in result.debug["windows_before"])
    assert any(w["hwnd"] == 7934096 and w["title"] == "" for w in result.debug["windows_after"])


def test_diff_ignores_title_rename_when_hwnd_still_present() -> None:
    before = [_win(100, "常用 - 檔案總管", left=0, top=0, width=800, height=600, pid=7)]
    after = [_win(100, "文件 - 檔案總管", left=0, top=0, width=800, height=600, pid=7)]
    change = diff_snapshots(before, after, click_xy=(72, 307))
    assert change is None


def test_diff_detects_minimize_from_iconic_rect_without_flag() -> None:
    before = [_win(100, "Google Chrome", left=400, top=100, width=900, height=700)]
    after = [
        _win(
            100,
            "Google Chrome",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=False,
        )
    ]
    change = diff_snapshots(before, after, click_xy=(500, 120))
    assert change == WindowStateChange(action="minimize", title="Google Chrome", confidence="medium")


def test_diff_title_bar_prefers_window_at_point_over_larger_window() -> None:
    vscode = _win(1, "VS Code", left=0, top=0, width=1920, height=1080)
    chrome = _win(2, "Google Chrome", left=400, top=100, width=900, height=700)
    before = [vscode, chrome]
    after = [
        _win(1, "VS Code", left=0, top=0, width=1920, height=1080),
        _win(
            2,
            "Google Chrome",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
        ),
    ]
    with patch_package("src.recorder.window_snapshot.window_at_point", return_value=chrome):
        change = diff_snapshots(before, after, click_xy=(1531, 46))
    assert change == WindowStateChange(action="minimize", title="Google Chrome", confidence="high")


def test_diff_global_minimize_fallback_when_target_not_at_click() -> None:
    before = [
        _win(1, "VS Code", left=0, top=0, width=1920, height=1080),
        _win(2, "Google Chrome", left=400, top=100, width=900, height=700),
    ]
    after = [
        _win(1, "VS Code", left=0, top=0, width=1920, height=1080),
        _win(
            2,
            "Google Chrome",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
        ),
    ]
    change = diff_snapshots(before, after, click_xy=(10, 10))
    assert change == WindowStateChange(action="minimize", title="Google Chrome", confidence="medium")


def test_diff_close_does_not_pair_vanished_window_with_minimized_sibling() -> None:
    """Closing one Explorer must not become a minimize of another with the same title.

    WindowFromPoint after the close hits the window that was behind it.
    """
    visible = _win(
        261229422,
        "圖片 - 檔案總管",
        left=-8,
        top=-8,
        width=1936,
        height=1048,
        is_maximized=True,
        pid=52892,
        class_name="CabinetWClass",
        caption_button_bounds=(1790, 0, 1928, 28),
    )
    already_minimized = _win(
        2557630,
        "圖片 - 檔案總管",
        left=-32000,
        top=-32000,
        width=160,
        height=28,
        is_minimized=True,
        pid=52892,
        class_name="CabinetWClass",
    )
    behind = _win(
        264204,
        "main.py - QualityAssuranceAgent - Cursor",
        left=-8,
        top=-8,
        width=1936,
        height=1048,
        is_maximized=True,
        pid=16048,
        class_name="Chrome_WidgetWin_1",
    )
    before = [visible, already_minimized, behind]
    after = [already_minimized, behind]
    click_xy = (1898, 14)
    with patch_package("src.recorder.window_snapshot.window_at_point", return_value=behind):
        result = diff_snapshots_with_debug(before, after, click_xy=click_xy)
    assert result.change == WindowStateChange(
        action="close",
        title="圖片 - 檔案總管",
        confidence="high",
        from_title_bar_close=True,
    )
    assert result.debug["detection_path"] == "closed_at_click"
    assert result.debug["target_hwnd"] == 261229422
    assert instruction_for_window_change(result.change) == "關閉「圖片 - 檔案總管」視窗"


def test_diff_sibling_close_when_click_misses_the_vanished_window() -> None:
    visible = _win(10, "圖片 - 檔案總管", left=0, top=0, width=800, height=600, pid=5)
    sibling = _win(
        11,
        "圖片 - 檔案總管",
        left=-32000,
        top=-32000,
        width=160,
        height=28,
        is_minimized=True,
        pid=5,
    )
    result = diff_snapshots_with_debug(
        [visible, sibling],
        [sibling],
        click_xy=(2000, 2000),
    )
    assert result.change == WindowStateChange(
        action="close",
        title="圖片 - 檔案總管",
        confidence="medium",
        from_title_bar_close=False,
    )
    assert result.debug["detection_path"] == "hwnd_close"


def test_diff_global_restore_from_taskbar_click() -> None:
    """Taskbar click hits the shell strip, not the app; restore is off-target."""
    taskbar = _win(65714, "", left=0, top=880, width=1918, height=40, pid=6324)
    before = [
        _win(1, "神網7", left=-8, top=-8, width=1934, height=896, is_maximized=True, pid=10424),
        _win(
            459206,
            "電腦使用代理",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
            pid=9284,
        ),
        taskbar,
    ]
    after = [
        _win(459206, "電腦使用代理", left=156, top=156, width=976, height=719, pid=9284),
        _win(1, "神網7", left=-8, top=-8, width=1934, height=896, is_maximized=True, pid=10424),
        taskbar,
    ]
    result = diff_snapshots_with_debug(before, after, click_xy=(612, 894))
    assert result.change == WindowStateChange(
        action="restored", title="電腦使用代理", confidence="medium"
    )
    assert result.debug["detection_path"] == "global_restore"
    assert result.debug["target_hwnd"] == 65714


def test_diff_global_restore_from_iconic_rect_without_flag() -> None:
    taskbar = _win(10, "", left=0, top=880, width=1920, height=40)
    before = [
        _win(
            2,
            "Google Chrome",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=False,
        ),
        taskbar,
    ]
    after = [
        _win(2, "Google Chrome", left=100, top=80, width=900, height=700),
        taskbar,
    ]
    result = diff_snapshots_with_debug(before, after, click_xy=(100, 900))
    assert result.change == WindowStateChange(
        action="restored", title="Google Chrome", confidence="medium"
    )
    assert result.debug["detection_path"] == "global_restore"


def test_diff_global_restore_to_maximized() -> None:
    """Taskbar restore often returns a previously-maximized window as maximized."""
    taskbar = _win(10, "", left=0, top=880, width=1920, height=40)
    before = [
        _win(
            2,
            "Excel",
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
        ),
        taskbar,
    ]
    after = [
        _win(2, "Excel", left=-8, top=-8, width=1936, height=1056, is_maximized=True),
        taskbar,
    ]
    result = diff_snapshots_with_debug(before, after, click_xy=(200, 900))
    assert result.change == WindowStateChange(action="restored", title="Excel", confidence="medium")
    assert result.debug["detection_path"] == "global_restore"


def test_diff_global_restore_skips_when_ambiguous() -> None:
    taskbar = _win(10, "", left=0, top=880, width=1920, height=40)
    before = [
        _win(1, "App A", left=-32000, top=-32000, width=160, height=28, is_minimized=True),
        _win(2, "App B", left=-32000, top=-32000, width=160, height=28, is_minimized=True),
        taskbar,
    ]
    after = [
        _win(1, "App A", left=50, top=50, width=400, height=300),
        _win(2, "App B", left=500, top=50, width=400, height=300),
        taskbar,
    ]
    result = diff_snapshots_with_debug(before, after, click_xy=(100, 900))
    assert result.change is None
    assert result.debug["detection_path"] is None


def test_window_state_change_to_dict_includes_process_name() -> None:
    change = WindowStateChange(
        action="maximize",
        title="記事本",
        confidence="high",
        process_name="Notepad.exe",
    )
    assert change.to_dict() == {
        "action": "maximize",
        "title": "記事本",
        "confidence": "high",
        "process_name": "Notepad.exe",
    }
    assert "process_name" not in WindowStateChange(
        action="maximize", title="記事本", confidence="high"
    ).to_dict()


def test_diff_maximize_carries_process_name_from_window() -> None:
    before = [
        _win(
            1,
            "記事本",
            left=100,
            top=100,
            width=400,
            height=300,
            process_name="Notepad.exe",
        )
    ]
    after = [
        _win(
            1,
            "記事本",
            left=-8,
            top=-8,
            width=1936,
            height=1048,
            is_maximized=True,
            process_name="Notepad.exe",
        )
    ]
    change = diff_snapshots(before, after, click_xy=(200, 120))
    assert change == WindowStateChange(
        action="maximize",
        title="記事本",
        confidence="high",
        process_name="Notepad.exe",
    )


def test_instruction_for_high_confidence_window_change() -> None:
    change = WindowStateChange(action="minimize", title="Google Chrome", confidence="high")
    assert instruction_for_window_change(change) == "最小化「Google Chrome」視窗"
    assert (
        instruction_for_window_change(
            {
                "action": "close",
                "title": "Notepad",
                "confidence": "high",
                "from_title_bar_close": True,
            }
        )
        == "關閉「Notepad」視窗"
    )
    assert (
        instruction_for_window_change(
            {
                "action": "close",
                "title": "Notepad",
                "confidence": "medium",
                "from_title_bar_close": True,
            }
        )
        == "關閉「Notepad」視窗"
    )
    assert (
        instruction_for_window_change(
            {
                "action": "close",
                "title": "Notepad",
                "confidence": "high",
                "from_title_bar_close": False,
            }
        )
        is None
    )
    assert instruction_for_window_change(
        {"action": "close", "title": "Notepad", "confidence": "high"}
    ) is None
    assert instruction_for_window_change({"action": "minimize", "title": "Chrome", "confidence": "medium"}) == "最小化「Chrome」視窗"
    assert instruction_for_window_change(
        {"action": "minimize", "title": "電腦使用代理", "confidence": "medium"}
    ) is None
    assert instruction_for_window_change({"action": "restored", "title": "電腦使用代理", "confidence": "medium"}) == "還原「電腦使用代理」視窗"
    assert instruction_for_window_change({"action": "opened", "title": "X", "confidence": "medium"}) is None


def test_expected_outcome_for_window_change() -> None:
    assert (
        expected_outcome_for_window_change(
            {"action": "opened", "title": "常用 - 檔案總管", "confidence": "medium"}
        )
        == "「常用 - 檔案總管」視窗已開啟"
    )
    assert (
        expected_outcome_for_window_change(
            WindowStateChange(action="restored", title="檔案總管", confidence="high")
        )
        == "「檔案總管」視窗已顯示"
    )
    assert (
        expected_outcome_for_window_change(
            {"action": "maximize", "title": "常用 - 檔案總管", "confidence": "high"}
        )
        == "「常用 - 檔案總管」視窗已最大化並佔滿螢幕"
    )
    assert (
        expected_outcome_for_window_change(
            {"action": "close", "title": "下載 - 檔案總管", "confidence": "high"}
        )
        == "「下載 - 檔案總管」視窗已關閉"
    )
    assert expected_outcome_for_window_change(None) is None
    assert expected_outcome_for_window_change(
        {"action": "opened", "title": "電腦使用代理", "confidence": "medium"}
    ) is None
    assert expected_outcome_for_window_change(
        {"action": "restored", "title": "電腦使用代理", "confidence": "medium"}
    ) is None
    assert expected_outcome_for_window_change(
        {"action": "opened", "title": "X", "confidence": "low"}
    ) is None
    # Synthetic hwnd titles are not checkable at replay (taskbar shell strips).
    assert expected_outcome_for_window_change(
        {"action": "close", "title": "hwnd:65934", "confidence": "high"}
    ) is None


def test_diff_ignores_untitled_taskbar_strip_close_on_search_click() -> None:
    """Search/Start clicks can make an untitled taskbar hwnd vanish; not a close."""
    before = [
        _win(196998, "NVIDIA GeForce Overlay", left=0, top=0, width=1920, height=1080),
        _win(66018, "Program Manager", left=0, top=-1, width=3840, height=1081),
        _win(65934, "", left=0, top=1032, width=1920, height=48, pid=15728),
    ]
    after = [
        _win(196998, "NVIDIA GeForce Overlay", left=0, top=0, width=1920, height=1080),
        _win(66018, "Program Manager", left=0, top=-1, width=3840, height=1081),
    ]
    live = _win(65934, "", left=0, top=1032, width=1920, height=48, pid=15728)
    with patch_package("src.recorder.window_snapshot.window_at_point", return_value=live):
        result = diff_snapshots_with_debug(before, after, click_xy=(558, 1070))
    assert result.change is None
    assert expected_outcome_for_window_change(
        {"action": "close", "title": "hwnd:65934", "confidence": "high"}
    ) is None


def test_click_hits_caption_buttons_uses_stored_and_fallback_bounds() -> None:
    win = _win(
        1,
        "Dialog",
        left=100,
        top=200,
        width=400,
        height=300,
        caption_button_bounds=(362, 200, 500, 232),
    )
    assert click_hits_caption_buttons((400, 210), win)
    assert not click_hits_caption_buttons((200, 350), win)

    fallback = _win(2, "App", left=0, top=0, width=800, height=600)
    # Right-edge caption strip via geometry fallback
    assert click_hits_caption_buttons((780, 10), fallback)
    assert not click_hits_caption_buttons((100, 10), fallback)

    # Tiny tool windows must not get an invented caption strip.
    tiny = _win(3, "", left=1789, top=170, width=32, height=19)
    assert not click_hits_caption_buttons((1790, 212), tiny)


def test_click_hits_caption_buttons_includes_bottom_right_edge() -> None:
    """DWM caption rects are tight; edge and slightly-below clicks still count."""
    win = _win(
        1773306,
        "OANDA Lab - Google Chrome",
        left=1912,
        top=-9,
        width=1936,
        height=1048,
        is_maximized=True,
        caption_button_bounds=(3693, -9, 3839, 21),
    )
    assert click_hits_caption_buttons((3814, 21), win)  # y == bottom
    assert click_hits_caption_buttons((3839, 21), win)  # right+bottom corner
    # Maximized Chrome: click can land a few px below DWM bottom (real X).
    assert click_hits_caption_buttons((3810, 23), win)
    assert not click_hits_caption_buttons((3814, 40), win)  # well below caption
    assert not click_hits_caption_buttons((3600, 21), win)  # left of caption strip


def test_close_click_is_title_bar_recovers_office_uia_close() -> None:
    change = {
        "action": "close",
        "title": "活頁簿1.xlsx - Excel",
        "confidence": "high",
        "from_title_bar_close": False,
    }
    windows_before = [
        {
            "hwnd": 593092,
            "title": "活頁簿1.xlsx - Excel",
            "pid": 41560,
            "left": 1912,
            "top": -9,
            "width": 1936,
            "height": 1048,
            "is_minimized": False,
            "is_maximized": True,
            "class_name": "XLMAIN",
            "process_name": "EXCEL.EXE",
        }
    ]
    assert close_click_is_title_bar(
        change,
        click_xy=(3805, 40),
        element_from_point={
            "name": "關閉",
            "bbox": [3780, -1, 60, 60],
            "control_type": "button",
        },
        windows_before=windows_before,
        target_hwnd=593092,
    )
    assert not close_click_is_title_bar(
        {
            "action": "close",
            "title": "另存新檔",
            "confidence": "high",
            "from_title_bar_close": False,
        },
        click_xy=(2675, 629),
        element_from_point={
            "name": "儲存(S)",
            "bbox": [2635, 613, 99, 28],
            "control_type": "button",
        },
        windows_before=[
            {
                "hwnd": 1,
                "title": "另存新檔",
                "pid": 1,
                "left": 1920,
                "top": -1,
                "width": 941,
                "height": 667,
                "is_minimized": False,
                "is_maximized": False,
                "class_name": "#32770",
                "process_name": "EXCEL.EXE",
            }
        ],
        target_hwnd=1,
    )


def test_format_hint_notes_non_caption_close() -> None:
    assert format_window_change_hint(
        {
            "action": "close",
            "title": "另存新檔",
            "confidence": "high",
            "from_title_bar_close": False,
        }
    ) == (
        "action=close (not title-bar X; prefer click label), "
        "title='另存新檔', confidence=high"
    )
    assert format_window_change_hint(
        {
            "action": "close",
            "title": "Notepad",
            "confidence": "high",
            "from_title_bar_close": True,
        }
    ) == "action=close, title='Notepad', confidence=high"


def test_is_agent_app_restore() -> None:
    assert is_agent_app_restore(
        {"action": "restored", "title": "電腦使用代理", "confidence": "medium"}
    )
    assert not is_agent_app_restore(
        {"action": "restored", "title": "Google Chrome", "confidence": "medium"}
    )
    assert not is_agent_app_restore(
        {"action": "minimize", "title": "電腦使用代理", "confidence": "high"}
    )
    assert not is_agent_app_restore(None)


def test_is_agent_app_minimize() -> None:
    assert is_agent_app_minimize(
        {"action": "minimize", "title": "電腦使用代理", "confidence": "medium"}
    )
    assert not is_agent_app_minimize(
        {"action": "minimize", "title": "Google Chrome", "confidence": "medium"}
    )
    assert not is_agent_app_minimize(
        {"action": "restored", "title": "電腦使用代理", "confidence": "high"}
    )
    assert not is_agent_app_minimize(None)


def test_resolve_window_change_prefers_captured_then_rediffs_debug() -> None:
    captured = {"action": "minimize", "title": "Chrome", "confidence": "high"}
    assert resolve_window_change(captured, None, (1, 1)) == captured

    taskbar = {
        "hwnd": 10,
        "title": "",
        "pid": 1,
        "left": 0,
        "top": 880,
        "width": 1920,
        "height": 40,
        "is_minimized": False,
        "is_maximized": False,
    }
    debug = {
        "windows_before": [
            {
                "hwnd": 2,
                "title": "電腦使用代理",
                "pid": 9,
                "left": -32000,
                "top": -32000,
                "width": 160,
                "height": 28,
                "is_minimized": True,
                "is_maximized": False,
            },
            taskbar,
        ],
        "windows_after": [
            {
                "hwnd": 2,
                "title": "電腦使用代理",
                "pid": 9,
                "left": 100,
                "top": 100,
                "width": 800,
                "height": 600,
                "is_minimized": False,
                "is_maximized": False,
            },
            taskbar,
        ],
    }
    resolved = resolve_window_change(None, debug, (100, 900))
    assert resolved == {
        "action": "restored",
        "title": "電腦使用代理",
        "confidence": "medium",
    }


def test_reconcile_promotes_foreground_opened_when_list_lags() -> None:
    from src.recorder.window_snapshot import reconcile_window_change_with_signals

    debug = {
        "windows_before": [
            {
                "hwnd": 1,
                "title": "Git - 檔案總管",
                "class_name": "CabinetWClass",
                "process_name": "explorer.exe",
            }
        ],
        "windows_after": [
            {
                "hwnd": 1,
                "title": "Git - 檔案總管",
                "class_name": "CabinetWClass",
                "process_name": "explorer.exe",
            }
        ],
        "detection_path": None,
    }
    change, out = reconcile_window_change_with_signals(
        None,
        debug,
        {
            "foreground": {
                "class_name": "Windows.UI.Core.CoreWindow",
                "title": "搜尋",
                "process_name": "SearchHost.exe",
            }
        },
        {
            "foreground": {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
                "process_name": "explorer.exe",
            }
        },
    )
    assert change == {
        "action": "opened",
        "title": "常用 - 檔案總管",
        "confidence": "medium",
    }
    assert out["detection_path"] == "foreground_opened"


def test_reconcile_suppresses_opened_when_already_foreground() -> None:
    from src.recorder.window_snapshot import reconcile_window_change_with_signals

    opened = {
        "action": "opened",
        "title": "常用 - 檔案總管",
        "confidence": "medium",
    }
    change, out = reconcile_window_change_with_signals(
        opened,
        {"detection_path": "opened_at_click"},
        {
            "foreground": {
                "class_name": "CabinetWClass",
                "title": "檔案總管",
                "process_name": "explorer.exe",
            }
        },
        {
            "foreground": {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
                "process_name": "explorer.exe",
            }
        },
    )
    assert change is None
    assert out["detection_path"] == "opened_suppressed_already_foreground"
    assert out["suppressed_opened"] == opened


def test_instruction_ignores_shell_experience_host_window() -> None:
    assert (
        instruction_for_window_change(
            {"action": "close", "title": "快顯主機", "confidence": "medium"}
        )
        is None
    )
    assert (
        instruction_for_window_change(
            {"action": "close", "title": "快顯主機", "confidence": "high"}
        )
        is None
    )
    assert format_window_change_hint(
        {"action": "close", "title": "快顯主機", "confidence": "medium"}
    ) == "(none)"


def test_flyout_dismiss_is_not_a_close_action_but_stays_in_verify() -> None:
    """Menu dismiss must not become window_change close; verify still sees disappeared."""
    explorer = _win(
        1,
        "常用 - 檔案總管",
        class_name="CabinetWClass",
        process_name="explorer.exe",
        left=0,
        top=0,
        width=1920,
        height=1040,
    )
    flyout = _win(
        9,
        "快顯主機",
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        process_name="explorer.exe",
        left=438,
        top=131,
        width=213,
        height=217,
        # Cap strip overlaps menu body; must not become from_title_bar_close.
        caption_button_bounds=(550, 131, 650, 160),
    )
    # Click on 「並排」 inside the flyout (would hit caption slack without flyout guard).
    result = diff_snapshots_with_debug(
        [explorer, flyout],
        [explorer],
        click_xy=(560, 150),
    )
    assert result.change is None

    predicate = build_window_verify_predicate([explorer, flyout], [explorer])
    assert predicate.get("disappeared") == [
        {
            "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
            "title": "快顯主機",
            "process_name": "explorer.exe",
        }
    ]
    assert expected_outcome_for_window_change(
        {
            "action": "close",
            "title": "快顯主機",
            "confidence": "high",
            "from_title_bar_close": True,
        }
    ) is None


def test_from_title_bar_close_never_true_for_flyout() -> None:
    from src.recorder.window_snapshot import _from_title_bar_close

    flyout = _win(
        9,
        "快顯主機",
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        left=100,
        top=100,
        width=200,
        height=200,
        caption_button_bounds=(150, 100, 300, 140),
    )
    assert _from_title_bar_close((200, 120), flyout) is False
    normal = _win(
        1,
        "Notepad",
        left=100,
        top=100,
        width=800,
        height=600,
        caption_button_bounds=(700, 100, 900, 140),
    )
    assert _from_title_bar_close((800, 120), normal) is True


def test_caption_button_role_at_point_maps_nchittest_codes() -> None:
    from src.recorder.window_snapshot import (
        HTCLOSE,
        HTMAXBUTTON,
        HTMINBUTTON,
        caption_button_role_at_point,
    )

    bounds = (700, 100, 900, 140)
    win = _win(
        1,
        "Notepad",
        left=100,
        top=100,
        width=800,
        height=600,
        caption_button_bounds=bounds,
    )
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=object(),
    ), patch_package(
        "src.recorder.window_snapshot._send_wm_nchittest",
        side_effect=lambda _send, _hwnd, x, _y: {
            720: HTMINBUTTON,
            780: HTMAXBUTTON,
            860: HTCLOSE,
        }.get(x),
    ):
        assert caption_button_role_at_point((720, 120), win) == "最小化視窗"
        assert caption_button_role_at_point((780, 120), win) == "最大化視窗"
        assert caption_button_role_at_point((860, 120), win) == "關閉視窗"

    maximized = _win(
        1,
        "Notepad",
        left=100,
        top=100,
        width=800,
        height=600,
        is_maximized=True,
        caption_button_bounds=bounds,
    )
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=object(),
    ), patch_package(
        "src.recorder.window_snapshot._send_wm_nchittest",
        return_value=HTMAXBUTTON,
    ):
        assert caption_button_role_at_point((780, 120), maximized) == "縮小視窗"


def test_caption_button_role_at_point_falls_back_to_strip_cell() -> None:
    from src.recorder.window_snapshot import caption_button_role_at_point

    # Three equal cells: [700,766), [766,832), [832,900)
    bounds = (700, 100, 900, 140)
    win = _win(
        1,
        "App",
        left=100,
        top=100,
        width=800,
        height=600,
        caption_button_bounds=bounds,
    )
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=object(),
    ), patch_package(
        "src.recorder.window_snapshot._send_wm_nchittest",
        return_value=1,  # HTCLIENT — force geometric fallback
    ):
        assert caption_button_role_at_point((720, 120), win) == "最小化視窗"
        assert caption_button_role_at_point((790, 120), win) == "最大化視窗"
        assert caption_button_role_at_point((870, 120), win) == "關閉視窗"

    maximized = _win(
        1,
        "App",
        left=100,
        top=100,
        width=800,
        height=600,
        is_maximized=True,
        caption_button_bounds=bounds,
    )
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=None,
    ):
        assert caption_button_role_at_point((790, 120), maximized) == "縮小視窗"


def test_caption_button_role_at_point_rejects_htclient_outside_tight_strip() -> None:
    """Slack-admitted client clicks must not become minimize via strip-cell clamp.

    Mirrors short login dialog: strip right half, click left-of-strip / below
    bottom still inside 12px slack (account textbox under title bar).
    """
    from src.recorder.window_snapshot import (
        _CAPTION_HIT_SLACK_PX,
        caption_button_role_at_point,
        click_hits_caption_buttons,
    )

    # Window 登入系統-like: (827,363) 264x153; strip right 132px, height ~31
    bounds = (959, 363, 1091, 394)
    win = _win(
        2098882,
        "登入系統",
        left=827,
        top=363,
        width=264,
        height=153,
        caption_button_bounds=bounds,
    )
    # Left of strip, at strip bottom + slack → was false-positive 最小化視窗
    click_left_of_strip = (951, 394 + _CAPTION_HIT_SLACK_PX)
    assert click_hits_caption_buttons(click_left_of_strip, win)
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=object(),
    ), patch_package(
        "src.recorder.window_snapshot._send_wm_nchittest",
        return_value=1,  # HTCLIENT
    ):
        assert caption_button_role_at_point(click_left_of_strip, win) is None

    # Below strip bottom, still in vertical slack, x inside minimize cell
    click_below_strip = (970, 394 + _CAPTION_HIT_SLACK_PX)
    assert click_hits_caption_buttons(click_below_strip, win)
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=object(),
    ), patch_package(
        "src.recorder.window_snapshot._send_wm_nchittest",
        return_value=1,
    ):
        assert caption_button_role_at_point(click_below_strip, win) is None


def test_caption_button_role_at_point_rejects_flyout() -> None:
    from src.recorder.window_snapshot import caption_button_role_at_point

    flyout = _win(
        9,
        "快顯主機",
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
        left=100,
        top=100,
        width=200,
        height=200,
        caption_button_bounds=(150, 100, 300, 140),
    )
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=object(),
    ), patch_package(
        "src.recorder.window_snapshot._send_wm_nchittest",
        return_value=20,
    ):
        assert caption_button_role_at_point((200, 120), flyout) is None


def test_diff_snapshots_stores_caption_button_role() -> None:
    from src.recorder.window_snapshot import HTCLOSE

    before = [
        _win(
            1,
            "Notepad",
            left=100,
            top=100,
            width=800,
            height=600,
            caption_button_bounds=(700, 100, 900, 140),
        )
    ]
    after = list(before)
    with patch_package(
        "src.recorder.window_snapshot._nchittest_sender",
        return_value=object(),
    ), patch_package(
        "src.recorder.window_snapshot._send_wm_nchittest",
        return_value=HTCLOSE,
    ):
        result = diff_snapshots_with_debug(before, after, click_xy=(860, 120))
    assert result.debug.get("caption_button_role") == "關閉視窗"
    assert result.debug.get("target_hwnd") == 1


def test_settle_delay_is_longer_for_title_bar_clicks() -> None:
    from src.recorder.window_snapshot import (
        WINDOW_SETTLE_DELAY_S,
        WINDOW_SETTLE_TITLE_BAR_DELAY_S,
    )

    assert WINDOW_SETTLE_DELAY_S == 0.25
    assert WINDOW_SETTLE_TITLE_BAR_DELAY_S == 0.45
    assert settle_delay_for_click((100, 40)) > settle_delay_for_click((100, 200))
    win = _win(1, "App", left=0, top=400, width=800, height=400)
    # Relative to window top (y=410), not absolute screen y<=80
    assert settle_delay_for_click((100, 410), [win]) > settle_delay_for_click((100, 600), [win])


def test_resolve_ocr_roi_local_keeps_rect_when_maximized() -> None:
    from src.recorder.window_snapshot import resolve_ocr_roi_local

    payload = {
        "hwnd": 1,
        "title": "App",
        "rect": [10, 10, 200, 150],
        "is_maximized": True,
    }
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        assert resolve_ocr_roi_local(payload, image_w=1000, image_h=800) == (
            10,
            10,
            200,
            150,
        )


def test_resolve_ocr_roi_local_keeps_rect_when_coverage_high() -> None:
    from src.recorder.window_snapshot import resolve_ocr_roi_local

    payload = {
        "hwnd": 1,
        "title": "App",
        "rect": [0, 0, 950, 750],
        "is_maximized": False,
    }
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        assert resolve_ocr_roi_local(payload, image_w=1000, image_h=800) == (
            0,
            0,
            950,
            750,
        )


def test_resolve_ocr_roi_local_clips_maximized_window_to_image() -> None:
    from src.recorder.window_snapshot import resolve_ocr_roi_local

    payload = {
        "hwnd": 1,
        "title": "常用 - 檔案總管",
        "rect": [-8, -8, 1936, 1048],
        "is_maximized": True,
    }
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        assert resolve_ocr_roi_local(payload, image_w=1920, image_h=1080) == (
            0,
            0,
            1920,
            1040,
        )


def test_resolve_ocr_roi_local_returns_clipped_rect_for_small_window() -> None:
    from src.recorder.window_snapshot import resolve_ocr_roi_local

    payload = {
        "hwnd": 1,
        "title": "Taskbar",
        "rect": [0, 700, 1000, 80],
        "is_maximized": False,
        "is_taskbar": True,
    }
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        roi = resolve_ocr_roi_local(payload, image_w=1000, image_h=800)
    assert roi == (0, 700, 1000, 80)


def test_resolve_ocr_roi_local_live_window_uses_monitor_offset() -> None:
    """A maximized window on monitor 2 must cover that screenshot, not an 8px strip."""
    from src.recorder.window_snapshot import ClickWindowInfo, resolve_ocr_roi_local

    payload = {
        "hwnd": 7,
        "title": "Chrome",
        "rect": [-8, -8, 1936, 1048],
        "is_maximized": True,
    }
    live = ClickWindowInfo(
        hwnd=7,
        title="Chrome",
        process_name="chrome.exe",
        left=1912,
        top=-9,
        width=1936,
        height=1048,
        is_maximized=True,
    )
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=live,
    ):
        roi = resolve_ocr_roi_local(
            payload,
            image_w=1920,
            image_h=1080,
            monitor_offset=(1920, -1),
        )
    assert roi == (0, 0, 1920, 1040)


def test_resolve_ocr_roi_local_none_on_other_monitor_offset() -> None:
    from src.recorder.window_snapshot import ClickWindowInfo, resolve_ocr_roi_local

    info = ClickWindowInfo(
        hwnd=1,
        title="App",
        process_name="app.exe",
        left=1920,
        top=0,
        width=400,
        height=300,
        is_maximized=False,
    )
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=info,
    ):
        # Image is monitor 0; window lives on monitor 1 → no intersection.
        assert (
            resolve_ocr_roi_local(
                info.to_dict(),
                image_w=1920,
                image_h=1080,
                monitor_offset=(0, 0),
            )
            is None
        )


def test_resolve_live_ocr_roi_local_requires_live_match() -> None:
    from src.recorder.window_snapshot import (
        ClickWindowInfo,
        resolve_live_ocr_roi_local,
        resolve_recorded_ocr_roi_local,
    )

    payload = {
        "hwnd": 1,
        "title": "App",
        "rect": [10, 20, 200, 150],
        "is_maximized": False,
    }
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        assert (
            resolve_live_ocr_roi_local(payload, image_w=1000, image_h=800) is None
        )
        assert resolve_recorded_ocr_roi_local(payload, image_w=1000, image_h=800) == (
            10,
            20,
            200,
            150,
        )

    live = ClickWindowInfo(
        hwnd=1,
        title="App",
        process_name="app.exe",
        left=100,
        top=50,
        width=300,
        height=200,
        is_maximized=False,
    )
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=live,
    ):
        assert resolve_live_ocr_roi_local(payload, image_w=1000, image_h=800) == (
            100,
            50,
            300,
            200,
        )


def test_click_window_to_local_payload_subtracts_monitor_offset() -> None:
    from src.recorder.window_snapshot import ClickWindowInfo

    info = ClickWindowInfo(
        hwnd=7,
        title="Flyout",
        process_name="explorer.exe",
        left=100,
        top=200,
        width=300,
        height=400,
        is_maximized=False,
        is_flyout=True,
        class_name="Windows.UI.Core.CoreWindow",
    )
    payload = info.to_local_payload((50, 80))
    assert payload["rect"] == [50, 120, 300, 400]
    assert payload["is_flyout"] is True


def test_ensure_recorded_click_window_maximized_noop_when_not_recorded_maximized() -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="Excel",
        process_name="EXCEL.EXE",
        left=10,
        top=10,
        width=800,
        height=600,
        is_maximized=False,
    )
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window"
    ) as match:
        assert ensure_recorded_click_window_maximized(recorded) is None
        match.assert_not_called()


def test_ensure_recorded_click_window_maximized_skips_taskbar() -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="",
        process_name="explorer.exe",
        left=0,
        top=1040,
        width=1920,
        height=40,
        is_maximized=True,
        is_taskbar=True,
    )
    assert ensure_recorded_click_window_maximized(recorded) == {
        "status": "skipped_taskbar",
        "hwnd": 7,
    }


def test_ensure_recorded_click_window_maximized_skips_flyout() -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="Clock flyout",
        process_name="ShellExperienceHost.exe",
        left=100,
        top=100,
        width=300,
        height=400,
        is_maximized=True,
        is_flyout=True,
    )
    assert ensure_recorded_click_window_maximized(recorded) == {
        "status": "skipped_flyout",
        "hwnd": 7,
    }


def test_ensure_recorded_click_window_maximized_skips_no_match() -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="Excel",
        process_name="EXCEL.EXE",
        left=-8,
        top=-8,
        width=1936,
        height=1056,
        is_maximized=True,
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=None,
    ):
        assert ensure_recorded_click_window_maximized(recorded) == {
            "status": "skipped_no_match"
        }


def test_ensure_recorded_click_window_maximized_skips_weak_identity() -> None:
    """Stale hwnd with no title/class must not maximize a nearest-area guess."""
    recorded = ClickWindowInfo(
        hwnd=7,
        title="",
        process_name=None,
        left=-8,
        top=-8,
        width=1920,
        height=1080,
        is_maximized=True,
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
    ) as match:
        assert ensure_recorded_click_window_maximized(recorded) == {
            "status": "skipped_no_match"
        }
        match.assert_not_called()


def test_ensure_recorded_click_window_maximized_already_zoomed() -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="Excel",
        process_name="EXCEL.EXE",
        left=-8,
        top=-8,
        width=1936,
        height=1056,
        is_maximized=True,
    )
    live = ClickWindowInfo(
        hwnd=42,
        title="Excel",
        process_name="EXCEL.EXE",
        left=-8,
        top=-8,
        width=1936,
        height=1056,
        is_maximized=True,
    )
    with patch_package(
        "src.recorder.window_snapshot.find_matching_click_window",
        return_value=live,
    ), patch_package(
        "src.recorder.window_snapshot._is_zoomed",
        return_value=True,
    ), patch_package(
        "src.recorder.window_snapshot._show_window",
    ) as show:
        assert ensure_recorded_click_window_maximized(recorded) == {
            "status": "already_maximized",
            "hwnd": 42,
        }
        show.assert_not_called()


def test_ensure_recorded_click_window_maximized_restores_then_maximizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="Excel",
        process_name="EXCEL.EXE",
        left=-8,
        top=-8,
        width=1936,
        height=1056,
        is_maximized=True,
    )
    live = ClickWindowInfo(
        hwnd=42,
        title="Excel",
        process_name="EXCEL.EXE",
        left=100,
        top=100,
        width=800,
        height=600,
        is_maximized=False,
    )
    calls: list[tuple[int, int]] = []

    def fake_show(hwnd: int, cmd: int) -> bool:
        calls.append((hwnd, cmd))
        return True

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda _cw: live,
    )
    patch_package_global(monkeypatch, "src.recorder.window_snapshot._is_zoomed", lambda _h: False)
    patch_package_global(monkeypatch, "src.recorder.window_snapshot._is_iconic", lambda _h: True)
    patch_package_global(monkeypatch, "src.recorder.window_snapshot._show_window", fake_show)
    monkeypatch.setattr("time.sleep", lambda _s: None)

    from src.recorder.window_snapshot import _SW_MAXIMIZE, _SW_RESTORE

    assert ensure_recorded_click_window_maximized(recorded) == {
        "status": "maximized",
        "hwnd": 42,
    }
    assert calls == [(42, _SW_RESTORE), (42, _SW_MAXIMIZE)]


def test_ensure_recorded_click_window_maximized_from_dict_restored_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = ClickWindowInfo(
        hwnd=99,
        title="Word",
        process_name="WINWORD.EXE",
        left=50,
        top=50,
        width=900,
        height=700,
        is_maximized=False,
    )
    calls: list[tuple[int, int]] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda _cw: live,
    )
    patch_package_global(monkeypatch, "src.recorder.window_snapshot._is_zoomed", lambda _h: False)
    patch_package_global(monkeypatch, "src.recorder.window_snapshot._is_iconic", lambda _h: False)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._show_window",
        lambda hwnd, cmd: calls.append((hwnd, cmd)) or True,
    )
    monkeypatch.setattr("time.sleep", lambda _s: None)

    from src.recorder.window_snapshot import _SW_MAXIMIZE

    result = ensure_recorded_click_window_maximized(
        {
            "hwnd": 7,
            "title": "Word",
            "process_name": "WINWORD.EXE",
            "rect": [-8, -8, 1936, 1056],
            "is_maximized": True,
        }
    )
    assert result == {"status": "maximized", "hwnd": 99}
    assert calls == [(99, _SW_MAXIMIZE)]


def test_find_matching_click_window_foreground_when_enum_misses_search() -> None:
    """SearchHost CoreWindow can be foreground yet absent from EnumWindows."""
    recorded = ClickWindowInfo(
        hwnd=66030,
        title="搜尋",
        process_name="SearchHost.exe",
        left=509,
        top=142,
        width=858,
        height=938,
        is_maximized=False,
        is_flyout=True,
        class_name="Windows.UI.Core.CoreWindow",
    )
    stale = _win(
        66030,
        "搜尋",
        width=0,
        height=0,
        class_name="Windows.UI.Core.CoreWindow",
        process_name="SearchHost.exe",
    )
    foreground = ClickWindowInfo(
        hwnd=66076,
        title="搜尋",
        process_name="SearchHost.exe",
        left=509,
        top=142,
        width=858,
        height=938,
        is_maximized=False,
        is_flyout=True,
        class_name="Windows.UI.Core.CoreWindow",
    )
    other = _win(
        5,
        "Notepad",
        width=800,
        height=600,
        class_name="Notepad",
        process_name="notepad.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=True,
    ), patch_package(
        "src.recorder.window_snapshot._window_info_from_hwnd",
        return_value=stale,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[other],
    ), patch_package(
        "src.recorder.window_snapshot.sample_foreground_click_window",
        return_value=foreground,
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 66076
    assert matched.is_flyout is True
    assert matched.process_name == "SearchHost.exe"


def test_find_matching_click_window_foreground_rejects_wrong_identity() -> None:
    recorded = ClickWindowInfo(
        hwnd=1,
        title="搜尋",
        process_name="SearchHost.exe",
        left=0,
        top=0,
        width=100,
        height=100,
        is_maximized=False,
        is_flyout=True,
        class_name="Windows.UI.Core.CoreWindow",
    )
    foreground = ClickWindowInfo(
        hwnd=99,
        title="Chrome",
        process_name="chrome.exe",
        left=0,
        top=0,
        width=800,
        height=600,
        is_maximized=False,
        class_name="Chrome_WidgetWin_1",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[],
    ), patch_package(
        "src.recorder.window_snapshot.sample_foreground_click_window",
        return_value=foreground,
    ):
        assert find_matching_click_window(recorded) is None


def test_find_matching_click_window_untitled_uses_class_and_process() -> None:
    """Stale ComboLBox hwnd must not fall back to the titled owner by area alone."""
    recorded = ClickWindowInfo(
        hwnd=1,
        title="",
        process_name="WM7Ldr.exe",
        left=290,
        top=94,
        width=268,
        height=314,
        is_maximized=False,
        class_name="ComboLBox",
    )
    main = _win(
        2,
        "神網7",
        width=1900,
        height=900,
        class_name="WindowsForms10.Window.8.app",
        process_name="WM7Ldr.exe",
    )
    popup = _win(
        3,
        "",
        left=290,
        top=94,
        width=268,
        height=314,
        class_name="ComboLBox",
        process_name="WM7Ldr.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[main, popup],
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 3
    assert matched.class_name == "ComboLBox"


def test_is_desktop_shell_click_window() -> None:
    assert is_desktop_shell_click_window(
        {"hwnd": 1, "class_name": "Progman", "rect": [0, 0, 100, 100]}
    )
    assert is_desktop_shell_click_window(
        ClickWindowInfo(
            hwnd=2,
            title="",
            process_name="explorer.exe",
            left=0,
            top=0,
            width=100,
            height=100,
            is_maximized=False,
            class_name="WorkerW",
        )
    )
    assert not is_desktop_shell_click_window(
        {"hwnd": 3, "class_name": "Chrome_WidgetWin_1", "rect": [0, 0, 100, 100]}
    )


def test_find_matching_click_window_desktop_workerw_matches_progman() -> None:
    recorded = ClickWindowInfo(
        hwnd=1,
        title="",
        process_name="explorer.exe",
        left=0,
        top=0,
        width=1918,
        height=920,
        is_maximized=False,
        class_name="WorkerW",
    )
    progman = _win(
        2,
        "Program Manager",
        width=1918,
        height=920,
        class_name="Progman",
        process_name="explorer.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[progman],
    ), patch_package(
        "src.recorder.window_snapshot._click_window_from_window_info",
        side_effect=lambda win: ClickWindowInfo(
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
            is_maximized=win.is_maximized,
            class_name=win.class_name,
        ),
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 2
    assert matched.class_name == "Progman"


def test_find_matching_click_window_desktop_progman_matches_workerw() -> None:
    recorded = ClickWindowInfo(
        hwnd=1,
        title="Program Manager",
        process_name="explorer.exe",
        left=0,
        top=0,
        width=1918,
        height=920,
        is_maximized=False,
        class_name="Progman",
    )
    worker = _win(
        3,
        "",
        width=1918,
        height=920,
        class_name="WorkerW",
        process_name="explorer.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[worker],
    ), patch_package(
        "src.recorder.window_snapshot._click_window_from_window_info",
        side_effect=lambda win: ClickWindowInfo(
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
            is_maximized=win.is_maximized,
            class_name=win.class_name,
        ),
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 3
    assert matched.class_name == "WorkerW"


def test_find_matching_click_window_skips_hidden_or_zero_size_stale_hwnd() -> None:
    recorded = ClickWindowInfo(
        hwnd=99,
        title="Program Manager",
        process_name="explorer.exe",
        left=0,
        top=0,
        width=1918,
        height=920,
        is_maximized=False,
        class_name="Progman",
    )
    hidden = _win(
        99,
        "Program Manager",
        width=0,
        height=0,
        class_name="Progman",
        process_name="explorer.exe",
    )
    live = _win(
        5,
        "",
        width=1918,
        height=920,
        class_name="WorkerW",
        process_name="explorer.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=True,
    ), patch_package(
        "src.recorder.window_snapshot._window_info_from_hwnd",
        return_value=hidden,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[live],
    ), patch_package(
        "src.recorder.window_snapshot._click_window_from_window_info",
        side_effect=lambda win: ClickWindowInfo(
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
            is_maximized=win.is_maximized,
            class_name=win.class_name,
        ),
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 5
    assert matched.class_name == "WorkerW"


def test_find_matching_click_window_fuzzy_title_matches_version_drift() -> None:
    recorded = ClickWindowInfo(
        hwnd=263558,
        title="神網7 (Ver: 2026/12/02 | Cert:2034/04/25)   Joseph(Joseph)",
        process_name="WM7Ldr.exe",
        left=-8,
        top=-8,
        width=1934,
        height=888,
        is_maximized=True,
        class_name="WindowsForms10.Window.8.app.0.141b42a_r6_ad1",
    )
    live = _win(
        5001,
        "神網7 (Ver: 2026/12/09 | Cert:2034/04/25)   Joseph(Joseph)",
        width=1934,
        height=888,
        class_name="WindowsForms10.Window.8.app.0.141b42a_r6_ad1",
        process_name="WM7Ldr.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[live],
    ), patch_package(
        "src.recorder.window_snapshot._click_window_from_window_info",
        side_effect=lambda win: ClickWindowInfo(
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
            is_maximized=win.is_maximized,
            class_name=win.class_name,
        ),
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 5001


def test_find_matching_click_window_exact_title_beats_fuzzy_closer_area() -> None:
    recorded = ClickWindowInfo(
        hwnd=999,
        title="MyApp Dashboard v1.0.0",
        process_name="myapp.exe",
        left=0,
        top=0,
        width=1000,
        height=800,
        is_maximized=False,
        class_name="MainWnd",
    )
    fuzzy_closer = _win(
        10,
        "MyApp Dashboard v1.0.1",
        width=1000,
        height=800,
        class_name="MainWnd",
        process_name="myapp.exe",
    )
    exact_farther = _win(
        20,
        "MyApp Dashboard v1.0.0",
        width=1400,
        height=900,
        class_name="MainWnd",
        process_name="myapp.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[fuzzy_closer, exact_farther],
    ), patch_package(
        "src.recorder.window_snapshot._click_window_from_window_info",
        side_effect=lambda win: ClickWindowInfo(
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
            is_maximized=win.is_maximized,
            class_name=win.class_name,
        ),
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 20


def test_find_matching_click_window_fuzzy_rejects_different_process() -> None:
    recorded = ClickWindowInfo(
        hwnd=999,
        title="MyApp Dashboard v1.0.0",
        process_name="myapp.exe",
        left=0,
        top=0,
        width=1000,
        height=800,
        is_maximized=False,
        class_name="MainWnd",
    )
    other_proc = _win(
        10,
        "MyApp Dashboard v1.0.1",
        width=1000,
        height=800,
        class_name="MainWnd",
        process_name="other.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[other_proc],
    ):
        assert find_matching_click_window(recorded) is None


def test_find_matching_click_window_fuzzy_rejects_short_or_low_similarity() -> None:
    short_recorded = ClickWindowInfo(
        hwnd=999,
        title="設定1",
        process_name="myapp.exe",
        left=0,
        top=0,
        width=400,
        height=300,
        is_maximized=False,
    )
    short_live = _win(10, "設定2", width=400, height=300, process_name="myapp.exe")

    long_recorded = ClickWindowInfo(
        hwnd=999,
        title="MyApp Main Console",
        process_name="myapp.exe",
        left=0,
        top=0,
        width=1000,
        height=800,
        is_maximized=False,
    )
    unrelated_live = _win(
        20,
        "About Settings Dialog",
        width=1000,
        height=800,
        process_name="myapp.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[short_live],
    ):
        assert find_matching_click_window(short_recorded) is None

    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[unrelated_live],
    ):
        assert find_matching_click_window(long_recorded) is None


def test_find_matching_click_window_fuzzy_prefers_class_then_ratio_then_area() -> None:
    recorded = ClickWindowInfo(
        hwnd=999,
        title="MyApp Dashboard v1.0.0",
        process_name="myapp.exe",
        left=0,
        top=0,
        width=1000,
        height=800,
        is_maximized=False,
        class_name="MainWnd",
    )
    wrong_class_higher_ratio = _win(
        10,
        "MyApp Dashboard v1.0.1",
        width=1000,
        height=800,
        class_name="DialogWnd",
        process_name="myapp.exe",
    )
    right_class_lower_ratio = _win(
        20,
        "MyApp Dashboard v1.0.22",
        width=1200,
        height=800,
        class_name="MainWnd",
        process_name="myapp.exe",
    )
    right_class_higher_ratio = _win(
        30,
        "MyApp Dashboard v1.0.2",
        width=1200,
        height=800,
        class_name="MainWnd",
        process_name="myapp.exe",
    )
    with patch_package(
        "src.recorder.window_snapshot._hwnd_still_valid",
        return_value=False,
    ), patch_package(
        "src.recorder.window_snapshot.snapshot_top_level_windows",
        return_value=[
            wrong_class_higher_ratio,
            right_class_lower_ratio,
            right_class_higher_ratio,
        ],
    ), patch_package(
        "src.recorder.window_snapshot._click_window_from_window_info",
        side_effect=lambda win: ClickWindowInfo(
            hwnd=win.hwnd,
            title=win.title,
            process_name=win.process_name,
            left=win.left,
            top=win.top,
            width=win.width,
            height=win.height,
            is_maximized=win.is_maximized,
            class_name=win.class_name,
        ),
    ):
        matched = find_matching_click_window(recorded)
    assert matched is not None
    assert matched.hwnd == 30


def test_sample_foreground_click_window_resolves_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win = WindowInfo(
        hwnd=55,
        title="Foreground",
        pid=1234,
        left=0,
        top=0,
        width=200,
        height=100,
        is_minimized=False,
        is_maximized=False,
        class_name="AppWindow",
        process_name=None,
    )
    monkeypatch.setattr(
        "os.name",
        "nt",
    )
    monkeypatch.setattr(
        "ctypes.windll.user32.GetForegroundWindow",
        lambda: 55,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._window_info_from_hwnd",
        lambda hwnd: win if int(hwnd) == 55 else None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._process_name_for_pid",
        lambda pid: "app.exe" if int(pid) == 1234 else None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._window_class_name",
        lambda _hwnd: "AppWindow",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._is_taskbar_class",
        lambda _c: False,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._is_flyout_window",
        lambda **_k: False,
    )

    sampled = sample_foreground_click_window()
    assert sampled is not None
    assert sampled.hwnd == 55
    assert sampled.title == "Foreground"
    assert sampled.process_name == "app.exe"


def test_ensure_recorded_click_window_on_screen_restores_minimized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="Excel",
        process_name="EXCEL.EXE",
        left=10,
        top=10,
        width=800,
        height=600,
        is_maximized=False,
    )
    live = ClickWindowInfo(
        hwnd=42,
        title="Excel",
        process_name="EXCEL.EXE",
        left=-32000,
        top=-32000,
        width=160,
        height=28,
        is_maximized=False,
    )
    calls: list[tuple[int, int]] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda _cw: live,
    )
    patch_package_global(monkeypatch, "src.recorder.window_snapshot._is_iconic", lambda _h: True)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._show_window",
        lambda hwnd, cmd: calls.append((hwnd, cmd)) or True,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._bring_hwnd_foreground_best_effort",
        lambda _h: False,
    )
    monkeypatch.setattr("time.sleep", lambda _s: None)

    from src.recorder.window_snapshot import _SW_RESTORE

    assert ensure_recorded_click_window_on_screen(recorded) == {
        "status": "restored",
        "hwnd": 42,
    }
    assert calls == [(42, _SW_RESTORE)]


def test_ensure_recorded_click_window_on_screen_skips_desktop_taskbar_flyout() -> None:
    desktop = ClickWindowInfo(
        hwnd=1,
        title="Program Manager",
        process_name="explorer.exe",
        left=0,
        top=0,
        width=1918,
        height=920,
        is_maximized=False,
        class_name="Progman",
    )
    assert ensure_recorded_click_window_on_screen(desktop) == {
        "status": "skipped_desktop",
        "hwnd": 1,
    }
    taskbar = ClickWindowInfo(
        hwnd=2,
        title="",
        process_name="explorer.exe",
        left=0,
        top=1040,
        width=1920,
        height=40,
        is_maximized=False,
        is_taskbar=True,
        class_name="Shell_TrayWnd",
    )
    assert ensure_recorded_click_window_on_screen(taskbar) == {
        "status": "skipped_taskbar",
        "hwnd": 2,
    }
    flyout = ClickWindowInfo(
        hwnd=3,
        title="快顯主機",
        process_name="explorer.exe",
        left=100,
        top=100,
        width=200,
        height=200,
        is_maximized=False,
        is_flyout=True,
    )
    assert ensure_recorded_click_window_on_screen(flyout) == {
        "status": "skipped_flyout",
        "hwnd": 3,
    }
    combo = ClickWindowInfo(
        hwnd=4,
        title="",
        process_name="WM7Ldr.exe",
        left=290,
        top=94,
        width=268,
        height=302,
        is_maximized=False,
        class_name="ComboLBox",
    )
    assert ensure_recorded_click_window_on_screen(combo) == {
        "status": "skipped_combolbox",
        "hwnd": 4,
    }


def test_ensure_recorded_click_window_on_screen_skips_combolbox_without_foreground(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recorded ComboLBox must not SetForegroundWindow (dismisses the dropdown)."""
    recorded = ClickWindowInfo(
        hwnd=67566,
        title="",
        process_name="WM7Ldr.exe",
        left=290,
        top=94,
        width=268,
        height=302,
        is_maximized=False,
        class_name="ComboLBox",
    )
    foreground_calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._bring_hwnd_foreground_best_effort",
        lambda hwnd: foreground_calls.append(int(hwnd)) or True,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda _cw: (_ for _ in ()).throw(AssertionError("must not match")),
    )
    assert ensure_recorded_click_window_on_screen(recorded) == {
        "status": "skipped_combolbox",
        "hwnd": 67566,
    }
    assert foreground_calls == []


def test_ensure_recorded_click_window_on_screen_skips_live_combolbox_without_foreground(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live ComboLBox match (blank recorded class) must not be foregrounded."""
    recorded = ClickWindowInfo(
        hwnd=7,
        title="神網7",
        process_name="WM7Ldr.exe",
        left=290,
        top=94,
        width=268,
        height=302,
        is_maximized=False,
        class_name="",
    )
    live = ClickWindowInfo(
        hwnd=99,
        title="",
        process_name="WM7Ldr.exe",
        left=290,
        top=94,
        width=268,
        height=302,
        is_maximized=False,
        class_name="ComboLBox",
    )
    foreground_calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda _cw: live,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._bring_hwnd_foreground_best_effort",
        lambda hwnd: foreground_calls.append(int(hwnd)) or True,
    )
    assert ensure_recorded_click_window_on_screen(recorded) == {
        "status": "skipped_combolbox",
        "hwnd": 99,
    }
    assert foreground_calls == []


def test_ensure_recorded_click_window_on_screen_already_on_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = ClickWindowInfo(
        hwnd=7,
        title="Word",
        process_name="WINWORD.EXE",
        left=50,
        top=50,
        width=900,
        height=700,
        is_maximized=False,
    )
    live = ClickWindowInfo(
        hwnd=99,
        title="Word",
        process_name="WINWORD.EXE",
        left=50,
        top=50,
        width=900,
        height=700,
        is_maximized=False,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda _cw: live,
    )
    patch_package_global(monkeypatch, "src.recorder.window_snapshot._is_iconic", lambda _h: False)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._bring_hwnd_foreground_best_effort",
        lambda _h: False,
    )
    with patch_package("src.recorder.window_snapshot._show_window") as show:
        assert ensure_recorded_click_window_on_screen(recorded) == {
            "status": "already_on_screen",
            "hwnd": 99,
        }
        show.assert_not_called()


def test_nchittest_lparam_packs_signed_screen_coordinates() -> None:
    import os

    from src.recorder.window_snapshot import (
        _nchittest_coord_fits,
        _nchittest_lparam,
        sample_caption_nchittest,
    )

    assert _nchittest_lparam(3815, 13) == ((13 & 0xFFFF) << 16) | (3815 & 0xFFFF)
    assert _nchittest_lparam(-8, -8) == ((-8 & 0xFFFF) << 16) | (-8 & 0xFFFF)
    assert _nchittest_coord_fits(3815, 13)
    assert not _nchittest_coord_fits(40000, 0)
    if os.name != "nt":
        assert sample_caption_nchittest(1, (0, 0, 40, 20)) is None


def test_sample_caption_nchittest_stops_when_window_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    if os.name != "nt":
        pytest.skip("WM_NCHITTEST sampling is Windows-only")

    from src.recorder.window_snapshot import sample_caption_nchittest

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._nchittest_sender",
        lambda: object(),
    )
    calls = {"n": 0}

    def _send(_send, _hwnd: int, x: int, y: int) -> int | None:
        calls["n"] += 1
        if calls["n"] > 2:
            return None
        return 20

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot._send_wm_nchittest",
        _send,
    )
    samples = sample_caption_nchittest(1, (0, 0, 80, 30), step=10, slack=0)
    assert samples is not None
    assert [(x, y, code) for x, y, code in samples] == [(0, 15, 20), (10, 15, 20)]


def test_window_verify_keeps_flyout_disappear() -> None:
    before = [
        _win(
            9,
            "快顯主機",
            class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
            process_name="explorer.exe",
            left=446,
            top=139,
            width=213,
            height=217,
        )
    ]
    predicate = build_window_verify_predicate(before, [])
    assert predicate == {
        "disappeared": [
            {
                "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
                "title": "快顯主機",
                "process_name": "explorer.exe",
            }
        ]
    }
    ok, reason = window_verify_satisfied(predicate, {}, live_windows_after=before)
    assert ok is False
    assert "快顯主機" in reason
    ok, _reason = window_verify_satisfied(predicate, {}, live_windows_after=[])
    assert ok is True


def test_window_verify_disappeared_passes_when_flyout_was_never_open() -> None:
    recorded = {
        "disappeared": [
            {
                "class_name": "Microsoft.UI.Content.PopupWindowSiteBridge",
                "title": "快顯主機",
                "process_name": "explorer.exe",
            }
        ]
    }
    ok, _reason = window_verify_satisfied(recorded, {}, live_windows_after=[])
    assert ok is True


def test_window_verify_disappeared_ignores_other_titles_of_same_app() -> None:
    """Closing one Chrome window leaves sibling Chrome windows open."""
    recorded = {
        "disappeared": [
            {
                "class_name": "Chrome_WidgetWin_1",
                "title": "新分頁 - Google Chrome",
                "process_name": "chrome.exe",
            }
        ]
    }
    siblings = [
        _win(1, "子母畫面", class_name="Chrome_WidgetWin_1", process_name="chrome.exe"),
        _win(
            2,
            "Stock Stalker TW - Google Chrome",
            class_name="Chrome_WidgetWin_1",
            process_name="chrome.exe",
        ),
    ]
    ok, _reason = window_verify_satisfied(recorded, {}, live_windows_after=siblings)
    assert ok is True
    still_open = [
        *siblings,
        _win(
            3,
            "新分頁 - Google Chrome",
            class_name="Chrome_WidgetWin_1",
            process_name="chrome.exe",
        ),
    ]
    ok, reason = window_verify_satisfied(recorded, {}, live_windows_after=still_open)
    assert ok is False
    assert "新分頁" in reason
    wrong_close = {
        "disappeared": [
            {
                "class_name": "Chrome_WidgetWin_1",
                "title": "子母畫面",
                "process_name": "chrome.exe",
            }
        ]
    }
    ok, reason = window_verify_satisfied(recorded, wrong_close)
    assert ok is False
    assert "新分頁" in reason
    ok, _reason = window_verify_satisfied(recorded, recorded)
    assert ok is True


def test_window_verify_blank_disappeared_title_matches_any_same_app_window() -> None:
    recorded = {
        "disappeared": [
            {
                "class_name": "Chrome_WidgetWin_1",
                "title": "",
                "process_name": "chrome.exe",
            }
        ]
    }
    sibling = _win(1, "子母畫面", class_name="Chrome_WidgetWin_1", process_name="chrome.exe")
    ok, _reason = window_verify_satisfied(recorded, {}, live_windows_after=[sibling])
    assert ok is False
    ok, _reason = window_verify_satisfied(recorded, {}, live_windows_after=[])
    assert ok is True


def test_window_verify_appeared_checks_live_after_not_the_delta() -> None:
    recorded = {
        "appeared": [
            {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
                "process_name": "explorer.exe",
            }
        ]
    }
    explorer = _win(
        3,
        "常用 - 檔案總管",
        class_name="CabinetWClass",
        process_name="explorer.exe",
    )
    ok, reason = window_verify_satisfied(recorded, {}, live_windows_after=[])
    assert ok is False
    assert "檔案總管" in reason
    ok, _reason = window_verify_satisfied(
        recorded,
        {},
        live_windows_after=[explorer],
    )
    assert ok is True


def test_window_verify_appeared_requires_recorded_title_among_same_app() -> None:
    """A same-class/process sibling (loader) must not satisfy a titled login appear."""
    recorded = {
        "appeared": [
            {
                "class_name": "WindowsForms10.Window.8.app.0.297b065_r6_ad1",
                "title": "登入系統",
                "process_name": "WM7Ldr.exe",
            }
        ]
    }
    loader = _win(
        1,
        "WinMaster7Ldr",
        class_name="WindowsForms10.Window.8.app.0.297b065_r6_ad1",
        process_name="WM7Ldr.exe",
    )
    login = _win(
        2,
        "登入系統",
        class_name="WindowsForms10.Window.8.app.0.297b065_r6_ad1",
        process_name="WM7Ldr.exe",
    )
    ok, reason = window_verify_satisfied(recorded, {}, live_windows_after=[loader])
    assert ok is False
    assert "登入系統" in reason
    ok, _reason = window_verify_satisfied(
        recorded,
        {},
        live_windows_after=[loader, login],
    )
    assert ok is True
    # Delta path must use the same title rule.
    ok, reason = window_verify_satisfied(
        recorded,
        {
            "appeared": [
                {
                    "class_name": "WindowsForms10.Window.8.app.0.297b065_r6_ad1",
                    "title": "WinMaster7Ldr",
                    "process_name": "WM7Ldr.exe",
                }
            ]
        },
    )
    assert ok is False
    assert "登入系統" in reason
    ok, _reason = window_verify_satisfied(
        recorded,
        {
            "appeared": [
                {
                    "class_name": "WindowsForms10.Window.8.app.0.297b065_r6_ad1",
                    "title": "登入系統",
                    "process_name": "WM7Ldr.exe",
                }
            ]
        },
    )
    assert ok is True


def test_window_verify_blank_appeared_title_matches_any_same_app_window() -> None:
    recorded = {
        "appeared": [
            {
                "class_name": "WindowsForms10.Window.8.app.0.297b065_r6_ad1",
                "title": "",
                "process_name": "WM7Ldr.exe",
            }
        ]
    }
    loader = _win(
        1,
        "WinMaster7Ldr",
        class_name="WindowsForms10.Window.8.app.0.297b065_r6_ad1",
        process_name="WM7Ldr.exe",
    )
    ok, _reason = window_verify_satisfied(recorded, {}, live_windows_after=[loader])
    assert ok is True
    ok, reason = window_verify_satisfied(recorded, {}, live_windows_after=[])
    assert ok is False
    assert "appeared" in reason


def test_window_verify_state_checks_live_after_flags_not_the_delta() -> None:
    recorded = {
        "state": [
            {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
                "change": "maximized",
            }
        ]
    }
    snapped = _win(
        3,
        "常用 - 檔案總管",
        class_name="CabinetWClass",
        is_maximized=False,
        left=0,
        top=0,
        width=960,
        height=1040,
    )
    maximized = _win(
        3,
        "常用 - 檔案總管",
        class_name="CabinetWClass",
        is_maximized=True,
        left=-8,
        top=-8,
        width=1936,
        height=1048,
    )
    # Already maximized before the step: no live delta, but after flags hold.
    ok, _reason = window_verify_satisfied(
        recorded,
        {"state": []},
        live_windows_after=[maximized],
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        recorded,
        {"state": []},
        live_windows_after=[snapped],
    )
    assert ok is False
    assert "常用 - 檔案總管" in reason
    # Without live_windows_after, still require the before→after delta.
    ok, reason = window_verify_satisfied(recorded, {"state": []})
    assert ok is False
    assert "常用 - 檔案總管" in reason
    ok, _reason = window_verify_satisfied(
        recorded,
        {
            "state": [
                {
                    "class_name": "CabinetWClass",
                    "title": "常用 - 檔案總管",
                    "change": "maximized",
                }
            ]
        },
    )
    assert ok is True


def test_window_verify_state_restored_and_minimized_use_after_flags() -> None:
    restored_recorded = {
        "state": [
            {
                "class_name": "Chrome_WidgetWin_1",
                "title": "Google Chrome",
                "change": "restored",
            }
        ]
    }
    minimized_recorded = {
        "state": [
            {
                "class_name": "Chrome_WidgetWin_1",
                "title": "Google Chrome",
                "change": "minimized",
            }
        ]
    }
    open_win = _win(
        4,
        "Google Chrome",
        class_name="Chrome_WidgetWin_1",
        is_minimized=False,
    )
    min_win = _win(
        4,
        "Google Chrome",
        class_name="Chrome_WidgetWin_1",
        is_minimized=True,
        left=-32000,
        top=-32000,
        width=160,
        height=28,
    )
    ok, _reason = window_verify_satisfied(
        restored_recorded,
        {},
        live_windows_after=[open_win],
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        restored_recorded,
        {},
        live_windows_after=[min_win],
    )
    assert ok is False
    assert "Google Chrome" in reason
    ok, _reason = window_verify_satisfied(
        minimized_recorded,
        {},
        live_windows_after=[min_win],
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        minimized_recorded,
        {},
        live_windows_after=[open_win],
    )
    assert ok is False
    assert "Google Chrome" in reason


def test_window_verify_ignores_title_when_class_and_process_match() -> None:
    recorded_appeared = {
        "appeared": [
            {
                "class_name": "CabinetWClass",
                "title": "",
                "process_name": "explorer.exe",
            }
        ]
    }
    renamed = _win(
        3,
        "下載 - 檔案總管",
        class_name="CabinetWClass",
        process_name="explorer.exe",
    )
    ok, _reason = window_verify_satisfied(
        recorded_appeared,
        {},
        live_windows_after=[renamed],
    )
    assert ok is True
    titled_appeared = {
        "appeared": [
            {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
                "process_name": "explorer.exe",
            }
        ]
    }
    ok, _reason = window_verify_satisfied(
        titled_appeared,
        {},
        live_windows_after=[renamed],
    )
    assert ok is False
    other_process = _win(
        4,
        "常用 - 檔案總管",
        class_name="CabinetWClass",
        process_name="chrome.exe",
    )
    ok, reason = window_verify_satisfied(
        titled_appeared,
        {},
        live_windows_after=[other_process],
    )
    assert ok is False
    assert "檔案總管" in reason

    recorded_state = {
        "state": [
            {
                "class_name": "CabinetWClass",
                "title": "常用 - 檔案總管",
                "process_name": "explorer.exe",
                "change": "maximized",
            }
        ]
    }
    maximized = _win(
        3,
        "下載 - 檔案總管",
        class_name="CabinetWClass",
        process_name="explorer.exe",
        is_maximized=True,
    )
    ok, _reason = window_verify_satisfied(
        recorded_state,
        {},
        live_windows_after=[maximized],
    )
    assert ok is True

    recorded_foreground = {
        "foreground": {
            "class_name": "Chrome_WidgetWin_1",
            "title": "新分頁 - Google Chrome",
            "process_name": "chrome.exe",
        }
    }
    ok, _reason = window_verify_satisfied(
        recorded_foreground,
        {},
        live_after={
            "foreground": {
                "class_name": "Chrome_WidgetWin_1",
                "title": "YouTube - Google Chrome",
                "process_name": "chrome.exe",
            }
        },
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        recorded_foreground,
        {},
        live_after={
            "foreground": {
                "class_name": "Chrome_WidgetWin_1",
                "title": "新分頁 - Google Chrome",
                "process_name": "msedge.exe",
            }
        },
    )
    assert ok is False
    assert "foreground" in reason

    recorded_click = {
        "click_window": {
            "class_name": "CabinetWClass",
            "title": "常用 - 檔案總管",
            "process_name": "explorer.exe",
        }
    }
    ok, _reason = window_verify_satisfied(
        recorded_click,
        {},
        live_after={
            "point_window": {
                "class_name": "CabinetWClass",
                "title": "下載 - 檔案總管",
                "process_name": "explorer.exe",
            }
        },
    )
    assert ok is True


def test_limit_appeared_to_windows_that_become_foreground() -> None:
    from src.recorder.window_snapshot import limit_appeared_to_later_foreground

    predicate = {
        "appeared": [
            {
                "class_name": "Chrome_WidgetWin_1",
                "title": "Google Chrome",
                "process_name": "chrome.exe",
            },
            {
                "class_name": "Windows.UI.Core.CoreWindow",
                "title": "搜尋",
                "process_name": "SearchHost.exe",
            },
        ],
        "disappeared": [
            {"class_name": "Notepad", "title": "Untitled", "process_name": "notepad.exe"}
        ],
    }
    chrome_later = {
        "class_name": "Chrome_WidgetWin_1",
        "title": "新分頁 - Google Chrome",
        "process_name": "chrome.exe",
    }
    limited = limit_appeared_to_later_foreground(predicate, [chrome_later])
    assert limited["appeared"] == [predicate["appeared"][0]]
    assert limited["disappeared"] == predicate["disappeared"]
    assert "appeared" not in limit_appeared_to_later_foreground(predicate, [])


def test_limit_appeared_keeps_one_per_class_process_matching_foreground() -> None:
    from src.recorder.window_snapshot import limit_appeared_to_later_foreground

    net_ui = {
        "class_name": "Net UI Tool Window",
        "title": "",
        "process_name": "WINWORD.EXE",
    }
    chrome = {
        "class_name": "Chrome_WidgetWin_1",
        "title": "Google Chrome",
        "process_name": "chrome.exe",
    }
    predicate = {"appeared": [net_ui, dict(net_ui), chrome]}
    foregrounds = [
        {
            "class_name": "Net UI Tool Window",
            "title": "",
            "process_name": "WINWORD.EXE",
        },
        {
            "class_name": "Chrome_WidgetWin_1",
            "title": "新分頁 - Google Chrome",
            "process_name": "chrome.exe",
        },
    ]
    limited = limit_appeared_to_later_foreground(predicate, foregrounds)
    assert limited["appeared"] == [net_ui, chrome]


def test_disappeared_dropped_when_same_window_is_in_next_before() -> None:
    from src.recorder.window_snapshot import limit_disappeared_absent_from_next_before

    notepad = {
        "class_name": "Notepad",
        "title": "Untitled - Notepad",
        "process_name": "notepad.exe",
    }
    chrome = {
        "class_name": "Chrome_WidgetWin_1",
        "title": "Google Chrome",
        "process_name": "chrome.exe",
    }
    predicate = {
        "disappeared": [notepad, chrome],
        "appeared": [
            {
                "class_name": "Chrome_WidgetWin_1",
                "title": "新分頁 - Google Chrome",
                "process_name": "chrome.exe",
            }
        ],
    }
    next_before = [
        _win(
            9,
            "Untitled - Notepad",
            class_name="Notepad",
            process_name="notepad.exe",
        ).to_dict(),
        _win(
            10,
            "新分頁 - Google Chrome",
            class_name="Chrome_WidgetWin_1",
            process_name="chrome.exe",
        ).to_dict(),
    ]
    limited = limit_disappeared_absent_from_next_before(predicate, next_before)
    assert limited["disappeared"] == [chrome]
    assert limited["appeared"] == predicate["appeared"]

    stayed_gone = limit_disappeared_absent_from_next_before(
        predicate,
        [
            _win(
                10,
                "新分頁 - Google Chrome",
                class_name="Chrome_WidgetWin_1",
                process_name="chrome.exe",
            ).to_dict()
        ],
    )
    assert stayed_gone["disappeared"] == predicate["disappeared"]
    assert limit_disappeared_absent_from_next_before(predicate, None) is predicate
    assert "disappeared" not in limit_disappeared_absent_from_next_before(
        {"disappeared": [notepad]},
        [
            _win(
                9,
                "Untitled - Notepad",
                class_name="Notepad",
                process_name="notepad.exe",
            ).to_dict()
        ],
    )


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


def _explorer_foreground() -> dict[str, str]:
    return {
        "class_name": "CabinetWClass",
        "title": "檔案總管",
        "process_name": "explorer.exe",
    }


def _chrome_foreground() -> dict[str, str]:
    return {
        "class_name": "Chrome_WidgetWin_1",
        "title": "Google Chrome",
        "process_name": "chrome.exe",
    }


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

