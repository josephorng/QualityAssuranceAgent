"""Window snapshot tests: snapshot diffs, caption buttons, window changes, and OCR regions."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from src.recorder.window_snapshot import (
    ClickWindowInfo,
    WindowInfo,
    WindowStateChange,
    build_window_verify_predicate,
    click_hits_caption_buttons,
    close_click_is_title_bar,
    diff_snapshots,
    diff_snapshots_with_debug,
    ensure_recorded_click_window_maximized,
    expected_outcome_for_window_change,
    format_window_change_hint,
    instruction_for_window_change,
    is_agent_app_minimize,
    is_agent_app_restore,
    resolve_window_change,
    settle_delay_for_click,
    snapshot_top_level_windows,
    window_at_point as _window_at_point_impl,
)
from package_patch import patch_package_global
from package_patch import patch_package
from recorder_window_snapshot_support import (
    _win,
)
from recorder_window_snapshot_support import _no_live_window_at_point  # noqa: F401, F811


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
