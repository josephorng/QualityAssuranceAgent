"""Window snapshot tests: matching the recorded click window against live windows."""

from __future__ import annotations


import pytest

from src.recorder.window_snapshot import (
    ClickWindowInfo,
    WindowInfo,
    build_window_verify_predicate,
    ensure_recorded_click_window_on_screen,
    find_matching_click_window,
    is_desktop_shell_click_window,
    sample_foreground_click_window,
    window_verify_satisfied,
)
from package_patch import patch_package_global
from package_patch import patch_package
from recorder_window_snapshot_support import (
    _win,
)
from recorder_window_snapshot_support import _no_live_window_at_point  # noqa: F401, F811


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
