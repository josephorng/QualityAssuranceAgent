"""Shared helpers and fixtures for the recorder_window_snapshot tests."""

from __future__ import annotations


import pytest

from src.recorder.window_snapshot import (
    WindowInfo,
)
from package_patch import patch_package


@pytest.fixture(autouse=True)
def _no_live_window_at_point():
    with patch_package("src.recorder.window_snapshot.window_at_point", return_value=None):
        yield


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
