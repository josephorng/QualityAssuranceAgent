"""Tests for typing focus/caret screen-point resolution."""

from __future__ import annotations

from src.recorder.focus_point import (
    resolve_typing_focus,
    resolve_typing_screen_xy,
    sample_debug_focus_rect,
    sample_focused_element,
)
from src.recorder.uia_probe import focused_element_focus_rect
from package_patch import patch_package_global


def test_resolve_typing_prefers_rect_center_when_last_click_outside_focus_rect() -> None:
    caret = (100, 200, 120, 220)  # center 110, 210; click far away
    point = resolve_typing_screen_xy(
        last_click_xy=(2416, 240),
        mouse_xy=(1, 1),
        caret_rect_fn=lambda: caret,
        uia_rect_fn=lambda: None,
    )
    assert point == (110, 210)


def test_resolve_typing_accepts_huge_uia_rect_and_returns_center() -> None:
    huge = (0, 0, 1920, 1080)
    focus = resolve_typing_focus(
        last_click_xy=(2416, 240),  # outside the UIA window
        mouse_xy=(1, 1),
        caret_rect_fn=lambda: None,
        uia_rect_fn=lambda: huge,
    )
    assert focus.point == (960, 540)
    assert focus.rect == huge


def test_resolve_typing_prefers_last_click_inside_caret_rect() -> None:
    caret = (100, 200, 300, 400)
    point = resolve_typing_screen_xy(
        last_click_xy=(150, 250),
        mouse_xy=(1, 1),
        caret_rect_fn=lambda: caret,
        uia_rect_fn=lambda: None,
    )
    assert point == (150, 250)


def test_resolve_typing_falls_back_to_uia_when_caret_missing() -> None:
    uia = (0, 0, 100, 50)  # center 50, 25
    point = resolve_typing_screen_xy(
        last_click_xy=None,
        mouse_xy=(9, 9),
        caret_rect_fn=lambda: None,
        uia_rect_fn=lambda: uia,
    )
    assert point == (50, 25)


def test_resolve_typing_prefers_last_click_inside_uia_rect() -> None:
    uia = (0, 0, 200, 100)
    point = resolve_typing_screen_xy(
        last_click_xy=(40, 30),
        mouse_xy=(9, 9),
        caret_rect_fn=lambda: (0, 0, 0, 0),
        uia_rect_fn=lambda: uia,
    )
    assert point == (40, 30)


def test_resolve_typing_last_resort_last_click_then_mouse() -> None:
    assert resolve_typing_screen_xy(
        last_click_xy=(400, 300),
        mouse_xy=(100, 100),
        caret_rect_fn=lambda: None,
        uia_rect_fn=lambda: None,
    ) == (400, 300)
    assert resolve_typing_screen_xy(
        last_click_xy=None,
        mouse_xy=(100, 100),
        caret_rect_fn=lambda: None,
        uia_rect_fn=lambda: None,
    ) == (100, 100)
    assert resolve_typing_screen_xy(
        last_click_xy=None,
        mouse_xy=None,
        caret_rect_fn=lambda: None,
        uia_rect_fn=lambda: None,
    ) is None


def test_resolve_typing_ignores_empty_caret_and_uses_uia() -> None:
    point = resolve_typing_screen_xy(
        last_click_xy=None,
        mouse_xy=(1, 1),
        caret_rect_fn=lambda: (10, 10, 10, 10),
        uia_rect_fn=lambda: (10, 20, 30, 40),
    )
    assert point == (20, 30)


def test_sample_debug_focus_rect_returns_uia_bounds(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.recorder.focus_point.resolve_typing_focus",
        lambda **_kwargs: type(
            "Focus",
            (),
            {"rect": (1, 2, 3, 4), "point": (2, 3)},
        )(),
    )
    assert sample_debug_focus_rect() == (1, 2, 3, 4)


def test_sample_debug_focus_rect_swallows_errors(monkeypatch) -> None:
    def _boom(**_kwargs):
        raise RuntimeError("uia down")

    monkeypatch.setattr("src.recorder.focus_point.resolve_typing_focus", _boom)
    assert sample_debug_focus_rect() is None


def test_sample_focused_element_returns_snapshot(monkeypatch) -> None:
    payload = {
        "name": "文件 (已釘選)",
        "value": "文件 (已釘選)",
        "bbox": [53, 294, 34, 32],
        "control_type": "tree_item",
        "automation_id": "Documents",
    }
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.uia_focused_element_snapshot",
        lambda: payload,
    )
    assert sample_focused_element() == payload


def test_sample_focused_element_swallows_errors(monkeypatch) -> None:
    def _boom():
        raise RuntimeError("uia down")

    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.uia_focused_element_snapshot",
        _boom,
    )
    assert sample_focused_element() is None


def test_focused_element_focus_rect_from_bbox_xywh() -> None:
    assert focused_element_focus_rect(
        {"bbox": [53, 294, 34, 32]}
    ) == (53, 294, 87, 326)
    assert focused_element_focus_rect(None) is None
    assert focused_element_focus_rect({"bbox": [1, 2, 0, 4]}) is None


def test_uia_focused_screen_rect_marshals_impl(monkeypatch) -> None:
    """Default UIA path for resolve_typing_focus goes through uia_call."""
    import src.recorder.focus_point as focus_mod
    from src.recorder.focus_point import (
        _uia_focused_screen_rect,
        _uia_focused_screen_rect_impl,
    )

    monkeypatch.setattr(focus_mod, "os", type("O", (), {"name": "nt"})())
    expected = (10, 20, 110, 60)
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _uia_focused_screen_rect_impl
        assert args == ()
        return expected

    monkeypatch.setattr("src.recorder.uia_thread.uia_call", fake_uia_call)
    assert _uia_focused_screen_rect() == expected
    assert len(calls) == 1

    # Default resolve_typing_focus uses the marshaled wrapper when caret missing.
    focus = resolve_typing_focus(
        last_click_xy=None,
        mouse_xy=(1, 1),
        caret_rect_fn=lambda: None,
    )
    assert focus.rect == expected
    assert focus.point == (60, 40)
    assert len(calls) == 2
