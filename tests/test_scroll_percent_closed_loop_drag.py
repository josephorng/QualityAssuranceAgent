"""ScrollPercent instruction rewrite, tol-0 verify, and closed-loop drag."""

from __future__ import annotations

from typing import Any

import pytest
from package_patch import patch_package_global


def test_format_and_scrollbar_drag_scroll_percent_instruction() -> None:
    from src.recorder.verify_signals import (
        SCROLL_SOURCE_RANGE_VALUE,
        SCROLL_SOURCE_SCROLL_PATTERN,
        format_scroll_percent_instruction_token,
        format_scroll_percent_label,
        scrollbar_drag_scroll_percent_instruction,
        scrollbar_drag_scroll_value_instruction,
        scroll_percent_drag_endpoints,
    )

    assert format_scroll_percent_instruction_token(22.0) == "22"
    assert format_scroll_percent_instruction_token(22.2) == "22.2"
    assert scroll_percent_drag_endpoints(
        {"scroll": {"vertical": 77.8}},
        {"scroll": {"vertical": 22.2}},
    ) == (77.8, 22.2)
    assert (
        scrollbar_drag_scroll_percent_instruction(
            {
                "scroll": {"vertical": 77.8, "horizontal": 0.0},
                "scroll_source": SCROLL_SOURCE_SCROLL_PATTERN,
            },
            {
                "scroll": {"vertical": 22.2, "horizontal": 0.0},
                "scroll_source": SCROLL_SOURCE_SCROLL_PATTERN,
            },
        )
        == "從滾動條的77.8%處拖到22.2%處"
    )
    assert (
        scrollbar_drag_scroll_value_instruction(
            {
                "scroll": {"vertical": 470.0},
                "scroll_source": SCROLL_SOURCE_RANGE_VALUE,
            },
            {
                "scroll": {"vertical": 890.0},
                "scroll_source": SCROLL_SOURCE_RANGE_VALUE,
            },
        )
        == "從滾動條的值470處拖到值890處"
    )
    assert (
        scrollbar_drag_scroll_percent_instruction(
            {
                "scroll": {"vertical": 470.0},
                "scroll_source": SCROLL_SOURCE_RANGE_VALUE,
            },
            {
                "scroll": {"vertical": 890.0},
                "scroll_source": SCROLL_SOURCE_RANGE_VALUE,
            },
        )
        == "從滾動條的值470處拖到值890處"
    )
    assert format_scroll_percent_label(
        {"vertical": 470.0}, source=SCROLL_SOURCE_RANGE_VALUE
    ) == "V470"
    assert format_scroll_percent_label({"vertical": 37.2}) == "V37%"


def test_scroll_assertion_tolerance_is_exact() -> None:
    from src.recorder.window_snapshot import window_verify_satisfied

    recorded = {"scroll": {"vertical": 22.2}}
    ok, _ = window_verify_satisfied(
        recorded,
        {},
        live_after={"scroll": {"vertical": 22.2}},
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        recorded,
        {},
        live_after={"scroll": {"vertical": 22.3}},
    )
    assert ok is False
    assert "scroll" in reason


def test_scroll_assertion_accepts_discrete_snap_of_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Set(16.8)→16.0: live 16.0 still satisfies recorded 16.8 (tol stays 0)."""
    from src.recorder import verify_signals
    from src.recorder.window_snapshot import window_verify_satisfied

    patch_package_global(monkeypatch, verify_signals, "last_scroll_pin_xy", lambda: (100, 200))
    patch_package_global(
        monkeypatch,
        verify_signals,
        "set_scroll_percents",
        lambda **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        verify_signals,
        "read_scroll_percents",
        lambda **_kwargs: {"vertical": 16.0},
    )
    recorded = {"scroll": {"vertical": 16.8}}
    ok, _ = window_verify_satisfied(
        recorded,
        {},
        live_after={"scroll": {"vertical": 16.0}},
    )
    assert ok is True


def test_canonicalize_scroll_percents_uses_set_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.recorder import verify_signals

    sets: list[dict] = []
    patch_package_global(
        monkeypatch,
        verify_signals,
        "set_scroll_percents",
        lambda **kwargs: sets.append(kwargs) or True,
    )
    patch_package_global(
        monkeypatch,
        verify_signals,
        "read_scroll_percents",
        lambda **_kwargs: {"vertical": 16.0},
    )
    landed = verify_signals.canonicalize_scroll_percents(
        cursor_xy=(1, 2),
        scroll={"vertical": 16.8},
    )
    assert landed == {"vertical": 16.0}
    assert sets and sets[0]["vertical"] == 16.8


def test_canonicalize_skips_range_value_source() -> None:
    from src.recorder import verify_signals

    landed = verify_signals.canonicalize_scroll_percents(
        cursor_xy=(1, 2),
        scroll={"vertical": 470.0},
        scroll_source=verify_signals.SCROLL_SOURCE_RANGE_VALUE,
    )
    assert landed == {"vertical": 470.0}


def test_collect_scroll_position_prefers_range_value_raw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.recorder import verify_signals

    element = object()
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_range_value_axis_value",
        lambda _el: ("vertical", 470.0),
    )
    patch_package_global(
        monkeypatch,
        verify_signals, "_uia_is_scrollbar_control", lambda _el: True
    )
    patch_package_global(monkeypatch, verify_signals, "_uia_range_value_raw", lambda _el: 470.0)
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_value_pattern_axis_value",
        lambda _el: ("vertical", 42.0),
    )
    patch_package_global(
        monkeypatch,
        verify_signals, "_uia_scroll_pattern_percents", lambda _el: {"vertical": 12.0}
    )
    axes, source = verify_signals._collect_scroll_position(element, None, 1)
    assert source == verify_signals.SCROLL_SOURCE_RANGE_VALUE
    assert axes == {"vertical": 470.0}


def test_collect_scroll_position_uses_value_pattern_when_no_range_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.recorder import verify_signals

    element = object()
    patch_package_global(
        monkeypatch,
        verify_signals, "_uia_range_value_axis_value", lambda _el: None
    )
    patch_package_global(monkeypatch, verify_signals, "_uia_range_value_raw", lambda _el: None)
    patch_package_global(
        monkeypatch,
        verify_signals, "_uia_is_scrollbar_control", lambda _el: True
    )
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_value_pattern_axis_value",
        lambda _el: ("vertical", 42.0),
    )
    patch_package_global(
        monkeypatch,
        verify_signals, "_uia_scroll_pattern_percents", lambda _el: {"vertical": 12.0}
    )
    axes, source = verify_signals._collect_scroll_position(element, None, 1)
    assert source == verify_signals.SCROLL_SOURCE_VALUE_PATTERN
    assert axes == {"vertical": 42.0}


def test_scrollbar_drag_instruction_uses_value_pattern_absolute() -> None:
    from src.recorder.verify_signals import (
        SCROLL_SOURCE_VALUE_PATTERN,
        canonicalize_scroll_percents,
        scrollbar_drag_scroll_percent_instruction,
        scrollbar_drag_scroll_value_instruction,
        scroll_source_uses_absolute_value,
    )

    assert scroll_source_uses_absolute_value(SCROLL_SOURCE_VALUE_PATTERN) is True
    before = {
        "scroll": {"vertical": 42.0},
        "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
    }
    after = {
        "scroll": {"vertical": 21.0},
        "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
    }
    assert (
        scrollbar_drag_scroll_value_instruction(before, after)
        == "從滾動條的值42處拖到值21處"
    )
    assert (
        scrollbar_drag_scroll_percent_instruction(before, after)
        == "從滾動條的值42處拖到值21處"
    )
    assert canonicalize_scroll_percents(
        cursor_xy=(1, 2),
        scroll={"vertical": 21.0},
        scroll_source=SCROLL_SOURCE_VALUE_PATTERN,
    ) == {"vertical": 21.0}


def test_extract_scrollbar_drag_scroll_percents_supports_decimals() -> None:
    from cua_mcp.instruction_offset import (
        extract_scrollbar_drag_scroll_percents,
        extract_scrollbar_drag_scroll_values,
        extract_scroll_value,
        extract_track_percent,
    )

    assert extract_track_percent("滾動條的22.2%處") == 22.2
    assert extract_scrollbar_drag_scroll_percents(
        "從滾動條的77.8%處拖到22.2%處"
    ) == (77.8, 22.2)
    assert extract_scroll_value("滾動條的值470處") == 470.0
    assert extract_scrollbar_drag_scroll_values(
        "從滾動條的值470處拖到值890處"
    ) == (470.0, 890.0)
    assert (
        extract_scrollbar_drag_scroll_percents(
            "從滾動條的值470處拖到值890處"
        )
        is None
    )


def test_drag_scrollbar_to_scroll_percent_stops_on_cross(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import hand_tools

    moves: list[tuple[int, int]] = []
    downs: list[str] = []
    ups: list[str] = []
    reads = iter(
        [
            {"vertical": 70.0},
            {"vertical": 50.0},
            {"vertical": 30.0},
            {"vertical": 20.0},
            {"vertical": 22.2},
        ]
    )
    sets: list[dict[str, Any]] = []

    monkeypatch.setattr(
        hand_tools.pyautogui,
        "moveTo",
        lambda x, y, duration=0: moves.append((int(x), int(y))),
    )
    monkeypatch.setattr(
        hand_tools.pyautogui,
        "mouseDown",
        lambda button="left": downs.append(button),
    )
    monkeypatch.setattr(
        hand_tools.pyautogui,
        "mouseUp",
        lambda button="left": ups.append(button),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.read_scroll_percents",
        lambda cursor_xy=None: next(reads, {"vertical": 22.2}),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.set_scroll_percents",
        lambda **kwargs: sets.append(kwargs) or True,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.remember_scroll_pin",
        lambda xy: None,
    )

    out = hand_tools.drag_scrollbar_to_scroll_percent(
        200,
        300,
        track_bbox=(190, 100, 20, 400),
        start_percent=77.8,
        end_percent=22.2,
        pin_xy=(200, 300),
        duration=0.0,
        max_steps=8,
    )
    assert downs and ups
    assert out["crossed"] is True
    assert out["end_percent"] == 22.2
    assert out["direction_source"] == "live"
    assert out["settle_ok"] is True
    assert sets and sets[0].get("vertical") == 22.2
    # Toward lower ScrollPercent → move toward track top (y decreases).
    assert moves[-1][1] <= 300


def test_drag_scrollbar_direction_follows_live_not_recorded_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recorded 20→80 must drag toward the low end when live is already 90."""
    from cua_mcp import hand_tools

    moves: list[tuple[int, int]] = []
    reads = iter(
        [
            {"vertical": 90.0},
            {"vertical": 85.0},
            {"vertical": 80.0},
        ]
    )

    monkeypatch.setattr(
        hand_tools.pyautogui,
        "moveTo",
        lambda x, y, duration=0: moves.append((int(x), int(y))),
    )
    monkeypatch.setattr(hand_tools.pyautogui, "mouseDown", lambda button="left": None)
    monkeypatch.setattr(hand_tools.pyautogui, "mouseUp", lambda button="left": None)
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.read_scroll_percents",
        lambda cursor_xy=None: next(reads, {"vertical": 80.0}),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.set_scroll_percents",
        lambda **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.remember_scroll_pin",
        lambda _xy: None,
    )

    out = hand_tools.drag_scrollbar_to_scroll_percent(
        200,
        300,
        track_bbox=(190, 100, 20, 400),
        start_percent=20.0,
        end_percent=80.0,
        pin_xy=(200, 300),
        duration=0.0,
        max_steps=4,
    )
    assert out["direction_source"] == "live"
    assert out["start_percent"] == 20.0
    assert moves[-1][1] < 300


def test_drag_scrollbar_direction_falls_back_to_recorded_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import hand_tools

    moves: list[tuple[int, int]] = []
    reads = iter(
        [
            {},
            {"vertical": 70.0},
            {"vertical": 40.0},
            {"vertical": 20.0},
        ]
    )

    monkeypatch.setattr(
        hand_tools.pyautogui,
        "moveTo",
        lambda x, y, duration=0: moves.append((int(x), int(y))),
    )
    monkeypatch.setattr(hand_tools.pyautogui, "mouseDown", lambda button="left": None)
    monkeypatch.setattr(hand_tools.pyautogui, "mouseUp", lambda button="left": None)
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.read_scroll_percents",
        lambda cursor_xy=None: next(reads, {"vertical": 20.0}),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.set_scroll_percents",
        lambda **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.remember_scroll_pin",
        lambda _xy: None,
    )

    out = hand_tools.drag_scrollbar_to_scroll_percent(
        200,
        300,
        track_bbox=(190, 100, 20, 400),
        start_percent=80.0,
        end_percent=20.0,
        pin_xy=(200, 300),
        duration=0.0,
        max_steps=4,
    )
    assert out["direction_source"] == "recorded_start"
    assert moves[-1][1] < 300
