"""ScrollPercent instruction rewrite, tol-0 verify, and closed-loop drag."""

from __future__ import annotations

from typing import Any

import pytest


def test_format_and_scrollbar_drag_scroll_percent_instruction() -> None:
    from src.recorder.verify_signals import (
        format_scroll_percent_instruction_token,
        scrollbar_drag_scroll_percent_instruction,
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
            {"scroll": {"vertical": 77.8, "horizontal": 0.0}},
            {"scroll": {"vertical": 22.2, "horizontal": 0.0}},
        )
        == "從滾動條的77.8%處拖到22.2%處"
    )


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

    monkeypatch.setattr(verify_signals, "last_scroll_pin_xy", lambda: (100, 200))
    monkeypatch.setattr(
        verify_signals,
        "set_scroll_percents",
        lambda **_kwargs: True,
    )
    monkeypatch.setattr(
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
    monkeypatch.setattr(
        verify_signals,
        "set_scroll_percents",
        lambda **kwargs: sets.append(kwargs) or True,
    )
    monkeypatch.setattr(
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


def test_extract_scrollbar_drag_scroll_percents_supports_decimals() -> None:
    from cua_mcp.instruction_offset import (
        extract_scrollbar_drag_scroll_percents,
        extract_track_percent,
    )

    assert extract_track_percent("滾動條的22.2%處") == 22.2
    assert extract_scrollbar_drag_scroll_percents(
        "從滾動條的77.8%處拖到22.2%處"
    ) == (77.8, 22.2)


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
    monkeypatch.setattr(
        "src.recorder.verify_signals.read_scroll_percents",
        lambda cursor_xy=None: next(reads, {"vertical": 22.2}),
    )
    monkeypatch.setattr(
        "src.recorder.verify_signals.set_scroll_percents",
        lambda **kwargs: sets.append(kwargs) or True,
    )
    monkeypatch.setattr(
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
    assert out["settle_ok"] is True
    assert sets and sets[0].get("vertical") == 22.2
    # Toward lower ScrollPercent → move toward track top (y decreases).
    assert moves[-1][1] <= 300
