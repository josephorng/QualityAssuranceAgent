from __future__ import annotations

import pytest

from cua_mcp import hand_tools


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("left", "left"),
        ("RIGHT", "right"),
        ('<|"|>left<|"|>', "left"),
        ("'middle'", "middle"),
        (1, 1),
        ("2", 2),
        ('<|"|>3<|"|>', 3),
    ],
)
def test_normalize_button(raw: str | int, expected: str | int) -> None:
    assert hand_tools._normalize_button(raw) == expected


def test_move_refuses_failsafe_corner(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hand_tools, "_primary_screen_size", lambda: (1920, 1080))
    moved: list[tuple[int, int]] = []

    def _fake_moveTo(*, x: int, y: int, duration: float = 0.0) -> None:
        moved.append((int(x), int(y)))

    monkeypatch.setattr(hand_tools.pyautogui, "moveTo", _fake_moveTo)

    with pytest.raises(ValueError, match="fail-safe corner"):
        hand_tools.move(1919, 1079)
    assert moved == []

    result = hand_tools.move(100, 200)
    assert result == {"x": 100, "y": 200, "duration": 0.0}
    assert moved == [(100, 200)]


def test_move_notifies_pointer_target_before_moving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []
    monkeypatch.setattr(
        hand_tools,
        "notify_pointer_target",
        lambda x, y: order.append(f"target:{x},{y}"),
    )
    monkeypatch.setattr(hand_tools, "notify_step_progress", lambda _phase: None)

    def _fake_moveTo(*, x: int, y: int, duration: float = 0.0) -> None:
        del duration
        order.append(f"move:{x},{y}")

    monkeypatch.setattr(hand_tools.pyautogui, "moveTo", _fake_moveTo)
    hand_tools.move(40, 50)
    assert order == ["target:40,50", "move:40,50"]


def test_move_recovers_from_failsafe_when_cursor_already_in_corner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hand_tools, "_primary_screen_size", lambda: (1920, 1080))
    moves: list[tuple[int, int]] = []
    cursor = {"x": 1919, "y": 1079}

    def _fake_moveTo(*, x: int, y: int, duration: float = 0.0) -> None:
        if hand_tools.pyautogui.FAILSAFE and hand_tools._is_pyautogui_failsafe_corner(
            cursor["x"], cursor["y"]
        ):
            raise hand_tools.pyautogui.FailSafeException(
                "PyAutoGUI fail-safe triggered from mouse moving to a corner of the screen."
            )
        cursor["x"], cursor["y"] = int(x), int(y)
        moves.append((int(x), int(y)))

    monkeypatch.setattr(hand_tools.pyautogui, "moveTo", _fake_moveTo)
    monkeypatch.setattr(
        hand_tools.pyautogui,
        "position",
        lambda: type("P", (), {"x": cursor["x"], "y": cursor["y"]})(),
    )
    monkeypatch.setattr(hand_tools.pyautogui, "FAILSAFE", True)

    result = hand_tools.move(500, 400)
    assert result["x"] == 500
    assert result["y"] == 400
    # Nudge off corner, then the intended move.
    assert moves == [(1918, 1078), (500, 400)]


def test_click_strips_model_button_wrappers(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _fake_click(**kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(hand_tools.pyautogui, "click", _fake_click)
    monkeypatch.setattr(
        hand_tools.pyautogui,
        "position",
        lambda: type("P", (), {"x": 10, "y": 20})(),
    )

    result = hand_tools.click(button='<|"|>left<|"|>', clicks=1)

    assert captured["button"] == "left"
    assert result["button"] == "left"


def test_click_reads_root_window_before_the_button_goes_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    def _fake_click(**_kwargs: object) -> None:
        order.append("click")

    def _point_window(_x: int, _y: int) -> dict[str, str]:
        order.append("point")
        return {
            "class_name": "Windows.UI.Core.CoreWindow",
            "title": "搜尋",
            "process_name": "SearchHost.exe",
        }

    monkeypatch.setattr(hand_tools.pyautogui, "click", _fake_click)
    monkeypatch.setattr(
        hand_tools.pyautogui,
        "position",
        lambda: type("P", (), {"x": 704, "y": 286})(),
    )
    monkeypatch.setattr(hand_tools, "_press_time_point_window", _point_window)

    result = hand_tools.click()

    assert order == ["point", "click"]
    assert result["point_window"]["title"] == "搜尋"
    assert result["x"] == 704
    assert result["y"] == 286


def test_mcp_click_keeps_point_window_when_attaching_instruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import tools as mcp_tools

    monkeypatch.setattr(
        mcp_tools,
        "_click",
        lambda **_kwargs: {
            "x": 641,
            "y": 1056,
            "button": "left",
            "clicks": 1,
            "interval": 0.0,
            "modifiers": [],
            "point_window": {
                "class_name": "Shell_TrayWnd",
                "title": "",
                "process_name": "explorer.exe",
            },
        },
    )

    result = mcp_tools.click(instruction="點擊搜尋")

    assert result["instruction"] == "點擊搜尋"
    assert result["point_window"]["class_name"] == "Shell_TrayWnd"
    assert result["x"] == 641


def test_merged_tool_args_keeps_point_window_from_fastmcp_text() -> None:
    from mcp.types import TextContent

    from src.hand.module import _merged_tool_args

    tool_output = [
        TextContent(
            type="text",
            text=(
                '{"x": 641, "y": 1056, "button": "left", "clicks": 1, '
                '"point_window": {"class_name": "Shell_TrayWnd", '
                '"title": "", "process_name": "explorer.exe"}, '
                '"instruction": "點擊搜尋"}'
            ),
        )
    ]
    merged = _merged_tool_args(
        {"button": "left", "clicks": 1, "instruction": "點擊搜尋"},
        tool_output,
    )
    assert merged["point_window"]["class_name"] == "Shell_TrayWnd"
    assert merged["x"] == 641


def _patch_double_click_message_path(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hwnd: int = 77,
    client: tuple[int, int] | None = (12, 34),
    send_results: list[bool] | None = None,
) -> dict[str, object]:
    recorded: dict[str, object] = {
        "moves": [],
        "messages": [],
        "mouse_clicks": [],
    }

    def _fake_move(x: int, y: int, duration: float = 0.0) -> dict[str, float]:
        recorded["moves"].append((int(x), int(y), float(duration)))
        return {"x": int(x), "y": int(y), "duration": float(duration)}

    def _fake_send(_send, target_hwnd, message, wparam, lparam) -> bool:
        recorded["messages"].append(
            {
                "hwnd": int(target_hwnd),
                "message": int(message),
                "wparam": int(wparam),
                "lparam": int(lparam),
            }
        )
        if send_results is None:
            return True
        index = len(recorded["messages"]) - 1
        if index < len(send_results):
            return bool(send_results[index])
        return True

    def _fake_click(**kwargs: object) -> None:
        recorded["mouse_clicks"].append(dict(kwargs))

    monkeypatch.setattr(hand_tools, "move", _fake_move)
    monkeypatch.setattr(hand_tools, "_child_hwnd_at_point", lambda _x, _y: int(hwnd))
    monkeypatch.setattr(hand_tools, "_screen_to_client", lambda _hwnd, _x, _y: client)
    monkeypatch.setattr(hand_tools, "_send_message_timeout_sender", lambda: object())
    monkeypatch.setattr(hand_tools, "_send_mouse_message", _fake_send)
    monkeypatch.setattr(hand_tools.pyautogui, "click", _fake_click)
    monkeypatch.setattr(hand_tools.pyautogui, "keyDown", lambda *_a, **_k: None)
    monkeypatch.setattr(hand_tools.pyautogui, "keyUp", lambda *_a, **_k: None)
    monkeypatch.setattr(
        hand_tools,
        "_press_time_point_window",
        lambda _x, _y: {
            "class_name": "Progman",
            "title": "Program Manager",
            "process_name": "explorer.exe",
        },
    )
    return recorded


def test_left_double_click_posts_message_sequence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_double_click_message_path(monkeypatch)

    result = hand_tools.click(x=114, y=171, button="left", clicks=2, interval=0.1)

    assert recorded["moves"] == [(114, 171, 0.0)]
    assert recorded["mouse_clicks"] == []
    assert [row["message"] for row in recorded["messages"]] == [
        hand_tools._WM_LBUTTONDOWN,
        hand_tools._WM_LBUTTONUP,
        hand_tools._WM_LBUTTONDBLCLK,
        hand_tools._WM_LBUTTONUP,
    ]
    assert all(row["hwnd"] == 77 for row in recorded["messages"])
    assert all(row["wparam"] == hand_tools._MK_LBUTTON for row in recorded["messages"])
    assert all(
        row["lparam"] == hand_tools._mouse_message_lparam(12, 34)
        for row in recorded["messages"]
    )
    assert result["click_delivery"] == "wm_lbuttondblclk"
    assert result["clicks"] == 2
    assert result["point_window"]["class_name"] == "Progman"


def test_left_double_click_sets_ctrl_and_shift_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_double_click_message_path(monkeypatch)

    result = hand_tools.click(
        x=40,
        y=50,
        clicks=2,
        modifiers=["ctrl", "shift"],
    )

    expected = (
        hand_tools._MK_LBUTTON | hand_tools._MK_CONTROL | hand_tools._MK_SHIFT
    )
    assert recorded["messages"]
    assert all(row["wparam"] == expected for row in recorded["messages"])
    assert result["modifiers"] == ["ctrl", "shift"]
    assert result["click_delivery"] == "wm_lbuttondblclk"
    assert recorded["mouse_clicks"] == []


def test_child_hwnd_at_point_keeps_window_from_point_hwnd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeUser32:
        def WindowFromPoint(self, _pt: object) -> int:
            return 4242

        def GetAncestor(self, _hwnd: int, _flag: int) -> int:
            raise AssertionError("double-click targeting must keep the child hwnd")

    monkeypatch.setattr(hand_tools.ctypes, "windll", type("W", (), {"user32": FakeUser32()})())
    monkeypatch.setattr(hand_tools.os, "name", "nt")

    assert hand_tools._child_hwnd_at_point(114, 171) == 4242


def test_left_double_click_falls_back_when_hwnd_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_double_click_message_path(monkeypatch, hwnd=0)

    result = hand_tools.click(x=10, y=20, clicks=2, interval=0.1)

    assert recorded["messages"] == []
    assert recorded["mouse_clicks"] == [
        {"x": 10, "y": 20, "button": "left", "clicks": 2, "interval": 0.1}
    ]
    assert result["click_delivery"] == "mouse_fallback"


def test_left_double_click_falls_back_when_first_send_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_double_click_message_path(
        monkeypatch,
        send_results=[False, True, True, True],
    )

    result = hand_tools.click(x=10, y=20, clicks=2, interval=0.1)

    assert len(recorded["messages"]) == 1
    assert recorded["mouse_clicks"]
    assert result["click_delivery"] == "mouse_fallback"


def test_left_double_click_does_not_mix_partial_messages_with_mouse_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_double_click_message_path(
        monkeypatch,
        send_results=[True, False, True, True],
    )

    result = hand_tools.click(x=10, y=20, clicks=2, interval=0.1)

    assert len(recorded["messages"]) == 2
    assert recorded["mouse_clicks"] == []
    assert result["click_delivery"] == "wm_lbuttondblclk"


def test_single_click_and_triple_click_stay_on_mouse_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _patch_double_click_message_path(monkeypatch)

    single = hand_tools.click(x=8, y=9, clicks=1)
    triple = hand_tools.click(x=8, y=9, clicks=3, interval=0.1)

    assert recorded["messages"] == []
    assert recorded["mouse_clicks"] == [
        {"x": 8, "y": 9, "button": "left", "clicks": 1, "interval": 0.0},
        {"x": 8, "y": 9, "button": "left", "clicks": 3, "interval": 0.1},
    ]
    assert "click_delivery" not in single
    assert "click_delivery" not in triple
