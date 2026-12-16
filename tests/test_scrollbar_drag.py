from __future__ import annotations

from src.recorder.coalesce import reclassify_negligible_drags_as_clicks
from src.recorder.compile_tool_calls import compile_tool_calls
from src.recorder.models import RecordedEvent
from src.recorder.scrollbar_drag import (
    SCROLL_DRAG_PROMOTED_KEY,
    promote_scrollbar_holds_to_drags,
)

_THUMB_EFP = {
    "name": "位置",
    "control_type": "thumb",
    "parents": [
        {
            "control_type": "scrollbar",
            "name": "垂直",
            "automation_id": "NonClientVerticalScrollBar",
            "bbox": [211, 124, 17, 245],
        }
    ],
}


def _signals(value: float, source: str) -> dict:
    return {"scroll": {"vertical": value}, "scroll_source": source}


def _hold(
    *,
    efp: dict | None = None,
    end_xy: tuple[int, int] | None = (220, 172),
    before: dict | None = None,
    after: dict | None = None,
) -> RecordedEvent:
    return RecordedEvent(
        index=9,
        timestamp_utc="2026-12-16T08:00:51+00:00",
        kind="hold",
        cursor_xy=(220, 179),
        end_xy=end_xy,
        button="left",
        duration_seconds=1.281,
        screenshot_path="shot.jpeg",
        monitor_index=2,
        monitor_offset=(0, 0),
        click_window={"hwnd": 1, "title": "另存新檔"},
        element_from_point=_THUMB_EFP if efp is None else efp,
        window_snapshot_debug={
            "signals_before": before if before is not None else _signals(5.0, "range_value"),
            "signals_after": after if after is not None else _signals(0.0, "range_value"),
        },
    )


def test_hold_on_thumb_with_value_change_becomes_drag() -> None:
    result = promote_scrollbar_holds_to_drags([_hold()])
    assert len(result) == 1
    drag = result[0]
    assert drag.kind == "drag"
    assert drag.cursor_xy == (220, 179)
    assert drag.end_xy == (220, 172)
    assert drag.duration_seconds is None
    assert drag.end_screenshot_path == "shot.jpeg"
    assert drag.end_monitor_index == 2
    assert drag.end_click_window == {"hwnd": 1, "title": "另存新檔"}
    assert drag.window_snapshot_debug[SCROLL_DRAG_PROMOTED_KEY] is True


def test_promoted_drag_survives_negligible_drag_pass() -> None:
    promoted = promote_scrollbar_holds_to_drags([_hold()])
    again = reclassify_negligible_drags_as_clicks(promoted)
    assert again[0].kind == "drag"
    assert again[0].end_xy == (220, 172)


def test_no_promotion_when_value_unchanged() -> None:
    event = _hold(after=_signals(5.0, "range_value"))
    assert promote_scrollbar_holds_to_drags([event])[0].kind == "hold"


def test_no_promotion_when_scroll_sources_differ() -> None:
    event = _hold(after=_signals(0.0, "scroll_pattern"))
    assert promote_scrollbar_holds_to_drags([event])[0].kind == "hold"


def test_no_promotion_when_press_not_on_thumb() -> None:
    arrow = {
        "name": "向上滾動",
        "control_type": "button",
        "parents": _THUMB_EFP["parents"],
    }
    assert promote_scrollbar_holds_to_drags([_hold(efp=arrow)])[0].kind == "hold"


def test_no_promotion_without_axis_movement() -> None:
    sideways = _hold(end_xy=(228, 179))
    assert promote_scrollbar_holds_to_drags([sideways])[0].kind == "hold"
    tiny = _hold(end_xy=(220, 178))
    assert promote_scrollbar_holds_to_drags([tiny])[0].kind == "hold"


def test_no_promotion_without_release_point() -> None:
    assert promote_scrollbar_holds_to_drags([_hold(end_xy=None)])[0].kind == "hold"


def test_no_promotion_for_other_kinds() -> None:
    event = _hold()
    event.kind = "click"
    assert promote_scrollbar_holds_to_drags([event])[0].kind == "click"


def test_compile_promoted_scrollbar_drag() -> None:
    drag = promote_scrollbar_holds_to_drags([_hold()])[0]
    instruction = "從滾動條的值5處拖到值0處（在「圖庫」文字的右邊）"
    calls = compile_tool_calls(drag, instruction)
    assert calls is not None
    assert [call["name"] for call in calls] == ["drag"]
    args = calls[0]["arguments"]
    assert args["start_instruction"] == "滾動條的值5處"
    assert args["destination_instruction"] == "值0處"
    assert args["start_click_window"] == {"hwnd": 1, "title": "另存新檔"}
