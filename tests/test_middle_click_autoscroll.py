from __future__ import annotations

from src.recorder.analyze import rebuild_pointer_instruction
from src.recorder.coalesce import coalesce_middle_click_autoscroll
from src.recorder.compile_tool_calls import compile_tool_calls
from src.recorder.models import RecordedEvent

_URL = "https://pro.104.com.tw/psc2/m1/f01101"
_GOAL = "在「104企業大師 - 私人秘書」元件滾動到垂直 100%位置"


def _host(name: str = "104企業大師 - 私人秘書") -> dict:
    return {
        "control_type": "document",
        "automation_id": "RootWebArea",
        "name": name,
        "sibling_index": 0,
        "axes": ["vertical"],
        "source": "scroll_pattern",
        "rel_bbox": [8, 50, 1921, 991],
        "window": {"class_name": "Chrome_WidgetWin_1", "process_name": "msedge.exe"},
        "chain": [
            {
                "control_type": "pane",
                "automation_id": "908",
                "class_name": "Chrome_RenderWidgetHostHWND",
                "name": "Chrome Legacy Window",
                "sibling_index": 2,
            }
        ],
        "chain_complete": False,
    }


def _signals(vertical: float, *, url: str = _URL, host: dict | None = None) -> dict:
    return {
        "point_window_hwnd": 778902644,
        "focused": {"name": "104", "value": url, "control_type": "document"},
        "scroll": {"vertical": vertical},
        "scroll_source": "scroll_pattern",
        "scroll_host": host or _host(),
    }


def _middle(
    index: int,
    *,
    ts: str,
    before: dict | None,
    after: dict | None,
    modifiers: list[str] | None = None,
    kind: str = "middle_click",
) -> RecordedEvent:
    debug: dict = {"signal_kind": kind}
    if before is not None:
        debug["signals_before"] = before
    if after is not None:
        debug["signals_after"] = after
    return RecordedEvent(
        index=index,
        timestamp_utc=ts,
        kind=kind,
        button="middle" if kind == "middle_click" else "left",
        cursor_xy=(2727, 302 + index),
        screenshot_path=f"shot_{index}.jpeg",
        modifiers=modifiers,
        window_snapshot_debug=debug,
    )


def _pair(**second_overrides) -> list[RecordedEvent]:
    first = _middle(
        16,
        ts="2026-12-24T05:44:32.941423+00:00",
        before=_signals(0.0),
        after=_signals(0.0),
    )
    kwargs = {
        "ts": "2026-12-24T05:44:34.893244+00:00",
        "before": None,
        "after": _signals(100.0),
    }
    kwargs.update(second_overrides)
    return [first, _middle(17, **kwargs)]


def test_autoscroll_pair_merges_first_before_last_after() -> None:
    merged = coalesce_middle_click_autoscroll(_pair())
    assert len(merged) == 1
    event = merged[0]
    assert event.index == 16
    assert event.kind == "middle_click"
    assert event.cursor_xy == (2727, 318)
    assert event.end_screenshot_path == "shot_17.jpeg"
    debug = event.window_snapshot_debug
    assert debug["signals_before"]["scroll"] == {"vertical": 0.0}
    assert debug["signals_after"]["scroll"] == {"vertical": 100.0}
    assert debug["signal_kind"] == "middle_click"


def test_pair_without_scroll_change_stays_separate() -> None:
    events = _pair(after=_signals(0.0))
    assert coalesce_middle_click_autoscroll(events) == events


def test_pair_on_different_host_or_url_stays_separate() -> None:
    other_host = _pair(after=_signals(100.0, host=_host("other")))
    assert len(coalesce_middle_click_autoscroll(other_host)) == 2
    new_tab = _pair(after=_signals(100.0, url="https://example.com/"))
    assert len(coalesce_middle_click_autoscroll(new_tab)) == 2


def test_pair_over_gap_or_with_modifiers_stays_separate() -> None:
    late = _pair(ts="2026-12-24T05:45:34.893244+00:00")
    assert len(coalesce_middle_click_autoscroll(late)) == 2
    ctrl = _pair(modifiers=["ctrl"])
    assert len(coalesce_middle_click_autoscroll(ctrl)) == 2


def test_middle_click_next_to_left_click_untouched() -> None:
    first, _ = _pair()
    click = _middle(
        17,
        ts="2026-12-24T05:44:34.893244+00:00",
        before=None,
        after=_signals(100.0),
        kind="click",
    )
    events = [first, click]
    assert coalesce_middle_click_autoscroll(events) == events


def test_rebuild_middle_click_with_scroll_change_yields_scroll_host() -> None:
    event = coalesce_middle_click_autoscroll(_pair())[0]
    debug = event.window_snapshot_debug
    phrase = rebuild_pointer_instruction(
        event,
        {"candidates": []},
        promote_primary=False,
        signals_before=debug["signals_before"],
        signals_after=debug["signals_after"],
    )
    assert phrase == _GOAL


def test_compile_middle_click_scroll_host_goal_to_scroll() -> None:
    event = coalesce_middle_click_autoscroll(_pair())[0]
    analysis = {
        "window_verify": {
            "scroll": {"vertical": 100.0},
            "scroll_source": "scroll_pattern",
            "scroll_host": _host(),
        }
    }
    calls = compile_tool_calls(event, _GOAL, analysis=analysis)
    assert calls is not None and len(calls) == 1
    assert calls[0]["name"] == "scroll"
    args = calls[0]["arguments"]
    assert args["clicks"] == 0
    assert args["vertical"] == 100.0
    assert args["scroll_host"] == _host()


def test_compile_plain_middle_click_unchanged() -> None:
    event = RecordedEvent(
        index=1, timestamp_utc="t", kind="middle_click", button="middle", cursor_xy=(10, 10)
    )
    goal = "將滑鼠移到「研發部AIT」文字，並按中鍵一下。"
    calls = compile_tool_calls(event, goal)
    assert calls is not None
    assert [c["name"] for c in calls] == ["move_mouse", "middle_click"]


def test_stop_sealed_last_pair_merges_without_after_hwnd_or_url() -> None:
    after = _signals(71.4)
    after.pop("point_window_hwnd", None)
    after.pop("focused", None)
    merged = coalesce_middle_click_autoscroll(_pair(after=after))
    assert len(merged) == 1
    assert merged[0].window_snapshot_debug["signals_after"]["scroll"] == {"vertical": 71.4}


def test_merged_autoscroll_keeps_scroll_verify_when_focus_moves() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    after = _signals(58.9, url="")
    after["focused"] = {"name": "step button", "value": "", "control_type": "button"}
    event = coalesce_middle_click_autoscroll(_pair(after=after))[0]
    debug = event.window_snapshot_debug
    assert debug["scroll_gesture"] is True
    fields = signal_verify_fields(
        debug["signals_before"],
        debug["signals_after"],
        kind="middle_click",
        scroll_gesture=bool(debug.get("scroll_gesture")),
    )
    assert fields.get("scroll") == {"vertical": 58.9}
    assert fields.get("scroll_host") == _host()


