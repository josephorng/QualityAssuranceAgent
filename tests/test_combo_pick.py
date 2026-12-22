"""Combobox open → dropdown gestures → item pick collapses into one value set."""

from __future__ import annotations

from typing import Any

from src.recorder.combo_pick import (
    collapse_combo_dropdown_picks,
    combo_pick_marker,
    combo_pick_window_verify,
    instruction_for_combo_pick,
)
from src.recorder.compile_tool_calls import compile_tool_calls
from src.recorder.models import RecordedEvent

_COMBO = {
    "control_type": "combo_box",
    "name": "保管人|ComboBox|txt_PC_Custodian",
    "automation_id": "txt_PC_Custodian",
    "bbox": [215, 204, 1349, 21],
}
_FORM_WINDOW = {
    "hwnd": 132482,
    "title": "編輯電腦資產",
    "process_name": "WM7Ldr.exe",
    "rect": [92, 67, 1734, 738],
}
_POPUP = {"hwnd": 59180746, "title": "", "process_name": "WM7Ldr.exe", "rect": [215, 225, 1351, 162]}


def _open(index: int = 15) -> RecordedEvent:
    return RecordedEvent(
        index=index,
        timestamp_utc="t",
        kind="click",
        button="left",
        cursor_xy=(1556, 218),
        click_window=dict(_FORM_WINDOW),
        element_from_point={
            "control_type": "split_button",
            "name": "Open",
            "parents": [{"control_type": "combo_box", "bbox": _COMBO["bbox"]}, dict(_COMBO)],
        },
        window_snapshot_debug={"signals_before": {"focused": {"name": "..."}}},
    )


def _popup_drag(index: int) -> RecordedEvent:
    return RecordedEvent(
        index=index,
        timestamp_utc="t",
        kind="drag",
        button="left",
        cursor_xy=(1555, 249),
        end_xy=(1556, 298),
        click_window=dict(_POPUP),
        element_from_point={"control_type": "list", "bbox": [215, 225, 1351, 162]},
    )


def _pick(index: int, after: dict[str, Any] | None = None) -> RecordedEvent:
    return RecordedEvent(
        index=index,
        timestamp_utc="t",
        kind="click",
        button="left",
        cursor_xy=(249, 312),
        click_window=dict(_POPUP),
        element_from_point={"control_type": "list_item", "name": "布萊恩"},
        window_snapshot_debug={"signals_after": after or {}},
    )


def _typed(index: int) -> RecordedEvent:
    return RecordedEvent(index=index, timestamp_utc="t", kind="text_input", text="x")


def test_open_scroll_pick_collapse_into_open_press() -> None:
    after = {"focused": {"name": _COMBO["name"], "value": "布萊恩"}}
    events = [_open(), _popup_drag(16), _pick(17, after), _typed(18)]
    out = collapse_combo_dropdown_picks(events, None)
    assert [e.index for e in out] == [15, 18]
    marker = combo_pick_marker(out[0])
    assert marker is not None
    assert marker["value"] == "布萊恩"
    assert marker["absorbed_indices"] == [16, 17]
    assert out[0].window_snapshot_debug["signals_after"] == after
    assert out[0].window_snapshot_debug["signals_before"] == {"focused": {"name": "..."}}
    assert instruction_for_combo_pick(marker) == "（UIA）將「保管人」下拉選單設為「布萊恩」"
    assert combo_pick_window_verify(marker) == {
        "focused": {"name": _COMBO["name"], "value": "布萊恩"}
    }


def test_committed_text_wins_over_item_name() -> None:
    after = {"focused": {"name": _COMBO["name"], "value": "布萊恩 (IT)"}}
    out = collapse_combo_dropdown_picks([_open(), _pick(16, after)], None)
    assert combo_pick_marker(out[0])["value"] == "布萊恩 (IT)"


def test_item_name_when_after_still_holds_pre_pick_text() -> None:
    stale = {"focused": {"name": _COMBO["name"], "value": "Lannie"}}
    pick = _pick(16, stale)
    pick.window_snapshot_debug["signals_before"] = dict(stale)
    out = collapse_combo_dropdown_picks([_open(), pick], None)
    assert combo_pick_marker(out[0])["value"] == "布萊恩"


def test_item_name_when_after_has_no_combo_text() -> None:
    out = collapse_combo_dropdown_picks([_open(), _pick(16)], None)
    assert combo_pick_marker(out[0])["value"] == "布萊恩"


def test_browse_without_pick_is_dropped_unless_keys_follow() -> None:
    no_pick = [_open(), _popup_drag(16), _popup_drag(17)]
    assert collapse_combo_dropdown_picks(no_pick, None) == []

    then_typed = [_open(), _popup_drag(16), _typed(17)]
    assert collapse_combo_dropdown_picks(then_typed, None) == then_typed


def test_no_collapse_outside_popup() -> None:
    elsewhere = _pick(17)
    elsewhere.click_window = dict(_FORM_WINDOW)
    elsewhere.cursor_xy = (249, 500)
    broken = [_open(), _popup_drag(16), elsewhere]
    assert collapse_combo_dropdown_picks(broken, None) == [elsewhere]

    interrupted = [_open(), _typed(16), _pick(17)]
    assert collapse_combo_dropdown_picks(interrupted, None) == interrupted


def test_pick_with_owner_click_window_inside_popup_rect_merges() -> None:
    # WindowFromPoint can resolve the pick press to the titled owner form even
    # though the cursor is inside the popup learned from the preceding drag.
    pick = _pick(17)
    pick.click_window = dict(_FORM_WINDOW)
    out = collapse_combo_dropdown_picks([_open(), _popup_drag(16), pick], None)
    assert [e.index for e in out] == [15]
    assert combo_pick_marker(out[0])["value"] == "布萊恩"


def test_phantom_text_input_between_drag_and_pick_is_absorbed() -> None:
    phantom = _typed(17)
    phantom.text = "Lannie"
    focused = {"name": _COMBO["name"], "value": "Lannie"}
    phantom.window_snapshot_debug = {
        "signals_before": {"focused": dict(focused)},
        "signals_after": {"focused": dict(focused)},
    }
    out = collapse_combo_dropdown_picks([_open(), _popup_drag(16), phantom, _pick(18)], None)
    assert [e.index for e in out] == [15]
    assert combo_pick_marker(out[0])["absorbed_indices"] == [16, 17, 18]


def test_genuine_text_input_between_drag_and_pick_blocks_collapse() -> None:
    genuine = _typed(17)
    genuine.text = "abc"
    genuine.window_snapshot_debug = {
        "signals_before": {"focused": {"name": _COMBO["name"], "value": ""}},
        "signals_after": {"focused": {"name": _COMBO["name"], "value": "abc"}},
    }
    events = [_open(), _popup_drag(16), genuine, _pick(18)]
    assert collapse_combo_dropdown_picks(events, None) == events


def test_hold_open_press_collapses_with_popup_drags_and_pick() -> None:
    opener = _open(2)
    opener.kind = "hold"
    out = collapse_combo_dropdown_picks([opener, _popup_drag(3), _pick(4)], None)
    assert [e.index for e in out] == [2]
    assert combo_pick_marker(out[0])["value"] == "布萊恩"


def test_plain_click_is_not_an_open_press() -> None:
    plain = _open()
    plain.element_from_point = {"control_type": "button", "name": "確定", "parents": []}
    events = [plain, _pick(16)]
    assert collapse_combo_dropdown_picks(events, None) == events


def test_compile_emits_set_combo_box_value_at_combo_center() -> None:
    out = collapse_combo_dropdown_picks([_open(), _pick(16)], None)
    goal = instruction_for_combo_pick(combo_pick_marker(out[0]))
    calls = compile_tool_calls(out[0], goal)
    assert calls == [
        {
            "name": "set_combo_box_value",
            "arguments": {
                "instruction": goal,
                "combo_name": _COMBO["name"],
                "value": "布萊恩",
                "x": 889,
                "y": 214,
                "shown": "",
            },
        }
    ]


def test_web_select_press_on_unnamed_combo_on_second_monitor_collapses() -> None:
    combo_bbox = [2370, 366, 504, 47]
    popup = {"hwnd": 20060624, "title": "", "process_name": "chrome.exe", "rect": [451, 412, 596, 623]}
    opener = RecordedEvent(
        index=4,
        timestamp_utc="t",
        kind="click",
        button="left",
        cursor_xy=(2854, 394),
        monitor_offset=(1920, -1),
        click_window={"hwnd": 394222, "title": "威秀影城 - Google Chrome", "process_name": "chrome.exe", "rect": [-8, -8, 1936, 1048]},
        element_from_point={"control_type": "combo_box", "name": "", "value": "請選擇影片", "bbox": combo_bbox},
    )
    drag = RecordedEvent(
        index=5, timestamp_utc="t", kind="drag", button="left",
        cursor_xy=(2953, 459), end_xy=(2953, 520), monitor_offset=(1920, -1),
        click_window=dict(popup), element_from_point={"control_type": "group"},
    )
    after = {"focused": {"name": "", "value": "來自深淵", "control_type": "combo_box"}}
    pick = RecordedEvent(
        index=6, timestamp_utc="t", kind="click", button="left",
        cursor_xy=(2529, 902), monitor_offset=(1920, -1), click_window=dict(popup),
        element_from_point={
            "control_type": "list_item",
            "name": "歡迎光臨魔法秘境",
            "parents": [{"control_type": "combo_box", "bbox": combo_bbox}],
        },
        window_snapshot_debug={"signals_after": after},
    )
    out = collapse_combo_dropdown_picks([opener, drag, pick], None)
    assert [e.index for e in out] == [4]
    marker = combo_pick_marker(out[0])
    assert marker["value"] == "來自深淵"
    assert instruction_for_combo_pick(marker) == "（UIA）將「請選擇影片」下拉選單設為「來自深淵」"


def _web_event(index, xy, efp, *, popup=None, before=None, after=None):
    return RecordedEvent(
        index=index,
        timestamp_utc="t",
        kind="click",
        button="left",
        cursor_xy=xy,
        monitor_offset=(1920, -1),
        click_window=dict(popup) if popup else {"hwnd": 394222, "title": "威秀影城 - Google Chrome", "process_name": "chrome.exe", "rect": [-8, -8, 1936, 1048]},
        element_from_point=efp,
        window_snapshot_debug={"signals_before": before or {}, "signals_after": after or {}},
    )


def test_web_select_stale_pick_efp_commits_by_value_then_next_press_opens_next_combo() -> None:
    date_box = [2370, 654, 504, 46]
    time_box = [2370, 712, 504, 46]
    date_popup = {"hwnd": 60561974, "title": "", "process_name": "chrome.exe", "rect": [451, 701, 596, 300]}
    time_popup = {"hwnd": 70000000, "title": "", "process_name": "chrome.exe", "rect": [451, 759, 596, 300]}
    open_date = _web_event(6, (2848, 674), {"control_type": "combo_box", "name": "", "value": "請選擇日期", "bbox": date_box})
    stale_pick = _web_event(
        7, (2467, 756),
        {"control_type": "combo_box", "name": "", "value": "請選擇場次", "bbox": time_box},
        popup=date_popup,
        before={"focused": {"name": "請選擇日期", "control_type": "list_item"}, "combo_value": "請選擇場次"},
        after={"focused": {"name": "", "value": "2026/12/23(三)", "control_type": "combo_box"}},
    )
    open_time = _web_event(
        8, (2861, 736), {"control_type": "list_item", "name": "h"},
        before={"focused": {"name": "", "value": "2026/12/23(三)", "control_type": "combo_box"}, "combo_value": "請選擇場次"},
    )
    pick_time = _web_event(
        9, (2415, 809),
        {"control_type": "list_item", "name": "08:50", "parents": [{"control_type": "combo_box", "bbox": time_box}]},
        popup=time_popup,
        before={"combo_value": "請選擇場次"},
        after={"combo_value": "08:50"},
    )
    out = collapse_combo_dropdown_picks([open_date, stale_pick, open_time, pick_time], None)
    assert [e.index for e in out] == [6, 8]
    assert combo_pick_marker(out[0])["value"] == "2026/12/23(三)"
    assert instruction_for_combo_pick(combo_pick_marker(out[1])) == "（UIA）將「請選擇場次」下拉選單設為「08:50」"


def test_web_select_pick_uses_opener_combo_reread_when_focus_is_stale() -> None:
    date_box = [2370, 488, 504, 46]
    popup = {"hwnd": 1190927346, "title": "", "process_name": "chrome.exe", "rect": [451, 533, 502, 117]}
    open_date = _web_event(5, (2863, 508), {"control_type": "combo_box", "name": "", "value": "請選擇日期", "bbox": date_box})
    stale = {"focused": {"name": "請選擇日期", "control_type": "list_item"}, "combo_value": "請選擇場次"}
    pick = _web_event(
        6, (2428, 585),
        {"control_type": "combo_box", "name": "", "value": "請選擇場次", "bbox": [2370, 546, 504, 46]},
        popup=popup,
        before=stale,
        after={**stale, "opener_combo": {"xy": [2863, 508], "value": "2026/12/23(三)"}},
    )
    out = collapse_combo_dropdown_picks([open_date, pick], None)
    assert [e.index for e in out] == [5]
    assert combo_pick_marker(out[0])["value"] == "2026/12/23(三)"
