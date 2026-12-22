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


def test_item_name_when_after_has_no_combo_text() -> None:
    out = collapse_combo_dropdown_picks([_open(), _pick(16)], None)
    assert combo_pick_marker(out[0])["value"] == "布萊恩"


def test_no_collapse_without_pick_or_outside_popup() -> None:
    no_pick = [_open(), _popup_drag(16), _popup_drag(17)]
    assert collapse_combo_dropdown_picks(no_pick, None) == no_pick

    elsewhere = _pick(17)
    elsewhere.click_window = dict(_FORM_WINDOW)
    broken = [_open(), _popup_drag(16), elsewhere]
    assert collapse_combo_dropdown_picks(broken, None) == broken

    interrupted = [_open(), _typed(16), _pick(17)]
    assert collapse_combo_dropdown_picks(interrupted, None) == interrupted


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
            },
        }
    ]
