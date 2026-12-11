from __future__ import annotations

from cua_mcp.select_mouse_target import (
    _efp_identity_and_parents_agree_at,
    _recorded_efp_sidecar_present,
)
from src.recorder.compile_tool_calls import _element_from_point_args
from src.recorder.uia_probe import efp_payload_opens_uia_hub


def test_empty_label_button_stays_closed_for_uia_hub_but_compiles_sidecar() -> None:
    efp = {
        "bbox": [1079, 419, 26, 26],
        "control_type": "button",
        "toggle_state": "on",
        "parents": [
            {"control_type": "pane", "name": "有效時間", "automation_id": "panel_1"},
            {"control_type": "window", "name": "資產回報設定", "automation_id": "win_1"},
        ],
    }
    assert not efp_payload_opens_uia_hub(efp)

    args = _element_from_point_args(efp)
    assert "name" not in args
    assert "value" not in args
    assert args["efp_control_type"] == "button"
    assert args["efp_toggle_state"] == "on"
    assert len(args["parents"]) == 2
    assert _recorded_efp_sidecar_present(
        None,
        None,
        args["parents"],
        args["efp_control_type"],
        args["efp_toggle_state"],
    )


def test_empty_label_efp_verify_passes_with_different_automation_id_and_toggle_state() -> None:
    recorded_parents = [
        {"control_type": "pane", "name": "有效時間", "automation_id": "old_id"},
        {"control_type": "window", "name": "資產回報設定", "automation_id": "old_win"},
    ]
    live_parents = [
        {"control_type": "pane", "name": "有效時間", "automation_id": "different_id"},
        {"control_type": "window", "name": "資產回報設定", "automation_id": "different_win"},
    ]
    ok = _efp_identity_and_parents_agree_at(
        1092,
        432,
        recorded_efp_parents=recorded_parents,
        recorded_efp_control_type="button",
        recorded_efp_toggle_state="on",
        parents_probe_fn=lambda _x, _y: live_parents,
        leaf_meta_probe_fn=lambda _x, _y: {
            "control_type": "button",
            "toggle_state": "off",
        },
        require_name_value=False,
    )
    assert ok is True


def test_empty_label_efp_verify_vetoes_on_parents_control_type_or_missing_toggle() -> None:
    recorded_parents = [
        {"control_type": "pane", "name": "有效時間"},
    ]
    # Wrong parents
    assert (
        _efp_identity_and_parents_agree_at(
            1092,
            432,
            recorded_efp_parents=recorded_parents,
            recorded_efp_control_type="button",
            recorded_efp_toggle_state="on",
            parents_probe_fn=lambda _x, _y: [{"control_type": "pane", "name": "其他區塊"}],
            leaf_meta_probe_fn=lambda _x, _y: {"control_type": "button", "toggle_state": "on"},
            require_name_value=False,
        )
        is False
    )
    # Wrong control_type
    assert (
        _efp_identity_and_parents_agree_at(
            1092,
            432,
            recorded_efp_parents=recorded_parents,
            recorded_efp_control_type="button",
            recorded_efp_toggle_state="on",
            parents_probe_fn=lambda _x, _y: recorded_parents,
            leaf_meta_probe_fn=lambda _x, _y: {"control_type": "text", "toggle_state": "on"},
            require_name_value=False,
        )
        is False
    )
    # Missing TogglePattern on live leaf
    assert (
        _efp_identity_and_parents_agree_at(
            1092,
            432,
            recorded_efp_parents=recorded_parents,
            recorded_efp_control_type="button",
            recorded_efp_toggle_state="on",
            parents_probe_fn=lambda _x, _y: recorded_parents,
            leaf_meta_probe_fn=lambda _x, _y: {"control_type": "button"},
            require_name_value=False,
        )
        is False
    )


def test_efp_control_type_miss_rescued_by_tree_fallback_when_overlapping() -> None:
    recorded_parents = [
        {"control_type": "pane", "name": "密碼|Textbox|txt_Password"},
        {"name": "登入系統|Form|wmLogin"},
    ]
    # Overlapping tree_item wins ElementFromPoint, but UIA tree has matching input at (976, 443)
    assert (
        _efp_identity_and_parents_agree_at(
            976,
            443,
            recorded_efp_parents=recorded_parents,
            recorded_efp_control_type="input",
            parents_probe_fn=lambda _x, _y: recorded_parents,
            leaf_meta_probe_fn=lambda _x, _y: {"control_type": "tree_item"},
            tree_match_fn=lambda _x, _y, **_kw: True,
            require_name_value=False,
        )
        is True
    )
    # Still rejects when tree fallback finds no matching control at (976, 443)
    assert (
        _efp_identity_and_parents_agree_at(
            976,
            443,
            recorded_efp_parents=recorded_parents,
            recorded_efp_control_type="input",
            parents_probe_fn=lambda _x, _y: recorded_parents,
            leaf_meta_probe_fn=lambda _x, _y: {"control_type": "tree_item"},
            tree_match_fn=lambda _x, _y, **_kw: False,
            require_name_value=False,
        )
        is False
    )


def test_idle_empty_label_button_latches_and_reuses_for_press(tmp_path) -> None:
    from src.recorder.capture import RecordingSession

    session = RecordingSession(runs_root=tmp_path)
    idle_button = {
        "bbox": [1080, 419, 24, 26],
        "control_type": "button",
        "toggle_state": "on",
        "parents": [{"control_type": "pane", "name": "有效時間"}],
    }
    idle_group = {
        "bbox": [120, 174, 1515, 605],
        "control_type": "group",
    }
    assert session._efp_payload_usable(idle_button) is True
    assert session._idle_efp_reusable_for_press(idle_button, None) is True
    assert session._efp_payload_usable(idle_group) is False
    assert session._idle_efp_reusable_for_press(idle_group, None) is False

    session._idle_efp_payload = idle_button
    session._idle_efp_cursor_xy = (1090, 429)
    latched = session._idle_efp_payload_near_press_locked(1090, 429)
    assert latched == idle_button

