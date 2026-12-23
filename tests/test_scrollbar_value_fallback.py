"""Scrollbar RangeValue instruction preserve + YOLO twin promotion."""

from __future__ import annotations
from package_patch import patch_package_global


def test_ocr_fallback_keeps_scrollbar_metric_rejects_text_cursor_twin() -> None:
    from cua_mcp.select_mouse_target import (
        _instruction_is_scrollbar_metric_hub,
        _ocr_fallback_keeps_scrollbar_metric,
    )

    original = "（UIA）滾動條的47%處"
    twin = "（YOLO+OCR）「文字游標」圖示"
    assert _instruction_is_scrollbar_metric_hub(original) is True
    assert _ocr_fallback_keeps_scrollbar_metric(original, twin) is False
    assert _ocr_fallback_keeps_scrollbar_metric(
        original, "（YOLO+OCR）滾動條的47%處"
    ) is True
    assert _instruction_is_scrollbar_metric_hub("（UIA）滾動條的值470處") is True
    assert _ocr_fallback_keeps_scrollbar_metric(
        "「儲存」文字", twin
    ) is True


def test_promote_scrollbar_track_candidate_moves_bar_to_primary() -> None:
    from src.recorder.vision_context import _promote_scrollbar_track_candidate

    candidates = [
        {
            "bbox": [1167, 635, 5, 11],
            "center": [1169, 640],
            "class_name": "element",
            "text": None,
        },
        {
            "bbox": [1735, 46, 20, 800],
            "center": [1745, 446],
            "class_name": "scrollbar",
            "text": None,
        },
    ]
    track = {
        "bbox": [1735, 46, 20, 800],
        "axis": "vertical",
        "percent": 47,
        "anchor_class": "scrollbar",
    }
    promoted = _promote_scrollbar_track_candidate(candidates, track)
    assert promoted[0]["class_name"] == "scrollbar"
    assert promoted[0]["bbox"] == [1735, 46, 20, 800]
    assert promoted[1]["class_name"] == "element"


def test_signal_verify_fields_copies_scroll_source() -> None:
    from src.recorder.verify_signals import (
        SCROLL_SOURCE_RANGE_VALUE,
        SCROLL_SOURCE_VALUE_PATTERN,
        signal_verify_fields,
    )

    fields = signal_verify_fields(
        {
            "scroll": {"vertical": 470.0},
            "scroll_source": SCROLL_SOURCE_RANGE_VALUE,
        },
        {
            "scroll": {"vertical": 890.0},
            "scroll_source": SCROLL_SOURCE_RANGE_VALUE,
        },
        kind="drag",
    )
    assert fields["scroll"] == {"vertical": 890.0}
    assert fields["scroll_source"] == SCROLL_SOURCE_RANGE_VALUE

    value_fields = signal_verify_fields(
        {
            "scroll": {"vertical": 42.0},
            "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
        },
        {
            "scroll": {"vertical": 21.0},
            "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
        },
        kind="drag",
    )
    assert value_fields["scroll"] == {"vertical": 21.0}
    assert value_fields["scroll_source"] == SCROLL_SOURCE_VALUE_PATTERN

    click_fields = signal_verify_fields(
        {
            "scroll": {"horizontal": 2088.0},
            "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
        },
        {
            "scroll": {"horizontal": 1400.0},
            "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
        },
        kind="click",
    )
    assert click_fields["scroll"] == {"horizontal": 1400.0}
    assert click_fields["scroll_source"] == SCROLL_SOURCE_VALUE_PATTERN


def test_signal_verify_fields_hold_asserts_changed_scroll() -> None:
    from src.recorder.verify_signals import (
        SCROLL_SOURCE_VALUE_PATTERN,
        signal_verify_fields,
    )

    before = {
        "scroll": {"vertical": 10.0},
        "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
    }
    after = {
        "scroll": {"vertical": 16.0},
        "scroll_source": SCROLL_SOURCE_VALUE_PATTERN,
    }
    fields = signal_verify_fields(before, after, kind="hold")
    assert fields["scroll"] == {"vertical": 16.0}
    assert fields["scroll_source"] == SCROLL_SOURCE_VALUE_PATTERN
    # Hold gets only the scroll block, never click-only fields.
    assert "click_window" not in fields
    assert "focused" not in fields


def test_signal_verify_fields_scroll_gesture_asserts_small_or_zero_move() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    before = {"scroll": {"vertical": 10.0}}
    small = {"scroll": {"vertical": 10.2}}
    same = {"scroll": {"vertical": 10.0}}
    for kind in ("click", "hold"):
        assert "scroll" not in signal_verify_fields(before, small, kind=kind)
        assert "scroll" not in signal_verify_fields(before, same, kind=kind)
        assert signal_verify_fields(
            before,
            small,
            kind=kind,
            scroll_gesture=True,
            scroll_gesture_axes=["vertical"],
        )["scroll"] == {"vertical": 10.2}
        assert signal_verify_fields(
            before,
            same,
            kind=kind,
            scroll_gesture=True,
            scroll_gesture_axes=["vertical"],
        )["scroll"] == {"vertical": 10.0}


def test_signal_verify_fields_scroll_gesture_limits_axes_and_needs_after() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    both = {"scroll": {"vertical": 10.0, "horizontal": 5.0}}
    fields = signal_verify_fields(
        both,
        dict(both),
        kind="click",
        scroll_gesture=True,
        scroll_gesture_axes=["horizontal"],
    )
    assert fields["scroll"] == {"horizontal": 5.0}

    # No after reading: a failed read is not "unchanged".
    assert "scroll" not in signal_verify_fields(
        both,
        {"foreground": {"title": "x"}},
        kind="click",
        scroll_gesture=True,
        scroll_gesture_axes=["vertical"],
    )
    # Axes unknown and ambiguous: no guess.
    assert "scroll" not in signal_verify_fields(
        both, dict(both), kind="click", scroll_gesture=True
    )
    # Axes unknown, one axis read: use it.
    assert signal_verify_fields(
        {"scroll": {"vertical": 3.0}},
        {"scroll": {"vertical": 3.0}},
        kind="click",
        scroll_gesture=True,
    )["scroll"] == {"vertical": 3.0}
    # The flag never applies to non-pointer kinds.
    assert "scroll" not in signal_verify_fields(
        both, dict(both), kind="text_input", scroll_gesture=True
    )


_EXPLORER_FG = {
    "class_name": "CabinetWClass",
    "title": "常用 - 檔案總管",
    "process_name": "explorer.exe",
}
_QUICK_ACCESS_FOCUS = {"name": "快速存取", "value": "", "control_type": "group"}


def _explorer_signals(vertical: float, **extra: object) -> dict[str, object]:
    """Signals shaped like recording event_003 (EFP saw ``list``, not a bar)."""
    sample: dict[str, object] = {
        "foreground": dict(_EXPLORER_FG),
        "focused": dict(_QUICK_ACCESS_FOCUS),
        "point_window": dict(_EXPLORER_FG),
        "scroll": {"vertical": vertical},
        "scroll_source": "scroll_pattern",
    }
    sample.update(extra)
    return sample


def test_read_uia_for_click_reads_scroll_like_the_before_sample(monkeypatch) -> None:
    from src.recorder.verify_signals import read_uia_for_kind

    calls: list[dict[str, object]] = []

    def _fields(**kwargs: object) -> dict[str, object]:
        calls.append(dict(kwargs))
        return {}

    patch_package_global(monkeypatch, "src.recorder.verify_signals.read_uia_fields", _fields)
    assert read_uia_for_kind("click", (1434, 180)) == {}
    assert calls[0]["want_scroll"] is True
    assert calls[0]["want_focused"] is True


def test_click_scroll_moved_without_efp_scrollbar_is_asserted() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    fields = signal_verify_fields(
        _explorer_signals(0.0),
        _explorer_signals(65.4),
        kind="click",
    )
    assert fields["scroll"] == {"vertical": 65.4}
    assert fields["scroll_source"] == "scroll_pattern"


def test_click_scroll_unchanged_is_not_asserted() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    # event_003: the thumb was already at the top, so nothing moved.
    fields = signal_verify_fields(
        _explorer_signals(0.0),
        _explorer_signals(0.0),
        kind="click",
    )
    assert "scroll" not in fields
    assert "scroll_source" not in fields


def test_click_scroll_move_with_focus_change_is_not_asserted() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    moved_focus = dict(_QUICK_ACCESS_FOCUS, name="ss.txt", control_type="list_item")
    fields = signal_verify_fields(
        _explorer_signals(0.0),
        _explorer_signals(30.0, focused=moved_focus),
        kind="click",
    )
    assert "scroll" not in fields

    # Only the control type differs: still a focus move.
    retyped = dict(_QUICK_ACCESS_FOCUS, control_type="list_item")
    assert "scroll" not in signal_verify_fields(
        _explorer_signals(0.0),
        _explorer_signals(30.0, focused=retyped),
        kind="click",
    )


def test_click_scroll_move_with_foreground_or_window_change_is_not_asserted() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    other = {
        "class_name": "Chrome_WidgetWin_1",
        "title": "Next page",
        "process_name": "chrome.exe",
    }
    navigated = signal_verify_fields(
        _explorer_signals(40.0),
        _explorer_signals(0.0, foreground=other),
        kind="click",
    )
    assert "foreground" in navigated
    assert "scroll" not in navigated

    new_point = signal_verify_fields(
        _explorer_signals(40.0),
        _explorer_signals(0.0, point_window=other),
        kind="click",
    )
    assert "click_window" in new_point
    assert "scroll" not in new_point


def test_click_scroll_move_without_focus_reading_is_still_asserted() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    before = _explorer_signals(0.0)
    after = _explorer_signals(65.4)
    before.pop("focused")
    after.pop("focused")
    assert signal_verify_fields(before, after, kind="click")["scroll"] == {
        "vertical": 65.4
    }


def test_scroll_gesture_click_ignores_the_side_effect_guards() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    moved_focus = dict(_QUICK_ACCESS_FOCUS, name="ss.txt", control_type="list_item")
    fields = signal_verify_fields(
        _explorer_signals(10.0),
        _explorer_signals(10.0, focused=moved_focus),
        kind="click",
        scroll_gesture=True,
        scroll_gesture_axes=["vertical"],
    )
    assert fields["scroll"] == {"vertical": 10.0}


def test_window_verify_from_debug_scroll_gesture_round_trip() -> None:
    from src.recorder.window_snapshot import (
        window_verify_from_debug,
        window_verify_satisfied,
    )

    debug = {
        "signal_kind": "hold",
        "signals_before": {"scroll": {"vertical": 40.0}},
        "signals_after": {"scroll": {"vertical": 40.0}},
        "scroll_gesture": True,
        "scroll_gesture_axes": ["vertical"],
    }
    predicate = window_verify_from_debug(debug)
    assert predicate["scroll"] == {"vertical": 40.0}
    ok, _reason = window_verify_satisfied(
        predicate, {}, live_after={"scroll": {"vertical": 40.0}}
    )
    assert ok is True
    ok, reason = window_verify_satisfied(
        predicate, {}, live_after={"scroll": {"vertical": 60.0}}
    )
    assert ok is False
    assert "scroll" in reason
    plain = {k: v for k, v in debug.items() if not k.startswith("scroll_gesture")}
    assert "scroll" not in window_verify_from_debug(plain)


_AGENT_FG = {
    "class_name": "TkTopLevel",
    "title": "電腦使用代理",
    "process_name": "python.exe",
}


def _uia_leaf_over_bar_vision() -> dict[str, object]:
    """Vision shaped like event_002: UIA list item outranks the YOLO bar."""
    bar = {
        "bbox": [1423, 125, 22, 879],
        "center": [1434, 564],
        "class_id": 3,
        "class_name": "scrollbar",
        "text": None,
        "icons": None,
    }
    leaf = {
        "bbox": [339, 470, 1101, 56],
        "center": [889, 498],
        "class_id": 0,
        "class_name": "text",
        "text": "Video Project.clipchamp",
        "icons": None,
        "source": "uia_efp",
        "uia_control_type": "list_item",
    }
    return {
        "local_cursor": [1431, 500],
        "vision_path": "uia",
        "candidates": [leaf, bar],
        "candidate_text": "",
        "scrollbar_track": {
            "bbox": [1423, 125, 22, 879],
            "axis": "vertical",
            "percent": 43,
            "anchor_class": "scrollbar",
        },
    }


def _track_click_event():
    from src.recorder.models import RecordedEvent

    return RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="click",
        cursor_xy=(1431, 500),
        button="left",
        screenshot_path="",
    )


def test_track_click_becomes_drag_when_uia_leaf_outranks_scrollbar() -> None:
    from src.recorder.analyze import _finish_scrollbar_track_click_drag

    vision = _uia_leaf_over_bar_vision()
    got = _finish_scrollbar_track_click_drag(
        _track_click_event(),
        vision,
        signals_before=_explorer_signals(13.9),
        signals_after=_explorer_signals(27.8),
        include_nearby=False,
    )
    assert got == "（YOLO+OCR）從滾動條的13.9%處拖到27.8%處"
    # The caller's vision is not mutated.
    assert vision["candidates"][0]["class_name"] == "text"


def test_track_click_with_focus_move_stays_a_click() -> None:
    from src.recorder.analyze import _finish_scrollbar_track_click_drag

    moved_focus = dict(_QUICK_ACCESS_FOCUS, name="ss.txt", control_type="list_item")
    got = _finish_scrollbar_track_click_drag(
        _track_click_event(),
        _uia_leaf_over_bar_vision(),
        signals_before=_explorer_signals(13.9),
        signals_after=_explorer_signals(27.8, focused=moved_focus),
        include_nearby=False,
    )
    assert got is None


def test_track_click_without_scroll_change_stays_a_click() -> None:
    from src.recorder.analyze import _finish_scrollbar_track_click_drag

    got = _finish_scrollbar_track_click_drag(
        _track_click_event(),
        _uia_leaf_over_bar_vision(),
        signals_before=_explorer_signals(13.9),
        signals_after=_explorer_signals(13.9),
        include_nearby=False,
    )
    assert got is None


def test_track_click_click_outside_bar_stays_a_click() -> None:
    from src.recorder.analyze import _finish_scrollbar_track_click_drag

    vision = _uia_leaf_over_bar_vision()
    vision["local_cursor"] = [900, 500]
    got = _finish_scrollbar_track_click_drag(
        _track_click_event(),
        vision,
        signals_before=_explorer_signals(13.9),
        signals_after=_explorer_signals(27.8),
        include_nearby=False,
    )
    assert got is None


def test_scroll_assert_survives_recorder_window_before_sample() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    before = _explorer_signals(
        0.0,
        foreground=dict(_AGENT_FG),
        focused={"name": "桌面 1", "value": "", "control_type": "pane"},
    )
    after = _explorer_signals(13.9)
    fields = signal_verify_fields(before, after, kind="click")
    assert fields["scroll"] == {"vertical": 13.9}
    assert fields["foreground"] == _EXPLORER_FG


def test_scroll_not_asserted_when_real_foreground_changes() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    other = {
        "class_name": "Chrome_WidgetWin_1",
        "title": "Before",
        "process_name": "chrome.exe",
    }
    fields = signal_verify_fields(
        _explorer_signals(0.0, foreground=other),
        _explorer_signals(13.9),
        kind="click",
    )
    assert "scroll" not in fields
