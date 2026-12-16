"""Scrollbar RangeValue instruction preserve + YOLO twin promotion."""

from __future__ import annotations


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
