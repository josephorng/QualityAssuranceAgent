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
