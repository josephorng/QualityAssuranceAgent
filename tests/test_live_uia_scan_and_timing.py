"""Live UIA input scan gating and superseded-pass timing accounting."""

from __future__ import annotations

import cua_mcp.select_mouse_target as smt


def test_scan_skipped_for_button_target() -> None:
    needed, reason = smt._live_uia_scan_needed(
        "（UIA）「電腦資產|LeftMenu|Asset_PC」按鈕", ["在「組織資訊」文字的上面"], "button"
    )
    assert needed is False
    assert reason == "control_type=button"


def test_scan_needed_for_input_scrollbar_and_ambiguous() -> None:
    assert smt._live_uia_scan_needed("x", None, "input")[0] is True
    assert smt._live_uia_scan_needed("x", None, "scrollbar")[0] is True
    assert smt._live_uia_scan_needed("「搜尋」輸入欄", None, None)[0] is True
    assert smt._live_uia_scan_needed("「垂直」滾動條", None, None)[0] is True
    assert smt._live_uia_scan_needed("x", None, "button", track_percent=50)[0] is True
    assert smt._live_uia_scan_needed("「確定」", None, None)[0] is True


def test_scan_skipped_for_text_or_icon_without_control_type() -> None:
    needed, _ = smt._live_uia_scan_needed("「電腦資產」文字", None, None)
    assert needed is False


def test_scan_kwargs_only_when_skipping() -> None:
    assert smt._live_uia_scan_kwargs(True) == {}
    assert smt._live_uia_scan_kwargs(False) == {"live_uia_scan": False}


def test_timing_includes_superseded_passes() -> None:
    acc: dict = {}
    smt._fold_prior_vision_pass(
        acc, {"yolo_s": 2.0, "uia_input_s": 5.35}, 0.2, label="t"
    )
    timing = smt._build_move_mouse_timing(
        total_s=24.0,
        capture_s=0.2,
        vision={"yolo_s": 5.9, "uia_input_s": 0.0, "uia_first_s": 10.0},
        parse_s=0.0,
        select_s=0.0,
        prior_passes=acc,
    )
    assert timing["vision_passes"] == 2
    assert timing["yolo_s"] == 7.9
    assert timing["uia_input_s"] == 5.35
    assert timing["capture_s"] == 0.4
    # capture .4 + uia_first 10 + pass1 wall 5.35 + pass2 wall 5.9 = 21.65
    assert abs(timing["other_s"] - (24.0 - 21.65)) < 0.01
    assert timing["phases"][-1]["name"] == "select"
