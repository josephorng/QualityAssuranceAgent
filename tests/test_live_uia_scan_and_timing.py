"""Live UIA input scan gating and superseded-pass timing accounting."""

from __future__ import annotations

import cua_mcp.select_mouse_target as smt
from package_patch import patch_package_global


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


# --- YOLO prefetch ---------------------------------------------------------


def _fake_yolo(calls: list):
    import numpy as np

    def _run(bgr, **kwargs):
        calls.append((bgr.shape[:2], kwargs.get("enhance_roi")))
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    return _run


def test_should_prefetch_yolo_truth_table() -> None:
    base = dict(
        enabled=True,
        has_crop=True,
        ocr_fallback_present=True,
        skip_subtarget=False,
        constellation_joint=False,
    )
    assert smt._should_prefetch_yolo(**base) is True
    assert smt._should_prefetch_yolo(**{**base, "enabled": False}) is False
    assert smt._should_prefetch_yolo(**{**base, "has_crop": False}) is False
    assert smt._should_prefetch_yolo(**{**base, "ocr_fallback_present": False}) is False
    assert smt._should_prefetch_yolo(**{**base, "skip_subtarget": True}) is False
    # Constellation pass runs YOLO even without a subtarget fallback.
    assert (
        smt._should_prefetch_yolo(
            **{**base, "ocr_fallback_present": False, "constellation_joint": True}
        )
        is True
    )


def test_subtarget_skip_flags() -> None:
    common = dict(
        offset_dx=0,
        offset_dy=0,
        instruction_text="x",
        recorded_efp_name="n",
        recorded_efp_value="",
        hub_source="uia_efp",
    )
    assert smt._subtarget_skip_flags(**common, control_type_token="button") == (
        False, False, False, False,
    )
    # Index 2 is require_ocr_input: inputs run the subtarget pass, OCR-gated.
    assert smt._subtarget_skip_flags(**common, control_type_token="input")[2] is True
    assert (
        smt._subtarget_skip_flags(**common, control_type_token="combo_box")[2] is True
    )
    offset_input = {**common, "offset_dx": 5}
    assert (
        smt._subtarget_skip_flags(**offset_input, control_type_token="input")[2]
        is False
    )
    assert (
        smt._subtarget_skip_flags(**common, control_type_token="scrollbar")[3] is True
    )
    empty = {**common, "recorded_efp_name": "", "offset_dx": 5}
    flags = smt._subtarget_skip_flags(**empty, control_type_token="button")
    assert flags[0] is True and flags[1] is True


def test_yolo_prefetch_enabled_env(monkeypatch) -> None:
    monkeypatch.delenv("CUA_YOLO_PREFETCH", raising=False)
    assert smt._yolo_prefetch_enabled() is True
    monkeypatch.setenv("CUA_YOLO_PREFETCH", "0")
    assert smt._yolo_prefetch_enabled() is False


def test_yolo_prefetch_hit_and_miss(monkeypatch) -> None:
    import numpy as np

    calls: list = []
    patch_package_global(monkeypatch, smt, "run_yolo_onnx_end2end", _fake_yolo(calls))
    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    pf = smt._YoloPrefetch(bgr, (10, 20, 50, 40), 0.25)
    assert pf.matches(bgr, (10, 20, 50, 40), 0.25)
    assert not pf.matches(bgr.copy(), (10, 20, 50, 40), 0.25)
    assert not pf.matches(bgr, (0, 0, 50, 40), 0.25)
    assert not pf.matches(bgr, (10, 20, 50, 40), 0.5)
    pf.take()
    assert calls == [((40, 50), None)]
    fields = pf.timing_fields()
    assert fields["yolo_prefetch_used"] is True
    assert fields["yolo_overlap_saved_s"] >= 0.0


def test_detect_uses_prefetch_instead_of_inline_yolo(monkeypatch) -> None:
    import numpy as np

    calls: list = []
    patch_package_global(monkeypatch, smt, "run_yolo_onnx_end2end", _fake_yolo(calls))
    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = (10, 20, 50, 40)
    pf = smt._YoloPrefetch(bgr, crop, smt.DEFAULT_CONF_YOLOV26_END2END)
    out = smt._detect_mouse_targets_from_bgr(
        bgr,
        yolo_crop_roi=crop,
        yolo_prefetch=pf,
        refine_with_uia=False,
    )
    assert out == []
    assert len(calls) == 1  # only the prefetch thread ran YOLO
    assert pf.hits == 1


def test_detect_falls_back_inline_on_mismatch_and_failure(monkeypatch) -> None:
    import numpy as np

    calls: list = []
    patch_package_global(monkeypatch, smt, "run_yolo_onnx_end2end", _fake_yolo(calls))
    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    crop = (10, 20, 50, 40)
    pf = smt._YoloPrefetch(bgr, crop, smt.DEFAULT_CONF_YOLOV26_END2END)
    pf.take()
    calls.clear()
    # Different frame object -> mismatch -> inline YOLO.
    other = bgr.copy()
    smt._detect_mouse_targets_from_bgr(
        other, yolo_crop_roi=crop, yolo_prefetch=pf, refine_with_uia=False
    )
    assert len(calls) == 1

    # Prefetch whose worker failed -> inline fallback.
    def _boom(*_a, **_k):
        raise RuntimeError("triton down")

    patch_package_global(monkeypatch, smt, "run_yolo_onnx_end2end", _boom)
    bad = smt._YoloPrefetch(bgr, crop, smt.DEFAULT_CONF_YOLOV26_END2END)
    assert isinstance(bad._future.exception(timeout=5), RuntimeError)
    patch_package_global(monkeypatch, smt, "run_yolo_onnx_end2end", _fake_yolo(calls))
    calls.clear()
    smt._detect_mouse_targets_from_bgr(
        bgr, yolo_crop_roi=crop, yolo_prefetch=bad, refine_with_uia=False
    )
    assert len(calls) == 1


def test_prefetch_kwargs_helper() -> None:
    assert smt._yolo_prefetch_kwargs(None) == {}
    sentinel = object()
    assert smt._yolo_prefetch_kwargs(sentinel) == {"yolo_prefetch": sentinel}