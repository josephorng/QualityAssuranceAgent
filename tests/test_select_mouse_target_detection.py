"""select_mouse_target tests: class ids, YOLO/OCR detection, vision plans, and the UIA-first EFP path."""

from __future__ import annotations

from pathlib import Path

import pytest

from cua_mcp.select_mouse_target import (
    _mouse_vision_plan,
)
from cua_mcp.yolo_onnx import (
    MOUSE_TARGET_CLASS_IDS,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global
from select_mouse_target_support import (
    _install_cached_detect_fakes,
    _patch_detect_passthrough,
    _pattern_bgr,
    _scrollbar_track_probe,
)


def test_mouse_target_class_ids() -> None:
    assert MOUSE_TARGET_CLASS_IDS == frozenset({
        YOLO_CLASS_TEXT,
        YOLO_CLASS_ELEMENT,
        YOLO_CLASS_INPUT,
        YOLO_CLASS_SCROLLBAR,
    })


def test_mouse_vision_plan_text_only_skips_icon_ocr() -> None:
    """Undirected text neighbors stay text-OCR-only; UIA refine stays on."""
    plan = _mouse_vision_plan("「類型」文字", nearby_objects=["「修改日期」文字"])
    assert plan.ocr_class_ids == frozenset({YOLO_CLASS_TEXT})
    assert plan.refine_with_uia is True


def test_mouse_vision_plan_directed_text_landmarks_ocr_both_classes() -> None:
    """Directed landmarks force element OCR so a same-place icon can be clicked."""
    plan = _mouse_vision_plan(
        "「類型」文字",
        nearby_objects=["在「修改日期」文字的下面"],
    )
    assert plan.ocr_class_ids == frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    assert plan.refine_with_uia is True


def test_mouse_vision_plan_icon_only() -> None:
    plan = _mouse_vision_plan("「資料夾」圖示", nearby_objects=["「Edge」圖示"])
    assert plan.ocr_class_ids == frozenset({YOLO_CLASS_ELEMENT})
    assert plan.refine_with_uia is True


def test_mouse_vision_plan_input_keeps_uia_refine_skips_ocr() -> None:
    plan = _mouse_vision_plan("輸入欄")
    assert plan.ocr_class_ids == frozenset()
    assert plan.refine_with_uia is True


def test_mouse_vision_plan_text_near_input_ocr_text_and_refine() -> None:
    plan = _mouse_vision_plan(
        "「搜尋」文字",
        nearby_objects=["在輸入欄的裡面"],
    )
    # Directed landmark → both OCR streams; UIA refine always on.
    assert plan.ocr_class_ids == frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    assert plan.refine_with_uia is True


def test_mouse_vision_plan_mixed_text_and_icon() -> None:
    plan = _mouse_vision_plan(
        "「A」圖示",
        nearby_objects=["「B」文字"],
    )
    assert plan.ocr_class_ids == frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    assert plan.refine_with_uia is True


def test_mouse_vision_plan_ambiguous_keeps_both_ocr() -> None:
    plan = _mouse_vision_plan("移到目標")
    assert plan.ocr_class_ids == frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT})
    assert plan.refine_with_uia is True


def test_detect_skips_element_ocr_when_plan_is_text_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr

    bgr = np.zeros((40, 40, 3), dtype=np.uint8)
    xyxy = np.asarray([[1, 1, 10, 10], [15, 15, 25, 25]], dtype=np.float32)
    scores = np.asarray([0.9, 0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT], dtype=np.int32)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )

    ocr_calls: list[list[tuple[int, int, int, int]]] = []

    def fake_ocr(bgr_img, boxes, *, mode=None, **_kwargs):
        ocr_calls.append(list(boxes))
        return [["類型"] for _ in boxes]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("line refine should skip")),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._retry_empty_unknown_icon_ocr",
        lambda bgr_img, candidates: (_ for _ in ()).throw(
            AssertionError("icon OCR retry should skip")
        ),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.fit_scrollbar_bboxes_to_arrow_controls",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.create_scrollbars_from_arrow_pairs",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.drop_scrollbars_without_arrow_ends",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_overlapping_scrollbars",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.relabel_caption_button_detections",
        lambda cands, **_k: cands,
    )

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        ocr_class_ids=frozenset({YOLO_CLASS_TEXT}),
        refine_with_uia=False,
    )
    assert len(ocr_calls) == 1
    assert len(ocr_calls[0]) == 1
    assert all(d.class_name == "text" for d in dets)
    assert dets[0].text == "類型"


def test_assign_reused_ocr_texts_accepts_one_pixel_box_shift() -> None:
    from cua_mcp.geometry import iou_xywh
    from cua_mcp.select_mouse_target import _OcrFrameEntry, _assign_reused_ocr_texts

    image = _pattern_bgr(40, 60)
    previous = (10, 10, 20, 16)
    shifted = (11, 10, 20, 16)
    assert iou_xywh(previous, shifted) >= 0.85
    reused = _assign_reused_ocr_texts(
        image,
        [_OcrFrameEntry(bbox=previous, mode="text", text=("Keep",))],
        image,
        [shifted],
        ["text"],
    )
    assert reused == [["Keep"]]


def test_assign_reused_ocr_texts_rejects_changed_pixel_low_iou_and_mode() -> None:
    from cua_mcp.geometry import iou_xywh
    from cua_mcp.select_mouse_target import _OcrFrameEntry, _assign_reused_ocr_texts

    image = _pattern_bgr(40, 80)
    box = (10, 10, 20, 16)
    entry = _OcrFrameEntry(bbox=box, mode="text", text=("Keep",))

    changed = image.copy()
    changed[18, 18] = (9, 8, 7)
    assert _assign_reused_ocr_texts(image, [entry], changed, [box], ["text"]) == [None]

    distant = (40, 10, 20, 16)
    assert iou_xywh(box, distant) < 0.85
    assert _assign_reused_ocr_texts(image, [entry], image, [distant], ["text"]) == [None]

    assert _assign_reused_ocr_texts(image, [entry], image, [box], ["icon"]) == [None]


def test_assign_reused_ocr_texts_gives_one_previous_box_to_one_new_box() -> None:
    from cua_mcp.geometry import iou_xywh
    from cua_mcp.select_mouse_target import _OcrFrameEntry, _assign_reused_ocr_texts

    image = _pattern_bgr(40, 80)
    previous = (10, 10, 40, 20)
    exact = previous
    shifted = (12, 10, 40, 20)
    assert iou_xywh(previous, exact) >= iou_xywh(previous, shifted) >= 0.85
    reused = _assign_reused_ocr_texts(
        image,
        [_OcrFrameEntry(bbox=previous, mode="text", text=("Only",))],
        image,
        [shifted, exact],
        ["text", "text"],
    )
    assert reused == [None, ["Only"]]


def test_detect_reuses_ocr_when_box_shifts_one_pixel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import (
        _detect_mouse_targets_from_bgr,
        clear_ocr_frame_cache,
    )

    clear_ocr_frame_cache()
    image = _pattern_bgr(80, 80)
    first = np.asarray([[10, 10, 30, 26]], dtype=np.float32)
    second = np.asarray([[11, 10, 31, 26], [10, 50, 26, 66]], dtype=np.float32)
    ocr_calls: list[list[tuple[int, int, int, int]]] = []
    labels = {"text": "Keep"}

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        copied = [tuple(int(v) for v in box) for box in boxes]
        ocr_calls.append(copied)
        texts = []
        for box in copied:
            texts.append(["New"] if box[1] >= 40 else [labels["text"]])
        return texts

    pending = [first, second]

    def fake_yolo(*_args, **_kwargs):
        xyxy = pending.pop(0)
        scores = np.ones((len(xyxy),), dtype=np.float32)
        class_ids = np.full((len(xyxy),), YOLO_CLASS_TEXT, dtype=np.int32)
        return xyxy, scores, class_ids

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        fake_yolo,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )

    kwargs = {
        "ocr_class_ids": frozenset({YOLO_CLASS_TEXT}),
        "refine_with_uia": False,
        "ocr_cache_key": 1,
    }
    first_timing: dict = {}
    second_timing: dict = {}
    first_dets = _detect_mouse_targets_from_bgr(image, timing_out=first_timing, **kwargs)
    second_dets = _detect_mouse_targets_from_bgr(image, timing_out=second_timing, **kwargs)

    assert first_dets[0].text == "Keep"
    assert [det.text for det in second_dets] == ["Keep", "New"]
    assert len(ocr_calls) == 2
    assert all(box[1] >= 40 for box in ocr_calls[1])
    assert first_timing["ocr_reused"] == 0
    assert first_timing["ocr_fresh"] == 1
    assert second_timing["ocr_reused"] == 1
    assert second_timing["ocr_fresh"] == 1
    clear_ocr_frame_cache()


def test_detect_without_cache_key_always_runs_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import (
        _detect_mouse_targets_from_bgr,
        clear_ocr_frame_cache,
    )

    clear_ocr_frame_cache()
    image = _pattern_bgr(40, 40)
    xyxy = np.asarray([[8, 8, 24, 24]], dtype=np.float32)
    ocr_calls: list[list[tuple[int, int, int, int]]] = []
    labels = {"text": "Fresh"}
    _install_cached_detect_fakes(monkeypatch, [xyxy, xyxy, xyxy], ocr_calls, labels)
    common = {
        "ocr_class_ids": frozenset({YOLO_CLASS_TEXT}),
        "refine_with_uia": False,
    }

    seeded = _detect_mouse_targets_from_bgr(image, ocr_cache_key=3, **common)
    assert seeded[0].text == "Fresh"
    assert len(ocr_calls) == 1

    labels["text"] = "Other"
    uncached = _detect_mouse_targets_from_bgr(image, **common)
    assert uncached[0].text == "Other"
    assert len(ocr_calls) == 2

    again = _detect_mouse_targets_from_bgr(image, ocr_cache_key=3, **common)
    assert again[0].text == "Fresh"
    assert len(ocr_calls) == 2
    clear_ocr_frame_cache()


def test_recognize_ocr_boxes_keeps_entries_outside_this_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp.select_mouse_target import _recognize_ocr_boxes, clear_ocr_frame_cache

    clear_ocr_frame_cache()
    image = _pattern_bgr(80, 80)
    box_a = (10, 10, 20, 16)
    box_b = (10, 50, 16, 16)
    calls: list[list[tuple[int, int, int, int]]] = []

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        copied = [tuple(int(v) for v in box) for box in boxes]
        calls.append(copied)
        return [["A"] if box[1] < 40 else ["B"] for box in copied]

    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target._ocr_boxes_on_bgr", fake_ocr)

    first, reused, fresh = _recognize_ocr_boxes(
        image, [box_a, box_b], ["text", "text"], cache_key=7
    )
    assert first == [["A"], ["B"]]
    assert (reused, fresh) == (0, 2)

    second, reused, fresh = _recognize_ocr_boxes(
        image, [box_b], ["text"], cache_key=7
    )
    assert second == [["B"]]
    assert (reused, fresh) == (1, 0)
    assert len(calls) == 1

    third, reused, fresh = _recognize_ocr_boxes(
        image, [box_a, box_b], ["text", "text"], cache_key=7
    )
    assert third == [["A"], ["B"]]
    assert (reused, fresh) == (2, 0)
    assert len(calls) == 1
    clear_ocr_frame_cache()


def test_recognize_ocr_boxes_drops_entry_when_pixels_change_off_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp.select_mouse_target import _recognize_ocr_boxes, clear_ocr_frame_cache

    clear_ocr_frame_cache()
    image = _pattern_bgr(80, 80)
    changed = image.copy()
    changed[18, 18] = (9, 8, 7)
    box_a = (10, 10, 20, 16)
    box_b = (10, 50, 16, 16)
    calls: list[list[tuple[int, int, int, int]]] = []

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        copied = [tuple(int(v) for v in box) for box in boxes]
        calls.append(copied)
        return [["A"] if box[1] < 40 else ["B"] for box in copied]

    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target._ocr_boxes_on_bgr", fake_ocr)

    _recognize_ocr_boxes(image, [box_a, box_b], ["text", "text"], cache_key=8)
    _recognize_ocr_boxes(changed, [box_b], ["text"], cache_key=8)
    preds, reused, fresh = _recognize_ocr_boxes(
        changed, [box_a, box_b], ["text", "text"], cache_key=8
    )
    assert preds == [["A"], ["B"]]
    assert (reused, fresh) == (1, 1)
    assert calls[-1] == [box_a]
    clear_ocr_frame_cache()


def test_recognize_ocr_boxes_empty_request_keeps_unchanged_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp.select_mouse_target import _recognize_ocr_boxes, clear_ocr_frame_cache

    clear_ocr_frame_cache()
    image = _pattern_bgr(40, 40)
    box = (8, 8, 16, 16)
    calls: list[int] = []

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        calls.append(len(boxes))
        return [["Keep"] for _ in boxes]

    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target._ocr_boxes_on_bgr", fake_ocr)

    _recognize_ocr_boxes(image, [box], ["text"], cache_key=9)
    empty, reused, fresh = _recognize_ocr_boxes(image, [], [], cache_key=9)
    assert empty == []
    assert (reused, fresh) == (0, 0)
    again, reused, fresh = _recognize_ocr_boxes(image, [box], ["text"], cache_key=9)
    assert again == [["Keep"]]
    assert (reused, fresh) == (1, 0)
    assert calls == [1]
    clear_ocr_frame_cache()


def test_detect_roi_capture_keeps_ocr_cache_outside_roi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import (
        _detect_mouse_targets_from_bgr,
        clear_ocr_frame_cache,
    )

    clear_ocr_frame_cache()
    image = _pattern_bgr(80, 80)
    both = np.asarray([[10, 10, 30, 26], [10, 50, 26, 66]], dtype=np.float32)
    lower_only_roi = (0, 40, 80, 40)
    frames = [both, both, both]
    calls: list[list[tuple[int, int, int, int]]] = []

    def fake_yolo(*_args, **_kwargs):
        xyxy = frames.pop(0)
        scores = np.ones((len(xyxy),), dtype=np.float32)
        class_ids = np.full((len(xyxy),), YOLO_CLASS_TEXT, dtype=np.int32)
        return xyxy, scores, class_ids

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        copied = [tuple(int(v) for v in box) for box in boxes]
        calls.append(copied)
        return [["Upper"] if box[1] < 40 else ["Lower"] for box in copied]

    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target.run_yolo_onnx_end2end", fake_yolo)
    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target._ocr_boxes_on_bgr", fake_ocr)
    common = {
        "ocr_class_ids": frozenset({YOLO_CLASS_TEXT}),
        "refine_with_uia": False,
        "ocr_cache_key": 4,
    }
    _detect_mouse_targets_from_bgr(image, **common)
    roi_dets = _detect_mouse_targets_from_bgr(
        image, ocr_roi=lower_only_roi, ocr_roi_pad=0, **common
    )
    assert [det.text for det in roi_dets] == ["Lower"]
    assert len(calls) == 1
    full_dets = _detect_mouse_targets_from_bgr(image, **common)
    assert [det.text for det in full_dets] == ["Upper", "Lower"]
    assert len(calls) == 1
    clear_ocr_frame_cache()


def test_detect_empty_frame_keeps_ocr_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import (
        _detect_mouse_targets_from_bgr,
        clear_ocr_frame_cache,
    )

    clear_ocr_frame_cache()
    image = _pattern_bgr(40, 40)
    box = np.asarray([[8, 8, 24, 24]], dtype=np.float32)
    empty = np.zeros((0, 4), dtype=np.float32)
    frames = [box, empty, box]
    calls: list[int] = []

    def fake_yolo(*_args, **_kwargs):
        xyxy = frames.pop(0)
        scores = np.ones((len(xyxy),), dtype=np.float32)
        class_ids = np.full((len(xyxy),), YOLO_CLASS_TEXT, dtype=np.int32)
        return xyxy, scores, class_ids

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        calls.append(len(boxes))
        return [["Keep"] for _ in boxes]

    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target.run_yolo_onnx_end2end", fake_yolo)
    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target._ocr_boxes_on_bgr", fake_ocr)
    common = {
        "ocr_class_ids": frozenset({YOLO_CLASS_TEXT}),
        "refine_with_uia": False,
        "ocr_cache_key": 5,
    }
    _detect_mouse_targets_from_bgr(image, **common)
    assert _detect_mouse_targets_from_bgr(image, **common) == []
    again = _detect_mouse_targets_from_bgr(image, **common)
    assert again[0].text == "Keep"
    assert calls == [1]
    clear_ocr_frame_cache()


def test_detect_ocr_roi_passes_enhance_roi_and_drops_outside_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    # In-ROI text at center (25,25); out-of-ROI text at (150,25).
    xyxy = np.asarray([[10, 10, 40, 40], [140, 10, 170, 40]], dtype=np.float32)
    scores = np.asarray([0.9, 0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_TEXT, YOLO_CLASS_TEXT], dtype=np.int32)
    yolo_kwargs: dict = {}

    def fake_yolo(*_a, **kwargs):
        yolo_kwargs.update(kwargs)
        return xyxy, scores, class_ids

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        fake_yolo,
    )
    ocr_calls: list[list[tuple[int, int, int, int]]] = []

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        ocr_calls.append(list(boxes))
        return [["內"] for _ in boxes]

    patch_package_global(monkeypatch, "cua_mcp.select_mouse_target._ocr_boxes_on_bgr", fake_ocr)
    for name in (
        "merge_yolo_inputs_with_line_rectangles",
        "_retry_empty_unknown_icon_ocr",
        "fit_scrollbar_bboxes_to_arrow_controls",
        "create_scrollbars_from_arrow_pairs",
        "drop_scrollbars_without_arrow_ends",
        "merge_overlapping_scrollbars",
        "relabel_caption_button_detections",
    ):
        if name == "merge_yolo_inputs_with_line_rectangles":
            monkeypatch.setattr(
                f"cua_mcp.select_mouse_target.{name}",
                lambda *a, **k: a[1] if len(a) > 1 else [],
            )
        elif name == "_retry_empty_unknown_icon_ocr":
            monkeypatch.setattr(
                f"cua_mcp.select_mouse_target.{name}",
                lambda _b, cands: cands,
            )
        else:
            monkeypatch.setattr(
                f"cua_mcp.select_mouse_target.{name}",
                lambda cands, **_k: cands,
            )

    roi = (0, 0, 80, 80)
    timing_out: dict = {}
    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=False,
        ocr_roi=roi,
        ocr_roi_pad=0,
        timing_out=timing_out,
    )
    assert yolo_kwargs.get("enhance_roi") == roi
    assert len(ocr_calls) == 1
    assert len(ocr_calls[0]) == 1
    assert len(dets) == 1
    assert dets[0].text == "內"
    assert dets[0].bbox[0] < 80
    assert timing_out.get("ocr_roi") == [0, 0, 80, 80]
    assert timing_out.get("ocr_roi_pad") == 0


def test_build_move_mouse_timing_includes_ocr_roi_on_yolo_and_ocr_phases() -> None:
    from cua_mcp.select_mouse_target import _build_move_mouse_timing

    timing = _build_move_mouse_timing(
        total_s=1.5,
        capture_s=0.1,
        vision={
            "uia_first_s": 0.75,
            "element_from_point_s": 0.012,
            "element_from_point_n": 1,
            "yolo_s": 0.5,
            "line_s": 0.0,
            "ocr_s": 0.4,
            "icon_ocr_retry_s": 1.2,
            "ocr_roi": [12, 34, 100, 80],
            "ocr_roi_pad": 16,
            "ocr_reused": 12,
            "ocr_fresh": 3,
            "uia_text_orphans": 2,
            "uia_text_ocr_skipped": 4,
        },
        parse_s=0.2,
        select_s=0.3,
        select_phase="select_unique",
    )
    assert timing["ocr_roi"] == [12, 34, 100, 80]
    assert timing["ocr_roi_pad"] == 16
    assert timing["uia_first_s"] == 0.75
    assert timing["element_from_point_s"] == 0.012
    assert timing["element_from_point_n"] == 1
    assert timing["icon_ocr_retry_s"] == 1.2
    by_name = {p["name"]: p for p in timing["phases"]}
    assert by_name["uia_first"]["seconds"] == 0.75
    assert "ocr_roi" not in by_name["uia_first"]
    assert by_name["element_from_point"]["seconds"] == 0.012
    assert by_name["element_from_point"]["calls"] == 1
    assert by_name["yolo"]["ocr_roi"] == [12, 34, 100, 80]
    assert by_name["line_refine"]["ocr_roi"] == [12, 34, 100, 80]
    assert by_name["uia_input"]["ocr_roi"] == [12, 34, 100, 80]
    assert by_name["uia_scrollbar"]["ocr_roi"] == [12, 34, 100, 80]
    assert by_name["uia_text"]["ocr_roi"] == [12, 34, 100, 80]
    assert by_name["ocr"]["ocr_roi"] == [12, 34, 100, 80]
    assert by_name["ocr"]["ocr_reused"] == 12
    assert by_name["ocr"]["ocr_fresh"] == 3
    assert by_name["ocr"]["uia_text_orphans"] == 2
    assert by_name["ocr"]["uia_text_ocr_skipped"] == 4
    assert by_name["icon_ocr_retry"]["seconds"] == 1.2
    assert timing["ocr_reused"] == 12
    assert timing["ocr_fresh"] == 3
    assert timing["uia_text_orphans"] == 2
    assert timing["uia_text_ocr_skipped"] == 4
    assert "ocr_reused" not in by_name["yolo"]
    assert "ocr_reused" not in by_name["line_refine"]
    assert "ocr_roi" not in by_name["capture"]


def test_capture_and_detect_keeps_ocr_reuse_counts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import _capture_and_detect_mouse_candidates

    yolo_dir = tmp_path / "yolo_ocr"
    yolo_dir.mkdir()

    class _Paths:
        yolo_ocr_dir = yolo_dir

    class _Manager:
        @staticmethod
        def require_paths() -> _Paths:
            return _Paths()

        @staticmethod
        def log_info(*_args: object, **_kwargs: object) -> None:
            return None

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: _Manager(),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda _index: (1, np.zeros((4, 4, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )

    def fake_collect(_captured, *, timing_out, **_kwargs):
        timing_out.clear()
        timing_out.update(
            {
                "yolo_s": 0.1,
                "line_s": 0.0,
                "ocr_s": 0.2,
                "total_s": 0.3,
                "ocr_reused": 20,
                "ocr_fresh": 16,
            }
        )
        return []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        fake_collect,
    )

    *_, timing = _capture_and_detect_mouse_candidates()
    assert timing["ocr_reused"] == 20
    assert timing["ocr_fresh"] == 16


def test_add_vision_phase_timing_sums_ocr_reuse_counts() -> None:
    from cua_mcp.select_mouse_target import _add_vision_phase_timing

    total: dict = {
        "yolo_s": 0.0,
        "line_s": 0.0,
        "ocr_s": 0.0,
        "icon_ocr_retry_s": 0.0,
        "total_s": 0.0,
    }
    _add_vision_phase_timing(
        total,
        {"ocr_s": 0.2, "icon_ocr_retry_s": 0.5, "ocr_reused": 4, "ocr_fresh": 1},
    )
    _add_vision_phase_timing(
        total,
        {"ocr_s": 0.1, "icon_ocr_retry_s": 0.3, "ocr_reused": 2, "ocr_fresh": 3},
    )
    assert total["ocr_reused"] == 6
    assert total["ocr_fresh"] == 4
    assert round(total["ocr_s"], 3) == 0.3
    assert round(total["icon_ocr_retry_s"], 3) == 0.8


def test_detect_refine_inputs_only_inside_ocr_roi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_INPUT

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray(
        [[10, 10, 40, 30], [140, 10, 180, 30]],
        dtype=np.float32,
    )
    scores = np.asarray([0.9, 0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_INPUT, YOLO_CLASS_INPUT], dtype=np.int32)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    merge_calls: list[list[tuple[int, int, int, int]]] = []

    def fake_merge(_bgr, inputs, **_kwargs):
        merge_calls.append(list(inputs))
        return list(inputs)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        fake_merge,
    )
    for name in (
        "fit_scrollbar_bboxes_to_arrow_controls",
        "create_scrollbars_from_arrow_pairs",
        "drop_scrollbars_without_arrow_ends",
        "merge_overlapping_scrollbars",
        "relabel_caption_button_detections",
    ):
        monkeypatch.setattr(
            f"cua_mcp.select_mouse_target.{name}",
            lambda cands, **_k: cands,
        )

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        ocr_roi=(0, 0, 80, 80),
        ocr_roi_pad=0,
        ocr_class_ids=frozenset(),
    )
    assert len(merge_calls) == 1
    assert len(merge_calls[0]) == 1
    assert merge_calls[0][0][0] < 80
    assert len(dets) == 1
    assert dets[0].class_id == YOLO_CLASS_INPUT



def test_detect_no_live_hwnd_uses_hough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_INPUT

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[10, 10, 40, 30]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_INPUT], dtype=np.int32)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    merge_calls: list[object] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda _bgr, inputs, **_k: merge_calls.append(list(inputs)) or list(inputs),
    )
    _patch_detect_passthrough(monkeypatch)

    def boom(*_a, **_k):
        raise AssertionError("UIA should not run without live hwnd")


    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        ocr_class_ids=frozenset(),
    )
    assert len(merge_calls) == 1
    assert len(dets) == 1


def test_detect_refine_inputs_false_skips_uia_and_hough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_INPUT

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[10, 10, 40, 30]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_INPUT], dtype=np.int32)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("hough")),
    )
    _patch_detect_passthrough(monkeypatch)

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=False,
        ocr_class_ids=frozenset(),
        live_input_hwnd=42,
        live_input_monitor_offset=(0, 0),
    )
    assert len(dets) == 1
    assert dets[0].bbox == (10, 10, 30, 20)


def test_detect_empty_uia_scrollbars_keeps_yolo_arrow_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_SCROLLBAR

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[180, 10, 195, 90]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_SCROLLBAR], dtype=np.int32)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.list_uia_input_and_scrollbar_boxes_image_local",
        lambda *_a, **_k: ([], [], []),
    )
    create_calls: list[object] = []
    drop_calls: list[object] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.fit_scrollbar_bboxes_to_arrow_controls",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.create_scrollbars_from_arrow_pairs",
        lambda cands, **_k: create_calls.append("create") or cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.drop_scrollbars_without_arrow_ends",
        lambda cands, **_k: drop_calls.append("drop") or cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_overlapping_scrollbars",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.relabel_caption_button_detections",
        lambda cands, **_k: cands,
    )

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        ocr_class_ids=frozenset(),
        live_input_hwnd=42,
        live_input_monitor_offset=(0, 0),
        live_input_window_screen_xywh=(0, 0, 200, 100),
    )
    assert create_calls == ["create"]
    assert drop_calls == ["drop"]
    scrollbars = [d for d in dets if d.class_id == YOLO_CLASS_SCROLLBAR]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (180, 10, 15, 80)


def test_detect_uia_scrollbar_prefer_replace_skips_arrow_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_SCROLLBAR

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    # YOLO bar overlaps the UIA track; prefer-replace should keep UIA only.
    xyxy = np.asarray([[180, 10, 195, 90]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_SCROLLBAR], dtype=np.int32)
    uia_bar = (178, 8, 18, 100)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: [],
    )
    create_calls: list[object] = []
    drop_calls: list[object] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.fit_scrollbar_bboxes_to_arrow_controls",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.create_scrollbars_from_arrow_pairs",
        lambda cands, **_k: create_calls.append("create") or cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.drop_scrollbars_without_arrow_ends",
        lambda cands, **_k: drop_calls.append("drop") or cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_overlapping_scrollbars",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.relabel_caption_button_detections",
        lambda cands, **_k: cands,
    )

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        ocr_class_ids=frozenset(),
        uia_prefetched=(None, [uia_bar], []),
    )
    assert create_calls == []
    assert drop_calls == []
    scrollbars = [d for d in dets if d.class_id == YOLO_CLASS_SCROLLBAR]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == uia_bar
    assert scrollbars[0].source == "uia"


def test_detect_live_hwnd_uia_scrollbar_prefer_replace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_SCROLLBAR

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[180, 10, 195, 90]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_SCROLLBAR], dtype=np.int32)
    uia_bar = (178, 8, 18, 100)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.list_uia_input_and_scrollbar_boxes_image_local",
        lambda *_a, **_k: ([], [uia_bar], []),
    )
    create_calls: list[object] = []
    drop_calls: list[object] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.fit_scrollbar_bboxes_to_arrow_controls",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.create_scrollbars_from_arrow_pairs",
        lambda cands, **_k: create_calls.append("create") or cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.drop_scrollbars_without_arrow_ends",
        lambda cands, **_k: drop_calls.append("drop") or cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_overlapping_scrollbars",
        lambda cands, **_k: cands,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.relabel_caption_button_detections",
        lambda cands, **_k: cands,
    )

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        ocr_class_ids=frozenset(),
        live_input_hwnd=42,
        live_input_monitor_offset=(0, 0),
        live_input_window_screen_xywh=(0, 0, 200, 100),
    )
    assert create_calls == []
    assert drop_calls == []
    scrollbars = [d for d in dets if d.class_id == YOLO_CLASS_SCROLLBAR]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == uia_bar
    assert scrollbars[0].source == "uia"


def test_detect_uia_inputs_prefer_replace_skips_hough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_INPUT

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[10, 10, 40, 30]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_INPUT], dtype=np.int32)
    uia_input = (8, 8, 40, 28)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("hough")),
    )
    _patch_detect_passthrough(monkeypatch)

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        ocr_class_ids=frozenset(),
        uia_prefetched=([uia_input], None, []),
    )
    assert len(dets) == 1
    assert dets[0].bbox == uia_input
    assert dets[0].source == "uia"
    assert dets[0].class_id == YOLO_CLASS_INPUT


def test_detect_yolo_and_findall_overlap_prefer_replace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live FindAll runs with YOLO; prefer-replace still keeps UIA input box."""
    import threading
    import time

    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_INPUT

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[10, 10, 40, 30]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_INPUT], dtype=np.int32)
    uia_input = (8, 8, 40, 28)
    yolo_started = threading.Event()
    findall_started = threading.Event()
    both_running = threading.Event()

    def fake_yolo(*_a, **_k):
        yolo_started.set()
        if not findall_started.wait(timeout=1.0):
            raise AssertionError("FindAll did not start while YOLO ran")
        both_running.set()
        time.sleep(0.05)
        return xyxy, scores, class_ids

    def fake_findall(*_a, **_k):
        findall_started.set()
        if not yolo_started.wait(timeout=1.0):
            raise AssertionError("YOLO did not start while FindAll ran")
        time.sleep(0.05)
        return [uia_input], [], []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        fake_yolo,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("hough")),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.list_uia_input_and_scrollbar_boxes_image_local",
        fake_findall,
    )
    _patch_detect_passthrough(monkeypatch)

    timing: dict[str, float] = {}
    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        ocr_class_ids=frozenset(),
        live_input_hwnd=42,
        live_input_monitor_offset=(0, 0),
        live_input_window_screen_xywh=(0, 0, 200, 100),
        timing_out=timing,
    )
    assert both_running.is_set()
    assert len(dets) == 1
    assert dets[0].bbox == uia_input
    assert dets[0].source == "uia"
    assert float(timing.get("yolo_s", 0.0)) > 0.0
    assert float(timing.get("uia_input_s", 0.0)) > 0.0


def test_detect_persists_debug_layers_yolo_and_uia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr
    from cua_mcp.yolo_onnx import YOLO_CLASS_TEXT

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[10, 10, 90, 30]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_TEXT], dtype=np.int32)
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        lambda *_a, **_k: (xyxy, scores, class_ids),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.merge_yolo_inputs_with_line_rectangles",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._recognize_ocr_boxes",
        lambda _b, boxes, modes, **_k: ([""] * len(boxes), 0, len(boxes)),
    )
    _patch_detect_passthrough(monkeypatch)

    timing: dict = {}
    _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        timing_out=timing,
        uia_prefetched=(None, None, [((12, 12, 70, 16), "UIA Label")]),
    )
    layers = timing.get("debug_layers")
    assert isinstance(layers, dict)
    yolo = layers.get("yolo") or []
    uia = layers.get("uia") or []
    assert any(item.get("class_name") == "text" for item in yolo)
    assert any(
        item.get("class_name") == "uia_text" and item.get("text") == "UIA Label"
        for item in uia
    )


def test_scrollbar_identity_probe_climbs_to_scrollbar_track() -> None:
    from cua_mcp.select_mouse_target import _scrollbar_identity_probe

    chain = [
        {"control_type": "group", "name": "Data Area"},
        {"control_type": "scrollbar", "name": "Vertical scrollbar", "bbox": [2270, 737, 26, 764]},
    ]
    got = _scrollbar_identity_probe(2283, 900, parents_probe_fn=lambda x, y: chain)
    assert got == ("", (2270, 737, 26, 764), "scrollbar", "Vertical scrollbar", "")


def test_scrollbar_identity_probe_none_without_scrollbar_ancestor() -> None:
    from cua_mcp.select_mouse_target import _scrollbar_identity_probe

    chain = [{"control_type": "group", "name": "Data Area"}]
    assert _scrollbar_identity_probe(1, 2, parents_probe_fn=lambda x, y: chain) is None


def test_verify_scrollbar_hub_geometry_commits_track_on_name_match() -> None:
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_SCROLLBAR,
        _verify_scrollbar_hub_geometry,
    )

    det, point, reason = _verify_scrollbar_hub_geometry(
        [],
        synth=(2283, 1119),
        recorded_name="Vertical scrollbar",
        recorded_value="",
        point_probe_fn=_scrollbar_track_probe("Vertical scrollbar"),
    )
    assert reason == "hit"
    assert det is not None
    assert int(det.class_id) == YOLO_CLASS_SCROLLBAR
    assert tuple(det.bbox) == (2270, 737, 26, 764)
    assert point == (det.cx, det.cy)


def test_verify_scrollbar_hub_geometry_misses_on_name_mismatch() -> None:
    from cua_mcp.select_mouse_target import _verify_scrollbar_hub_geometry

    det, point, reason = _verify_scrollbar_hub_geometry(
        [],
        synth=(2283, 1119),
        recorded_name="Vertical scrollbar",
        recorded_value="",
        point_probe_fn=_scrollbar_track_probe("Horizontal scrollbar"),
    )
    assert (det, point, reason) == (None, None, "miss")


def test_verify_geometry_candidates_routes_scrollbar_token() -> None:
    from cua_mcp.select_mouse_target import _verify_geometry_candidates_with_efp

    det, _point, reason = _verify_geometry_candidates_with_efp(
        [],
        synth=(2283, 1119),
        geom_det=None,
        recorded_name="Vertical scrollbar",
        recorded_value="",
        point_probe_fn=_scrollbar_track_probe("Vertical scrollbar"),
        control_type_token="scrollbar",
    )
    assert reason == "hit"
    assert det is not None and tuple(det.bbox) == (2270, 737, 26, 764)


def test_uia_first_efp_path_hit_commits_scrollbar_track() -> None:
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_SCROLLBAR,
        _try_uia_first_unique_select,
    )

    hit = ((2270, 737, 26, 764), "Vertical scrollbar", "", "scrollbar")
    det, reason = _try_uia_first_unique_select(
        [],
        anchor="（UIA）滾動條的值0處",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="scrollbar",
        recorded_efp_name="Vertical scrollbar",
        recorded_efp_value="",
        hub_source="uia_efp",
        recorded_efp_parents=None,
        efp_path_lookup_fn=lambda name, value, type_id, parents: hit,
    )
    assert reason == "efp_path_hit"
    assert det is not None
    assert int(det.class_id) == YOLO_CLASS_SCROLLBAR
    assert tuple(det.bbox) == (2270, 737, 26, 764)
