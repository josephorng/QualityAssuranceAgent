from __future__ import annotations

from pathlib import Path

import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
    _detections_similar_to,
    _local_bbox_on_monitor,
    _merge_nearby_labels,
    _monitor_index_from_image_path,
    _mouse_vision_plan,
    _normalize_nearby_labels,
    _prefilter_anchors_by_nearby,
    _write_indexed_bbox_overlay_images,
)
from cua_mcp.select_ui_element import (
    UiDetection,
    _assign_exclusive_neighbors_to_anchors,
    _format_ui_candidates_relational,
    _format_ui_candidates_text,
    _format_ui_candidates_with_functions,
    _parse_anchor_nearby_indices_from_llm,
    _parse_function_descriptions_from_llm,
    _parse_index_from_llm,
    _parse_keep_indices_from_llm,
    _two_nearest_indices,
)
from cua_mcp.yolo_onnx import (
    MOUSE_TARGET_CLASS_IDS,
    PICKER_CLASS_UNKNOWN,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global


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


def _pattern_bgr(height: int, width: int) -> "np.ndarray":
    import numpy as np

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(width, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.arange(height, dtype=np.uint8)[:, None]
    return image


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


def _install_cached_detect_fakes(
    monkeypatch: pytest.MonkeyPatch,
    frames: list["np.ndarray"],
    ocr_calls: list[list[tuple[int, int, int, int]]],
    labels: dict[str, str],
) -> None:
    import numpy as np

    pending = list(frames)

    def fake_yolo(*_args, **_kwargs):
        xyxy = pending.pop(0)
        scores = np.ones((len(xyxy),), dtype=np.float32)
        class_ids = np.full((len(xyxy),), YOLO_CLASS_TEXT, dtype=np.int32)
        return xyxy, scores, class_ids

    def fake_ocr(_bgr, boxes, *, mode=None, **_kwargs):
        del mode
        copied = [tuple(int(v) for v in box) for box in boxes]
        ocr_calls.append(copied)
        return [[labels["text"]] for _ in copied]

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


def _patch_detect_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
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


def _scrollbar_track_probe(name: str):
    """Point probe shaped like ``_scrollbar_identity_probe`` (ScrollBar track hit)."""

    def _probe(x: int, y: int):
        return ("", (2270, 737, 26, 764), "scrollbar", name, "")

    return _probe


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


def test_normalize_nearby_labels_strips_and_dedupes() -> None:
    assert _normalize_nearby_labels(None) == []
    assert _normalize_nearby_labels([]) == []
    assert _normalize_nearby_labels(
        [" 「Edge」圖示 ", "", "「Copilot」圖示", "「Edge」圖示", 12]  # type: ignore[list-item]
    ) == ["「Edge」圖示", "「Copilot」圖示"]


def test_merge_nearby_labels_prefers_earlier_sources() -> None:
    assert _merge_nearby_labels(
        ["「Edge」圖示", "「Copilot」圖示"],
        ["「Copilot」圖示", "「Chrome」圖示"],
        None,
    ) == ["「Edge」圖示", "「Copilot」圖示", "「Chrome」圖示"]


@pytest.mark.asyncio
async def test_resolve_mouse_point_merges_nearby_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    captured_nearby: dict[str, list[str]] = {}

    def fake_parse(instruction: str):
        assert "資料夾" in instruction
        return "「資料夾」圖示", 0, 0, ["「Chrome」圖示"], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        captured_nearby["labels"] = list(nearby)
        return [detections[0]], []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((10, 10, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [
            _detection_from_bbox(
                (0, 0, 20, 20),
                YOLO_CLASS_ELEMENT,
                icons=[{"chinese_id": "資料夾"}],
            )
        ],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point(
        "「資料夾」圖示",
        nearby_objects=["「Edge」圖示", "「Copilot」圖示"],
    )

    assert captured_nearby["labels"] == [
        "「Edge」圖示",
        "「Copilot」圖示",
        "「Chrome」圖示",
    ]
    assert meta["nearby_objects"] == captured_nearby["labels"]
    assert (gx, gy) == (10, 10)


@pytest.mark.asyncio
async def test_find_mouse_point_parses_sync_before_vision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regex parse runs sync before vision; timing still records parse_instruction."""
    import numpy as np

    from cua_mcp.select_mouse_target import find_mouse_point

    order: list[str] = []

    def fake_parse(instruction: str):
        order.append("parse")
        return "目標", 0, 0, [], None, 0, None

    def fake_capture_detect(yolo_conf_threshold: float = 0.25, **_kwargs):
        order.append("vision")
        det = _detection_from_bbox(
            (0, 0, 20, 20),
            YOLO_CLASS_TEXT,
            text="目標",
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.02,
            "line_s": 0.0,
            "ocr_s": 0.03,
            "total_s": 0.06,
        }
        return [1], ["shot.png"], [(1, np.zeros((10, 10, 3), dtype=np.uint8))], [det], timing

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        assert anchor == "目標"
        assert detections and detections[0].text == "目標"
        return [detections[0]], []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._capture_and_detect_mouse_candidates",
        fake_capture_detect,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    found = await find_mouse_point("移到目標")

    assert found is not None
    assert found[0:2] == (10, 10)
    assert order == ["parse", "vision"]
    timing = found[2].get("timing")
    assert isinstance(timing, dict)
    assert timing["yolo_s"] == 0.02
    assert timing["ocr_s"] == 0.03
    assert timing["capture_s"] == 0.01
    assert isinstance(timing.get("phases"), list)
    parse_phase = next(p for p in timing["phases"] if p.get("name") == "parse_instruction")
    assert parse_phase.get("overlapped") is False
    assert any(p.get("name") == "yolo" for p in timing["phases"])


@pytest.mark.asyncio
async def test_find_mouse_point_skips_vision_for_caption_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp.select_mouse_target import find_mouse_point

    def fail_vision(*_args, **_kwargs):
        raise AssertionError("caption button click should skip vision")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._capture_and_detect_mouse_candidates",
        fail_vision,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.resolve_caption_button_mouse_point",
        lambda _instruction, _click_window: (
            3815,
            13,
            {
                "selection_method": "caption_button",
                "class_name": "element",
                "target_kind": "element",
                "target_text": "",
                "target_icons": [{"chinese_id": "關閉視窗"}],
                "target_bbox": {"x": 3796, "y": 0, "w": 44, "h": 32},
                "caption_role": "關閉視窗",
            },
        ),
    )

    found = await find_mouse_point(
        "「關閉視窗」圖示",
        nearby_objects=["在「詳細資料」文字的上面"],
        click_window={"hwnd": 7, "rect": [-8, -8, 1920, 1080], "is_maximized": True},
    )
    assert found is not None
    assert found[0:2] == (3815, 13)
    timing = found[2]["timing"]
    assert timing["yolo_s"] == 0.0
    assert timing["ocr_s"] == 0.0
    assert timing["capture_s"] == 0.0
    assert timing["phases"][-1]["name"] == "caption_button"
    assert found[2]["nearby_objects"] == ["在「詳細資料」文字的上面"]


@pytest.mark.asyncio
async def test_find_mouse_point_ensures_recorded_maximized_before_locate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    order: list[str] = []
    click_window = {
        "hwnd": 7,
        "rect": [-8, -8, 1920, 1080],
        "is_maximized": True,
    }

    def fake_on_screen(cw):
        order.append("on_screen")
        assert cw is click_window
        return {"status": "already_on_screen", "hwnd": 42}

    def fake_ensure(cw):
        order.append("ensure")
        assert cw is click_window
        return {"status": "maximized", "hwnd": 42}

    async def fake_attempt(*_args, **_kwargs):
        order.append("attempt")
        return (
            10,
            20,
            {"selection_method": "test", "target_kind": "text", "target_text": "x"},
        ), None

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        fake_on_screen,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        fake_ensure,
    )
    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)

    found = await smt.find_mouse_point("移到目標", click_window=click_window)
    assert found is not None
    assert found[0:2] == (10, 20)
    assert order == ["on_screen", "ensure", "attempt"]
    assert found[2]["click_window_on_screen"] == {
        "status": "already_on_screen",
        "hwnd": 42,
    }
    assert found[2]["click_window_maximize"] == {
        "status": "maximized",
        "hwnd": 42,
    }


@pytest.mark.asyncio
async def test_find_mouse_point_uses_vision_when_caption_hit_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import find_mouse_point

    called = {"vision": 0}

    def fake_parse(_instruction: str):
        return "「關閉視窗」圖示", 0, 0, [], None, 0, None

    def fake_capture_detect(*_args, **_kwargs):
        called["vision"] += 1
        det = _detection_from_bbox(
            (0, 0, 20, 20),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": "關閉視窗"}],
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.02,
            "line_s": 0.0,
            "ocr_s": 0.03,
            "total_s": 0.06,
        }
        return [1], ["shot.png"], [(1, np.zeros((10, 10, 3), dtype=np.uint8))], [det], timing

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._capture_and_detect_mouse_candidates",
        fake_capture_detect,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._grab_selected_monitors",
        lambda *_a, **_k: (
            [1],
            ["shot.png"],
            [(1, np.zeros((10, 10, 3), dtype=np.uint8))],
            0.01,
        ),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._uia_only_detections_for_click_window",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._finish_captured_mouse_candidates",
        fake_capture_detect,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.resolve_caption_button_mouse_point",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        lambda detections, _anchor, _nearby, recorded_anchor=False, **_k: (
            [detections[0]],
            [],
        ),
    )

    found = await find_mouse_point(
        "「關閉視窗」圖示",
        click_window={"hwnd": 7, "rect": [0, 0, 100, 40]},
    )
    assert found is not None
    assert called["vision"] == 1
    assert found[2]["timing"]["yolo_s"] == 0.02


def test_detection_from_bbox_text() -> None:
    det = _detection_from_bbox((10, 20, 100, 30), YOLO_CLASS_TEXT, text="Submit")
    assert det.class_name == "text"
    assert det.text == "Submit"
    assert det.cx == 60
    assert det.cy == 35


def test_detection_from_bbox_input() -> None:
    det = _detection_from_bbox((0, 0, 50, 20), YOLO_CLASS_INPUT)
    assert det.class_name == "input"
    assert det.text is None
    assert det.cx == 25
    assert det.cy == 10


def test_format_mouse_candidates_includes_class_and_text() -> None:
    detections = [
        _detection_from_bbox((0, 0, 80, 20), YOLO_CLASS_TEXT, text="OK"),
        _detection_from_bbox((100, 0, 12, 200), YOLO_CLASS_SCROLLBAR),
        _detection_from_bbox((200, 0, 50, 20), YOLO_CLASS_INPUT),
    ]
    text = _format_ui_candidates_text(detections)
    assert "[index 0] class=文字(Text)" in text
    assert "text='OK'" in text
    assert "[index 1] class=滾動條(Scrollbar)" in text
    assert "[index 2] class=輸入欄(Input)" in text
    assert "center=[106,100]" in text
    assert "w=12" in text
    assert "h=200" in text


def test_format_mouse_candidates_omits_geometry() -> None:
    detections = [
        _detection_from_bbox((0, 0, 80, 20), YOLO_CLASS_TEXT, text="OK"),
        _detection_from_bbox((100, 0, 12, 200), YOLO_CLASS_SCROLLBAR),
    ]
    text = _format_ui_candidates_text(detections, include_geometry=False)
    assert "[index 0] class=文字(Text) text='OK'" in text
    assert "[index 1] class=滾動條(Scrollbar)" in text
    assert "center=" not in text
    assert " w=" not in text
    assert " h=" not in text


def test_format_mouse_candidates_omits_pua_only_text() -> None:
    pua = "\ue002"
    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT, text=pua),
        _detection_from_bbox((30, 0, 80, 20), YOLO_CLASS_TEXT, text=f"OK{pua}"),
    ]
    text = _format_ui_candidates_text(detections)
    assert "text=" not in text.split("\n")[0]
    assert "icons=" in text.split("\n")[0]
    assert "text='OK" in text.split("\n")[1]


def test_format_mouse_candidates_omits_all_text_for_elements() -> None:
    """Element rows never expose OCR text, including mixed PUA+noise."""
    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT, text="\ue014)"),
        _detection_from_bbox((30, 0, 20, 20), YOLO_CLASS_ELEMENT, text="\ue012e"),
        _detection_from_bbox((60, 0, 80, 20), YOLO_CLASS_TEXT, text="OK"),
    ]
    text = _format_ui_candidates_text(detections, include_geometry=False)
    lines = text.split("\n")
    assert lines[0].startswith("[index 0] class=元素(Element)")
    assert "text=" not in lines[0]
    assert lines[1].startswith("[index 1] class=元素(Element)")
    assert "text=" not in lines[1]
    assert "text='OK'" in lines[2]


def test_parse_keep_indices_from_llm() -> None:
    raw = '{"keep_indices": [0, 2, 2, 99]}'
    keep = _parse_keep_indices_from_llm(raw, max_len=3)
    assert keep == [0, 2]


def test_parse_index_from_llm_returns_index_and_text() -> None:
    raw = (
        '{"index": 1, "text": "「文件」文字 center=(100,200)'
        '（左方27個像素有「目」未知、下方32個像素有「圖片」文字）"}'
    )
    idx, text = _parse_index_from_llm(raw, num_candidates=4)
    assert idx == 1
    assert text.startswith("「文件」文字 center=(100,200)")


def test_parse_index_from_llm_requires_text() -> None:
    with pytest.raises(ValueError, match="index.*text"):
        _parse_index_from_llm('{"index": 0}', num_candidates=2)


def test_parse_index_from_llm_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        _parse_index_from_llm('{"index": 0, "text": "  "}', num_candidates=2)


def test_parse_function_descriptions_from_llm() -> None:
    raw = (
        '{"items": ['
        '{"index": 1, "function": "工作列搜尋"}, '
        '{"index": 0, "function": "Outlook 郵件搜尋"}'
        "]}"
    )
    funcs = _parse_function_descriptions_from_llm(raw, num_candidates=2)
    assert funcs == ["Outlook 郵件搜尋", "工作列搜尋"]


def test_parse_function_descriptions_requires_all_indices() -> None:
    with pytest.raises(ValueError, match="missing function"):
        _parse_function_descriptions_from_llm(
            '{"items": [{"index": 0, "function": "only one"}]}',
            num_candidates=2,
        )


def test_parse_function_descriptions_rejects_duplicate_index() -> None:
    with pytest.raises(ValueError, match="duplicate index"):
        _parse_function_descriptions_from_llm(
            '{"items": ['
            '{"index": 0, "function": "a"}, '
            '{"index": 0, "function": "b"}'
            "]}",
            num_candidates=2,
        )


def test_detections_similar_to_groups_same_label() -> None:
    outlook = _detection_from_bbox((2240, 20, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    taskbar = _detection_from_bbox((2550, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    left_bar = _detection_from_bbox((630, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    other = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="關閉")
    detections = [outlook, taskbar, left_bar, other]

    peers = _detections_similar_to(taskbar, detections)
    assert len(peers) == 3
    # Reading order: top row first, then left-to-right on the bottom row.
    assert peers == [outlook, left_bar, taskbar]
    assert other not in peers


def test_detections_similar_to_reading_order_not_chosen_first() -> None:
    """Similar peers are indexed in reading order even when chosen is lower on screen."""
    first = _detection_from_bbox((100, 100, 80, 16), YOLO_CLASS_TEXT, text="104企業大師")
    second = _detection_from_bbox((100, 160, 80, 16), YOLO_CLASS_TEXT, text="104企業大師")
    third = _detection_from_bbox((100, 220, 80, 16), YOLO_CLASS_TEXT, text="104企業大師")
    detections = [first, second, third]

    peers = _detections_similar_to(third, detections)
    assert peers == [first, second, third]
    assert peers.index(third) == 2


def test_detections_similar_to_unique_label_is_singleton() -> None:
    only = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="唯一")
    other = _detection_from_bbox((200, 200, 30, 16), YOLO_CLASS_TEXT, text="關閉")
    peers = _detections_similar_to(only, [only, other])
    assert peers == [only]


def test_monitor_index_from_image_path() -> None:
    assert _monitor_index_from_image_path(r"C:\tmp\stamp_mon2.png") == 2
    assert _monitor_index_from_image_path("runs/yolo_ocr/2026_mon1.png") == 1
    assert _monitor_index_from_image_path("shot.png") is None


def test_local_bbox_on_monitor_clips_and_rejects_offscreen() -> None:
    assert _local_bbox_on_monitor(
        (100, 50, 40, 20),
        left=100,
        top=50,
        img_w=200,
        img_h=100,
    ) == (0, 0, 40, 20)
    assert (
        _local_bbox_on_monitor(
            (0, 0, 10, 10),
            left=100,
            top=50,
            img_w=200,
            img_h=100,
        )
        is None
    )


def test_write_indexed_bbox_overlay_images(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from src.common.io_utils import imread_bgr, imwrite_bgr

    src = tmp_path / "cap_mon2.png"
    blank = np.zeros((120, 200, 3), dtype=np.uint8)
    assert imwrite_bgr(src, blank)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._monitor_geometry",
        lambda _idx: (1000, 0, 200, 120),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._log_info",
        lambda *_a, **_k: None,
    )

    # Virtual-desktop bbox on monitor 2 (left=1000): local (20,30)
    det = _detection_from_bbox((1020, 30, 40, 20), YOLO_CLASS_TEXT, text="搜尋")
    out_paths = _write_indexed_bbox_overlay_images(
        [det],
        [str(src)],
        [2],
        tmp_path,
        stamp="t1",
    )
    assert len(out_paths) == 1
    annotated = Path(out_paths[0])
    assert annotated.name == "t1_indexed_mon2.png"
    assert annotated.is_file()
    img = imread_bgr(annotated)
    assert img is not None
    # Yellow pixel should appear near the labeled box region.
    assert img[30:50, 20:60].max() > 0


def test_format_ui_candidates_with_functions_appends_role() -> None:
    detections = [
        _detection_from_bbox((2240, 20, 30, 16), YOLO_CLASS_TEXT, text="搜尋"),
        _detection_from_bbox((2550, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋"),
    ]
    text = _format_ui_candidates_with_functions(
        detections,
        ["Outlook 郵件搜尋", "Windows 工作列搜尋"],
    )
    lines = text.split("\n")
    assert lines[0].endswith("功能：Outlook 郵件搜尋")
    assert lines[1].endswith("功能：Windows 工作列搜尋")


def test_parse_anchor_nearby_indices_from_llm() -> None:
    raw = '{"anchor_indices": [1, 1, 99], "nearby_indices": [0, 2, 1]}'
    anchor, nearby = _parse_anchor_nearby_indices_from_llm(raw, max_len=3)
    assert anchor == [1]
    # 1 is also in nearby_raw but must be dropped because it is an anchor match.
    assert nearby == [0, 2]


def test_parse_anchor_nearby_indices_requires_both_keys() -> None:
    try:
        _parse_anchor_nearby_indices_from_llm(
            '{"keep_indices": [0]}', max_len=3
        )
    except ValueError as exc:
        assert "anchor_indices" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_offset_detection_preserves_class() -> None:
    from cua_mcp.select_mouse_target import _offset_detection

    det = _detection_from_bbox((5, 5, 10, 10), YOLO_CLASS_ELEMENT, text="icon")
    shifted = _offset_detection(det, 100, 200)
    assert shifted.bbox == (105, 205, 10, 10)
    assert shifted.cx == 110
    assert shifted.cy == 210
    assert shifted.class_name == "element"
    assert shifted.text == "icon"


def test_resolve_ocr_class_id_element_plain_text_becomes_unknown() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "搜") == PICKER_CLASS_UNKNOWN
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "g") == PICKER_CLASS_UNKNOWN


def test_resolve_ocr_class_id_empty_element_becomes_unknown() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "") == PICKER_CLASS_UNKNOWN


def test_resolve_ocr_class_id_keeps_element_for_known_pua() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id

    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "\ue002") == YOLO_CLASS_ELEMENT
    assert _resolve_ocr_class_id(YOLO_CLASS_TEXT, "OK") == YOLO_CLASS_TEXT


def test_resolve_ocr_class_id_unknown_pua_only_becomes_unknown() -> None:
    from cua_mcp.select_mouse_target import _resolve_ocr_class_id
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    # Unmapped PUA, or the mapped ``unknown_icon`` entry (U+E01A).
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "\uf000") == PICKER_CLASS_UNKNOWN
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, "\ue01a") == PICKER_CLASS_UNKNOWN
    assert _resolve_ocr_class_id(YOLO_CLASS_TEXT, "\ue01a") == PICKER_CLASS_UNKNOWN


def test_expand_bbox_avoiding_text_clamps_side_near_text() -> None:
    from cua_mcp.geometry import boxes_overlap
    from cua_mcp.select_mouse_target import _expand_bbox_avoiding_text

    # Icon left of text with a 1px gap; +2 expand would overlap without clamp.
    icon = (100, 100, 10, 10)  # 100..110
    text = (111, 100, 40, 10)  # 111..151
    out = _expand_bbox_avoiding_text(icon, [text], img_w=200, img_h=200, extra_margin=2)
    assert out == (98, 98, 13, 14)
    assert not boxes_overlap(out, text)


def test_expand_bbox_side_margins_left_right() -> None:
    from cua_mcp.select_mouse_target import _expand_bbox_avoiding_text

    icon = (100, 100, 10, 10)
    out = _expand_bbox_avoiding_text(
        icon, [], img_w=200, img_h=200, side_margins=(4, 0, 4, 0)
    )
    assert out == (96, 100, 18, 10)


def test_expand_bbox_avoiding_text_keeps_original_when_text_already_overlaps() -> None:
    from cua_mcp.select_mouse_target import _expand_bbox_avoiding_text

    icon = (100, 100, 13, 12)  # 100..113
    text = (110, 100, 50, 12)  # overlaps original
    out = _expand_bbox_avoiding_text(icon, [text], img_w=200, img_h=200, extra_margin=2)
    x, y, w, h = out
    assert x == 98
    assert y == 98
    assert x + w >= 113  # never shrinks below original right edge
    assert h >= 12


def test_is_empty_unknown_detection_requires_blank_ocr() -> None:
    from cua_mcp.select_mouse_target import _is_empty_unknown_detection

    blank = _detection_from_bbox((0, 0, 10, 10), PICKER_CLASS_UNKNOWN)
    with_text = _detection_from_bbox((0, 0, 10, 10), PICKER_CLASS_UNKNOWN, text="搜")
    with_icons = _detection_from_bbox(
        (0, 0, 10, 10),
        PICKER_CLASS_UNKNOWN,
        icons=[{"chinese_id": "星號、我的最愛"}],
    )
    element = _detection_from_bbox((0, 0, 10, 10), YOLO_CLASS_ELEMENT)

    assert _is_empty_unknown_detection(blank) is True
    assert _is_empty_unknown_detection(with_text) is False
    assert _is_empty_unknown_detection(with_icons) is False
    assert _is_empty_unknown_detection(element) is False


def test_single_known_icon_pua_rejects_multi_and_unknown() -> None:
    from cua_mcp.select_mouse_target import _single_known_icon_pua

    assert _single_known_icon_pua("\ue002") == "\ue002"
    assert _single_known_icon_pua("") is None
    assert _single_known_icon_pua("搜") is None
    assert _single_known_icon_pua("\ue01a") is None  # unknown_icon
    assert _single_known_icon_pua("\ue002\ue075") is None


def test_retry_empty_unknown_icon_ocr_upgrades_known_pua(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import (
        _UNKNOWN_ICON_RETRY_SIDE_MARGINS,
        _retry_empty_unknown_icon_ocr,
    )

    unknown = _detection_from_bbox((100, 100, 12, 12), PICKER_CLASS_UNKNOWN)
    # Close enough that +2 right expand would overlap without clamp.
    text = _detection_from_bbox(
        (113, 100, 40, 12), YOLO_CLASS_TEXT, text="類別名稱"
    )
    captured: dict[str, object] = {}

    def fake_ocr(bgr, boxes, *, mode="text", margin=2, **_kwargs):
        captured["boxes"] = list(boxes)
        captured["mode"] = mode
        captured["margin"] = margin
        return [["\ue002"] for _ in boxes]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )

    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown, text])

    assert captured["mode"] == "icon"
    assert captured["margin"] == 0
    assert len(captured["boxes"]) == len(_UNKNOWN_ICON_RETRY_SIDE_MARGINS)
    # First variant: +2 all; right side clamped before text at x=113.
    assert captured["boxes"][0] == (98, 98, 15, 16)
    assert len(out) == 2
    assert out[0].class_id == YOLO_CLASS_ELEMENT
    assert out[0].text == "\ue002"
    assert out[0].bbox == (100, 100, 12, 12)  # stored bbox unchanged
    assert out[0].icons
    assert out[1].class_id == YOLO_CLASS_TEXT


def test_retry_empty_unknown_uses_later_variant_when_first_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import (
        _UNKNOWN_ICON_RETRY_SIDE_MARGINS,
        _retry_empty_unknown_icon_ocr,
    )

    unknown = _detection_from_bbox((100, 100, 12, 12), PICKER_CLASS_UNKNOWN)
    # Variant 0 (+2 all) empty; variant 1 (+4 L+R) yields known PUA.
    responses = [[], ["\ue075"], [], [], []]

    def fake_ocr(_bgr, boxes, *, mode="text", margin=2, **_kwargs):
        assert len(boxes) == len(_UNKNOWN_ICON_RETRY_SIDE_MARGINS)
        return responses

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )

    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown])

    assert len(out) == 1
    assert out[0].class_id == YOLO_CLASS_ELEMENT
    assert out[0].text == "\ue075"
    assert out[0].bbox == (100, 100, 12, 12)


def test_retry_empty_unknown_rejects_multi_pua_variants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import _retry_empty_unknown_icon_ocr

    unknown = _detection_from_bbox((10, 10, 12, 12), PICKER_CLASS_UNKNOWN)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        lambda *_a, **_k: [["\ue002\ue075"] for _ in range(5)],
    )

    bgr = np.zeros((80, 80, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown])

    assert len(out) == 1
    assert out[0].class_id == PICKER_CLASS_UNKNOWN
    assert out[0].text is None


def test_retry_empty_unknown_skips_unknown_with_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import _retry_empty_unknown_icon_ocr

    called = {"n": 0}

    def fake_ocr(*_args, **_kwargs):
        called["n"] += 1
        return []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        fake_ocr,
    )

    unknown_with_text = _detection_from_bbox(
        (0, 0, 10, 10), PICKER_CLASS_UNKNOWN, text="搜"
    )
    bgr = np.zeros((50, 50, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown_with_text])

    assert called["n"] == 0
    assert out[0].text == "搜"
    assert out[0].class_id == PICKER_CLASS_UNKNOWN


def test_retry_empty_unknown_leaves_plain_text_as_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.select_mouse_target import _retry_empty_unknown_icon_ocr

    unknown = _detection_from_bbox((10, 10, 12, 12), PICKER_CLASS_UNKNOWN)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        lambda *_a, **_k: [["搜"] for _ in range(5)],
    )

    bgr = np.zeros((80, 80, 3), dtype=np.uint8)
    out = _retry_empty_unknown_icon_ocr(bgr, [unknown])

    assert len(out) == 1
    assert out[0].class_id == PICKER_CLASS_UNKNOWN
    assert out[0].text is None


def test_ocr_boxes_on_bgr_respects_custom_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from cua_mcp.read_screen_text.ocr_image import _ocr_boxes_on_bgr

    bgr = np.zeros((40, 40, 3), dtype=np.uint8)
    captured: dict[str, object] = {}

    class _FakePredictor:
        def predict_images(self, *_args, **_kwargs):
            return []

    def fake_batched(crops, *_args, **_kwargs):
        captured["crop_shapes"] = [c.shape[:2] for c in crops]
        return [[] for _ in crops]

    monkeypatch.setattr(
        "cua_mcp.read_screen_text.ocr_image._get_ocr_predictor",
        lambda *_a, **_k: _FakePredictor(),
    )
    monkeypatch.setattr(
        "cua_mcp.read_screen_text.ocr_image._ocr_crops_batched",
        fake_batched,
    )

    _ocr_boxes_on_bgr(bgr, [(10, 10, 8, 8)], margin=0)
    assert captured["crop_shapes"] == [(8, 8)]

    _ocr_boxes_on_bgr(bgr, [(10, 10, 8, 8)], margin=2)
    assert captured["crop_shapes"] == [(12, 12)]


def test_split_multi_icon_element_two_pua_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from cua_mcp.read_screen_text.constrained_decode import CharSpan
    from cua_mcp.select_mouse_target import _split_multi_icon_element_detection

    pua_a, pua_b = "\ue000", "\ue001"
    text = pua_a + pua_b
    bbox = (100, 50, 60, 20)
    spans = [
        CharSpan(char=pua_a, t_start=0, t_end=0, x_start=0.0, x_end=48.0),
        CharSpan(char=pua_b, t_start=1, t_end=1, x_start=48.0, x_end=96.0),
    ]
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.ocr_box_with_spans",
        lambda *_args, **_kwargs: (text, spans),
    )
    bgr = np.zeros((200, 400, 3), dtype=np.uint8)
    split = _split_multi_icon_element_detection(bgr, bbox, text)
    assert split is not None
    assert len(split) == 2
    assert split[0].text == pua_a
    assert split[1].text == pua_b
    assert split[0].icons and len(split[0].icons) == 1
    assert split[1].icons and len(split[1].icons) == 1
    assert split[0].icons[0]["chinese_id"] == "資料夾"
    assert split[1].icons[0]["chinese_id"] == "檔案"
    assert split[0].bbox[0] < split[1].bbox[0]


def test_split_multi_icon_element_span_ocr_failure_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _split_multi_icon_element_detection

    text = "\ue000\ue001"
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.ocr_box_with_spans",
        lambda *_args, **_kwargs: ("", []),
    )
    bgr = np.zeros((40, 80, 3), dtype=np.uint8)
    assert _split_multi_icon_element_detection(bgr, (0, 0, 40, 20), text) is None


def test_split_multi_icon_element_single_icon_and_non_pua_skip() -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _split_multi_icon_element_detection

    bgr = np.zeros((40, 80, 3), dtype=np.uint8)
    assert _split_multi_icon_element_detection(bgr, (0, 0, 20, 20), "\ue000") is None
    assert _split_multi_icon_element_detection(bgr, (0, 0, 40, 20), "OK\ue000") is None
    assert _split_multi_icon_element_detection(bgr, (0, 0, 40, 20), "搜尋") is None


def test_detection_from_bbox_unknown() -> None:
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    det = _detection_from_bbox((0, 0, 20, 20), PICKER_CLASS_UNKNOWN, text="搜")
    assert det.class_name == "unknown"
    assert det.text == "搜"


def test_format_mouse_candidates_includes_unknown() -> None:
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    detections = [
        _detection_from_bbox((0, 0, 20, 20), PICKER_CLASS_UNKNOWN, text="搜"),
    ]
    text = _format_ui_candidates_text(detections)
    assert "class=未知(Unknown)" in text
    assert "text='搜'" in text


def test_should_keep_known_pua() -> None:
    from cua_mcp.select_mouse_target import _known_icons_for_text, _resolve_ocr_class_id

    pua = "\ue002"
    assert _resolve_ocr_class_id(YOLO_CLASS_ELEMENT, pua) == YOLO_CLASS_ELEMENT
    icons = _known_icons_for_text(pua)
    assert icons
    assert not any("未知" in str(ii.get("chinese_id", "")) for ii in icons)


def test_should_keep_text_with_unmapped_pua_when_label_present() -> None:
    from cua_mcp.select_mouse_target import _known_icons_for_text, _resolve_ocr_class_id

    text = f"OK\uf000"
    assert _resolve_ocr_class_id(YOLO_CLASS_TEXT, text) == YOLO_CLASS_TEXT
    assert _known_icons_for_text(text) is None


def test_dedupe_overlapping_same_icon_keeps_one() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    star = [{"chinese_id": "星號、我的最愛"}]
    # Near-identical boxes like the log (center=[539,528], w=16, h=16 vs h=15).
    a = UiDetection(
        bbox=(531, 520, 16, 16),
        cx=539,
        cy=528,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=star,
    )
    b = UiDetection(
        bbox=(531, 521, 16, 15),
        cx=539,
        cy=528,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=star,
    )
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 1
    assert kept[0].bbox == (531, 520, 16, 16)


def test_dedupe_overlapping_same_text_keeps_one() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    a = _detection_from_bbox((489, 245, 29, 15), YOLO_CLASS_TEXT, text="圖片")
    b = _detection_from_bbox((490, 245, 29, 15), YOLO_CLASS_TEXT, text="圖片")
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 1
    assert kept[0].text == "圖片"


def test_dedupe_keeps_distinct_labels_even_if_overlapping() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    a = _detection_from_bbox((100, 100, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "星號、我的最愛"}])
    b = _detection_from_bbox((101, 100, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "時鐘、鬧鐘"}])
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 2


def test_dedupe_keeps_non_overlapping_same_label() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    pin = [{"chinese_id": "圖釘"}]
    a = _detection_from_bbox((100, 100, 12, 12), YOLO_CLASS_ELEMENT, icons=pin)
    b = _detection_from_bbox((300, 100, 12, 12), YOLO_CLASS_ELEMENT, icons=pin)
    kept = _dedupe_overlapping_detections([a, b])
    assert len(kept) == 2


def test_dedupe_keeps_text_over_overlapping_unknown() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    text = _detection_from_bbox((100, 100, 40, 16), YOLO_CLASS_TEXT, text="儲存")
    unknown = _detection_from_bbox((101, 100, 40, 16), PICKER_CLASS_UNKNOWN)
    kept = _dedupe_overlapping_detections([unknown, text])
    assert len(kept) == 1
    assert kept[0].class_id == YOLO_CLASS_TEXT
    assert kept[0].text == "儲存"


def test_dedupe_keeps_icons_over_overlapping_unknown() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    element = _detection_from_bbox(
        (100, 100, 20, 20),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "下載"}],
    )
    unknown = _detection_from_bbox((100, 100, 18, 18), PICKER_CLASS_UNKNOWN)
    kept = _dedupe_overlapping_detections([unknown, element])
    assert len(kept) == 1
    assert kept[0].class_id == YOLO_CLASS_ELEMENT
    assert kept[0].icons == [{"chinese_id": "下載"}]


def test_dedupe_keeps_overlapping_element_icon_and_text_box() -> None:
    from cua_mcp.select_mouse_target import _dedupe_overlapping_detections

    element = _detection_from_bbox(
        (100, 100, 24, 24),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "下載"}],
    )
    text = _detection_from_bbox((101, 102, 40, 16), YOLO_CLASS_TEXT, text="下載")
    kept = _dedupe_overlapping_detections([element, text])
    assert len(kept) == 2
    classes = {d.class_id for d in kept}
    assert classes == {YOLO_CLASS_ELEMENT, YOLO_CLASS_TEXT}

def test_fit_vertical_scrollbar_extends_to_up_down_v_arrows() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Track-only YOLO box; arrow buttons sit just outside the ends.
    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 555, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # Combo-box chevrons in the same column must not win.
    combo = _detection_from_bbox(
        (1679, 396, 16, 15),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down, combo])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[0] == 1680
    assert fitted.bbox[2] == 20
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    assert fitted.cy == 418 + (565 - 418) // 2


def test_fit_vertical_scrollbar_shrinks_to_triangle_ends() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((100, 50, 16, 400), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (102, 100, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (102, 300, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (100, 96, 16, 220)


def test_fit_horizontal_scrollbar_extends_to_left_right_arrows() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((220, 500, 100, 16), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (200, 502, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左V箭頭"}],
    )
    right = _detection_from_bbox(
        (330, 502, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, left, right])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 500
    assert fitted.bbox[3] == 16
    assert fitted.bbox[0] == 196
    assert fitted.bbox[0] + fitted.bbox[2] == 346
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"


def test_project_point_onto_scrollbar_snaps_cross_axis_only() -> None:
    from cua_mcp.scrollbar_arrows import project_point_onto_scrollbar

    vertical = (100, 100, 20, 200)
    assert project_point_onto_scrollbar(90, 180, vertical) == (100, 180)
    assert project_point_onto_scrollbar(140, 180, vertical) == (119, 180)
    assert project_point_onto_scrollbar(110, 180, vertical) == (110, 180)
    # Along-axis past the track stays past the track.
    assert project_point_onto_scrollbar(0, 40, vertical) == (100, 40)

    horizontal = (10, 100, 200, 16)
    assert project_point_onto_scrollbar(50, 40, horizontal) == (50, 100)
    assert project_point_onto_scrollbar(50, 130, horizontal) == (50, 115)
    assert project_point_onto_scrollbar(50, 108, horizontal) == (50, 108)


def test_fit_scrollbar_skips_when_end_arrows_missing() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up])
    assert out[0].bbox == scrollbar.bbox


def test_fit_scrollbar_skips_when_fitted_bbox_overlaps_text() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Short YOLO track; far arrows would stretch through a mid-track label.
    scrollbar = _detection_from_bbox((177, 400, 29, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (181, 46, 21, 23),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (185, 864, 14, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    text = _detection_from_bbox(
        (158, 420, 71, 11),
        YOLO_CLASS_TEXT,
        text="取消自動校時",
    )
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, down, text],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上V箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下V箭頭"
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_scrollbar_skips_when_fitted_bbox_overlaps_input() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((177, 400, 29, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (181, 46, 21, 23),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (185, 864, 14, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    field = _detection_from_bbox((160, 500, 80, 24), YOLO_CLASS_INPUT)
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, down, field],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_scrollbar_allows_input_overlap_on_end_arrow() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # event_005-style: input clips only the down-triangle band, not the open track.
    scrollbar = _detection_from_bbox((183, 45, 20, 473), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (186, 50, 12, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (186, 862, 13, 11),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    field = _detection_from_bbox((71, 871, 263, 43), YOLO_CLASS_INPUT)
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down, field])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (183, 46, 20, 831)
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_scrollbar_skips_when_input_straddles_arrow_and_interior() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((183, 400, 20, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (186, 50, 12, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (186, 862, 13, 11),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    # Overlaps down arrow and extends into the open track above it.
    field = _detection_from_bbox((160, 850, 80, 30), YOLO_CLASS_INPUT)
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, down, field],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_horizontal_scrollbar_allows_parallel_text_graze() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # event_001-style: footer text sits just above the bar; 1px vertical graze.
    scrollbar = _detection_from_bbox((410, 398, 669, 24), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (409, 406, 11, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (1724, 408, 7, 9),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    text = _detection_from_bbox(
        (520, 385, 285, 14),
        YOLO_CLASS_TEXT,
        text="離線14 通訊異常 0未驗證1_未知0 Lite 7",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, left, right, text]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (405, 398, 1330, 24)
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"


def test_fit_horizontal_scrollbar_skips_when_text_cuts_into_track() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((410, 398, 669, 24), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (409, 406, 11, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (1724, 408, 7, 9),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    # Deep vertical penetration into the open track (not a 1px graze).
    text = _detection_from_bbox(
        (520, 390, 200, 20),
        YOLO_CLASS_TEXT,
        text="status through track",
    )
    logs: list[str] = []
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, left, right, text],
        log_info=logs.append,
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == scrollbar.bbox
    assert any("skipped_overlap=1" in line for line in logs)


def test_fit_horizontal_scrollbar_allows_tiny_text_on_track() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import DEFAULT_SMALL_TEXT_AS_ELEMENT_MAX_SIDE

    # event_001 + yolo_ui_small: tiny YOLO text on the thumb/track (e.g. "mr").
    scrollbar = _detection_from_bbox((400, 403, 677, 20), YOLO_CLASS_SCROLLBAR)
    left = _detection_from_bbox(
        (412, 409, 6, 8),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (1724, 408, 7, 9),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    tiny = _detection_from_bbox(
        (617, 408, 12, 8),
        YOLO_CLASS_TEXT,
        text="mr",
    )
    assert (
        tiny.bbox[2] < DEFAULT_SMALL_TEXT_AS_ELEMENT_MAX_SIDE
        and tiny.bbox[3] < DEFAULT_SMALL_TEXT_AS_ELEMENT_MAX_SIDE
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, left, right, tiny]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox == (408, 403, 1327, 20)
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"


def test_fit_scrollbar_allows_overlap_with_other_scrollbar() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # event_003-style: vertical fit clips a horizontal bar at the corner.
    vertical = _detection_from_bbox((181, 132, 26, 738), YOLO_CLASS_SCROLLBAR)
    horizontal = _detection_from_bbox((205, 853, 1527, 22), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (185, 49, 15, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (185, 863, 14, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [vertical, horizontal, up, down]
    )
    fitted = next(d for d in out if d.bbox[0] == 181)
    assert fitted.bbox == (181, 45, 26, 835)
    assert next(d for d in out if d.bbox == horizontal.bbox).bbox == horizontal.bbox
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_scrollbar_still_extends_when_text_does_not_overlap() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 555, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # Label sits clear of the track column.
    text = _detection_from_bbox(
        (1500, 480, 80, 14),
        YOLO_CLASS_TEXT,
        text="側邊文字",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down, text])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_vertical_scrollbar_accepts_unknown_icon_as_end() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    # Bottom end is an unrecognized icon (common when icon_map misses a glyph).
    unknown_down = _detection_from_bbox(
        (1684, 555, 11, 10),
        PICKER_CLASS_UNKNOWN,
        text="\uf000",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, unknown_down])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    relabeled = next(
        d
        for d in out
        if d.bbox == unknown_down.bbox
    )
    assert relabeled.class_name == "element"
    assert relabeled.class_id == YOLO_CLASS_ELEMENT
    assert (relabeled.icons or [])[0]["chinese_id"] == "向下滾動箭頭"
    assert (relabeled.icons or [])[0]["pua"] == "\uf000"
    up_out = next(d for d in out if d.bbox == up.bbox)
    assert (up_out.icons or [])[0]["chinese_id"] == "向上滾動箭頭"


def test_fit_vertical_scrollbar_reclassifies_unknown_top_and_bottom() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    unknown_up = _detection_from_bbox(
        (1683, 418, 12, 13),
        PICKER_CLASS_UNKNOWN,
        text="\uf001",
    )
    unknown_down = _detection_from_bbox(
        (1684, 555, 11, 10),
        PICKER_CLASS_UNKNOWN,
        text="\uf002",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, unknown_up, unknown_down]
    )
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[unknown_up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[unknown_down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"
    assert by_bbox[unknown_up.bbox].class_name == "element"
    assert by_bbox[unknown_down.bbox].class_name == "element"


def test_fit_vertical_scrollbar_extends_far_without_gap_limit() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Arrows sit well beyond the old 48px gap; still extend to them.
    scrollbar = _detection_from_bbox((1680, 500, 20, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 300, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 700, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 296
    assert fitted.bbox[1] + fitted.bbox[3] == 714


def test_fit_vertical_scrollbar_prefers_unknown_over_wrong_direction() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    # Closer to the bottom end than the unknown, but wrong direction for top
    # priority: bottom should pick unknown before this down-arrow-as-fallback.
    wrong_near_bottom = _detection_from_bbox(
        (1684, 530, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    unknown_down = _detection_from_bbox(
        (1684, 555, 11, 10),
        PICKER_CLASS_UNKNOWN,
        text="\uf000",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, up, wrong_near_bottom, unknown_down]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 414
    assert fitted.bbox[1] + fitted.bbox[3] == 569
    relabeled = next(d for d in out if d.bbox == unknown_down.bbox)
    assert (relabeled.icons or [])[0]["chinese_id"] == "向下滾動箭頭"


def test_fit_vertical_scrollbar_picks_closest_to_center_on_each_side() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    # Center at y=540. Farther preferred arrows should lose to nearer ones
    # on the same side of the center.
    scrollbar = _detection_from_bbox((1680, 500, 20, 80), YOLO_CLASS_SCROLLBAR)
    near_up = _detection_from_bbox(
        (1683, 480, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    far_up = _detection_from_bbox(
        (1683, 300, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    near_down = _detection_from_bbox(
        (1684, 600, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    far_down = _detection_from_bbox(
        (1684, 800, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # Below-center up-arrow must not be used for the top end.
    up_on_bottom_side = _detection_from_bbox(
        (1683, 560, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    out = fit_scrollbar_bboxes_to_arrow_controls(
        [scrollbar, far_up, near_up, near_down, far_down, up_on_bottom_side]
    )
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 476
    assert fitted.bbox[1] + fitted.bbox[3] == 616


def test_create_vertical_scrollbar_from_v_arrow_pair() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (1683, 100, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 400, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = create_scrollbars_from_arrow_pairs([up, down])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (1681, 96, 17, 320)
    by_bbox = {d.bbox: d for d in out if d.class_name != "scrollbar"}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_create_horizontal_scrollbar_from_triangle_pair() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    left = _detection_from_bbox(
        (200, 502, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向左三角"}],
    )
    right = _detection_from_bbox(
        (500, 504, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向右三角"}],
    )
    out = create_scrollbars_from_arrow_pairs([left, right])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (196, 500, 320, 18)
    by_bbox = {d.bbox: d for d in out if d.class_name != "scrollbar"}
    assert by_bbox[left.bbox].icons[0]["chinese_id"] == "向左滾動箭頭"
    assert by_bbox[right.bbox].icons[0]["chinese_id"] == "向右滾動箭頭"


def test_create_scrollbar_skips_when_yolo_scrollbar_overlaps() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    scrollbar = _detection_from_bbox((1680, 100, 20, 320), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 100, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 400, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = create_scrollbars_from_arrow_pairs([scrollbar, up, down])
    assert sum(1 for d in out if d.class_name == "scrollbar") == 1
    assert out[0].bbox == scrollbar.bbox
    assert (out[1].icons or [{}])[0].get("chinese_id") == "向上V箭頭"
    assert (out[2].icons or [{}])[0].get("chinese_id") == "向下V箭頭"


def test_create_scrollbar_allows_overlap_with_perpendicular_scrollbar() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    # event_001-style: vertical pair clips a horizontal bar at the corner.
    horizontal = _detection_from_bbox((839, 480, 885, 33), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1723, 490, 18, 27),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (1727, 848, 11, 8),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = create_scrollbars_from_arrow_pairs([horizontal, up, down])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 2
    assert horizontal.bbox in {d.bbox for d in scrollbars}
    assert (1721, 486, 22, 374) in {d.bbox for d in scrollbars}
    by_bbox = {d.bbox: d for d in out if d.class_name != "scrollbar"}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_create_scrollbar_skips_when_union_overlaps_text() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (100, 50, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (100, 300, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    text = _detection_from_bbox(
        (98, 150, 40, 20),
        YOLO_CLASS_TEXT,
        text="內容",
    )
    out = create_scrollbars_from_arrow_pairs([up, down, text])
    assert not any(d.class_name == "scrollbar" for d in out)


def test_create_scrollbar_skips_when_union_overlaps_input() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (100, 50, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (100, 300, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    field = _detection_from_bbox((98, 150, 40, 20), YOLO_CLASS_INPUT)
    out = create_scrollbars_from_arrow_pairs([up, down, field])
    assert not any(d.class_name == "scrollbar" for d in out)


def test_create_scrollbar_allows_input_outside_end_arrow_within_main_expand() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    # Matches Chrome's 2px toolbar separator (y=114..116) sitting just above
    # the top scrollbar arrow (y=119..132), within the +4px main-axis expand.
    separator = _detection_from_bbox((0, 114, 1920, 2), YOLO_CLASS_INPUT)
    up = _detection_from_bbox(
        (1904, 119, 15, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上三角"}],
    )
    down = _detection_from_bbox(
        (1904, 1015, 14, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = create_scrollbars_from_arrow_pairs([separator, up, down])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (1902, 115, 19, 917)


def test_create_scrollbar_ignores_text_overlapping_end_arrow() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (904, 450, 14, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (904, 574, 12, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # OCR misread on the up-arrow glyph — any overlap is ignored.
    ghost = _detection_from_bbox(
        (903, 454, 12, 9),
        YOLO_CLASS_TEXT,
        text="機",
    )
    out = create_scrollbars_from_arrow_pairs([up, down, ghost])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (902, 446, 18, 142)
    by_bbox = {d.bbox: d for d in out}
    assert by_bbox[up.bbox].icons[0]["chinese_id"] == "向上滾動箭頭"
    assert by_bbox[down.bbox].icons[0]["chinese_id"] == "向下滾動箭頭"


def test_create_scrollbar_ignores_partial_text_overlap_on_end_arrow() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (100, 50, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (100, 300, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    # Only partial overlap with the up arrow — still ignored.
    text = _detection_from_bbox(
        (106, 50, 12, 12),
        YOLO_CLASS_TEXT,
        text="半",
    )
    out = create_scrollbars_from_arrow_pairs([up, down, text])
    assert sum(1 for d in out if d.class_name == "scrollbar") == 1


def test_fit_scrollbar_ignores_text_overlapping_end_arrow() -> None:
    from cua_mcp.scrollbar_arrows import fit_scrollbar_bboxes_to_arrow_controls

    scrollbar = _detection_from_bbox((904, 480, 14, 80), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (904, 450, 14, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (904, 574, 12, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    ghost = _detection_from_bbox(
        (903, 454, 12, 9),
        YOLO_CLASS_TEXT,
        text="機",
    )
    out = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down, ghost])
    fitted = next(d for d in out if d.class_name == "scrollbar")
    assert fitted.bbox[1] == 446
    assert fitted.bbox[1] + fitted.bbox[3] == 588


def test_create_scrollbar_skips_misaligned_pair() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (100, 50, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    # Far to the right — not the same column.
    down = _detection_from_bbox(
        (300, 400, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    out = create_scrollbars_from_arrow_pairs([up, down])
    assert not any(d.class_name == "scrollbar" for d in out)


def test_create_scrollbar_skips_cross_family_pair() -> None:
    from cua_mcp.scrollbar_arrows import create_scrollbars_from_arrow_pairs

    up = _detection_from_bbox(
        (100, 50, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (100, 400, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = create_scrollbars_from_arrow_pairs([up, down])
    assert not any(d.class_name == "scrollbar" for d in out)


def test_create_scrollbar_does_not_steal_fitted_yolo_arrows() -> None:
    from cua_mcp.scrollbar_arrows import (
        create_scrollbars_from_arrow_pairs,
        fit_scrollbar_bboxes_to_arrow_controls,
    )

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上V箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 555, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    fitted = fit_scrollbar_bboxes_to_arrow_controls([scrollbar, up, down])
    out = create_scrollbars_from_arrow_pairs(fitted)
    assert sum(1 for d in out if d.class_name == "scrollbar") == 1
    fitted_sb = next(d for d in out if d.class_name == "scrollbar")
    assert fitted_sb.bbox[1] == 414
    assert fitted_sb.bbox[1] + fitted_sb.bbox[3] == 569


def test_drop_scrollbars_without_arrow_ends_removes_bare_yolo_bar() -> None:
    from cua_mcp.scrollbar_arrows import drop_scrollbars_without_arrow_ends

    bare = _detection_from_bbox((603, 852, 476, 20), YOLO_CLASS_SCROLLBAR)
    text = _detection_from_bbox((618, 855, 60, 12), YOLO_CLASS_TEXT, text="M1TTKT47A")
    out = drop_scrollbars_without_arrow_ends([bare, text])
    assert not any(d.class_name == "scrollbar" for d in out)
    assert out[0].text == "M1TTKT47A"


def test_drop_scrollbars_without_arrow_ends_keeps_v_arrow_pair() -> None:
    from cua_mcp.scrollbar_arrows import drop_scrollbars_without_arrow_ends

    scrollbar = _detection_from_bbox((1680, 418, 20, 147), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1683, 418, 12, 13),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上滾動箭頭"}],
    )
    down = _detection_from_bbox(
        (1684, 555, 11, 10),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下滾動箭頭"}],
    )
    out = drop_scrollbars_without_arrow_ends([scrollbar, up, down])
    assert sum(1 for d in out if d.class_name == "scrollbar") == 1


def test_drop_scrollbars_without_arrow_ends_keeps_double_v_up_arrow() -> None:
    from cua_mcp.scrollbar_arrows import drop_scrollbars_without_arrow_ends

    scrollbar = _detection_from_bbox((1426, 135, 22, 864), YOLO_CLASS_SCROLLBAR)
    up = _detection_from_bbox(
        (1425, 129, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向上雙V箭頭"}],
    )
    down = _detection_from_bbox(
        (1427, 988, 12, 11),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下三角"}],
    )
    out = drop_scrollbars_without_arrow_ends([scrollbar, up, down])
    assert sum(1 for d in out if d.class_name == "scrollbar") == 1


def test_drop_scrollbars_without_arrow_ends_rejects_unknown_only_ends() -> None:
    from cua_mcp.scrollbar_arrows import drop_scrollbars_without_arrow_ends
    from cua_mcp.yolo_onnx import PICKER_CLASS_UNKNOWN

    scrollbar = _detection_from_bbox((1680, 440, 20, 100), YOLO_CLASS_SCROLLBAR)
    unknown_up = _detection_from_bbox(
        (1683, 418, 12, 13),
        PICKER_CLASS_UNKNOWN,
        icons=[{"chinese_id": "未知圖示"}],
    )
    unknown_down = _detection_from_bbox(
        (1684, 555, 11, 10),
        PICKER_CLASS_UNKNOWN,
        icons=[{"chinese_id": "未知圖示"}],
    )
    out = drop_scrollbars_without_arrow_ends(
        [scrollbar, unknown_up, unknown_down]
    )
    assert not any(d.class_name == "scrollbar" for d in out)


def test_merge_overlapping_scrollbars_unions_high_iou_pair() -> None:
    from cua_mcp.scrollbar_arrows import merge_overlapping_scrollbars

    a = _detection_from_bbox((100, 50, 20, 200), YOLO_CLASS_SCROLLBAR)
    b = _detection_from_bbox((102, 80, 18, 200), YOLO_CLASS_SCROLLBAR)
    text = _detection_from_bbox((0, 0, 40, 20), YOLO_CLASS_TEXT, text="x")
    out = merge_overlapping_scrollbars([text, a, b])
    scrollbars = [d for d in out if d.class_name == "scrollbar"]
    assert len(scrollbars) == 1
    assert scrollbars[0].bbox == (100, 50, 20, 230)
    assert out[0].text == "x"


def test_merge_overlapping_scrollbars_skips_low_iou() -> None:
    from cua_mcp.scrollbar_arrows import merge_overlapping_scrollbars

    a = _detection_from_bbox((100, 0, 20, 100), YOLO_CLASS_SCROLLBAR)
    b = _detection_from_bbox((100, 200, 20, 100), YOLO_CLASS_SCROLLBAR)
    out = merge_overlapping_scrollbars([a, b])
    assert sum(1 for d in out if d.class_name == "scrollbar") == 2


def test_iou_xywh_near_identical_boxes() -> None:
    from cua_mcp.geometry import iou_xywh

    a = (531, 520, 16, 16)
    b = (531, 521, 16, 15)
    assert iou_xywh(a, b) > 0.5


def test_expand_keep_indices_adds_same_text_and_icon_labels() -> None:
    from cua_mcp.select_mouse_target import _expand_keep_indices_with_similar

    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "圖片"}]),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((100, 0, 30, 15), YOLO_CLASS_TEXT, text="圖片"),
        _detection_from_bbox((150, 0, 30, 15), YOLO_CLASS_TEXT, text="下載"),
        _detection_from_bbox((200, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "圖片"}]),
        _detection_from_bbox((250, 0, 30, 15), YOLO_CLASS_TEXT, text="圖片"),
        _detection_from_bbox((300, 0, 30, 15), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((350, 0, 40, 15), YOLO_CLASS_TEXT, text="文件\\Repos\\Git"),
    ]
    # LLM kept one 文件 and one 圖片 text row (under-recall).
    expanded = _expand_keep_indices_with_similar(detections, [1, 2])
    assert expanded == [0, 1, 2, 4, 5, 6]


def test_expand_keep_indices_ignores_blank_detections() -> None:
    from cua_mcp.select_mouse_target import _expand_keep_indices_with_similar

    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((100, 0, 20, 20), YOLO_CLASS_ELEMENT),
    ]
    expanded = _expand_keep_indices_with_similar(detections, [0, 1])
    assert expanded == [0, 1]


def test_normalize_similarity_label_strips_hub_wrappers() -> None:
    from cua_mcp.select_mouse_target import _normalize_similarity_label

    assert _normalize_similarity_label("「擷取」文字") == "擷取"
    assert _normalize_similarity_label("『檔案』圖示") == "檔案"
    assert _normalize_similarity_label("【Edge】圖示") == "Edge"
    assert _normalize_similarity_label("〔排序〕文字") == "排序"
    assert _normalize_similarity_label('[Submit]按鈕') == "Submit"
    assert _normalize_similarity_label('"Chrome"圖示') == "Chrome"
    assert _normalize_similarity_label("  「Edge」圖示  ") == "Edge"
    assert _normalize_similarity_label("擷取") == "擷取"
    assert _normalize_similarity_label("輸入欄") == "輸入欄"
    assert _normalize_similarity_label("") == ""
    assert _normalize_similarity_label("「」文字") == "「」文字"
    assert _normalize_similarity_label('""文字') == '""文字'
    # Office UIA names keep [role] brackets; do not collapse to the short label.
    assert _normalize_similarity_label("[檔案] 索引標籤") == "[檔案] 索引標籤"
    assert _normalize_similarity_label("「[檔案] 索引標籤」按鈕") == "[檔案] 索引標籤"
    # Spatial landmark phrases still unwrap the quoted control name.
    assert _normalize_similarity_label("在「註解」按鈕的左邊") == "註解"


def test_normalize_similarity_label_ocr_canonicalization() -> None:
    from cua_mcp.select_mouse_target import _normalize_similarity_label

    assert _normalize_similarity_label("Foo|") == "Foo"
    assert _normalize_similarity_label("|Foo|") == "Foo"
    assert _normalize_similarity_label(" |Foo| ") == "Foo"
    assert _normalize_similarity_label("a|b") == "a|b"
    assert _normalize_similarity_label("「More...」文字") == "More…"
    assert _normalize_similarity_label("More...") == "More…"
    assert _normalize_similarity_label("Save⋯") == "Save…"
    assert _normalize_similarity_label("Save‥") == "Save…"
    assert _normalize_similarity_label("【Ｅｄｇｅ】圖示") == "Edge"
    assert _normalize_similarity_label("A–B") == "A-B"
    assert _normalize_similarity_label("A—B") == "A-B"
    assert _normalize_similarity_label("A－B") == "A-B"
    assert _normalize_similarity_label("A─B") == "A-B"
    assert _normalize_similarity_label("完成。") == "完成."
    assert _normalize_similarity_label("甲、乙") == "甲,乙"
    assert _normalize_similarity_label("IDE") == "lDE"
    assert _normalize_similarity_label("file1") == "filel"
    assert _normalize_similarity_label("O0") == "00"
    assert _normalize_similarity_label("\u00a0Edge\u00a0") == "Edge"
    assert _normalize_similarity_label("　Edge　") == "Edge"
    assert _normalize_similarity_label("hello\u00a0world") == "hello world"


def test_label_similarity_hub_query_matches_ocr_near_miss() -> None:
    from cua_mcp.select_mouse_target import _label_similarity

    # OCR misread 擷取 → 握取; hub wrapper must not dilute the ratio below threshold.
    assert _label_similarity("「擷取」文字", "握取") == 0.5
    assert _label_similarity("『擷取』文字", "握取") == 0.5
    assert _label_similarity("【擷取】", "擷取") == 1.0
    assert _label_similarity('"擷取"', "擷取") == 1.0
    assert _label_similarity("[擷取]文字", "擷取") == 1.0
    assert _label_similarity("「擷取」文字", "文字文件") == 0.0
    assert _label_similarity("「Edge」圖示", "Edge") == 1.0
    # Hub query and raw Office UIA Name must exact-match after normalize.
    assert _label_similarity("「[檔案] 索引標籤」按鈕", "[檔案] 索引標籤") == 1.0


def test_detection_exact_match_office_bracket_tab_name() -> None:
    from cua_mcp.select_mouse_target import _detection_exact_match_to_query
    from cua_mcp.select_ui_element import UiDetection

    det = UiDetection(
        bbox=(0, 0, 10, 10),
        cx=0,
        cy=0,
        class_id=0,
        class_name="text",
        text="[檔案] 索引標籤",
        source="uia",
        uia_control_type="button",
    )
    assert _detection_exact_match_to_query(det, "「[檔案] 索引標籤」按鈕")
    assert _detection_exact_match_to_query(
        det, "[檔案] 索引標籤", recorded_anchor=True
    )


def test_normalize_strips_uia_shell_status_tails() -> None:
    from cua_mcp.select_mouse_target import (
        _detection_exact_match_to_query,
        _normalize_recorded_anchor_label,
        _normalize_similarity_label,
    )
    from cua_mcp.select_ui_element import UiDetection

    assert _normalize_similarity_label("Excel - 已釘選") == "Excel"
    assert (
        _normalize_similarity_label("Google Chrome - 1 個執行中視窗 - 已釘選")
        == "Google Chrome"
    )
    assert _normalize_similarity_label("「文件 (已釘選)」文字") == "文件"
    assert (
        _normalize_recorded_anchor_label("Cursor - 2 個執行中視窗") == "Cursor"
    )
    det = UiDetection(
        bbox=(0, 0, 10, 10),
        cx=0,
        cy=0,
        class_id=0,
        class_name="button",
        text="Excel",
        source="uia",
        uia_control_type="button",
    )
    assert _detection_exact_match_to_query(det, "Excel - 已釘選")
    assert _detection_exact_match_to_query(
        det, "「Excel - 1 個執行中視窗 - 已釘選」按鈕"
    )


def test_matches_for_phrase_recorded_anchor_skips_hub_unwrap() -> None:
    from cua_mcp.select_mouse_target import _matches_for_phrase
    from cua_mcp.select_ui_element import UiDetection

    det = UiDetection(
        bbox=(0, 0, 67, 37),
        cx=37,
        cy=78,
        class_id=0,
        class_name="text",
        text="[檔案] 索引標籤",
        source="uia",
        uia_control_type="button",
    )
    peer = UiDetection(
        bbox=(100, 20, 32, 33),
        cx=116,
        cy=36,
        class_id=0,
        class_name="text",
        text="儲存檔案",
        source="uia",
        uia_control_type="button",
    )
    hits = _matches_for_phrase(
        [det, peer],
        "[檔案] 索引標籤",
        control_type_token="button",
        recorded_anchor=True,
    )
    assert [item.text for item in hits] == ["[檔案] 索引標籤"]


def test_label_similarity_ocr_canonicalization_folds() -> None:
    from cua_mcp.select_mouse_target import _label_similarity

    assert _label_similarity("Foo|", "Foo") == 1.0
    assert _label_similarity("Save...", "Save…") == 1.0
    assert _label_similarity("Save⋯", "Save…") == 1.0
    assert _label_similarity("Save‥", "Save…") == 1.0
    assert _label_similarity("IDE", "lDE") == 1.0
    assert _label_similarity("file1", "filel") == 1.0
    assert _label_similarity("O0", "00") == 1.0
    assert _label_similarity("A–B", "A-B") == 1.0
    assert _label_similarity("A—B", "A-B") == 1.0
    assert _label_similarity("A－B", "A-B") == 1.0
    assert _label_similarity("完成。", "完成.") == 1.0
    assert _label_similarity("【Ｅｄｇｅ】圖示", "Edge") == 1.0
    assert _label_similarity("hello\u00a0world", "hello world") == 1.0
    assert _label_similarity("「More...」文字", "More…") == 1.0


def test_label_similarity_compound_uia_name_matches_short_ocr() -> None:
    from cua_mcp.select_mouse_target import (
        _label_similarity,
        _recorded_anchor_label_similarity,
    )

    # AutomationId-style Name|role|id vs visible OCR Name head.
    assert _label_similarity("異動認列|TopTab|Allot", "異動認列") == 1.0
    assert _recorded_anchor_label_similarity("異動認列|TopTab|Allot", "異動認列") == 1.0
    assert _label_similarity("「異動認列|TopTab|Allot」文字", "異動認列") == 1.0
    # Name|Value vs Value-only OCR (table cell / tree item).
    assert _label_similarity("電腦名稱|lannie-Ubuntu26", "lannie-Ubuntu26") == 1.0
    assert (
        _recorded_anchor_label_similarity("電腦名稱|lannie-Ubuntu26", "lannie-Ubuntu26")
        == 1.0
    )
    # Unrelated short labels must stay below the mouse-filter threshold.
    assert _label_similarity("異動認列|TopTab|Allot", "衝突處理") < 0.8
    assert _recorded_anchor_label_similarity("異動認列|TopTab|Allot", "衝突處理") < 0.8
    # Existing Office / hub-wrapper cases still exact-match.
    assert _label_similarity("「[檔案] 索引標籤」按鈕", "[檔案] 索引標籤") == 1.0


def test_filter_mouse_candidates_compound_uia_anchor_matches_ocr(
) -> None:
    from cua_mcp.select_mouse_target import _filter_mouse_candidates

    detections = [
        _detection_from_bbox((500, 30, 52, 14), YOLO_CLASS_TEXT, text="異動認列"),
        _detection_from_bbox((740, 30, 53, 14), YOLO_CLASS_TEXT, text="衝突處理"),
        _detection_from_bbox((10, 24, 39, 13), YOLO_CLASS_TEXT, text="功能列"),
    ]
    anchor_matches, nearby_matches = _filter_mouse_candidates(
        detections,
        "異動認列|TopTab|Allot",
        ["在「衝突處理」文字的左邊", "在「功能列」文字的右邊"],
        recorded_anchor=True,
    )
    assert [det.text for det in anchor_matches] == ["異動認列"]
    assert {det.text for det in nearby_matches} == {"衝突處理", "功能列"}


def test_prefilter_keeps_ocr_near_miss_over_shared_suffix() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 30, 15), YOLO_CLASS_TEXT, text="握取"),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="文字文件"),
        _detection_from_bbox((100, 0, 30, 15), YOLO_CLASS_TEXT, text="新增文字文件.txt"),
    ]
    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections, "「擷取」文字", []
    )
    assert [detections[i].text for i in anchor_indices] == ["握取"]
    assert nearby_indices == []


def test_prefilter_matches_ocr_typo_panel_settings() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 51, 12), YOLO_CLASS_TEXT, text="面板設定"),
        _detection_from_bbox((50, 0, 75, 17), YOLO_CLASS_TEXT, text="管理面板"),
        _detection_from_bbox(
            (100, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "螢幕"}]
        ),
    ]
    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections,
        "「面板詢定」文字",
        ["「W」未知", "「螢幕」圖示"],
    )
    assert [detections[i].text for i in anchor_indices] == ["面板設定"]
    assert [detections[i].class_name for i in nearby_indices] == ["element"]


def test_prefilter_keeps_top_anchor_score_excludes_partial_panel_match() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 51, 12), YOLO_CLASS_TEXT, text="面板設定"),
        _detection_from_bbox((50, 0, 75, 17), YOLO_CLASS_TEXT, text="管理面板"),
        _detection_from_bbox((100, 0, 53, 12), YOLO_CLASS_TEXT, text="資訊面板"),
    ]
    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections,
        "「面板設定」文字",
        [],
    )
    assert [detections[i].text for i in anchor_indices] == ["面板設定"]
    assert nearby_indices == []


def test_prefilter_keeps_tied_top_anchor_scores() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 30, 15), YOLO_CLASS_TEXT, text="Submit"),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="Submit"),
        _detection_from_bbox((100, 0, 30, 15), YOLO_CLASS_TEXT, text="Cancel"),
    ]
    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections,
        "「Submit」文字",
        [],
    )
    assert [detections[i].text for i in anchor_indices] == ["Submit", "Submit"]
    assert nearby_indices == []


def test_prefilter_nearby_keeps_only_top_similarity_score() -> None:
    """「新竹公司」must not also pull in lower-scoring 「新竹總部」as a landmark."""
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 9, 11), YOLO_CLASS_TEXT, text="", icons=[{"chinese_id": "展開節點"}]),
        _detection_from_bbox((50, 0, 80, 14), YOLO_CLASS_TEXT, text="|龅速的網域 (3)"),
        _detection_from_bbox((50, 30, 72, 13), YOLO_CLASS_TEXT, text="新竹公司 (17)"),
        _detection_from_bbox((50, 90, 66, 13), YOLO_CLASS_TEXT, text="新竹總部 (6)"),
        _detection_from_bbox((200, 0, 60, 12), YOLO_CLASS_TEXT, text="龜速的網域"),
    ]
    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections,
        "「展開節點」圖示",
        ["「龜速的網域 (3)」文字", "「新竹公司 (17)」文字"],
    )
    assert [detections[i].icons[0]["chinese_id"] for i in anchor_indices] == ["展開節點"]
    assert [detections[i].text for i in nearby_indices] == [
        "|龅速的網域 (3)",
        "新竹公司 (17)",
    ]


def test_prefilter_nearby_keeps_tied_top_scores() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "資料夾"}]),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="圖片"),
        _detection_from_bbox((100, 0, 30, 15), YOLO_CLASS_TEXT, text="圖片"),
        _detection_from_bbox((150, 0, 30, 15), YOLO_CLASS_TEXT, text="圖檔"),
    ]
    _, nearby_indices = _prefilter_detections_by_similarity(
        detections,
        "「資料夾」圖示",
        ["「圖片」文字"],
    )
    assert [detections[i].text for i in nearby_indices] == ["圖片", "圖片"]


def test_filter_mouse_candidates_splits_anchor_and_nearby_by_similarity() -> None:
    from cua_mcp.select_mouse_target import _filter_mouse_candidates

    detections = [
        _detection_from_bbox((0, 0, 30, 15), YOLO_CLASS_TEXT, text="下載"),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox(
            (100, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Chrome"}]
        ),
        _detection_from_bbox((150, 0, 30, 15), YOLO_CLASS_TEXT, text="圖片"),
    ]
    anchor_matches, nearby_matches = _filter_mouse_candidates(
        detections,
        "「文件」文字",
        ["「Chrome」圖示", "「圖片」文字"],
    )
    assert [d.text for d in anchor_matches] == ["文件"]
    assert [d.text or (d.icons or [{}])[0].get("chinese_id") for d in nearby_matches] == [
        "Chrome",
        "圖片",
    ]


def test_filter_mouse_candidates_dedupes_anchor_from_nearby() -> None:
    from cua_mcp.select_mouse_target import _filter_mouse_candidates

    detections = [
        _detection_from_bbox((0, 0, 30, 15), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="下載"),
    ]
    anchor_matches, nearby_matches = _filter_mouse_candidates(
        detections,
        "「文件」文字",
        ["「文件」文字"],
    )
    assert len(anchor_matches) == 1
    assert anchor_matches[0].text == "文件"
    assert nearby_matches == []


def test_prefilter_detections_by_similarity_keeps_anchor_and_nearby() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 30, 15), YOLO_CLASS_TEXT, text="簡"),
        _detection_from_bbox(
            (50, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "資料夾"}]
        ),
        _detection_from_bbox(
            (100, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Edge"}]
        ),
        _detection_from_bbox(
            (150, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Copilot"}]
        ),
        _detection_from_bbox(
            (200, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Chrome"}]
        ),
        _detection_from_bbox((250, 0, 30, 15), YOLO_CLASS_TEXT, text="下載"),
    ]
    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections,
        "資料夾",
        ["「Edge」圖示", "「Copilot」圖示"],
    )
    anchor_labels = [
        detections[i].text or (detections[i].icons or [{}])[0].get("chinese_id")
        for i in anchor_indices
    ]
    nearby_labels = [
        detections[i].text or (detections[i].icons or [{}])[0].get("chinese_id")
        for i in nearby_indices
    ]
    assert anchor_labels == ["資料夾"]
    assert nearby_labels == ["Edge", "Copilot"]


def test_prefilter_detections_by_similarity_empty_when_no_match() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 30, 15), YOLO_CLASS_TEXT, text="簡"),
        _detection_from_bbox(
            (50, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Chrome"}]
        ),
    ]
    assert _prefilter_detections_by_similarity(
        detections,
        "資料夾",
        ["「Edge」圖示"],
    ) == ([], [])


def test_filter_mouse_candidates_empty_similarity_returns_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp.select_mouse_target import _filter_mouse_candidates

    class _FakeRunManager:
        def log_info(self, message: str) -> None:
            return None

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: _FakeRunManager(),
    )

    detections = [
        _detection_from_bbox(
            (0, 0, 448, 12),
            YOLO_CLASS_TEXT,
            text="我們名樣的豐富和美善,為要讓我們可以高學神、服事神,不是為了要服事我們自...",
        ),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="搜尋聊天和訊息"),
    ]
    anchor_matches, nearby_matches = _filter_mouse_candidates(
        detections,
        "「我自己」文字",
        [],
    )
    assert anchor_matches == []
    assert nearby_matches == []


def test_prefilter_detections_by_similarity_keeps_input_and_scrollbar() -> None:
    from cua_mcp.select_mouse_target import _prefilter_detections_by_similarity

    detections = [
        _detection_from_bbox((0, 0, 80, 24), YOLO_CLASS_INPUT),
        _detection_from_bbox((100, 0, 12, 100), YOLO_CLASS_SCROLLBAR),
        _detection_from_bbox((50, 0, 30, 15), YOLO_CLASS_TEXT, text="排序"),
        _detection_from_bbox(
            (200, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "向下V箭頭"}]
        ),
        _detection_from_bbox(
            (300, 0, 20, 20), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "Chrome"}]
        ),
    ]
    anchor_indices, nearby_indices = _prefilter_detections_by_similarity(
        detections,
        "輸入欄",
        ["「排序」文字", "「向下V箭頭」圖示"],
    )
    anchor_labels = [detections[i].class_name for i in anchor_indices]
    nearby_labels = [detections[i].class_name for i in nearby_indices]
    assert anchor_labels == ["input"]
    assert nearby_labels == ["text", "element"]
    assert detections[nearby_indices[0]].text == "排序"
    assert (detections[nearby_indices[1]].icons or [{}])[0].get("chinese_id") == "向下V箭頭"

    anchor_scroll, nearby_scroll = _prefilter_detections_by_similarity(
        detections,
        "滾動條",
        [],
    )
    assert [detections[i].class_name for i in anchor_scroll] == ["scrollbar"]
    assert nearby_scroll == []


def test_two_nearest_indices_by_center_distance() -> None:
    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="遠"),  # center 10,10
        _detection_from_bbox((56, 280, 28, 14), YOLO_CLASS_TEXT, text="下載"),  # ~70,287
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件"),  # ~69,309
        _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片"),  # ~69,341
        _detection_from_bbox((500, 500, 20, 20), YOLO_CLASS_TEXT, text="遠2"),
    ]
    assert _two_nearest_indices(detections, 2) == [1, 3]


def test_two_nearest_indices_single_and_empty() -> None:
    alone = [_detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="A")]
    assert _two_nearest_indices(alone, 0) == []
    pair = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="A"),
        _detection_from_bbox((40, 0, 20, 20), YOLO_CLASS_TEXT, text="B"),
    ]
    assert _two_nearest_indices(pair, 0) == [1]


def test_assign_exclusive_neighbors_to_closest_anchor() -> None:
    anchors = [
        _detection_from_bbox((1000, 160, 60, 20), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件"),
    ]
    nearby = [
        _detection_from_bbox((20, 300, 16, 16), PICKER_CLASS_UNKNOWN, text="目"),
        _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片"),
    ]
    assigned = _assign_exclusive_neighbors_to_anchors(anchors, nearby)
    assert assigned[0] == []
    assert {d.text for d in assigned[1]} == {"目", "圖片"}


def test_prefilter_anchors_by_nearby_keeps_full_coverage() -> None:
    """Reproduce 1_1.log: only the 「文件」near 「目」/「圖片」covers both landmarks."""
    wrong_far = _detection_from_bbox((1057, 182, 31, 15), YOLO_CLASS_TEXT, text="文件")
    correct = _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件")
    other = _detection_from_bbox((1467, 380, 30, 14), YOLO_CLASS_TEXT, text="文件")
    partial = _detection_from_bbox((474, 634, 30, 14), YOLO_CLASS_TEXT, text="文件")
    anchors = [wrong_far, correct, other, partial]
    nearby_matches = [
        _detection_from_bbox((20, 300, 16, 16), PICKER_CLASS_UNKNOWN, text="目"),
        _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片"),
        # Second 「圖片」closer to partial; should not steal full coverage from correct.
        _detection_from_bbox((500, 620, 28, 14), YOLO_CLASS_TEXT, text="圖片"),
    ]
    kept = _prefilter_anchors_by_nearby(
        anchors, nearby_matches, ["目未知", "圖片文字"]
    )
    assert kept == [correct]


def test_admit_unknown_icon_peers_step8_style_picks_end_chevron() -> None:
    """OCR-missed End chevron is admitted; nearby sides drop the Start seed."""
    from cua_mcp.select_mouse_target import (
        _admit_unknown_icon_peers,
        _merge_anchor_detections,
        _prefilter_anchors_by_nearby,
    )

    # Geometry from 政策制定 step 8 / event_014.
    start_arrow = _detection_from_bbox(
        (892, 430, 13, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    end_arrow_unknown = _detection_from_bbox(
        (1048, 430, 14, 15),
        PICKER_CLASS_UNKNOWN,
    )
    large_unknown = _detection_from_bbox(
        (300, 400, 80, 80),
        PICKER_CLASS_UNKNOWN,
    )
    text_unknown = _detection_from_bbox(
        (1050, 500, 14, 14),
        PICKER_CLASS_UNKNOWN,
        text="搜",
    )
    landmark_start_time = _detection_from_bbox(
        (812, 431, 28, 11), YOLO_CLASS_TEXT, text="07:00"
    )
    landmark_end_label = _detection_from_bbox(
        (926, 431, 30, 14), YOLO_CLASS_TEXT, text="終止"
    )
    landmark_error = _detection_from_bbox(
        (770, 463, 199, 16),
        YOLO_CLASS_TEXT,
        text="求起始時間必須小於終止時間!",
    )
    detections = [
        start_arrow,
        end_arrow_unknown,
        large_unknown,
        text_unknown,
        landmark_start_time,
        landmark_end_label,
        landmark_error,
    ]
    nearby_matches = [landmark_start_time, landmark_end_label, landmark_error]
    nearby_phrases = [
        "在「終止」文字的右邊",
        "在「07:00」文字的右邊",
        "在「求起始時間必須小於終止時間!」文字的右上方",
    ]

    admitted = _admit_unknown_icon_peers(
        detections,
        [start_arrow],
        nearby_matches,
        nearby_phrases,
        anchor="「向下V箭頭」圖示",
    )
    assert admitted == [end_arrow_unknown]

    merged = _merge_anchor_detections([start_arrow], admitted)
    kept = _prefilter_anchors_by_nearby(merged, nearby_matches, nearby_phrases)
    assert kept == [end_arrow_unknown]


def test_admit_unknown_icon_peers_requires_icon_target_and_directed_sides() -> None:
    from cua_mcp.select_mouse_target import _admit_unknown_icon_peers

    labeled = _detection_from_bbox(
        (100, 100, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    unknown = _detection_from_bbox((200, 100, 16, 16), PICKER_CLASS_UNKNOWN)
    landmark = _detection_from_bbox((150, 100, 30, 14), YOLO_CLASS_TEXT, text="終止")
    detections = [labeled, unknown, landmark]

    # No directed side → no admit.
    assert (
        _admit_unknown_icon_peers(
            detections,
            [labeled],
            [landmark],
            ["「終止」文字"],
            anchor="「向下V箭頭」圖示",
        )
        == []
    )
    # Text target (no 圖示 / no icon labels on seed) → no admit.
    text_seed = _detection_from_bbox((100, 100, 30, 14), YOLO_CLASS_TEXT, text="終止")
    assert (
        _admit_unknown_icon_peers(
            [text_seed, unknown, landmark],
            [text_seed],
            [landmark],
            ["在「終止」文字的右邊"],
            anchor="「終止」文字",
        )
        == []
    )
    # Wrong side for the unknown → no admit.
    assert (
        _admit_unknown_icon_peers(
            detections,
            [labeled],
            [landmark],
            ["在「終止」文字的左邊"],
            anchor="「向下V箭頭」圖示",
        )
        == []
    )


def test_admit_unknown_icon_peers_skips_size_incompatible() -> None:
    from cua_mcp.select_mouse_target import _admit_unknown_icon_peers

    labeled = _detection_from_bbox(
        (100, 100, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "向下V箭頭"}],
    )
    huge_unknown = _detection_from_bbox((200, 100, 60, 60), PICKER_CLASS_UNKNOWN)
    landmark = _detection_from_bbox((150, 100, 30, 14), YOLO_CLASS_TEXT, text="終止")
    assert (
        _admit_unknown_icon_peers(
            [labeled, huge_unknown, landmark],
            [labeled],
            [landmark],
            ["在「終止」文字的右邊"],
            anchor="「向下V箭頭」圖示",
        )
        == []
    )


def test_prefilter_anchors_by_nearby_falls_back_when_unmatched() -> None:
    anchors = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((100, 0, 20, 20), YOLO_CLASS_TEXT, text="文件"),
    ]
    nearby_matches = [
        _detection_from_bbox((200, 200, 20, 20), YOLO_CLASS_TEXT, text="無關"),
    ]
    kept = _prefilter_anchors_by_nearby(
        anchors, nearby_matches, ["目未知", "圖片文字"]
    )
    assert kept == anchors


def test_prefilter_anchors_by_nearby_partial_when_no_full_cover() -> None:
    anchors = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((200, 0, 20, 20), YOLO_CLASS_TEXT, text="文件"),
    ]
    nearby_matches = [
        # Only one landmark present; closest to first anchor.
        _detection_from_bbox((10, 30, 20, 20), YOLO_CLASS_TEXT, text="圖片"),
    ]
    kept = _prefilter_anchors_by_nearby(
        anchors, nearby_matches, ["目未知", "圖片文字"]
    )
    assert kept == [anchors[0]]


def _asset_grid_checkbox_anchors() -> list[UiDetection]:
    """資產設備 grid checkboxes from 7_7.log: select-all header, then five row boxes."""
    return [
        _detection_from_bbox(
            bbox, YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "方框、矩形框線"}]
        )
        for bbox in (
            (264, 94, 14, 15),  # select-all header, center (271,101)
            (268, 114, 16, 15),  # test1 row, center (276,121)
            (269, 139, 14, 14),
            (269, 160, 14, 15),
            (269, 184, 14, 14),
            (269, 207, 14, 14),
        )
    ]


def test_prefilter_anchors_by_nearby_ranks_partial_coverage() -> None:
    """Reproduce 資產設備 7_7.log: pick the row checkbox, not the select-all header.

    Geometry is a stacked column of identical 「方框、矩形框線」checkboxes. The
    「對話氣泡、評論」landmark beside test1 was OCR'd as 「Python 終端機」that run, so
    the only match for that hint is the unrelated taskbar icon and no anchor can
    cover all three hints. 資產設備清單/下面 is satisfied by every checkbox in the
    column, so only test1/左邊 separates them: the test1 row covers 2 hints while
    the header and the other rows cover 1.
    """
    from src.common.nearby_side import NearbyHint, Side

    anchors = _asset_grid_checkbox_anchors()
    row_test1 = anchors[1]
    nearby_matches = [
        _detection_from_bbox((227, 74, 72, 13), YOLO_CLASS_TEXT, text="資產設備清單"),
        _detection_from_bbox((316, 117, 20, 10), YOLO_CLASS_TEXT, text="test1"),
        # Taskbar icon: the only 「對話氣泡、評論」on screen, 780px from the column.
        _detection_from_bbox(
            (407, 891, 18, 16),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": "對話氣泡、評論"}],
        ),
    ]
    hints = [
        NearbyHint(label="「對話氣泡、評論」圖示", side=Side.LEFT),
        NearbyHint(label="「test1」文字", side=Side.LEFT),
        NearbyHint(label="「資產設備清單」文字", side=Side.BELOW),
    ]
    kept = _prefilter_anchors_by_nearby(anchors, nearby_matches, hints)
    assert kept == [row_test1]


def test_prefilter_anchors_by_nearby_ties_on_far_landmark() -> None:
    """A far same-named detection ties its anchor with the real target.

    Generalizes the 資產設備 7_7 hazard: the landmark beside the target row was
    misdecoded, leaving only a match 780px away. Here the stray 「說明」 sits on
    the select-all header's row, so the 9-grid reads it as 在「說明」文字的左邊 for
    the header. Distance no longer disqualifies a landmark, so the header keeps
    its single covered hint and ties with the test1 row — both go to the LLM
    picker rather than one being committed to by ``select_unique``. The rows
    below cover nothing and are still dropped.
    """
    from src.common.nearby_side import NearbyHint, Side

    anchors = _asset_grid_checkbox_anchors()
    header, row_test1 = anchors[0], anchors[1]
    nearby_matches = [
        _detection_from_bbox((316, 117, 20, 10), YOLO_CLASS_TEXT, text="test1"),
        # Far right of the window, vertically aligned with the header row.
        _detection_from_bbox((1780, 95, 40, 13), YOLO_CLASS_TEXT, text="說明"),
    ]
    hints = [
        NearbyHint(label="「test1」文字", side=Side.LEFT),
        NearbyHint(label="「說明」文字", side=Side.LEFT),
    ]
    kept = _prefilter_anchors_by_nearby(anchors, nearby_matches, hints)
    assert kept == [header, row_test1]


def test_prefilter_anchors_by_nearby_login_form_picks_labelled_field() -> None:
    """Reproduce 打開神網 3_3.log: pick the 帳號 field, not the 密碼 field.

    Stacked login inputs sit 37px apart while their field labels sit ~123px to
    the left of each input's center. The 帳號 field satisfies all four directed
    hints; the 密碼 field satisfies only the two that are true of every row
    (確定/上面 and 登入系統/右下方). A distance gate keyed on peer spacing dropped
    the 帳號 field's own label and handed the step to the 密碼 field.
    """
    from src.common.nearby_side import NearbyHint, Side

    title_row = _detection_from_bbox((830, 365, 259, 19), YOLO_CLASS_INPUT)
    account = _detection_from_bbox((897, 400, 157, 20), YOLO_CLASS_INPUT)
    password = _detection_from_bbox((895, 436, 161, 23), YOLO_CLASS_INPUT)
    taskbar_search = _detection_from_bbox((49, 879, 348, 40), YOLO_CLASS_INPUT)
    anchors = [title_row, account, password, taskbar_search]
    nearby_matches = [
        _detection_from_bbox((833, 366, 50, 13), YOLO_CLASS_TEXT, text="登入系統"),
        _detection_from_bbox((839, 402, 26, 13), YOLO_CLASS_TEXT, text="帳號"),
        _detection_from_bbox((839, 439, 26, 13), YOLO_CLASS_TEXT, text="密碼"),
        _detection_from_bbox((914, 481, 25, 13), YOLO_CLASS_TEXT, text="確定"),
    ]
    hints = [
        NearbyHint(label="「帳號」文字", side=Side.RIGHT),
        NearbyHint(label="「密碼」文字", side=Side.UPPER_RIGHT),
        NearbyHint(label="「確定」文字", side=Side.ABOVE),
        NearbyHint(label="「登入系統」文字", side=Side.LOWER_RIGHT),
    ]
    kept = _prefilter_anchors_by_nearby(anchors, nearby_matches, hints)
    assert kept == [account]


def test_prefilter_anchors_by_nearby_noop_without_nearby() -> None:
    anchors = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="文件"),
    ]
    assert _prefilter_anchors_by_nearby(anchors, [], ["圖片文字"]) == anchors
    assert _prefilter_anchors_by_nearby(anchors, anchors, []) == anchors


def test_prefilter_anchors_by_nearby_respects_side() -> None:
    """Only the anchor whose bbox places the landmark in the matching cell survives."""
    from src.common.nearby_side import NearbyHint, Side

    # Landmark center at (100, 50). Left-of-landmark anchor has bbox to the left.
    left_anchor = _detection_from_bbox((40, 40, 20, 20), YOLO_CLASS_ELEMENT, text="框")
    right_anchor = _detection_from_bbox((120, 40, 20, 20), YOLO_CLASS_ELEMENT, text="框")
    landmark = _detection_from_bbox((90, 40, 20, 20), YOLO_CLASS_TEXT, text="標籤")
    # left_anchor edges x1=40,x2=60 → landmark cx=100 is RIGHT of bbox → script side LEFT
    # right_anchor edges x1=120,x2=140 → landmark cx=100 is LEFT of bbox → script side RIGHT
    kept = _prefilter_anchors_by_nearby(
        [left_anchor, right_anchor],
        [landmark],
        [NearbyHint(label="「標籤」文字", side=Side.LEFT)],
    )
    assert kept == [left_anchor]


def test_prefilter_anchors_by_nearby_respects_inside_side() -> None:
    from src.common.nearby_side import NearbyHint, Side

    inside_anchor = _detection_from_bbox((50, 40, 20, 20), YOLO_CLASS_TEXT, text="搜尋")
    outside_anchor = _detection_from_bbox((250, 40, 20, 20), YOLO_CLASS_TEXT, text="搜尋")
    input_landmark = _detection_from_bbox(
        (10, 10, 120, 80), YOLO_CLASS_INPUT, text=""
    )
    kept = _prefilter_anchors_by_nearby(
        [outside_anchor, inside_anchor],
        [input_landmark],
        [NearbyHint(label="輸入欄", side=Side.INSIDE)],
    )
    assert kept == [inside_anchor]


def test_live_html_overlay_fields_keeps_landmarks_that_fail_side() -> None:
    """HTML overlays include every label-matched nearby landmark, side or not."""
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _live_html_overlay_fields

    chosen = _detection_from_bbox((900, 10, 40, 20), YOLO_CLASS_INPUT)
    above_flag = _detection_from_bbox(
        (920, 100, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "國旗"}],
    )
    # Chosen is above 字型, so "below 字型" fails the directed side check.
    font = _detection_from_bbox((880, 180, 30, 14), YOLO_CLASS_TEXT, text="字型")
    a1 = _detection_from_bbox((40, 220, 18, 14), YOLO_CLASS_TEXT, text="A1")
    overlay = _live_html_overlay_fields(
        chosen,
        [chosen, above_flag, font, a1],
        [above_flag, font],
        [
            NearbyHint("「國旗」圖示", Side.ABOVE),
            NearbyHint("「字型」文字", Side.BELOW),
            NearbyHint("「A1」文字", Side.RIGHT),
        ],
    )
    labels = {item["label"] for item in overlay["landmarks"]}
    assert labels == {"「國旗」圖示", "「字型」文字", "「A1」文字"}


def test_live_html_overlay_fields_ten_keeps_upper_right_not_hundred_percent() -> None:
    """「10」must not inherit 「100%」's upper_left arrow on the row-header digit."""
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _live_html_overlay_fields

    chosen = _detection_from_bbox((900, 10, 40, 20), YOLO_CLASS_INPUT)
    row_ten = _detection_from_bbox((20, 500, 14, 12), YOLO_CLASS_TEXT, text="10")
    mid_ten = _detection_from_bbox((700, 300, 12, 12), YOLO_CLASS_TEXT, text="10")
    hundred = _detection_from_bbox((880, 900, 36, 12), YOLO_CLASS_TEXT, text="100%")
    overlay = _live_html_overlay_fields(
        chosen,
        [chosen, row_ten, mid_ten, hundred],
        [row_ten, mid_ten, hundred],
        [
            NearbyHint("「100%」文字", Side.UPPER_LEFT),
            NearbyHint("「10」文字", Side.UPPER_RIGHT),
        ],
    )
    by_label = {item["label"]: item for item in overlay["landmarks"]}
    assert by_label["「100%」文字"]["side"] == "upper_left"
    assert by_label["「100%」文字"]["rect"] == [880, 900, 916, 912]
    assert by_label["「10」文字"]["side"] == "upper_right"
    # Leftmost exact 「10」(row header), not the closer mid-grid OCR hit.
    assert by_label["「10」文字"]["rect"] == [20, 500, 34, 512]


def test_unique_target_from_landmarks_text_anchor_accepts_same_place_icon() -> None:
    """A 「…文字」anchor still clicks the co-located icon when OCR text is gone."""
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    grid = _detection_from_bbox(
        (200, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "網格檢視"}],
    )
    neighbor_icon = _detection_from_bbox(
        (240, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "側邊欄"}],
    )
    copilot = _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot")
    chat = _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天")
    hints = [
        NearbyHint("「Copilot」文字", Side.RIGHT),
        NearbyHint("「新聊天」文字", Side.UPPER_RIGHT),
    ]
    chosen = _unique_target_from_landmarks(
        [grid, neighbor_icon, copilot, chat],
        hints,
        anchor="「此」文字",
    )
    assert chosen is grid


def test_unique_target_from_landmarks_input_anchor_keeps_type() -> None:
    """輸入欄 anchors still ignore neighboring text and icons."""
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    field = _detection_from_bbox((900, 400, 160, 20), YOLO_CLASS_INPUT)
    label = _detection_from_bbox((840, 402, 26, 13), YOLO_CLASS_TEXT, text="帳號")
    icon = _detection_from_bbox(
        (920, 400, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "資料夾"}],
    )
    hints = [NearbyHint("「帳號」文字", Side.RIGHT)]
    chosen = _unique_target_from_landmarks(
        [field, label, icon],
        hints,
        anchor="輸入欄",
    )
    assert chosen is field


def test_unique_target_from_landmarks_picks_only_nearby_icon() -> None:
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    target = _detection_from_bbox(
        (200, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    far = _detection_from_bbox(
        (800, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "關閉視窗"}],
    )
    copilot = _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot")
    chat = _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天")
    hints = [
        NearbyHint("「Copilot」文字", Side.RIGHT),
        NearbyHint("「新聊天」文字", Side.UPPER_RIGHT),
    ]
    chosen = _unique_target_from_landmarks(
        [target, far, copilot, chat],
        hints,
        anchor="「網格檢視」圖示",
    )
    assert chosen is target


def test_unique_target_from_landmarks_picks_closer_of_two_icons() -> None:
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    left = _detection_from_bbox(
        (200, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    right = _detection_from_bbox(
        (230, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "側邊欄"}],
    )
    copilot = _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot")
    chat = _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天")
    hints = [
        NearbyHint("「Copilot」文字", Side.RIGHT),
        NearbyHint("「新聊天」文字", Side.UPPER_RIGHT),
    ]
    chosen = _unique_target_from_landmarks(
        [left, right, copilot, chat],
        hints,
        anchor="「網格檢視」圖示",
    )
    assert chosen is left


def test_unique_target_from_landmarks_refuses_tied_icons() -> None:
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    upper = _detection_from_bbox(
        (200, 80, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    lower = _detection_from_bbox(
        (200, 180, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "側邊欄"}],
    )
    left_text = _detection_from_bbox((20, 70, 40, 160), YOLO_CLASS_TEXT, text="Copilot")
    right_text = _detection_from_bbox((800, 70, 40, 160), YOLO_CLASS_TEXT, text="視窗")
    hints = [
        NearbyHint("「Copilot」文字", Side.RIGHT),
        NearbyHint("「視窗」文字", Side.LEFT),
    ]
    assert (
        _unique_target_from_landmarks(
            [upper, lower, left_text, right_text],
            hints,
            anchor="「網格檢視」圖示",
        )
        is None
    )


def test_unique_target_from_landmarks_collapses_colocated_boxes() -> None:
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    first = _detection_from_bbox(
        (200, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    second = _detection_from_bbox(
        (202, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "網格"}],
    )
    copilot = _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot")
    chat = _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天")
    hints = [
        NearbyHint("「Copilot」文字", Side.RIGHT),
        NearbyHint("「新聊天」文字", Side.UPPER_RIGHT),
    ]
    chosen = _unique_target_from_landmarks(
        [first, second, copilot, chat],
        hints,
        anchor="「網格檢視」圖示",
    )
    assert chosen is first


def test_unique_target_from_landmarks_uses_closest_when_none_are_near() -> None:
    """The closest icon on those sides is the target."""
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    closer = _detection_from_bbox(
        (300, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    farther = _detection_from_bbox(
        (500, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "關閉視窗"}],
    )
    copilot = _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot")
    chat = _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天")
    hints = [
        NearbyHint("「Copilot」文字", Side.RIGHT),
        NearbyHint("「新聊天」文字", Side.UPPER_RIGHT),
    ]
    chosen = _unique_target_from_landmarks(
        [closer, farther, copilot, chat],
        hints,
        anchor="「網格檢視」圖示",
    )
    assert chosen is closer


def test_unique_target_from_landmarks_skips_landmark_box() -> None:
    from src.common.nearby_side import NearbyHint, Side

    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    on_landmark = _detection_from_bbox(
        (120, 96, 40, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    copilot = _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot")
    chat = _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天")
    hints = [
        NearbyHint("「Copilot」文字", Side.RIGHT),
        NearbyHint("「新聊天」文字", Side.UPPER_RIGHT),
    ]
    assert (
        _unique_target_from_landmarks(
            [on_landmark, copilot, chat],
            hints,
            anchor="「網格檢視」圖示",
        )
        is None
    )


def test_unique_target_from_landmarks_skips_missing_directed_hint() -> None:
    """Replay still locates when one recorded landmark is absent from OCR.

    Mirrors copilot_8 step 3: 「此」/「應用程式及其他」 missing, same-place icon
    misread as 垂直更多; the remaining directed sides uniquely pick [262,30].
    """
    from cua_mcp.select_mouse_target import _unique_target_from_landmarks

    target = _detection_from_bbox(
        (251, 19, 22, 22),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    sidebar = _detection_from_bbox(
        (293, 21, 21, 19),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "側邊欄"}],
    )
    copilot = _detection_from_bbox((19, 19, 84, 24), YOLO_CLASS_TEXT, text="Copilot")
    chat = _detection_from_bbox((56, 81, 55, 16), YOLO_CLASS_TEXT, text="新聊天")
    auto = _detection_from_bbox((367, 84, 33, 17), YOLO_CLASS_TEXT, text="自動")
    search = _detection_from_bbox((56, 123, 37, 18), YOLO_CLASS_TEXT, text="搜尋")
    far = _detection_from_bbox(
        (1760, 18, 23, 22),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "最小化視窗"}],
    )
    hints = [
        "在「Copilot」文字的右邊",
        "在「應用程式及其他」文字的上面",
        "在「自動」文字的左上方",
        "在「新聊天」文字的右上方",
        "在「側邊欄」圖示的左邊",
        "在「搜尋」文字的右上方",
    ]
    chosen = _unique_target_from_landmarks(
        [target, sidebar, copilot, chat, auto, search, far],
        hints,
        anchor="「此」文字",
    )
    assert chosen is target
    assert (chosen.cx, chosen.cy) == (262, 30)


def test_prefilter_anchors_by_nearby_relaxes_side_when_none_match() -> None:
    from src.common.nearby_side import NearbyHint, Side

    anchor = _detection_from_bbox((120, 40, 20, 20), YOLO_CLASS_ELEMENT, text="框")
    landmark = _detection_from_bbox((90, 40, 20, 20), YOLO_CLASS_TEXT, text="標籤")
    # Required LEFT but geometry is RIGHT → relax to label-only.
    kept = _prefilter_anchors_by_nearby(
        [anchor],
        [landmark],
        [NearbyHint(label="「標籤」文字", side=Side.LEFT)],
    )
    assert kept == [anchor]


def _nine_nearby_hints() -> list[str]:
    return [
        "在「財產編號」文字的右邊",
        "在「192.168.11.101」文字的上面",
        "在「Lannie」文字的下面",
        "在「機殼序號」文字的右上方",
        "在「取消」文字的左下方",
        "在「保管人」文字的右下方",
        "在「放置地點」文字的右上方",
        "在「尺寸」文字的右下方",
        "在「備註」文字的下面",
    ]


def test_nearby_landmark_coverage_counts_distinct_hints() -> None:
    from cua_mcp.select_mouse_target import _nearby_landmark_coverage

    hints = _nine_nearby_hints()
    stray = [_detection_from_bbox((96, 493, 8, 13), YOLO_CLASS_TEXT, text="財產編號")]
    covered, total = _nearby_landmark_coverage(stray, hints)
    assert (covered, total) == (1, 9)

    three = [
        _detection_from_bbox((10, 10, 20, 12), YOLO_CLASS_TEXT, text="財產編號"),
        _detection_from_bbox((10, 40, 20, 12), YOLO_CLASS_TEXT, text="Lannie"),
        _detection_from_bbox((10, 70, 20, 12), YOLO_CLASS_TEXT, text="取消"),
    ]
    covered, total = _nearby_landmark_coverage(three, hints)
    assert (covered, total) == (3, 9)

    two_hints = ["在「財產編號」文字的右邊", "在「尺寸」文字的下面"]
    covered, total = _nearby_landmark_coverage(stray, two_hints)
    assert (covered, total) == (1, 2)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_continues_with_partial_nearby_landmarks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse nearby coverage must not block replay when the anchor is unique."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「財產編號」文字", 0, 0, [], None, 0, None)

    detections = [
        _detection_from_bbox((40, 40, 40, 14), YOLO_CLASS_TEXT, text="財產編號"),
        _detection_from_bbox((96, 493, 8, 13), YOLO_CLASS_TEXT, text="僅一附近"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「財產編號」文字",
            nearby_objects=_nine_nearby_hints(),
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_continues_with_three_landmarks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「財產編號」文字", 0, 0, [], None, 0, None)

    detections = [
        _detection_from_bbox((40, 40, 40, 14), YOLO_CLASS_TEXT, text="財產編號"),
        _detection_from_bbox((10, 80, 30, 12), YOLO_CLASS_TEXT, text="Lannie"),
        _detection_from_bbox((10, 110, 20, 12), YOLO_CLASS_TEXT, text="取消"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「財產編號」文字",
            nearby_objects=_nine_nearby_hints(),
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_continues_with_unmatched_short_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unmatched nearby hints no longer fail replay by themselves."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「文件」文字", 0, 0, [], None, 0, None)

    detections = [
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「文件」文字",
            nearby_objects=["圖片文字", "目未知"],
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_without_nearby_hints_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「文件」文字", 0, 0, [], None, 0, None)

    target = _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件")
    _install_find_mouse_point_fakes(monkeypatch, [target], pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point("「文件」文字")
    assert found is not None
    assert (found[0], found[1]) == (target.cx, target.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_live_move_ignores_landmark_minimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("single text match should not call the picker")

    def fake_parse(instruction: str):
        return ("「文件」文字", 0, 0, [], None, 0, None)

    target = _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件")
    stray = _detection_from_bbox((10, 10, 20, 12), YOLO_CLASS_TEXT, text="圖片")
    _install_find_mouse_point_fakes(monkeypatch, [target, stray], pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(monkeypatch, smt, "_select_center_with_llm", fake_pick)

    found = await smt.find_mouse_point(
        "「文件」文字",
        nearby_objects=["圖片文字", "目未知", "關閉文字"],
    )
    assert found is not None
    assert (found[0], found[1]) == (target.cx, target.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_unique_landmark_fixture_still_picks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass fallback must not run during replay")

    detections = _grid_icon_scene(second_icon=False)
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「網格檢視」圖示",
            nearby_objects=_GRID_NEARBY,
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)


@pytest.mark.asyncio
async def test_resolve_mouse_point_nearby_prefilter_skips_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When nearby uniquely identifies one anchor, skip the picker LLM."""
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    correct = _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件")
    wrong = _detection_from_bbox((1057, 182, 31, 15), YOLO_CLASS_TEXT, text="文件")
    landmark_mu = _detection_from_bbox(
        (20, 300, 16, 16), PICKER_CLASS_UNKNOWN, text="目"
    )
    landmark_img = _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片")

    def fake_parse(instruction: str):
        return "文件", 0, 0, [], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [wrong, correct], [landmark_mu, landmark_img]

    async def fail_ollama(*_args, **_kwargs):
        raise AssertionError("picker LLM should be skipped after nearby prefilter")

    async def fail_describe(*_args, **_kwargs):
        raise AssertionError("similar_function_describe should not run on move_mouse")

    async def fail_repick(*_args, **_kwargs):
        raise AssertionError("similar_function_describe should not run on move_mouse")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((10, 10, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [wrong, correct, landmark_mu, landmark_img],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_llm",
        fail_ollama,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._describe_ui_candidate_functions",
        fail_describe,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_functions",
        fail_repick,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point(
        "文件文字",
        nearby_objects=["目未知", "圖片文字"],
    )
    assert (gx, gy) == (correct.cx, correct.cy)
    assert meta["selected_index"] == 0
    assert meta["target_text"] == "文件"
    assert "disambiguation" not in meta


@pytest.mark.asyncio
async def test_resolve_mouse_point_does_not_run_function_describe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """similar_function_describe belongs on move_mouse_visual, not move_mouse."""
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    outlook = _detection_from_bbox((2240, 20, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    taskbar = _detection_from_bbox((2550, 1040, 30, 16), YOLO_CLASS_TEXT, text="搜尋")
    other = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="關閉")

    def fake_parse(instruction: str):
        return "搜尋欄位", 0, 0, [], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [outlook, taskbar], []

    async def fake_ollama(anchor, candidates, image_paths, **_kwargs):
        assert candidates == [outlook, taskbar]
        return 1, "picked-taskbar"

    async def fail_describe(*_args, **_kwargs):
        raise AssertionError("describe should not run on move_mouse")

    async def fail_repick(*_args, **_kwargs):
        raise AssertionError("re-pick should not run on move_mouse")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((10, 10, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [outlook, taskbar, other],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_llm",
        fake_ollama,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._describe_ui_candidate_functions",
        fail_describe,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_functions",
        fail_repick,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type(
                        "P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")}
                    )()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point("搜尋欄位")
    assert (gx, gy) == (taskbar.cx, taskbar.cy)
    assert meta["selected_index"] == 1
    assert meta["selected_text"] == "picked-taskbar"
    assert "disambiguation" not in meta


@pytest.mark.asyncio
async def test_resolve_mouse_point_skips_describe_when_unique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unique label → no describe/re-pick LLM calls."""
    import numpy as np

    from cua_mcp.select_mouse_target import resolve_mouse_point

    only = _detection_from_bbox((100, 100, 30, 16), YOLO_CLASS_TEXT, text="唯一按鈕")
    other = _detection_from_bbox((200, 200, 30, 16), YOLO_CLASS_TEXT, text="關閉")

    def fake_parse(instruction: str):
        return "唯一按鈕", 0, 0, [], None, 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [only], []

    async def fail_describe(*_args, **_kwargs):
        raise AssertionError("describe should not run for unique labels")

    async def fail_repick(*_args, **_kwargs):
        raise AssertionError("re-pick should not run for unique labels")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((10, 10, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [only, other],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._describe_ui_candidate_functions",
        fail_describe,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._select_center_with_functions",
        fail_repick,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point("唯一按鈕")
    assert (gx, gy) == (only.cx, only.cy)
    assert "disambiguation" not in meta


def test_format_ui_candidates_relational_uses_neighbor_phrases() -> None:
    detections = [
        _detection_from_bbox((56, 280, 28, 14), YOLO_CLASS_TEXT, text="下載"),
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="文件"),
        _detection_from_bbox((55, 334, 28, 14), YOLO_CLASS_TEXT, text="圖片"),
    ]
    text = _format_ui_candidates_relational(detections)
    lines = text.split("\n")
    assert lines[1].startswith("[index 1] 「文件」文字 center=(69,309)（")
    assert "上方" in lines[1] and "「下載」文字" in lines[1]
    assert "下方" in lines[1] and "「圖片」文字" in lines[1]
    assert " w=" not in text
    assert " h=" not in text


def test_format_ui_candidates_relational_neighbor_context_not_selectable() -> None:
    """Pick rows are anchors only; nearby landmarks appear only in neighbor clauses."""
    anchors = [
        _detection_from_bbox((54, 302, 30, 14), YOLO_CLASS_TEXT, text="自訂Office 範本"),
        _detection_from_bbox((200, 400, 30, 14), YOLO_CLASS_TEXT, text="自訂Office 範本"),
    ]
    nearby = [
        _detection_from_bbox((56, 280, 28, 14), YOLO_CLASS_TEXT, text="WindowsPowerShell"),
        _detection_from_bbox(
            (20, 300, 16, 16), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "資料夾"}]
        ),
    ]
    text = _format_ui_candidates_relational(anchors, neighbors=nearby)
    lines = text.split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("[index 0] 「自訂Office 範本」文字 center=(69,309)（")
    assert "WindowsPowerShell" in lines[0]
    assert "資料夾" in lines[0]
    assert "WindowsPowerShell" not in lines[0].split("（")[0]
    assert "WindowsPowerShell" not in lines[1]
    assert "資料夾" not in lines[1]
    assert "[index 2]" not in text


def test_format_ui_candidates_relational_neighbor_exclusive_to_closest_anchor() -> None:
    """Each landmark neighbor is cited only by the closest matching anchor."""
    anchors = [
        # Far 「文字文件」 (type column for another file)
        _detection_from_bbox((1000, 160, 60, 20), YOLO_CLASS_TEXT, text="文字文件"),
        # Near 「文字文件」 next to WinRAR / Excel
        _detection_from_bbox((100, 200, 60, 20), YOLO_CLASS_TEXT, text="文字文件"),
    ]
    nearby = [
        _detection_from_bbox((80, 160, 80, 20), YOLO_CLASS_TEXT, text="WinRAR麼縮檔"),
        _detection_from_bbox((150, 240, 100, 20), YOLO_CLASS_TEXT, text="Microsoft Excel工作表"),
    ]
    text = _format_ui_candidates_relational(anchors, neighbors=nearby)
    lines = text.split("\n")
    assert len(lines) == 2
    assert "WinRAR麼縮檔" not in lines[0]
    assert "Microsoft Excel工作表" not in lines[0]
    assert "WinRAR麼縮檔" in lines[1]
    assert "Microsoft Excel工作表" in lines[1]


def test_format_ui_candidates_relational_single_candidate() -> None:
    detections = [_detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="文件")]
    text = _format_ui_candidates_relational(detections)
    assert text == "[index 0] 「文件」文字 center=(10,10)"


def test_format_ui_candidates_relational_icon_label() -> None:
    detections = [
        _detection_from_bbox((0, 0, 16, 16), YOLO_CLASS_ELEMENT, icons=[{"chinese_id": "下載"}]),
        _detection_from_bbox((40, 0, 30, 14), YOLO_CLASS_TEXT, text="文件"),
    ]
    text = _format_ui_candidates_relational(detections)
    assert "「下載」圖示 center=(8,8)" in text
    assert "「文件」文字 center=(55,7)" in text
    assert "右方" in text
    assert "左方" in text


def test_collect_monitor_detections_preserves_order_and_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    calls: list[int] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, **_kwargs):
        monitor_tag = int(bgr[0, 0, 0])
        calls.append(monitor_tag)
        return [
            UiDetection(
                bbox=(1, 2, 3, 4),
                cx=2,
                cy=4,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text=f"m{monitor_tag}",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (100 * idx, 10 * idx),
    )

    img1 = np.full((4, 4, 3), 1, dtype=np.uint8)
    img2 = np.full((4, 4, 3), 2, dtype=np.uint8)
    detections = _collect_monitor_detections(
        [(1, img1), (2, img2)],
        yolo_conf_threshold=0.05,
    )

    assert [d.text for d in detections] == ["m1", "m2"]
    assert detections[0].bbox == (101, 12, 3, 4)
    assert detections[1].bbox == (201, 22, 3, 4)
    assert set(calls) == {1, 2}


def test_collect_skips_monitors_without_roi_when_another_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[int, tuple[int, int, int, int] | None]] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, ocr_roi=None, **_kwargs):
        monitor_tag = int(bgr[0, 0, 0])
        seen.append((monitor_tag, ocr_roi))
        return [
            UiDetection(
                bbox=(1, 2, 3, 4),
                cx=2,
                cy=4,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text=f"m{monitor_tag}",
                icons=None,
            )
        ]

    def fake_roi(_click_window, *, image_w, image_h, monitor_offset=(0, 0), **_kwargs):
        left, _top = monitor_offset
        if left == 0:
            return (0, 1000, image_w, 40)
        return None

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0) if idx == 1 else (1920, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        fake_roi,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        fake_roi,
    )

    img1 = np.full((4, 4, 3), 1, dtype=np.uint8)
    img2 = np.full((4, 4, 3), 2, dtype=np.uint8)
    detections = _collect_monitor_detections(
        [(1, img1), (2, img2)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 1, "rect": [0, 1000, 1920, 40], "is_maximized": False},
    )

    assert seen == [(1, (0, 1000, 4, 40))]
    assert [d.text for d in detections] == ["m1"]


def test_collect_uses_caption_button_cell_and_skips_other_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[int, tuple[int, int, int, int] | None]] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, ocr_roi=None, **_kwargs):
        seen.append((int(bgr[0, 0, 0]), ocr_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_ELEMENT,
                class_name="element",
                text=None,
                icons=[{"chinese_id": "關閉視窗"}],
            )
        ]

    def fail_window_roi(*_args, **_kwargs):
        raise AssertionError("caption cell roi should replace the window roi")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0) if idx == 1 else (1920, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        fail_window_roi,
    )

    img1 = np.full((40, 200, 3), 1, dtype=np.uint8)
    img2 = np.full((40, 200, 3), 2, dtype=np.uint8)
    # Close cell on monitor 2: local x=150..190, y=0..30.
    detections = _collect_monitor_detections(
        [(1, img1), (2, img2)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [-8, -8, 1936, 1048], "is_maximized": True},
        caption_roi_screen=(1920 + 150, 0, 1920 + 190, 30),
    )

    assert seen == [(2, (150, 0, 40, 30))]
    assert len(detections) == 1


def test_collect_falls_back_to_window_roi_when_caption_cell_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[int, int, int, int] | None] = []

    def fake_build(bgr, *, yolo_conf_threshold: float = 0.05, ocr_roi=None, **_kwargs):
        seen.append(ocr_roi)
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 80, 40),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 80, 40),
    )

    img = np.full((40, 80, 3), 1, dtype=np.uint8)
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [0, 0, 80, 40]},
        caption_roi_screen=(5000, 0, 5100, 30),
    )
    assert seen == [(0, 0, 80, 40)]


def test_collect_fails_when_no_live_click_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import (
        CLICK_WINDOW_MISS_MESSAGE,
        RECORDED_ANCHOR_MISS_MESSAGE,
        _collect_monitor_detections,
    )
    from src.recorder.window_snapshot import ClickWindowInfo

    def fake_build(*_args, **_kwargs):
        raise AssertionError("missing live click_window must not search other windows")

    logs: list[str] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda idx: (0, 0) if idx == 1 else (1920, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 1920, 1080),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.sample_foreground_click_window",
        lambda: ClickWindowInfo(
            hwnd=99,
            title="Live App",
            process_name="live.exe",
            left=0,
            top=0,
            width=100,
            height=100,
            is_maximized=False,
        ),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._log_info",
        logs.append,
    )

    img1 = np.full((4, 4, 3), 1, dtype=np.uint8)
    img2 = np.full((4, 4, 3), 2, dtype=np.uint8)
    assert RECORDED_ANCHOR_MISS_MESSAGE in CLICK_WINDOW_MISS_MESSAGE
    with pytest.raises(ValueError, match="Recorded click_window is not on screen"):
        _collect_monitor_detections(
            [(1, img1), (2, img2)],
            yolo_conf_threshold=0.05,
            click_window={
                "hwnd": 1,
                "title": "Recorded App",
                "process_name": "recorded.exe",
                "is_maximized": True,
                "rect": [0, 0, 1920, 1080],
            },
        )
    miss_logs = [line for line in logs if "fail: no live click_window match" in line]
    assert miss_logs, logs
    assert "recorded title='Recorded App' process='recorded.exe' hwnd=1" in miss_logs[0]
    assert "live_match title=None process=None hwnd=None" in miss_logs[0]
    assert "foreground title='Live App' process='live.exe' hwnd=99" in miss_logs[0]


def test_click_window_identity_log_formats_dict_and_object() -> None:
    from cua_mcp.select_mouse_target import _click_window_identity_log
    from src.recorder.window_snapshot import ClickWindowInfo

    assert (
        _click_window_identity_log("recorded", None)
        == "recorded title=None process=None hwnd=None"
    )
    assert (
        _click_window_identity_log(
            "recorded",
            {"title": "A", "process_name": "a.exe", "hwnd": 7},
        )
        == "recorded title='A' process='a.exe' hwnd=7"
    )
    assert (
        _click_window_identity_log(
            "foreground",
            ClickWindowInfo(
                hwnd=8,
                title="B",
                process_name="b.exe",
                left=0,
                top=0,
                width=1,
                height=1,
                is_maximized=False,
            ),
        )
        == "foreground title='B' process='b.exe' hwnd=8"
    )


def test_collect_desktop_live_miss_scans_full_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="WinMaster7 Console",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )

    img = np.full((40, 80, 3), 1, dtype=np.uint8)
    dets = _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={
            "hwnd": 1,
            "title": "Program Manager",
            "process_name": "explorer.exe",
            "class_name": "Progman",
            "rect": [0, 0, 1918, 920],
        },
    )
    assert len(dets) == 1
    assert seen == [(None, None)]


def test_collect_crops_yolo_only_with_live_roi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_recorded_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )

    img = np.full((200, 200, 3), 1, dtype=np.uint8)
    with pytest.raises(ValueError, match="Recorded click_window is not on screen"):
        _collect_monitor_detections(
            [(1, img)],
            yolo_conf_threshold=0.05,
            click_window={"hwnd": 7, "rect": [10, 20, 100, 80]},
        )
    assert seen == []

    seen.clear()
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (12, 24, 90, 70),
    )
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [10, 20, 100, 80]},
    )
    assert seen == [((10, 20, 100, 80), (12, 24, 90, 70))]


def test_collect_subtarget_hub_gates_ocr_but_yolo_uses_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hub yolo_roi_screen must not tight-crop Stage-1 YOLO."""
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 120, 90),
    )

    img = np.full((200, 200, 3), 1, dtype=np.uint8)
    # Hub screen xyxy → image-local OCR gate (50,40)-(90,70) => xywh (50,40,40,30).
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [10, 20, 130, 110]},
        yolo_roi_screen=(50, 40, 90, 70),
    )
    assert len(seen) == 1
    ocr_roi, yolo_crop_roi = seen[0]
    assert ocr_roi == (50, 40, 40, 30)
    # Window live crop — not the tight hub rect.
    assert yolo_crop_roi == (10, 20, 120, 90)
    assert yolo_crop_roi != ocr_roi


def test_collect_full_frame_when_landmarks_outside_recorded_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _collect_monitor_detections
    from cua_mcp.select_ui_element import UiDetection

    seen: list[tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]] = []

    def fake_build(
        bgr,
        *,
        yolo_conf_threshold: float = 0.05,
        ocr_roi=None,
        yolo_crop_roi=None,
        **_kwargs,
    ):
        seen.append((ocr_roi, yolo_crop_roi))
        return [
            UiDetection(
                bbox=(0, 0, 1, 1),
                cx=0,
                cy=0,
                class_id=YOLO_CLASS_TEXT,
                class_name="text",
                text="t",
                icons=None,
            )
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._detect_mouse_targets_from_bgr",
        fake_build,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_recorded_ocr_roi_local",
        lambda *_a, **_k: (10, 20, 100, 80),
    )

    img = np.full((200, 200, 3), 1, dtype=np.uint8)
    _collect_monitor_detections(
        [(1, img)],
        yolo_conf_threshold=0.05,
        click_window={"hwnd": 7, "rect": [10, 20, 100, 80]},
        # Center (150, 150) is outside recorded window.
        landmark_centers_image=[(150.0, 150.0)],
    )
    assert seen == [(None, None)]


def test_detect_yolo_crop_roi_runs_on_crop_and_offsets_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    yolo_shapes: list[tuple[int, ...]] = []

    def fake_yolo(img, **_kwargs):
        yolo_shapes.append(img.shape)
        # Box local to the crop.
        xyxy = np.asarray([[5, 5, 15, 15]], dtype=np.float32)
        scores = np.asarray([0.9], dtype=np.float32)
        class_ids = np.asarray([YOLO_CLASS_TEXT], dtype=np.int32)
        return xyxy, scores, class_ids

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.run_yolo_onnx_end2end",
        fake_yolo,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._ocr_boxes_on_bgr",
        lambda _bgr, boxes, **_k: [["x"] for _ in boxes],
    )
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

    dets = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=False,
        ocr_roi=(50, 10, 40, 30),
        ocr_roi_pad=0,
        yolo_crop_roi=(50, 10, 40, 30),
    )
    assert yolo_shapes == [(30, 40, 3)]
    assert len(dets) == 1
    assert dets[0].bbox[0] >= 50
    assert dets[0].bbox[1] >= 10


@pytest.mark.asyncio
async def test_resolve_mouse_point_char_target_uses_span_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.read_screen_text.constrained_decode import CharSpan
    from cua_mcp.select_mouse_target import resolve_mouse_point

    det = _detection_from_bbox((10, 20, 40, 10), YOLO_CLASS_TEXT, text="搜尋")

    def fake_parse(instruction: str):
        assert "搜" in instruction
        return "「搜尋」文字", 0, 0, [], "搜", 0, None

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [detections[0]], []

    def fake_ocr_with_spans(_bgr, _bbox, **_kwargs):
        return "搜尋", [
            CharSpan(char="搜", t_start=0, t_end=0, x_start=0.0, x_end=20.0),
            CharSpan(char="尋", t_start=1, t_end=1, x_start=20.0, x_end=40.0),
        ]

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((100, 100, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [det],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.ocr_box_with_spans",
        fake_ocr_with_spans,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.active_monitor_offset",
        lambda _idx: (0, 0),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": __import__("pathlib").Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point("將滑鼠移到「搜尋」的「搜」字上")

    assert meta["char_target"] == "搜"
    assert meta["resolved_char_center"] == {"x": gx, "y": gy}
    assert (gx, gy) != (det.cx, det.cy)


@pytest.mark.asyncio
async def test_resolve_mouse_point_scrollbar_track_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp.scrollbar_arrows import point_from_scrollbar_percent
    from cua_mcp.select_mouse_target import resolve_mouse_point

    det = _detection_from_bbox((100, 0, 20, 100), YOLO_CLASS_SCROLLBAR)

    def fake_parse(instruction: str):
        assert "60%" in instruction
        return "滾動條", 0, 0, [], None, 0, 60

    def fake_filter(detections, anchor, nearby, recorded_anchor=False, **_kwargs):
        return [detections[0]], []

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.parse_mouse_target_instruction",
        fake_parse,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.selected_eye_monitor_indices",
        lambda: [1],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.grab_monitor_bgr",
        lambda *_args, **_kwargs: (1, np.zeros((200, 200, 3), dtype=np.uint8)),
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.imwrite_bgr",
        lambda *_args, **_kwargs: True,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._collect_monitor_detections",
        lambda *_args, **_kwargs: [det],
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._filter_mouse_candidates",
        fake_filter,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    gx, gy, meta = await resolve_mouse_point("將滑鼠移到滾動條的60%處")
    expected = point_from_scrollbar_percent(det.bbox, 60)
    assert (gx, gy) == expected
    assert meta["track_percent"] == 60
    assert meta["relative_offset"] == {"dx": 0, "dy": 0}


def _install_find_mouse_point_fakes(
    monkeypatch: pytest.MonkeyPatch,
    detections: list[UiDetection],
    *,
    pick,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    def fake_parse(instruction: str):
        return ("「網格檢視」圖示", 0, 0, [], None, 0, None)

    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(monkeypatch, smt, "selected_eye_monitor_indices", lambda: [1])
    patch_package_global(monkeypatch, smt, "active_monitor_offset", lambda *_a, **_k: (0, 0))
    patch_package_global(
        monkeypatch,
        smt,
        "grab_monitor_bgr",
        lambda *_a, **_k: (1, np.zeros((500, 500, 3), dtype=np.uint8)),
    )
    patch_package_global(monkeypatch, smt, "imwrite_bgr", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_collect_monitor_detections", lambda *_a, **_k: detections)
    monkeypatch.setattr(
        "cua_mcp.gemma_roi_refine.pick_candidate_with_gemma",
        pick,
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )


def _grid_icon_scene(*, second_icon: bool) -> list[UiDetection]:
    target = _detection_from_bbox(
        (200, 96, 16, 16),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "垂直更多"}],
    )
    detections = [target]
    if second_icon:
        detections.append(
            _detection_from_bbox(
                (230, 96, 16, 16),
                YOLO_CLASS_ELEMENT,
                icons=[{"chinese_id": "側邊欄"}],
            )
        )
    detections.extend(
        [
            _detection_from_bbox((120, 96, 40, 16), YOLO_CLASS_TEXT, text="Copilot"),
            _detection_from_bbox((100, 130, 60, 16), YOLO_CLASS_TEXT, text="新聊天"),
        ]
    )
    return detections


_GRID_NEARBY = [
    "在「Copilot」文字的右邊",
    "在「新聊天」文字的右上方",
]


def _tied_icon_scene() -> list[UiDetection]:
    """Two icons at the same distance from both landmarks."""
    return [
        _detection_from_bbox(
            (200, 80, 16, 16),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": "垂直更多"}],
        ),
        _detection_from_bbox(
            (200, 180, 16, 16),
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": "側邊欄"}],
        ),
        _detection_from_bbox((20, 70, 40, 160), YOLO_CLASS_TEXT, text="Copilot"),
        _detection_from_bbox((800, 70, 40, 160), YOLO_CLASS_TEXT, text="視窗"),
    ]


_TIED_NEARBY = [
    "在「Copilot」文字的右邊",
    "在「視窗」文字的左邊",
]


@pytest.mark.asyncio
async def test_find_mouse_point_replay_uses_unique_landmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass fallback must not run during replay")

    detections = _grid_icon_scene(second_icon=False)
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「網格檢視」圖示",
            nearby_objects=_GRID_NEARBY,
        )
    assert found is not None
    assert (found[0], found[1]) == (detections[0].cx, detections[0].cy)
    assert found[2]["selection_method"] == "landmark_unique"


@pytest.mark.asyncio
async def test_find_mouse_point_replay_miss_stays_unresolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass fallback must not run during replay")

    _install_find_mouse_point_fakes(
        monkeypatch,
        _tied_icon_scene(),
        pick=fake_pick,
    )
    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「網格檢視」圖示",
            nearby_objects=_TIED_NEARBY,
        )
    assert found is None


def _ui_change_fingerprint(value: int = 0):
    import numpy as np

    from cua_mcp.select_mouse_target import _UiChangeFingerprint

    return _UiChangeFingerprint(
        monitor_index=1,
        bgr=np.full((40, 40, 3), int(value), dtype=np.uint8),
        roi_xywh=None,
        source="full_monitor",
    )


@pytest.mark.asyncio
async def test_find_mouse_point_hit_skips_ui_change_compare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    calls = {"attempt": 0, "fresh": 0}

    async def fake_attempt(*_a, **_k):
        calls["attempt"] += 1
        return (10, 20, {"timing": {}}), _ui_change_fingerprint(0)

    def fake_fresh(_click_window):
        calls["fresh"] += 1
        return _ui_change_fingerprint(255)

    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)
    patch_package_global(monkeypatch, smt, "_fresh_fingerprint_for_compare", fake_fresh)
    found = await smt.find_mouse_point("將滑鼠移到「目標」文字")
    assert found == (10, 20, {"timing": {}})
    assert calls["attempt"] == 1
    assert calls["fresh"] == 0


@pytest.mark.asyncio
async def test_find_mouse_point_ui_change_retry_skipped_when_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    calls = {"attempt": 0, "fresh": 0}

    async def fake_attempt(*_a, **_k):
        calls["attempt"] += 1
        return None, _ui_change_fingerprint(0)

    def fake_fresh(_click_window):
        calls["fresh"] += 1
        return _ui_change_fingerprint(0)

    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)
    patch_package_global(monkeypatch, smt, "_fresh_fingerprint_for_compare", fake_fresh)
    patch_package_global(monkeypatch, smt, "_ui_change_mad", lambda _a, _b: 0.01)
    found = await smt.find_mouse_point("將滑鼠移到「目標」文字")
    assert found is None
    assert calls["attempt"] == 1
    assert calls["fresh"] == 1


@pytest.mark.asyncio
async def test_find_mouse_point_ui_change_retries_once_when_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    calls = {"attempt": 0}

    async def fake_attempt(*_a, **_k):
        calls["attempt"] += 1
        if calls["attempt"] == 1:
            return None, _ui_change_fingerprint(0)
        return (30, 40, {"timing": {"select_phase": "select"}}), None

    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)
    patch_package_global(
        monkeypatch,
        smt,
        "_fresh_fingerprint_for_compare",
        lambda _cw: _ui_change_fingerprint(255),
    )
    patch_package_global(monkeypatch, smt, "_ui_change_mad", lambda _a, _b: 0.2)
    found = await smt.find_mouse_point("將滑鼠移到「目標」文字")
    assert calls["attempt"] == 2
    assert found is not None
    assert found[0] == 30 and found[1] == 40
    assert found[2]["ui_change_retry"] is True
    assert found[2]["ui_change_mad"] == 0.2
    assert found[2]["timing"]["ui_change_retry"] is True


@pytest.mark.asyncio
async def test_find_mouse_point_ui_change_never_retries_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    calls = {"attempt": 0}

    async def fake_attempt(*_a, **_k):
        calls["attempt"] += 1
        return None, _ui_change_fingerprint(0)

    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)
    patch_package_global(
        monkeypatch,
        smt,
        "_fresh_fingerprint_for_compare",
        lambda _cw: _ui_change_fingerprint(255),
    )
    patch_package_global(monkeypatch, smt, "_ui_change_mad", lambda _a, _b: 0.9)
    found = await smt.find_mouse_point("將滑鼠移到「目標」文字")
    assert found is None
    assert calls["attempt"] == 2


@pytest.mark.asyncio
async def test_find_mouse_point_live_miss_still_uses_visual_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    called = {"n": 0, "center": (0, 0)}

    async def fake_pick(_instruction, dets, _paths):
        called["n"] += 1
        chosen = dets[1]
        called["center"] = (chosen.cx, chosen.cy)
        return 1, "側邊欄", chosen

    _install_find_mouse_point_fakes(
        monkeypatch,
        _tied_icon_scene(),
        pick=fake_pick,
    )
    found = await smt.find_mouse_point(
        "「網格檢視」圖示",
        nearby_objects=_TIED_NEARBY,
    )
    assert called["n"] == 1
    assert found is not None
    assert found[2]["selection_method"] == "visual_one_pass_fallback"
    assert (found[0], found[1]) == called["center"]


def _geometry_landmark_scene(*, include_target: bool) -> list[UiDetection]:
    """Landmarks at (10,10)/(110,10)/(10,110); optional input near (60,60)."""
    dets = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="eee"),
        _detection_from_bbox((100, 0, 20, 20), YOLO_CLASS_TEXT, text="晴時多雲"),
        _detection_from_bbox((0, 100, 20, 20), YOLO_CLASS_TEXT, text="Ln1"),
    ]
    if include_target:
        dets.insert(
            0,
            _detection_from_bbox((50, 50, 20, 20), YOLO_CLASS_INPUT, text=""),
        )
    return dets


def _recorded_input_geometry() -> dict:
    from src.recorder.landmark_geometry import build_landmark_geometry
    from src.common.nearby_side import NearbyHint, Side

    vision = {
        "used_vision": True,
        "local_cursor": [60, 60],
        "candidates": [
            {
                "bbox": [50, 50, 20, 20],
                "class_name": "input",
                "text": "",
                "icons": [],
            },
            {
                "bbox": [0, 0, 20, 20],
                "class_name": "text",
                "text": "eee",
                "icons": [],
            },
            {
                "bbox": [100, 0, 20, 20],
                "class_name": "text",
                "text": "晴時多雲",
                "icons": [],
            },
            {
                "bbox": [0, 100, 20, 20],
                "class_name": "text",
                "text": "Ln1",
                "icons": [],
            },
        ],
    }
    geom = build_landmark_geometry(
        vision,
        [
            NearbyHint("「eee」文字", Side.LEFT),
            NearbyHint("「晴時多雲」文字", Side.RIGHT),
            NearbyHint("「Ln1」文字", Side.BELOW),
        ],
        target_label="輸入欄",
    )
    assert geom is not None
    return geom


_GEOMETRY_NEARBY = [
    "在「eee」文字的左邊",
    "在「晴時多雲」文字的右邊",
    "在「Ln1」文字的上面",
]


def test_uia_first_efp_path_wins_before_constellation_landmarks() -> None:
    """Unique efp_path commits even when landmark detections are present."""
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_SCROLLBAR,
        YOLO_CLASS_TEXT,
        _try_uia_first_unique_select,
    )

    path_calls: list[str] = []
    hit = ((1724, 491, 17, 362), "Vertical scrollbar", "", "scrollbar")

    def efp_path(name, value, type_id, parents):
        path_calls.append(name)
        return hit

    landmarks = [
        _detection_from_bbox(
            (1811, 500, 40, 16), YOLO_CLASS_TEXT, text="遠端操作", source="yolo"
        ),
        _detection_from_bbox(
            (1640, 450, 30, 16), YOLO_CLASS_TEXT, text="FCB", source="yolo"
        ),
    ]
    geom = {
        "version": 1,
        "scale": 100.0,
        "landmarks": [
            {"label": "「遠端操作」文字", "side": "left", "xy": [1831.0, 508.0]},
            {"label": "「FCB」文字", "side": "lower_right", "xy": [1655.0, 458.0]},
        ],
        "landmark_to_landmark": [],
        "landmark_to_target": [
            {"from": "「遠端操作」文字", "dx": -0.5, "dy": 0.2},
            {"from": "「FCB」文字", "dx": 0.4, "dy": 0.5},
        ],
        "target_label": "（UIA）滾動條的值0處",
    }
    det, reason = _try_uia_first_unique_select(
        landmarks,
        anchor="（UIA）滾動條的值0處",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="scrollbar",
        recorded_efp_name="Vertical scrollbar",
        recorded_efp_value="",
        hub_source="uia_efp",
        landmark_geometry=geom,
        efp_path_lookup_fn=efp_path,
        point_probe_fn=lambda *_a, **_k: (
            "Vertical scrollbar",
            hit[0],
            "scrollbar",
            "Vertical scrollbar",
            "",
        ),
    )
    assert reason == "efp_path_hit"
    assert det is not None
    assert int(det.class_id) == YOLO_CLASS_SCROLLBAR
    assert tuple(det.bbox) == hit[0]
    assert path_calls == ["Vertical scrollbar"]


def test_uia_first_path_miss_falls_through_to_constellation() -> None:
    """Ambiguous/missing efp_path still allows landmark_efp_hit."""
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_INPUT,
        _try_uia_first_unique_select,
    )

    near = _detection_from_bbox(
        (52, 52, 16, 16), YOLO_CLASS_INPUT, text="", source="uia"
    )
    landmarks = _geometry_landmark_scene(include_target=False)
    landmarks.append(near)

    def probe(x: int, y: int):
        if abs(x - near.cx) <= 2 and abs(y - near.cy) <= 2:
            return ("密碼", near.bbox, "input", "密碼", "")
        return ("其他", (0, 0, 1, 1), "text", "其他", "")

    det, reason = _try_uia_first_unique_select(
        landmarks,
        anchor="輸入欄",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="input",
        recorded_efp_name="密碼",
        recorded_efp_value="",
        hub_source="uia_efp",
        landmark_geometry=_recorded_input_geometry(),
        efp_path_lookup_fn=lambda *_a, **_k: None,
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert det is not None
    assert (det.cx, det.cy) == (near.cx, near.cy)


def test_uia_first_container_hub_skips_path_first_center_click() -> None:
    """Child-hosting containers must not path-first center-click the host."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select

    hit = ((10, 10, 400, 300), "檔案清單", "", "list")

    def efp_path(name, value, type_id, parents):
        return hit

    landmarks = _geometry_landmark_scene(include_target=False)
    det, reason = _try_uia_first_unique_select(
        landmarks,
        anchor="檔案清單",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="list",
        recorded_efp_name="檔案清單",
        recorded_efp_value="",
        hub_source="uia_efp",
        landmark_geometry=_recorded_input_geometry(),
        efp_path_lookup_fn=efp_path,
        point_probe_fn=lambda *_a, **_k: ("其他", (0, 0, 1, 1), "text", "其他", ""),
    )
    assert reason == "landmark_efp_miss"
    assert det is None


@pytest.mark.asyncio
async def test_find_mouse_point_efp_path_first_skips_constellation_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Path-first unique hit must not run constellation YOLO+OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    uia_bar = _detection_from_bbox(
        (1724, 491, 17, 362),
        YOLO_CLASS_SCROLLBAR,
        text="Vertical scrollbar",
        source="uia_efp",
    )
    finish_calls: list[str] = []
    select_pools: list[int] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append("yolo")
        raise AssertionError("constellation YOLO must not run after efp_path hit")

    def fake_select(dets, **_k):
        select_pools.append(len(dets))
        if not dets:
            return uia_bar, "efp_path_hit"
        raise AssertionError("second select with YOLO pool must not run")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_try_uia_first_unique_select", fake_select)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: {"status": "ok", "hwnd": 1},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )

    found = await smt.find_mouse_point(
        "（UIA）滾動條的值0處",
        click_window={
            "hwnd": 1,
            "title": "App",
            "process_name": "app.exe",
            "rect": [0, 0, 200, 200],
        },
        vision_mode="uia",
        control_type="scrollbar",
        recorded_efp_name="Vertical scrollbar",
        recorded_efp_value="",
        hub_source="uia_efp",
        landmark_geometry=_recorded_input_geometry(),
    )
    assert found is not None
    assert found[2]["selection_method"] == "efp_path_hit"
    assert finish_calls == []
    assert select_pools == [0]
    assert float(found[2]["timing"].get("yolo_s", 0.0)) == 0.0


@pytest.mark.asyncio
async def test_find_mouse_point_replay_geometry_refuses_bare_synth_when_target_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On-object hubs must not click constellation synth with no near detection."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "輸入欄",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
        )
    assert found is None


@pytest.mark.asyncio
async def test_resolve_landmark_geometry_refuses_bare_synth_without_near_detection() -> None:
    from cua_mcp.select_mouse_target import _resolve_with_landmark_geometry

    detections = _geometry_landmark_scene(include_target=False)
    hit = _resolve_with_landmark_geometry(
        detections,
        _recorded_input_geometry(),
        anchor="輸入欄",
        nearby_hints=_GEOMETRY_NEARBY,
    )
    assert hit is None


@pytest.mark.asyncio
async def test_find_mouse_point_replay_geometry_picks_near_synth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    near = _detection_from_bbox((52, 52, 16, 16), YOLO_CLASS_INPUT, text="")
    far = _detection_from_bbox((400, 400, 16, 16), YOLO_CLASS_INPUT, text="")
    detections.extend([near, far])
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    # Class-only 「輸入欄」 normally matches every input via similarity; force a
    # soft miss so constellation pick can choose the near box.
    patch_package_global(
        monkeypatch,
        smt,
        "_filter_mouse_candidates",
        lambda dets, _anchor, _nearby, **_kw: (
            [],
            [d for d in dets if d.class_name == "text"],
        ),
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "輸入欄",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
        )
    assert found is not None
    assert found[2]["selection_method"] == "landmark_geometry_pick"
    assert (found[0], found[1]) == (near.cx, near.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_geometry_refuses_bare_synth_when_peers_far(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Far type-compatible peers outside near-synth radius must not unlock bare synth."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    detections.append(
        _detection_from_bbox((400, 400, 20, 20), YOLO_CLASS_INPUT, text="")
    )
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(
        monkeypatch,
        smt,
        "_filter_mouse_candidates",
        lambda dets, _anchor, _nearby, **_kw: (
            [],
            [d for d in dets if d.class_name == "text"],
        ),
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "輸入欄",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
        )
    assert found is None


@pytest.mark.asyncio
async def test_find_mouse_point_input_hub_efp_miss_commits_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare 輸入欄 + recorded Name miss still commits nearby/geometry pick."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    def probe_miss(x: int, y: int):
        return ("label", (0, 0, 1, 1), "text", "其他", "")

    detections = _geometry_landmark_scene(include_target=False)
    near = _detection_from_bbox((52, 52, 16, 16), YOLO_CLASS_INPUT, text="")
    far = _detection_from_bbox((400, 400, 16, 16), YOLO_CLASS_INPUT, text="")
    detections.extend([near, far])
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.uia_text_element_at_point",
        probe_miss,
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "（YOLO+OCR）輸入欄",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
            vision_mode="yolo_ocr",
            control_type="input",
            recorded_efp_name="密碼|Textbox|txt_Password",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[2]["selection_method"] in (
        "landmark_geometry_pick",
        "landmark_geometry_efp_pick",
    )
    assert (found[0], found[1]) == (near.cx, near.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_soft_hub_rejects_out_of_bounds_synth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inflated landmark synth off-screen must not soft-commit; fall through."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    def probe_miss(x: int, y: int):
        return ("label", (0, 0, 1, 1), "text", "其他", "")

    # Landmarks far apart so live replay_scale explodes the cancel-like vector.
    detections = [
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="eee"),
        _detection_from_bbox((100, 0, 20, 20), YOLO_CLASS_TEXT, text="晴時多雲"),
        _detection_from_bbox((0, 100, 20, 20), YOLO_CLASS_TEXT, text="Ln1"),
        _detection_from_bbox((450, 50, 20, 20), YOLO_CLASS_TEXT, text="遠方"),
        _detection_from_bbox((52, 52, 16, 16), YOLO_CLASS_INPUT, text=""),
    ]
    # Recorded geometry: target near (60,60) but with a huge negative dx from
    # a far-right landmark so inflated live scale yields x << 0.
    geom = _recorded_input_geometry()
    geom = {
        **geom,
        "landmarks": list(geom["landmarks"])
        + [{"label": "「遠方」文字", "side": "lower_left", "xy": [450.0, 50.0]}],
        "landmark_to_target": list(geom["landmark_to_target"])
        + [{"from": "「遠方」文字", "dx": -9.0, "dy": 0.1}],
        "landmark_to_landmark": list(geom.get("landmark_to_landmark") or []),
    }
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.uia_text_element_at_point",
        probe_miss,
    )
    # Force synth to a known off-screen point regardless of geometry math.
    patch_package_global(
        monkeypatch,
        smt,
        "_resolve_with_landmark_geometry",
        lambda *_a, **_k: (None, (-1122, 75), "landmark_geometry_synth"),
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "（YOLO+OCR）輸入欄",
            nearby_objects=_GEOMETRY_NEARBY + ["在「遠方」文字的左下方"],
            landmark_geometry=geom,
            vision_mode="yolo_ocr",
            control_type="input",
            recorded_efp_name="密碼|Textbox|txt_Password",
            recorded_efp_value="",
        )
    # Must not commit the off-screen synth point (captured 500x500 rejects it).
    if found is not None:
        assert found[0] >= 0
        assert found[1] >= 0
        assert (found[0], found[1]) != (-1122, 75)
        assert found[2].get("selection_method") != "landmark_geometry_synth"


@pytest.mark.asyncio
async def test_find_mouse_point_input_hub_efp_hit_prefers_matching_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Soft EFP still prefers the live Name match among input candidates."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    near = _detection_from_bbox((52, 52, 16, 16), YOLO_CLASS_INPUT, text="")
    far = _detection_from_bbox((400, 400, 16, 16), YOLO_CLASS_INPUT, text="")
    detections.extend([near, far])

    def probe(x: int, y: int):
        if (x, y) == (far.cx, far.cy):
            return (
                "密碼|Textbox|txt_Password",
                far.bbox,
                "input",
                "密碼|Textbox|txt_Password",
                "",
            )
        return ("label", (0, 0, 1, 1), "text", "其他", "")

    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.uia_text_element_at_point",
        probe,
    )
    # Keep both inputs in the shortlist so EFP can prefer the far Name match.
    patch_package_global(
        monkeypatch,
        smt,
        "_prefilter_anchors_by_nearby",
        lambda anchors, *_a, **_k: list(anchors),
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "（YOLO+OCR）輸入欄",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
            vision_mode="yolo_ocr",
            control_type="input",
            recorded_efp_name="密碼|Textbox|txt_Password",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[2]["selection_method"] == "landmark_geometry_efp_pick"
    assert (found[0], found[1]) == (far.cx, far.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_efp_leaf_snap_appends_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EFP leaf snap builds a new UiDetection; index must append, not crash."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    hub = _detection_from_bbox((52, 52, 16, 16), YOLO_CLASS_INPUT, text="")
    detections.append(hub)
    # Distinct Value-cell leaf under the hub (not in the detections list).
    leaf_bbox = (228, 108, 125, 24)
    leaf_cx = leaf_bbox[0] + leaf_bbox[2] // 2
    leaf_cy = leaf_bbox[1] + leaf_bbox[3] // 2

    def probe(x: int, y: int):
        if (x, y) == (hub.cx, hub.cy):
            return (
                "龜速的網域 (3)",
                leaf_bbox,
                "text",
                "龜速的網域 (3)",
                "1",
            )
        return ("label", (0, 0, 1, 1), "text", "其他", "")

    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.uia_text_element_at_point",
        probe,
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_prefilter_anchors_by_nearby",
        lambda anchors, *_a, **_k: list(anchors),
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "（YOLO+OCR）輸入欄",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
            vision_mode="yolo_ocr",
            control_type="input",
            recorded_efp_name="龜速的網域 (3)",
            recorded_efp_value="1",
        )
    assert found is not None
    assert found[2]["selection_method"] == "landmark_geometry_efp_pick"
    assert (found[0], found[1]) == (leaf_cx, leaf_cy)
    assert found[2]["target_bbox"] == {
        "x": leaf_bbox[0],
        "y": leaf_bbox[1],
        "w": leaf_bbox[2],
        "h": leaf_bbox[3],
    }


@pytest.mark.asyncio
async def test_find_mouse_point_text_hub_efp_miss_still_hard_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Labeled text hubs keep a hard EFP gate on recorded Name miss."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「下載」文字", 0, 0, [], None, 0, None)

    def probe_miss(x: int, y: int):
        return ("label", (0, 0, 1, 1), "text", "其他", "")

    # No constellation: shortlist + hard anchor_efp (not radius-similarity).
    detections = [
        _detection_from_bbox((40, 40, 40, 16), YOLO_CLASS_TEXT, text="下載"),
        _detection_from_bbox((200, 40, 40, 16), YOLO_CLASS_TEXT, text="下載"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(
        monkeypatch,
        "src.recorder.uia_probe.uia_text_element_at_point",
        probe_miss,
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "（YOLO+OCR）「下載」文字",
            vision_mode="yolo_ocr",
            anchor_text="下載",
            control_type="text",
            recorded_efp_name="下載 (已釘選)",
            recorded_efp_value="下載 (已釘選)",
        )
    assert found is None


@pytest.mark.asyncio
async def test_find_mouse_point_replay_text_miss_fails_without_constellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「搜尋」文字", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「搜尋」文字",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
        )
    assert found is None


def _recorded_linux_text_geometry() -> dict:
    """Constellation for tree label near (60,60) with the same landmark layout."""
    from src.recorder.landmark_geometry import build_landmark_geometry
    from src.common.nearby_side import NearbyHint, Side

    vision = {
        "used_vision": True,
        "local_cursor": [60, 60],
        "candidates": [
            {
                "bbox": [45, 54, 30, 12],
                "class_name": "text",
                "text": "Linux",
                "icons": [],
            },
            {
                "bbox": [0, 0, 20, 20],
                "class_name": "text",
                "text": "eee",
                "icons": [],
            },
            {
                "bbox": [100, 0, 20, 20],
                "class_name": "text",
                "text": "晴時多雲",
                "icons": [],
            },
            {
                "bbox": [0, 100, 20, 20],
                "class_name": "text",
                "text": "Ln1",
                "icons": [],
            },
        ],
    }
    geom = build_landmark_geometry(
        vision,
        [
            NearbyHint("「eee」文字", Side.LEFT),
            NearbyHint("「晴時多雲」文字", Side.RIGHT),
            NearbyHint("「Ln1」文字", Side.BELOW),
        ],
        target_label="「Linux」文字",
    )
    assert geom is not None
    return geom


@pytest.mark.asyncio
async def test_find_mouse_point_replay_text_radius_similarity_prefers_linux_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-radius ``Linux (5)`` beats far exact ``Linux`` grid cells."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("LLM must not run when geometry radius-similarity hits")

    def fake_parse(instruction: str):
        return ("「Linux」文字", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    near_suffix = _detection_from_bbox(
        (45, 54, 40, 12), YOLO_CLASS_TEXT, text="Linux (5)"
    )
    far_a = _detection_from_bbox((400, 180, 30, 11), YOLO_CLASS_TEXT, text="Linux")
    far_b = _detection_from_bbox((400, 220, 30, 11), YOLO_CLASS_TEXT, text="Linux")
    detections.extend([near_suffix, far_a, far_b])
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「Linux」文字",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_linux_text_geometry(),
            anchor_text="Linux",
            control_type="text",
        )
    assert found is not None
    assert found[2]["selection_method"] == "landmark_geometry_pick"
    assert found[2]["target_text"] == "Linux (5)"
    assert (found[0], found[1]) == (near_suffix.cx, near_suffix.cy)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_text_radius_weak_labels_fall_through_no_synth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-radius labels below the floor must not synth-click; fall through fails."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        return ("「Linux」文字", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    detections.append(
        _detection_from_bbox((50, 50, 20, 14), YOLO_CLASS_TEXT, text="工程部")
    )
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(
        monkeypatch,
        smt,
        "_filter_mouse_candidates",
        lambda dets, _anchor, _nearby, **_kw: ([], []),
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「Linux」文字",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_linux_text_geometry(),
            anchor_text="Linux",
            control_type="text",
        )
    assert found is None


@pytest.mark.asyncio
async def test_find_mouse_point_replay_text_radius_exact_beats_suffix_in_circle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When exact and suffix both sit in-radius, highest similarity wins (exact)."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("LLM must not run when geometry radius-similarity hits")

    def fake_parse(instruction: str):
        return ("「Linux」文字", 0, 0, [], None, 0, None)

    detections = _geometry_landmark_scene(include_target=False)
    exact = _detection_from_bbox((58, 58, 30, 11), YOLO_CLASS_TEXT, text="Linux")
    suffix = _detection_from_bbox((45, 54, 40, 12), YOLO_CLASS_TEXT, text="Linux (5)")
    detections.extend([suffix, exact])
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「Linux」文字",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_linux_text_geometry(),
            anchor_text="Linux",
            control_type="text",
        )
    assert found is not None
    assert found[2]["selection_method"] == "landmark_geometry_pick"
    assert found[2]["target_text"] == "Linux"
    assert (found[0], found[1]) == (exact.cx, exact.cy)


def _recorded_offset_geometry() -> dict:
    """Constellation for empty-space click near (60,60) with 「字型」 as a landmark."""
    from src.recorder.landmark_geometry import build_landmark_geometry
    from src.common.nearby_side import NearbyHint, Side

    vision = {
        "used_vision": True,
        "local_cursor": [60, 60],
        "candidates": [
            {
                "bbox": [40, 40, 20, 20],
                "class_name": "text",
                "text": "字型",
                "icons": [],
            },
            {
                "bbox": [0, 0, 20, 20],
                "class_name": "text",
                "text": "eee",
                "icons": [],
            },
            {
                "bbox": [100, 0, 20, 20],
                "class_name": "text",
                "text": "晴時多雲",
                "icons": [],
            },
            {
                "bbox": [0, 100, 20, 20],
                "class_name": "text",
                "text": "Ln1",
                "icons": [],
            },
        ],
    }
    geom = build_landmark_geometry(
        vision,
        [
            NearbyHint("「字型」文字", None),
            NearbyHint("「eee」文字", Side.LEFT),
            NearbyHint("「晴時多雲」文字", Side.RIGHT),
            NearbyHint("「Ln1」文字", Side.BELOW),
        ],
        target_label="「字型」文字右方12個像素、下方49個像素的位置",
    )
    assert geom is not None
    return geom


@pytest.mark.asyncio
async def test_find_mouse_point_replay_replaces_llm_pick_with_constellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple 輸入欄 class matches: constellation picks near synth, not LLM."""
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    async def fake_llm(*_a, **_k):
        raise AssertionError("LLM pick must be replaced by constellation")

    def fake_parse(instruction: str):
        return ("輸入欄", 0, 0, [], None, 0, None)

    wrong = _detection_from_bbox((400, 10, 40, 20), YOLO_CLASS_INPUT, text="")
    right = _detection_from_bbox((52, 52, 20, 20), YOLO_CLASS_INPUT, text="")
    detections = _geometry_landmark_scene(include_target=False) + [wrong, right]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)
    patch_package_global(monkeypatch, smt, "_select_center_with_llm", fake_llm)
    # Keep both class-matched inputs so constellation chooses among them.
    patch_package_global(
        monkeypatch,
        smt,
        "_prefilter_anchors_by_nearby",
        lambda anchors, *_a, **_k: list(anchors),
    )

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "輸入欄",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_input_geometry(),
        )
    assert found is not None
    assert found[2]["selection_method"] == "landmark_geometry_pick"
    assert (found[0], found[1]) == (right.cx, right.cy)


def test_resolve_text_anchor_time_grid_prefers_exact_landmarks() -> None:
    """Dense HH:MM lookalikes must not displace exact landmark matches.

    Regression for replay that bound 「10:30」→09:30 by box preference, then
    radius-picked 「09:00」 for anchor 「10:00」.
    """
    from cua_mcp.select_mouse_target import (
        _resolve_text_anchor_with_landmark_geometry,
    )

    times = [
        ("07:00", 828, 452, 28, 12),
        ("07:30", 827, 469, 29, 12),
        ("08:00", 828, 486, 28, 12),
        ("08:30", 827, 503, 29, 11),
        ("09:00", 827, 520, 29, 12),
        ("09:30", 827, 537, 29, 13),
        ("10:00", 827, 554, 29, 11),
        ("10:30", 827, 571, 29, 12),
    ]
    detections = [
        _detection_from_bbox(
            (cx - w // 2, cy - h // 2, w, h), YOLO_CLASS_TEXT, text=text
        )
        for text, cx, cy, w, h in times
    ]
    # Recorded constellation around 「10:00」 with neighbors excluding the target.
    scale = 50.5
    landmarks = [
        ("「10:30」文字", 827.5, 571.0, "above"),
        ("「09:30」文字", 827.5, 537.5, "below"),
        ("「09:00」文字", 827.5, 520.0, "below"),
        ("「08:30」文字", 828.0, 503.5, "below"),
        ("「08:00」文字", 828.5, 486.0, "below"),
        ("「07:30」文字", 828.0, 469.5, "below"),
        ("「07:00」文字", 828.0, 452.0, "below"),
    ]
    target = (827.0, 553.0)
    landmark_to_landmark = []
    for i, (li, xi, yi, _) in enumerate(landmarks):
        for j, (lj, xj, yj, _) in enumerate(landmarks):
            if i == j:
                continue
            landmark_to_landmark.append(
                {
                    "from": li,
                    "to": lj,
                    "dx": (xj - xi) / scale,
                    "dy": (yj - yi) / scale,
                }
            )
    geometry = {
        "version": 1,
        "scale": scale,
        "landmarks": [
            {"label": lab, "side": side, "xy": [x, y]}
            for lab, x, y, side in landmarks
        ],
        "landmark_to_landmark": landmark_to_landmark,
        "landmark_to_target": [
            {
                "from": lab,
                "dx": (target[0] - x) / scale,
                "dy": (target[1] - y) / scale,
            }
            for lab, x, y, _ in landmarks
        ],
        "target_label": "（YOLO+OCR）「10:00」文字",
    }

    hit = _resolve_text_anchor_with_landmark_geometry(
        detections,
        geometry,
        match_anchor="「10:00」文字",
        recorded_anchor=False,
    )
    assert hit is not None
    chosen, point, method = hit
    assert method == "landmark_geometry_pick"
    assert chosen.text == "10:00"
    assert point == (827, 554)


@pytest.mark.asyncio
async def test_find_mouse_point_replay_offset_uses_constellation_not_pixels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt

    async def fake_pick(*_a, **_k):
        raise AssertionError("visual one-pass must not run during replay")

    def fake_parse(instruction: str):
        # Raw pixel offsets present; constellation must ignore them.
        return ("「字型」文字", 12, 49, [], None, 0, None)

    detections = [
        _detection_from_bbox((40, 40, 20, 20), YOLO_CLASS_TEXT, text="字型"),
        _detection_from_bbox((0, 0, 20, 20), YOLO_CLASS_TEXT, text="eee"),
        _detection_from_bbox((100, 0, 20, 20), YOLO_CLASS_TEXT, text="晴時多雲"),
        _detection_from_bbox((0, 100, 20, 20), YOLO_CLASS_TEXT, text="Ln1"),
    ]
    _install_find_mouse_point_fakes(monkeypatch, detections, pick=fake_pick)
    patch_package_global(monkeypatch, smt, "parse_mouse_target_instruction", fake_parse)

    with smt.require_similarity_match():
        found = await smt.find_mouse_point(
            "「字型」文字右方12個像素、下方49個像素的位置",
            nearby_objects=_GEOMETRY_NEARBY,
            landmark_geometry=_recorded_offset_geometry(),
        )
    assert found is not None
    assert found[2]["selection_method"] == "landmark_geometry_synth"
    # Synthesized click (~60,60), not text center + raw pixels (50+12, 50+49).
    assert abs(found[0] - 60) <= 2
    assert abs(found[1] - 60) <= 2
    assert found[2]["relative_offset"] == {"dx": 0, "dy": 0}


def test_detect_defer_ocr_skips_recognize_until_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """defer_ocr=True returns UIA/class partials without calling leftover OCR."""
    import numpy as np

    from cua_mcp.select_mouse_target import (
        _detect_mouse_targets_from_bgr,
        _finish_mouse_ocr_pending,
    )

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    # One UIA-claimed text + one leftover text box for OCR.
    xyxy = np.asarray(
        [[10, 10, 50, 30], [100, 10, 160, 30]],
        dtype=np.float32,
    )
    scores = np.asarray([0.9, 0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_TEXT, YOLO_CLASS_TEXT], dtype=np.int32)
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
    ocr_calls: list[list[tuple[int, int, int, int]]] = []

    def fake_ocr(_bgr, boxes, modes, **_k):
        ocr_calls.append(list(boxes))
        return [["剩"], ["餘"]][: len(boxes)], 0, len(boxes)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._recognize_ocr_boxes",
        fake_ocr,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._retry_empty_unknown_icon_ocr",
        lambda _bgr, cands: cands,
    )
    _patch_detect_passthrough(monkeypatch)

    pending: list = []
    timing: dict = {}
    partial = _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        live_input_hwnd=42,
        live_input_monitor_offset=(0, 0),
        live_input_window_screen_xywh=(0, 0, 200, 100),
        defer_ocr=True,
        pending_out=pending,
        timing_out=timing,
        ocr_class_ids=frozenset({YOLO_CLASS_TEXT}),
    )
    assert ocr_calls == []
    assert len(pending) == 1
    assert timing.get("ocr_s") == 0.0
    assert timing.get("uia_first_pending") is True
    assert not any(d.source == "uia" for d in partial)
    leftover_boxes = set(pending[0].ocr_boxes)
    assert leftover_boxes == {(100, 10, 60, 20), (10, 10, 40, 20)}

    finished = _finish_mouse_ocr_pending(pending[0], timing_out=timing)
    assert len(ocr_calls) == 1
    assert set(ocr_calls[0]) == leftover_boxes
    assert timing.get("ocr_fresh", 0) >= 1
    texts = {d.text for d in finished if d.text}
    assert "剩" in texts
    assert "餘" in texts
    assert "記事本" not in texts


def test_detect_defer_ocr_without_pending_out_still_recognizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """defer_ocr without pending_out must not drop leftover OCR."""
    import numpy as np

    from cua_mcp.select_mouse_target import _detect_mouse_targets_from_bgr

    bgr = np.zeros((100, 200, 3), dtype=np.uint8)
    xyxy = np.asarray([[100, 10, 160, 30]], dtype=np.float32)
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
    ocr_calls: list[list[tuple[int, int, int, int]]] = []

    def fake_ocr(_bgr, boxes, modes, **_k):
        ocr_calls.append(list(boxes))
        return [["Console"]][: len(boxes)], 0, len(boxes)

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._recognize_ocr_boxes",
        fake_ocr,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._retry_empty_unknown_icon_ocr",
        lambda _bgr, cands: cands,
    )
    _patch_detect_passthrough(monkeypatch)

    timing: dict = {}
    dets = _detect_mouse_targets_from_bgr(
        bgr,
        defer_ocr=True,
        pending_out=None,
        timing_out=timing,
        ocr_class_ids=frozenset({YOLO_CLASS_TEXT}),
    )
    assert len(ocr_calls) == 1
    assert timing.get("uia_first_pending") is not True
    assert any(d.text == "Console" for d in dets)


def test_anchor_suffix_and_uia_control_type_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt
    from cua_mcp.select_mouse_target import (
        _anchor_type_suffix,
        _matches_landmark_fallback_type,
        _try_uia_first_unique_select,
    )

    logs: list[str] = []
    patch_package_global(monkeypatch, smt, "_log_info", logs.append)
    from cua_mcp.yolo_onnx import YOLO_CLASS_TEXT
    from src.common.nearby_side import normalize_nearby_hints

    assert _anchor_type_suffix("「清單項目」文字") == "文字"
    assert _anchor_type_suffix("「應用程式及其他」清單項目") == "清單項目"
    assert _anchor_type_suffix("「搜尋」文字所在的輸入欄") == "輸入欄"
    assert _anchor_type_suffix("「資料編輯列」輸入欄") == "輸入欄"

    text_box = _detection_from_bbox(
        (0, 0, 10, 10), YOLO_CLASS_TEXT, text="開啟", source="ocr"
    )
    assert _matches_landmark_fallback_type(text_box, "「開啟」按鈕")
    assert _matches_landmark_fallback_type(text_box, "「開啟」清單項目")

    hints = normalize_nearby_hints([])

    def efp_path_button(name, value, type_id, parents):
        return ((10, 10, 40, 16), "記事本", "", "button")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="「記事本」按鈕",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="button",
        recorded_efp_name="記事本",
        hub_source="uia_efp",
        efp_path_lookup_fn=efp_path_button,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.uia_control_type == "button"

    # Without EFP identity, UIA-first no longer Name-shortlists detections.
    only_text = _detection_from_bbox(
        (10, 40, 40, 16),
        YOLO_CLASS_TEXT,
        text="記事本",
        source="uia",
        uia_control_type="text",
    )
    fallback, fallback_reason = _try_uia_first_unique_select(
        [only_text],
        anchor="「記事本」按鈕",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
    )
    assert fallback is None
    assert fallback_reason == "no_efp_identity"


def test_try_uia_first_unique_select_hit_and_miss() -> None:
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    hints = normalize_nearby_hints([])
    leaf = ((10, 10, 40, 20), "記事本", "", "text")

    def efp_path(name, value, type_id, parents):
        assert name == "記事本"
        return leaf

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="「記事本」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="記事本",
        recorded_efp_value="",
        hub_source="uia_efp",
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.text == "記事本"

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="「記事本」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="記事本",
        recorded_efp_value="",
        hub_source="uia_efp",
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert chosen is None
    assert reason == "efp_path_miss"


def test_try_uia_first_efp_path_recovers_unique_miss() -> None:
    """Constellation/snapshot miss + ancestor-scoped path → efp_path_hit."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    leaf_bbox = (228, 108, 125, 24)
    parents = [{"control_type": "tree", "name": "導覽"}]
    calls: list[tuple] = []

    def efp_path(name, value, type_id, parents_arg):
        calls.append((name, value, type_id, parents_arg))
        assert name == "龜速的網域 (3)"
        assert value == "1"
        assert parents_arg == parents
        return (leaf_bbox, "龜速的網域 (3)", "1", "tree_item")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="龜速的網域 (3)|1",
        nearby_hints=normalize_nearby_hints([]),
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="text",
        recorded_anchor=True,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        recorded_efp_parents=parents,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.bbox == leaf_bbox
    assert "龜速的網域 (3)" in str(chosen.text or "")
    assert len(calls) == 1


def test_try_uia_first_efp_path_parents_chain_gate() -> None:
    """Constellation hit rejected when live parents disagree; efp_path may still hit."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    parents = [{"control_type": "tree", "name": "導覽"}]
    leaf = ((64, 290, 34, 32), "文件 (已釘選)", "文件 (已釘選)", "tree_item")

    def efp_path(name, value, type_id, parents_arg):
        return leaf

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="文件",
        nearby_hints=normalize_nearby_hints([]),
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="文件 (已釘選)",
        recorded_efp_value="文件 (已釘選)",
        hub_source="uia_efp",
        recorded_efp_parents=parents,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.cx == 64 + 34 // 2


def test_try_uia_first_unique_select_requires_exact_text() -> None:
    """Without efp_path / EFP identity, UIA-first does not Name-shortlist."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    dets = [
        _detection_from_bbox(
            (10, 10, 80, 20), YOLO_CLASS_TEXT, text="更多活頁簿", source="uia"
        ),
    ]
    hints = normalize_nearby_hints([])
    chosen, reason = _try_uia_first_unique_select(
        dets,
        anchor="「空白活頁簿」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
    )
    assert chosen is None
    assert reason == "no_efp_identity"

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="「空白活頁簿」文字",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="空白活頁簿",
        hub_source="uia_efp",
        efp_path_lookup_fn=lambda *_a, **_k: (
            (10, 10, 80, 20),
            "空白活頁簿",
            "",
            "text",
        ),
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.text == "空白活頁簿"


def test_try_uia_first_unique_select_name_then_value_tree_and_table() -> None:
    """efp_path carries Name/Value identity (tree transient Value; table Value)."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    hints = normalize_nearby_hints([])

    def tree_path(name, value, type_id, parents):
        assert name == "龜速的網域 (3)"
        assert value == "1"
        return ((10, 10, 80, 20), "龜速的網域 (3)", "", "text")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="龜速的網域 (3)|1",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_anchor=True,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        efp_path_lookup_fn=tree_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "龜速的網域 (3)" in str(chosen.text or "")

    def table_path(name, value, type_id, parents):
        assert name == "電腦名稱"
        assert value == "lannie-Ubuntu26"
        return ((10, 10, 120, 20), "電腦名稱", "lannie-Ubuntu26", "text")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="電腦名稱|lannie-Ubuntu26",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_anchor=True,
        recorded_efp_name="電腦名稱",
        recorded_efp_value="lannie-Ubuntu26",
        hub_source="uia_efp",
        efp_path_lookup_fn=table_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "lannie-Ubuntu26" in str(chosen.text or "")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="電腦名稱|CellValue",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        recorded_anchor=True,
        recorded_efp_name="電腦名稱",
        recorded_efp_value="CellValue",
        hub_source="uia_efp",
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert chosen is None
    assert reason == "efp_path_miss"


def test_try_uia_first_unique_select_name_then_value_with_control_type() -> None:
    """efp_path uses control_type_id from the structured control token."""
    from cua_mcp.select_mouse_target import _try_uia_first_unique_select
    from src.common.nearby_side import normalize_nearby_hints

    hints = normalize_nearby_hints([])
    seen: list[int | None] = []

    def efp_path(name, value, type_id, parents):
        seen.append(type_id)
        return ((10, 10, 80, 20), "龜速的網域 (3)", "1", "text")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="龜速的網域 (3)|1",
        nearby_hints=hints,
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="text",
        recorded_anchor=True,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "龜速的網域 (3)" in str(chosen.text or "")
    assert seen  # control_type_id_from_token("text") may be None


def test_pick_captured_monitor_for_window_prefers_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Maximized secondary window whose left overlaps primary uses secondary."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    primary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    secondary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    captured = [(1, primary), (2, secondary)]

    def _offset(monitor_index: int | None = None) -> tuple[int, int]:
        return {1: (0, 0), 2: (1920, 0)}.get(int(monitor_index or 1), (0, 0))

    patch_package_global(monkeypatch, smt, "active_monitor_offset", _offset)

    live = type(
        "Live",
        (),
        {"left": 1912, "top": -9, "width": 1936, "height": 1048},
    )()
    monitor_index, bgr, offset = smt._pick_captured_monitor_for_window(captured, live)
    assert monitor_index == 2
    assert offset == (1920, 0)
    assert bgr is secondary

    # Center on primary → primary.
    live_primary = type(
        "Live",
        (),
        {"left": 100, "top": 100, "width": 800, "height": 600},
    )()
    monitor_index, bgr, offset = smt._pick_captured_monitor_for_window(
        captured, live_primary
    )
    assert monitor_index == 1
    assert offset == (0, 0)
    assert bgr is primary


def test_pick_captured_monitor_for_window_returns_none_when_off_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    primary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    captured = [(1, primary)]

    def _offset(monitor_index: int | None = None) -> tuple[int, int]:
        return {1: (1920, -1)}.get(int(monitor_index or 1), (1920, -1))

    patch_package_global(monkeypatch, smt, "active_monitor_offset", _offset)

    live = type(
        "Live",
        (),
        {"left": 0, "top": 1032, "width": 1920, "height": 48},
    )()
    assert smt._pick_captured_monitor_for_window(captured, live) is None

    minimized = type(
        "Live",
        (),
        {"left": -32000, "top": -32000, "width": 1920, "height": 1080},
    )()
    assert smt._pick_captured_monitor_for_window(captured, minimized) is None


def test_detections_from_live_uia_snapshot_empty_when_window_misses_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    primary = np.zeros((1080, 1920, 3), dtype=np.uint8)
    captured = [(1, primary)]
    live = type(
        "Live",
        (),
        {"left": 0, "top": 1032, "width": 1920, "height": 48},
    )()

    patch_package_global(monkeypatch, smt, "_pick_captured_monitor_for_window", lambda *_a, **_k: None)
    assert smt._detections_from_live_uia_snapshot(captured, live, {"texts": []}) == []


def test_extra_monitor_index_for_click_window_home_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt
    from src.recorder.window_snapshot import ClickWindowInfo

    # Monitor 1 = primary at (0,0); monitor 2 = secondary at (1920,0).
    details = [
        {"index": 0, "left": 0, "top": 0, "width": 3840, "height": 1080, "name": "all_screens"},
        {"index": 1, "left": 0, "top": 0, "width": 1920, "height": 1080},
        {"index": 2, "left": 1920, "top": 0, "width": 1920, "height": 1080},
    ]
    patch_package_global(monkeypatch, smt, "monitor_details", lambda: details)

    assert smt._extra_monitor_index_for_click_window(None, [1]) is None
    assert smt._extra_monitor_index_for_click_window({"hwnd": 1}, [0]) is None

    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: None,
    )
    assert smt._extra_monitor_index_for_click_window({"hwnd": 1}, [1]) is None

    live = ClickWindowInfo(
        hwnd=10,
        title="",
        process_name="explorer.exe",
        left=1920,
        top=1032,
        width=1920,
        height=48,
        is_maximized=False,
        is_taskbar=True,
        class_name="Shell_TrayWnd",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: live,
    )
    assert smt._extra_monitor_index_for_click_window({"hwnd": 10}, [1]) == 2
    assert smt._extra_monitor_index_for_click_window({"hwnd": 10}, [2]) is None
    assert smt._extra_monitor_index_for_click_window({"hwnd": 10}, [1, 2]) is None

    # Maximized on secondary with ~8px overhang onto primary → still home=2.
    overhang = ClickWindowInfo(
        hwnd=11,
        title="App",
        process_name="app.exe",
        left=1912,
        top=-9,
        width=1936,
        height=1048,
        is_maximized=True,
        class_name="AppWindow",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: overhang,
    )
    assert smt._extra_monitor_index_for_click_window({"hwnd": 11}, [1]) == 2


def test_grab_selected_monitors_appends_home_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.window_snapshot import ClickWindowInfo

    grabbed: list[int] = []

    def fake_grab(monitor_index: int, *, include_cursor: bool = False):
        del include_cursor
        grabbed.append(int(monitor_index))
        return int(monitor_index), np.zeros((10, 10, 3), dtype=np.uint8)

    patch_package_global(monkeypatch, smt, "selected_eye_monitor_indices", lambda: [1])
    patch_package_global(monkeypatch, smt, "grab_monitor_bgr", fake_grab)
    patch_package_global(monkeypatch, smt, "imwrite_bgr", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        smt,
        "monitor_details",
        lambda: [
            {"index": 0, "left": 0, "top": 0, "width": 3840, "height": 1080},
            {"index": 1, "left": 1920, "top": -1, "width": 1920, "height": 1080},
            {"index": 2, "left": 0, "top": 0, "width": 1920, "height": 1080},
        ],
    )
    live = ClickWindowInfo(
        hwnd=10,
        title="",
        process_name="explorer.exe",
        left=0,
        top=1032,
        width=1920,
        height=48,
        is_maximized=False,
        is_taskbar=True,
        class_name="Shell_TrayWnd",
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.find_matching_click_window",
        lambda *_a, **_k: live,
    )

    indices, paths, captured, _s = smt._grab_selected_monitors(
        {"hwnd": 10, "class_name": "Shell_TrayWnd"}
    )
    assert indices == [1, 2]
    assert grabbed == [1, 2]
    assert len(paths) == 2
    assert [idx for idx, _bgr in captured] == [1, 2]


@pytest.mark.asyncio
async def test_find_mouse_point_uia_first_hit_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unique UIA partial → select_unique without finishing deferred OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    uia_det = _detection_from_bbox(
        (20, 20, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    pending = smt._MouseOcrPending(
        bgr=np.zeros((80, 80, 3), dtype=np.uint8),
        ocr_boxes=[(50, 50, 20, 10)],
        ocr_class_id_list=[YOLO_CLASS_TEXT],
        partial_candidates=[uia_det],
        used_uia_scrollbar=False,
        coord_offset=(0, 0),
        ocr_cache_key=1,
        ocr_wanted=frozenset({YOLO_CLASS_TEXT}),
        yolo_s=0.1,
        line_s=0.0,
        uia_input_s=0.05,
        uia_scrollbar_s=0.05,
        uia_text_s=0.05,
        vision_started=0.0,
        uia_text_orphans=0,
        uia_text_ocr_skipped=1,
        ocr_roi=None,
        ocr_roi_pad=0,
        refine_with_uia=True,
        yolo_box_count=2,
        input_box_count=0,
        debug_layers={"yolo": [], "uia": []},
    )

    finish_calls: list[object] = []

    def fake_capture(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.1,
            "line_s": 0.0,
            "uia_input_s": 0.05,
            "uia_scrollbar_s": 0.05,
            "uia_text_s": 0.05,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.16,
            "uia_first_pending": True,
            "_ocr_pending": [pending],
        }
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((80, 80, 3), dtype=np.uint8))],
            [uia_det],
            timing,
        )

    def fake_finish(*_a, **_k):
        finish_calls.append("finish")
        raise AssertionError("soft UIA hit must not finish leftover OCR")

    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_capture)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_det, "efp_path_hit"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "parse_mouse_target_instruction",
        lambda _i: ("「記事本」文字", 0, 0, [], None, 0, None),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )

    found = await smt.find_mouse_point(
        "將滑鼠移到「記事本」文字",
        recorded_efp_name="記事本",
        hub_source="uia_efp",
    )
    assert found is not None
    gx, gy, meta = found
    assert (gx, gy) == (uia_det.cx, uia_det.cy)
    assert meta["selection_method"] == "efp_path_hit"
    assert meta["timing"]["ocr_s"] == 0.0
    assert meta["timing"].get("uia_first_hit") is True
    assert finish_calls == []


@pytest.mark.asyncio
async def test_find_mouse_point_uia_first_miss_runs_ocr_then_select(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous UIA partial → finish OCR, then full select (no Gemma skip)."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    uia_a = _detection_from_bbox(
        (10, 10, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    uia_b = _detection_from_bbox(
        (10, 60, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    ocr_det = _detection_from_bbox(
        (100, 10, 40, 20), YOLO_CLASS_TEXT, text="Docker", source="ocr"
    )
    pending = smt._MouseOcrPending(
        bgr=np.zeros((100, 160, 3), dtype=np.uint8),
        ocr_boxes=[(100, 10, 40, 20)],
        ocr_class_id_list=[YOLO_CLASS_TEXT],
        partial_candidates=[uia_a, uia_b],
        used_uia_scrollbar=False,
        coord_offset=(0, 0),
        ocr_cache_key=1,
        ocr_wanted=frozenset({YOLO_CLASS_TEXT}),
        yolo_s=0.1,
        line_s=0.0,
        uia_input_s=0.05,
        uia_scrollbar_s=0.05,
        uia_text_s=0.05,
        vision_started=0.0,
        uia_text_orphans=0,
        uia_text_ocr_skipped=0,
        ocr_roi=None,
        ocr_roi_pad=0,
        refine_with_uia=True,
        yolo_box_count=3,
        input_box_count=0,
        debug_layers={"yolo": [], "uia": []},
    )

    def fake_capture(*_a, **_k):
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((100, 160, 3), dtype=np.uint8))],
            [uia_a, uia_b],
            {
                "capture_s": 0.01,
                "yolo_s": 0.1,
                "line_s": 0.0,
                "uia_input_s": 0.05,
                "uia_scrollbar_s": 0.05,
                "uia_text_s": 0.05,
                "ocr_s": 0.0,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.16,
                "uia_first_pending": True,
                "_ocr_pending": [pending],
            },
        )

    def fake_finish(pendings, *, timing_base, vision_path=None):
        assert pendings == [pending]
        timing = dict(timing_base)
        timing["ocr_s"] = 0.5
        timing["ocr_fresh"] = 1
        timing["uia_first_hit"] = False
        if vision_path is not None:
            timing["vision_path"] = vision_path
        timing.pop("_ocr_pending", None)
        timing.pop("uia_first_pending", None)
        return [uia_a, uia_b, ocr_det], timing

    gemma_calls: list[str] = []

    async def fake_gemma(*_a, **_k):
        gemma_calls.append("gemma")
        raise AssertionError("must not jump to Gemma before OCR fallthrough select")

    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_capture)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish)
    monkeypatch.setattr(
        "cua_mcp.gemma_roi_refine.pick_candidate_with_gemma",
        fake_gemma,
    )
    patch_package_global(
        monkeypatch,
        smt,
        "parse_mouse_target_instruction",
        lambda _i: (
            "「記事本」文字",
            0,
            0,
            ["在「Docker」文字的下面"],
            None,
            0,
            None,
        ),
    )

    async def fake_llm(*_a, **_k):
        return 0, "記事本"

    patch_package_global(monkeypatch, smt, "_select_center_with_llm", fake_llm)
    patch_package_global(
        monkeypatch,
        smt,
        "_run_manager",
        lambda: type(
            "M",
            (),
            {
                "require_paths": staticmethod(
                    lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
                ),
                "log_info": staticmethod(lambda *_a, **_k: None),
            },
        )(),
    )
    patch_package_global(monkeypatch, smt, "_write_yolo_ocr_sidecars", lambda *_a, **_k: None)

    found = await smt.find_mouse_point(
        "將滑鼠移到「記事本」文字（在「Docker」文字的下面）",
        nearby_objects=["在「Docker」文字的下面"],
    )
    assert found is not None
    assert gemma_calls == []
    assert found[2]["timing"]["ocr_s"] == 0.5
    assert found[2]["timing"].get("uia_first_hit") is False


def test_detect_defer_ocr_icon_retry_only_on_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Icon OCR retry runs on finish, not during deferred UIA-first partial."""
    import numpy as np

    from cua_mcp.select_mouse_target import (
        _detect_mouse_targets_from_bgr,
        _finish_mouse_ocr_pending,
    )

    bgr = np.zeros((80, 80, 3), dtype=np.uint8)
    xyxy = np.asarray([[10, 10, 30, 30]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    class_ids = np.asarray([YOLO_CLASS_ELEMENT], dtype=np.int32)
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
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._recognize_ocr_boxes",
        lambda _b, boxes, modes, **_k: ([""] * len(boxes), 0, len(boxes)),
    )
    retry_calls: list[str] = []

    def fake_retry(_bgr, cands):
        retry_calls.append("retry")
        return cands

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._retry_empty_unknown_icon_ocr",
        fake_retry,
    )
    _patch_detect_passthrough(monkeypatch)

    pending: list = []
    _detect_mouse_targets_from_bgr(
        bgr,
        refine_with_uia=True,
        live_input_hwnd=42,
        live_input_monitor_offset=(0, 0),
        live_input_window_screen_xywh=(0, 0, 80, 80),
        defer_ocr=True,
        pending_out=pending,
        ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
    )
    assert retry_calls == []
    assert len(pending) == 1
    _finish_mouse_ocr_pending(pending[0])
    assert retry_calls == ["retry"]


def _quiet_run_manager() -> object:
    return type(
        "M",
        (),
        {
            "require_paths": staticmethod(
                lambda: type("P", (), {"yolo_ocr_dir": Path(".")})()
            ),
            "log_info": staticmethod(lambda *_a, **_k: None),
        },
    )()


@pytest.mark.asyncio
async def test_yolo_ocr_replay_uses_efp_repair_without_findall_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """（YOLO+OCR）arms EFP repair and never starts a budgeted FindAll walk."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        UiaReplayRepairRequest,
        bind_uia_replay_repairs,
    )

    ocr = _detection_from_bbox(
        (10, 20, 30, 14), YOLO_CLASS_TEXT, text="文件", source="ocr"
    )
    repair_calls: list[str] = []
    snapshot_calls: list[str] = []

    def fake_snapshot(_click_window):
        snapshot_calls.append("walk")
        return None

    def fake_capture(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.1,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.2,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.31,
        }
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [ocr], timing

    def fake_attempt(*_a, **_k):
        repair_calls.append("repair")
        return 11, 22, {
            "target_text": "文件",
            "selection_method": "uia_replay_repair",
        }

    patch_package_global(monkeypatch, smt, "_live_uia_snapshot_for_click_window", fake_snapshot)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_capture)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    monkeypatch.setattr(
        "src.recorder.uia_replay_repair.attempt_uia_replay_repair",
        fake_attempt,
    )
    request = UiaReplayRepairRequest(
        recording_dir=Path("."),
        event_index=2,
        side="click",
        recorded_bbox=(10, 20, 30, 14),
        recorded_text="文件",
        recorded_window_xywh=(0, 0, 200, 200),
    )
    with bind_uia_replay_repairs([request]):
        with smt.require_similarity_match():
            found = await smt.find_mouse_point(
                "（YOLO+OCR）將滑鼠移到「文件」文字",
                click_window={
                    "hwnd": 5,
                    "title": "常用 - 檔案總管",
                    "process_name": "explorer.exe",
                    "rect": [0, 0, 200, 200],
                },
            )
    assert found is not None
    assert found[0:2] == (11, 22)
    assert repair_calls == ["repair"]
    assert snapshot_calls == []
    phases = found[2]["timing"]["phases"]
    assert any(phase.get("name") == "uia_replay_repair" for phase in phases)


@pytest.mark.asyncio
async def test_uia_instruction_does_not_replay_repair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A （UIA）replay keeps UIA select and does not rewrite the step."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        UiaReplayRepairRequest,
        bind_uia_replay_repairs,
    )

    target = _detection_from_bbox(
        (20, 20, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    extras = [
        _detection_from_bbox(
            (20, 40 + index * 12, 40, 10),
            YOLO_CLASS_TEXT,
            text=f"其他{index}",
            source="uia",
        )
        for index in range(7)
    ]
    repair_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_attempt(*_a, **_k):
        repair_calls.append("repair")
        return 1, 2, {"selection_method": "uia_replay_repair"}

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [target, *extras],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (target, None),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    monkeypatch.setattr(
        "src.recorder.uia_replay_repair.attempt_uia_replay_repair",
        fake_attempt,
    )
    request = UiaReplayRepairRequest(
        recording_dir=Path("."),
        event_index=1,
        side="click",
        recorded_bbox=(20, 20, 40, 20),
        recorded_text="記事本",
        recorded_window_xywh=(0, 0, 200, 200),
    )
    with bind_uia_replay_repairs([request]):
        with smt.require_similarity_match():
            found = await smt.find_mouse_point(
                "（UIA）將滑鼠移到「記事本」文字",
                click_window={
                    "hwnd": 5,
                    "title": "記事本",
                    "process_name": "notepad.exe",
                    "rect": [0, 0, 200, 200],
                },
            )
    assert repair_calls == []
    assert found is not None
    assert found[0:2] == (target.cx, target.cy)
    assert found[2]["selection_method"] == "uia_first_unique"

def test_yolo_subtargets_inside_uia_filters_and_matches() -> None:
    from cua_mcp.select_mouse_target import _yolo_subtargets_inside_uia

    uia = _detection_from_bbox(
        (10, 10, 100, 30), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    icon_in = _detection_from_bbox(
        (15, 15, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    icon_out = _detection_from_bbox(
        (200, 15, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    text_in = _detection_from_bbox(
        (40, 15, 50, 14), YOLO_CLASS_TEXT, text="龜速的網域", source="ocr"
    )
    uia_child = _detection_from_bbox(
        (20, 12, 20, 14), YOLO_CLASS_TEXT, text="展開節點", source="uia"
    )
    matched = _yolo_subtargets_inside_uia(
        uia,
        [icon_in, icon_out, text_in, uia_child],
        "展開節點",
        ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
    )
    assert matched == [icon_in]


def test_soft_efp_miss_for_painted_icon_scrolling_region(monkeypatch) -> None:
    """Unique checkbox under empty live EFP + Scrolling Region soft-continues."""
    from cua_mcp import select_mouse_target as smt

    icon = _detection_from_bbox(
        (1080, 419, 25, 26),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "已勾選方框"}],
        source="ocr",
    )

    def _empty_probe(x: int, y: int):
        return ("", (x, y, 1, 1), "group", "", "")

    monkey_probe = _empty_probe
    original = smt._probe_efp_leaf_at

    def _patched(x, y, *, point_probe_fn=None):
        return original(x, y, point_probe_fn=monkey_probe)

    patch_package_global(monkeypatch, smt, "_probe_efp_leaf_at", _patched)
    assert smt._soft_efp_miss_for_painted_icon(
        instruction="（YOLO+OCR）「已勾選方框」圖示",
        anchor="「已勾選方框」圖示",
        control_type_token="icon",
        recorded_efp_name="Scrolling Region",
        anchor_matches=[icon],
    )
    assert not smt._soft_efp_miss_for_painted_icon(
        instruction="（YOLO+OCR）「已勾選方框」圖示",
        anchor="「已勾選方框」圖示",
        control_type_token="icon",
        recorded_efp_name="確定",
        anchor_matches=[icon],
    )


def test_yolo_subtargets_inside_uia_prefers_exact_hhmm_lookalikes() -> None:
    """Dense HH:MM rows inside a Data Area hub must collapse to exact twin.

    Regression for uia_replay_repair keeping the list center when fuzzy
    similarity (≥0.5) matched every time row for anchor 「18:00」.
    """
    from cua_mcp.select_mouse_target import _yolo_subtargets_inside_uia

    hub = _detection_from_bbox(
        (967, 446, 109, 137),
        YOLO_CLASS_TEXT,
        text="Data Area",
        source="uia",
    )
    times = [
        ("15:30", 985, 452),
        ("16:00", 985, 469),
        ("16:30", 985, 486),
        ("17:00", 985, 503),
        ("17:30", 985, 520),
        ("18:00", 985, 537),
        ("18:30", 985, 554),
        ("19:00", 985, 571),
    ]
    detections = [
        _detection_from_bbox(
            (cx - 12, cy - 4, 25, 9),
            YOLO_CLASS_TEXT,
            text=text,
            source="ocr",
        )
        for text, cx, cy in times
    ]
    matched = _yolo_subtargets_inside_uia(
        hub,
        detections,
        "18:00",
        ocr_class_ids=frozenset({YOLO_CLASS_TEXT}),
    )
    assert len(matched) == 1
    assert matched[0].text == "18:00"
    assert (matched[0].cx, matched[0].cy) == (985, 537)


def _ocr_pending_for_boxes(
    boxes: list[tuple[tuple[int, int, int, int], int]],
    *,
    coord_offset: tuple[int, int] = (0, 0),
):
    """Minimal deferred OCR pending for UIA+fallback skip-OCR tests."""
    import numpy as np

    from cua_mcp.select_mouse_target import _MouseOcrPending

    frame = np.zeros((80, 160, 3), dtype=np.uint8)
    ocr_boxes = [bbox for bbox, _cls in boxes]
    ocr_class_id_list = [cls for _bbox, cls in boxes]
    return _MouseOcrPending(
        bgr=frame,
        ocr_boxes=ocr_boxes,
        ocr_class_id_list=ocr_class_id_list,
        partial_candidates=[],
        used_uia_scrollbar=False,
        coord_offset=coord_offset,
        ocr_cache_key=1,
        ocr_wanted=frozenset(ocr_class_id_list),
        yolo_s=0.05,
        line_s=0.0,
        uia_input_s=0.0,
        uia_scrollbar_s=0.0,
        uia_text_s=0.0,
        vision_started=0.0,
        uia_text_orphans=0,
        uia_text_ocr_skipped=0,
        ocr_roi=None,
        ocr_roi_pad=0,
        refine_with_uia=False,
        yolo_box_count=len(boxes),
        input_box_count=0,
        debug_layers={},
    )


def test_clamp_point_into_bbox_xywh_stays_on_hub_pixels() -> None:
    from cua_mcp.select_mouse_target import _clamp_point_into_bbox_xywh

    assert _clamp_point_into_bbox_xywh(50, 50, (100, 100, 50, 50)) == (100, 100)
    # Far edge x + w belongs to the neighbour; clamp to x + w - 1.
    assert _clamp_point_into_bbox_xywh(200, 200, (100, 100, 50, 50)) == (149, 149)
    assert _clamp_point_into_bbox_xywh(120, 130, (100, 100, 50, 50)) == (120, 130)


def test_hub_is_input_or_scrollbar_named_input_and_scrollbar() -> None:
    from cua_mcp.select_mouse_target import _hub_is_input_or_scrollbar

    assert _hub_is_input_or_scrollbar(
        instruction="（UIA）「文件1」文字所在的輸入欄",
        anchor="「文件1」文字所在的輸入欄",
        control_type_token="input",
    )
    assert _hub_is_input_or_scrollbar(
        instruction="將滑鼠移到輸入欄",
        anchor="輸入欄",
        control_type_token=None,
    )
    assert _hub_is_input_or_scrollbar(
        instruction="將滑鼠移到滾動條",
        anchor="滾動條",
        control_type_token="scrollbar",
    )
    assert _hub_is_input_or_scrollbar(control_type_token="combo_box")
    assert not _hub_is_input_or_scrollbar(
        instruction="（UIA）「文件1」文字",
        anchor="「文件1」文字",
        control_type_token="text",
    )


@pytest.mark.asyncio
async def test_uia_hit_input_hub_no_unique_twin_keeps_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-offset EFP input click commits the hub and skips the OCR twin."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_input = _detection_from_bbox(
        (100, 200, 400, 300),
        YOLO_CLASS_INPUT,
        text="文件1",
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        # Empty in-hub YOLO pool → no unique twin.
        frame = np.zeros((600, 800, 3), dtype=np.uint8)
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [],
            "debug_layers": {"yolo": []},
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_input],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_input, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「Intel」文字，並點擊滑鼠一下。",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「文件1」文字所在的輸入欄",
            click_window={
                "hwnd": 5,
                "title": "文件1 - Word",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 800, 600],
            },
            vision_mode="uia",
            anchor_text="文件1",
            control_type="input",
            recorded_efp_name="文件1",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (uia_input.cx, uia_input.cy)
    assert found[2]["selection_method"] == "efp_path_hit"
    assert found[2]["relative_offset"] == {"dx": 0, "dy": 0}


@pytest.mark.asyncio
async def test_uia_efp_named_input_lone_glyph_keeps_hub_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lone unmatched glyph inside an EFP input never replaces the hub center.

    Neither the unique-box shortcut nor the EFP ocr_miss fallback may commit the
    right-edge glyph of a wide field (formula bar); only an OCR twin match may.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub_bbox = (220, 214, 1700, 84)
    uia_input = _detection_from_bbox(
        hub_bbox,
        YOLO_CLASS_INPUT,
        text="資料編輯列",
        source="uia_efp",
    )
    glyph = (1890, 246, 18, 18)
    glyph_det = _detection_from_bbox(glyph, YOLO_CLASS_TEXT, text="", source="yolo")
    ocr_calls: list[int] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pending = _ocr_pending_for_boxes([(glyph, YOLO_CLASS_TEXT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
            "debug_layers": {"yolo": [{"bbox": list(glyph), "class_name": "text"}]},
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_ocr(pendings, *, timing_base, **_k):
        ocr_calls.append(len(pendings))
        return (
            [_detection_from_bbox(glyph, YOLO_CLASS_TEXT, text="▾", source="ocr")],
            {**timing_base, "ocr_s": 0.02},
        )

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_input],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_input, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_ocr)
    # Every glyph inside the field probes back to the same Edit leaf.
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (glyph_det, (glyph_det.cx, glyph_det.cy), "hit"),
    )
    patch_package_global(
        monkeypatch,
        smt, "_probe_efp_leaf_at", lambda x, y: ("資料編輯列", "", hub_bbox)
    )
    patch_package_global(monkeypatch, smt, "_parents_agree_at_point", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「=SUM(A1:A3)」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「資料編輯列」輸入欄，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [-8, -8, 1936, 1048],
            },
            vision_mode="uia",
            anchor_text="資料編輯列",
            control_type="input",
            recorded_efp_name="資料編輯列",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert ocr_calls, "input hub subtarget must OCR the lone box"
    assert found[0:2] == (uia_input.cx, uia_input.cy)
    assert found[2]["selection_method"] == "efp_path_hit"


@pytest.mark.asyncio
async def test_uia_efp_input_explorer_name_cell_clicks_ocr_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explorer Name cell: the wide input hub refines onto the OCR'd filename."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub_bbox = (375, 981, 462, 21)
    uia_input = _detection_from_bbox(
        hub_bbox,
        YOLO_CLASS_INPUT,
        text="名稱|活頁簿1.xlsx",
        source="uia_efp",
    )
    filename = (378, 984, 76, 15)
    filename_det = _detection_from_bbox(
        filename, YOLO_CLASS_TEXT, text="", source="yolo"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pending = _ocr_pending_for_boxes([(filename, YOLO_CLASS_TEXT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
            "debug_layers": {
                "yolo": [{"bbox": list(filename), "class_name": "text"}]
            },
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_input],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_input, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base, **_k: (
            [
                _detection_from_bbox(
                    filename, YOLO_CLASS_TEXT, text="活頁簿1.xlsx", source="ocr"
                )
            ],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (filename_det, (filename_det.cx, filename_det.cy), "hit"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("名稱", "活頁簿1.xlsx", hub_bbox),
    )
    patch_package_global(monkeypatch, smt, "_parents_agree_at_point", lambda *_a, **_k: True)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「活頁簿1.xix」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「名稱|活頁簿1.xlsx」輸入欄，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "文件 - 檔案總管",
                "process_name": "explorer.exe",
                "rect": [-8, -8, 1936, 1048],
            },
            vision_mode="uia",
            anchor_text="名稱|活頁簿1.xlsx",
            control_type="input",
            recorded_efp_name="名稱",
            recorded_efp_value="活頁簿1.xlsx",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (filename_det.cx, filename_det.cy)
    assert found[0:2] != (uia_input.cx, uia_input.cy)


@pytest.mark.asyncio
async def test_uia_hit_empty_efp_relative_offset_skips_yolo_subtarget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty recorded EFP + offset click commits hub+(dx,dy); no subtarget YOLO."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_quote = _detection_from_bbox(
        (940, 248, 133, 68),
        YOLO_CLASS_TEXT,
        text="引文",
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "empty-EFP relative-offset must not enter uia_yolo_subtarget YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_quote],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_quote, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「剪貼簿」文字左方10個像素、下方80個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「引文」清單項目左方931個像素的位置，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "文件1 - Word",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="引文",
            control_type="list_item",
            recorded_efp_name="",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (uia_quote.cx - 931, uia_quote.cy)
    assert found[2]["selection_method"] in ("hit", "uia_first_unique")
    assert found[2]["relative_offset"] == {"dx": -931, "dy": 0}


@pytest.mark.asyncio
async def test_uia_hit_offset_efp_synth_when_in_hub_pool_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-empty EFP + offset: empty in-hub YOLO pool still commits offset synth."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_quote = _detection_from_bbox(
        (940, 248, 133, 68),
        YOLO_CLASS_TEXT,
        text="引文",
        source="uia",
    )
    synth_x = int(uia_quote.cx) - 931
    synth_y = int(uia_quote.cy)

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        # Deferred OCR pending with no in-hub boxes → empty EFP pool.
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [],
            "debug_layers": {"yolo": []},
        }
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_probe(x: int, y: int, *, point_probe_fn=None):
        del point_probe_fn
        if int(x) == synth_x and int(y) == synth_y:
            return "文件1", ""
        return "", ""

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_quote],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_quote, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_probe_efp_name_value_at", fake_probe)
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, (synth_x, synth_y), "synth_hit"),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「剪貼簿」文字左方10個像素、下方80個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「引文」清單項目左方931個像素的位置，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "文件1 - Word",
                "process_name": "WINWORD.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="引文",
            control_type="list_item",
            recorded_efp_name="文件1",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (synth_x, synth_y)
    assert found[2]["selection_method"] == "uia_yolo_subtarget_efp_synth"
    # Must not fall through to OCR twin 「剪貼簿」.
    assert "剪貼簿" not in str(found[2].get("anchor_instruction") or "")


@pytest.mark.asyncio
async def test_landmark_efp_synth_hit_commits_not_ocr_scrollbar_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excel DataItem: EFP-verified constellation synth must not adopt OCR twin.

    UIA-first returns ``landmark_efp_synth_hit`` (no FindAll leaf). The recorded
    YOLO twin is a grid scrollbar percent click — adopting it would miss the cell.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    synth_x, synth_y = 285, 356
    synth_det = smt._synth_detection_at_point((synth_x, synth_y), text="D2")
    uia_scrollbar = _detection_from_bbox(
        (19, 300, 1654, 672),
        YOLO_CLASS_SCROLLBAR,
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "EFP synth hit must not enter uia_yolo_subtarget / OCR twin YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_scrollbar],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (synth_det, "landmark_efp_synth_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到滾動條的24%處（在「A1」文字的下面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「D2」資料項目（在滾動條的裡面），並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="D2",
            control_type="data_item",
            recorded_efp_name="D2",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (synth_x, synth_y)
    assert found[2]["selection_method"] == "landmark_efp_synth_hit"
    # Kept UIA cell instruction; did not rewrite to YOLO scrollbar twin.
    assert "YOLO" not in str(found[2].get("anchor_instruction") or "")
    assert "24%" not in str(found[2].get("anchor_instruction") or "")
    assert found[2].get("track_percent") is None
    assert found[2].get("class_name") != "scrollbar"


@pytest.mark.asyncio
async def test_landmark_efp_neighbor_hit_commits_not_ocr_scrollbar_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excel DataItem neighbor EFP hit must not adopt OCR scrollbar twin."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hit_x, hit_y = 500, 340
    neighbor_det = smt._synth_detection_at_point((hit_x, hit_y), text="K10")
    uia_scrollbar = _detection_from_bbox(
        (19, 300, 1654, 672),
        YOLO_CLASS_SCROLLBAR,
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "EFP neighbor hit must not enter uia_yolo_subtarget / OCR twin YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_scrollbar],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (neighbor_det, "landmark_efp_neighbor_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到滾動條的42%處（在「A1」文字的下面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「K10」資料項目（在滾動條的裡面），並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="K10",
            control_type="data_item",
            recorded_efp_name="K10",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (hit_x, hit_y)
    assert found[2]["selection_method"] == "landmark_efp_neighbor_hit"
    assert "YOLO" not in str(found[2].get("anchor_instruction") or "")
    assert "42%" not in str(found[2].get("anchor_instruction") or "")
    assert found[2].get("track_percent") is None
    assert found[2].get("class_name") != "scrollbar"


@pytest.mark.asyncio
async def test_uia_data_item_name_hit_commits_not_ocr_scrollbar_twin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excel DataItem Name FindFirst hit must not adopt OCR scrollbar twin."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hit_x, hit_y = 2936, 641
    name_det = smt._detection_from_bbox(
        (2900, 630, 72, 22),
        YOLO_CLASS_TEXT,
        text="N15",
        source="uia",
        uia_control_type="data_item",
    )
    uia_scrollbar = _detection_from_bbox(
        (19, 300, 1654, 672),
        YOLO_CLASS_SCROLLBAR,
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def boom_finish(*_a, **_k):
        raise AssertionError(
            "DataItem Name hit must not enter uia_yolo_subtarget / OCR twin YOLO"
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_scrollbar],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (name_det, "uia_data_item_name_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", boom_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到滾動條的42%處（在「A1」文字的下面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「N15」資料項目（在滾動條的裡面），並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="N15",
            control_type="data_item",
            recorded_efp_name="N15",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (hit_x, hit_y)
    assert found[2]["selection_method"] == "uia_data_item_name_hit"
    assert "YOLO" not in str(found[2].get("anchor_instruction") or "")
    assert "42%" not in str(found[2].get("anchor_instruction") or "")
    assert found[2].get("track_percent") is None
    assert found[2].get("class_name") != "scrollbar"


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_unique_element_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One in-box element under …圖示 → click it without finishing OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    element_box = (14, 14, 12, 12)
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes([(element_box, YOLO_CLASS_ELEMENT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique in-box element must skip OCR")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_row],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_row, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「資料夾」圖示，並點擊滑鼠一下。",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「龜速的網域|1」文字",
            click_window={
                "hwnd": 5,
                "title": "資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="龜速的網域|1",
            control_type="text",
        )
    assert found is not None
    assert found[0:2] == (20, 20)  # center of (14,14,12,12)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_unique_text_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One in-box text under …文字 → click it without finishing OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    text_box = (40, 14, 50, 14)
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes([(text_box, YOLO_CLASS_TEXT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique in-box text must skip OCR")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_row],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_row, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「龜速的網域」文字，並點擊滑鼠一下。",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「龜速的網域|1」文字",
            click_window={
                "hwnd": 5,
                "title": "資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="龜速的網域|1",
            control_type="text",
        )
    assert found is not None
    assert found[0:2] == (65, 21)  # center of (40,14,50,14)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_ambiguous_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two in-box elements → finish OCR; two matches → keep UIA center."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    icon_a = _detection_from_bbox(
        (14, 14, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    icon_b = _detection_from_bbox(
        (90, 14, 12, 12),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes(
            [
                ((14, 14, 12, 12), YOLO_CLASS_ELEMENT),
                ((90, 14, 12, 12), YOLO_CLASS_ELEMENT),
            ]
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(pendings, *, timing_base, vision_path=None):
        deferred_calls.append("finish_deferred")
        timing = dict(timing_base)
        timing["ocr_s"] = 0.02
        if vision_path is not None:
            timing["vision_path"] = vision_path
        return [icon_a, icon_b], timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_row],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_row, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「展開節點」圖示，並點擊滑鼠一下。",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「龜速的網域|1」文字",
            click_window={
                "hwnd": 5,
                "title": "資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="龜速的網域|1",
            control_type="text",
        )
    assert found is not None
    assert found[0:2] == (uia_row.cx, uia_row.cy)
    assert found[2]["selection_method"] == "uia_first_unique"
    assert deferred_calls == ["finish_deferred"]


_FAR_LANDMARK_TWIN = (
    "（YOLO+OCR）將滑鼠移到「LINE」文字右方317個像素的位置，並點擊滑鼠一下。"
)


async def _find_point_with_hub_twin(
    monkeypatch: pytest.MonkeyPatch,
    fallback,
    *,
    hub_bbox: tuple[int, int, int, int],
    boxes: list[tuple[tuple[int, int, int, int], int]],
    deferred_result: list | None = None,
):
    """Run ``find_mouse_point`` on a UIA hub with in-hub YOLO boxes.

    Returns ``(found, finish_calls, deferred_calls)``. ``finish_calls`` counts
    subtarget YOLO passes; ``deferred_calls`` counts OCR finishes.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import bind_yolo_ocr_fallbacks

    uia_row = _detection_from_bbox(
        hub_bbox, YOLO_CLASS_TEXT, text="Launch 檔案總管", source="uia"
    )
    finish_calls: list[str] = []
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append("finish")
        pending = _ocr_pending_for_boxes(boxes)
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(pendings, *, timing_base, vision_path=None):
        deferred_calls.append("finish_deferred")
        timing = dict(timing_base)
        if vision_path is not None:
            timing["vision_path"] = vision_path
        return list(deferred_result or []), timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [uia_row]
    )
    patch_package_global(
        monkeypatch,
        smt, "_try_uia_first_unique_select", lambda *_a, **_k: (uia_row, "hit")
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「Launch 檔案總管」超連結",
            click_window={
                "hwnd": 5,
                "title": "搜尋",
                "process_name": "SearchHost.exe",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="Launch 檔案總管",
            control_type="hyperlink",
        )
    return found, finish_calls, deferred_calls, uia_row


def test_twin_anchor_fits_hub_geometry() -> None:
    from cua_mcp.select_mouse_target import _twin_anchor_fits_hub

    hub = (816, 559, 114, 111)
    assert not _twin_anchor_fits_hub(317, 0, hub)
    assert _twin_anchor_fits_hub(20, 0, hub)
    # Boundary is hub size plus the 12px gate pad.
    assert _twin_anchor_fits_hub(114 + 12, 0, hub)
    assert not _twin_anchor_fits_hub(114 + 13, 0, hub)
    assert _twin_anchor_fits_hub(0, -(111 + 12), hub)
    assert not _twin_anchor_fits_hub(0, 111 + 13, hub)
    # Unknown / degenerate hubs never reject.
    assert _twin_anchor_fits_hub(317, 0, None)
    assert _twin_anchor_fits_hub(317, 0, (0, 0, 0, 0))


def test_contain_twin_point_in_hub_edge_and_center() -> None:
    from cua_mcp.select_mouse_target import _contain_twin_point_in_hub

    hub = (816, 559, 114, 111)
    # Far offset is not a near miss: use the hub centre, never an edge pixel.
    assert _contain_twin_point_in_hub(1191, 629, hub) == (873, 614, "center")
    # Small overshoot clamps to the last hub pixel, not the neighbour's.
    assert _contain_twin_point_in_hub(935, 629, hub) == (929, 629, "edge")
    assert _contain_twin_point_in_hub(810, 560, hub) == (816, 560, "edge")


def test_select_in_hub_twin_variants() -> None:
    from cua_mcp.select_mouse_target import _select_in_hub_twin
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    far = YoloOcrMoveFallback(instruction=_FAR_LANDMARK_TWIN)
    near = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「資料夾」圖示，並點擊滑鼠一下。"
    )

    # Legacy recording: far anchor rejected, in-hub anchor kept.
    assert _select_in_hub_twin(far, hub)[0] is None
    assert _select_in_hub_twin(near, hub)[0] is near
    # Recording with an in_hub_twin uses only that twin.
    with_in_hub = YoloOcrMoveFallback(
        instruction=_FAR_LANDMARK_TWIN, in_hub=near, in_hub_checked=True
    )
    assert _select_in_hub_twin(with_in_hub, hub)[0] is near
    # Recording made with in-hub twins but none usable: skip the twin.
    checked_only = YoloOcrMoveFallback(
        instruction=near.instruction, in_hub_checked=True
    )
    twin, reason = _select_in_hub_twin(checked_only, hub)
    assert twin is None and "no in-hub twin" in reason
    assert _select_in_hub_twin(None, hub)[0] is None


@pytest.mark.asyncio
async def test_far_landmark_twin_does_not_misclick_tile_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """「LINE」+317px twin on a 114x111 tile must click inside the tile."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    label_box = (845, 621, 58, 16)  # the tile's own label, sole text box
    found, finish_calls, deferred_calls, uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(instruction=_FAR_LANDMARK_TWIN),
        hub_bbox=hub,
        boxes=[(label_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    x, y = found[0], found[1]
    assert (x, y) == (uia_row.cx, uia_row.cy)
    assert hub[0] <= x < hub[0] + hub[2]
    assert hub[1] <= y < hub[1] + hub[3]
    assert finish_calls == []
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_in_hub_twin_overrides_far_whole_screen_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recorded in_hub_twin is used even when the whole-screen twin is far."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    label_box = (845, 621, 58, 16)
    in_hub = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「檔案總管」文字，並點擊滑鼠一下。"
    )
    found, finish_calls, deferred_calls, _uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction=_FAR_LANDMARK_TWIN, in_hub=in_hub, in_hub_checked=True
        ),
        hub_bbox=hub,
        boxes=[(label_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert found[0:2] == (874, 629)  # centre of the sole in-hub text box
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert finish_calls == ["finish"]
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_checked_recording_without_in_hub_twin_keeps_uia_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No usable in-hub anchor was recorded: keep the UIA hit, skip the twin."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (816, 559, 114, 111)
    found, finish_calls, deferred_calls, uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction="（YOLO+OCR）將滑鼠移到「檔案總管」文字，並點擊滑鼠一下。",
            in_hub_checked=True,
        ),
        hub_bbox=hub,
        boxes=[((845, 621, 58, 16), YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert found[0:2] == (uia_row.cx, uia_row.cy)
    assert finish_calls == []
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_unique_box_in_hub_offset_still_skips_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A twin offset that stays in the hub keeps the unique-box OCR skip."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (10, 10, 120, 28)
    text_box = (14, 14, 40, 14)  # centre (34, 21); +30px stays inside the hub
    found, finish_calls, deferred_calls, _uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction=(
                "（YOLO+OCR）將滑鼠移到「龜速」文字右方30個像素的位置，並點擊滑鼠一下。"
            )
        ),
        hub_bbox=hub,
        boxes=[(text_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert found[0:2] == (64, 21)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert finish_calls == ["finish"]
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_unique_box_offset_leaving_hub_runs_ocr_instead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offset fits the hub size but the box position pushes it out: run OCR."""
    from src.recorder.uia_replay_repair import YoloOcrMoveFallback

    hub = (10, 10, 120, 28)
    text_box = (100, 14, 50, 14)  # centre (125, 21); +100px leaves the hub
    found, finish_calls, deferred_calls, _uia_row = await _find_point_with_hub_twin(
        monkeypatch,
        YoloOcrMoveFallback(
            instruction=(
                "（YOLO+OCR）將滑鼠移到「龜速」文字右方100個像素的位置，並點擊滑鼠一下。"
            )
        ),
        hub_bbox=hub,
        boxes=[(text_box, YOLO_CLASS_TEXT)],
    )
    assert found is not None
    assert finish_calls == ["finish"]
    assert deferred_calls == ["finish_deferred"]
    assert hub[0] <= found[0] < hub[0] + hub[2]
    assert hub[1] <= found[1] < hub[1] + hub[3]


@pytest.mark.asyncio
async def test_uia_efp_hit_coreinput_soft_miss_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified uia_efp hub + CoreInput EFP soft-miss must keep hub center."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_leaf = _detection_from_bbox(
        (697, 114, 788, 56),
        YOLO_CLASS_TEXT,
        text="控制台 系統 12 天前",
        source="uia",
    )
    # Two TEXT boxes → unique-box impossible; OCR labels miss twin.
    text_a = (760, 127, 42, 14)
    text_b = (760, 146, 25, 12)
    pane_fallback = _detection_from_bbox(
        (675, 49, 832, 810),
        YOLO_CLASS_TEXT,
        text="CoreInput",
        source="uia",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        pending = _ocr_pending_for_boxes(
            [(text_a, YOLO_CLASS_TEXT), (text_b, YOLO_CLASS_TEXT)]
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
            "debug_layers": {
                "yolo": [
                    {"bbox": list(text_a), "class_name": "text"},
                    {"bbox": list(text_b), "class_name": "text"},
                ]
            },
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_verify(pool, *, synth, geom_det, recorded_name, recorded_value, **_k):
        # Return a det whose center will be snapped via leaf probe to pane.
        return pane_fallback, (pane_fallback.cx, pane_fallback.cy), "hit"

    def fake_probe(x: int, y: int):
        return ("CoreInput", "", (675, 49, 832, 810))

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_leaf],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_leaf, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base, **_k: (
            [
                _detection_from_bbox(
                    text_a, YOLO_CLASS_TEXT, text="系統", source="ocr"
                ),
                _detection_from_bbox(
                    text_b, YOLO_CLASS_TEXT, text="天前", source="ocr"
                ),
            ],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(monkeypatch, smt, "_verify_geometry_candidates_with_efp", fake_verify)
    patch_package_global(monkeypatch, smt, "_probe_efp_leaf_at", fake_probe)
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: True,
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「控制台」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「控制台 系統 12 天前」按鈕",
            click_window={
                "hwnd": 5,
                "title": "搜尋",
                "process_name": "SearchHost.exe",
                "rect": [662, 36, 858, 884],
            },
            vision_mode="uia",
            anchor_text="控制台 系統 12 天前",
            control_type="button",
            hub_source="uia_efp",
            recorded_efp_name="CoreInput",
            recorded_efp_value="",
        )
    assert found is not None
    # Must keep efp_path hub center — not CoreInput pane [1091, 454].
    assert found[0:2] == (uia_leaf.cx, uia_leaf.cy)
    assert found[2]["selection_method"] == "efp_path_hit"
    assert found[1] != 454


@pytest.mark.asyncio
async def test_efp_path_hit_unique_twin_applies_twin_relative_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """event_002 shape: list_item hub + unique text twin + 右方79個像素."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    # Hub list item; twin text centered 40px left of hub center so +79 stays inside.
    hub = _detection_from_bbox(
        (2050, 171, 225, 179),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    twin_bbox = (2160, 240, 40, 20)  # center (2180, 250); hub center (2162, 260)
    twin = _detection_from_bbox(
        twin_bbox, YOLO_CLASS_TEXT, text="空自活頁簿", source="ocr"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 3840, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        pending = _ocr_pending_for_boxes([(twin_bbox, YOLO_CLASS_TEXT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
            "debug_layers": {
                "yolo": [{"bbox": list(twin_bbox), "class_name": "text"}]
            },
        }
        frame = np.zeros((1080, 3840, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (hub, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base: ([twin], {**timing_base, "ocr_s": 0.02}),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda pool, *, synth, geom_det, recorded_name, recorded_value, **_k: (
            (pool[0], (pool[0].cx, pool[0].cy), "hit") if pool else (None, None, "miss")
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方79個像素的位置，"
            "並點擊滑鼠一下。"
        ),
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 3840, 1080],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    gx, gy, meta = found
    assert meta["selection_method"] in (
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
    )
    assert meta["image_center"] == {"x": twin.cx, "y": twin.cy}
    assert meta["relative_offset"] == {"dx": 79, "dy": 0}
    assert (gx, gy) == (twin.cx + 79, twin.cy)
    assert smt._leaf_bbox_contains_point(hub.bbox, gx, gy)


@pytest.mark.asyncio
async def test_efp_path_hit_twin_offset_clamped_into_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Twin offset that slightly overshoots the hub is clamped to the last hub pixel."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub = _detection_from_bbox(
        (100, 100, 100, 100),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    twin_bbox = (120, 140, 20, 20)  # center (130, 150)
    twin = _detection_from_bbox(
        twin_bbox, YOLO_CLASS_TEXT, text="空自活頁簿", source="ocr"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        pending = _ocr_pending_for_boxes([(twin_bbox, YOLO_CLASS_TEXT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
            "debug_layers": {
                "yolo": [{"bbox": list(twin_bbox), "class_name": "text"}]
            },
        }
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (hub, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base, vision_path=None: (
            [twin],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda pool, *, synth, geom_det, recorded_name, recorded_value, **_k: (
            (pool[0], (pool[0].cx, pool[0].cy), "hit") if pool else (None, None, "miss")
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方80個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    gx, gy, meta = found
    assert meta["selection_method"] in (
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
    )
    assert smt._leaf_bbox_contains_point(hub.bbox, gx, gy)
    # Twin x 130 + 80 = 210 overshoots by 11px: clamped to the last hub pixel
    # (x + w - 1 = 199), not the neighbouring element's first pixel.
    assert gx == 199
    assert gy == twin.cy


@pytest.mark.asyncio
async def test_efp_path_hit_no_unique_twin_clears_twin_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous in-hub texts + twin fallback offset → hub center, not hub+79."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub = _detection_from_bbox(
        (100, 100, 200, 80),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    text_a = (110, 110, 40, 20)
    text_b = (160, 110, 40, 20)

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        pending = _ocr_pending_for_boxes(
            [(text_a, YOLO_CLASS_TEXT), (text_b, YOLO_CLASS_TEXT)]
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
            "debug_layers": {
                "yolo": [
                    {"bbox": list(text_a), "class_name": "text"},
                    {"bbox": list(text_b), "class_name": "text"},
                ]
            },
        }
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (hub, "efp_path_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda pendings, *, timing_base: (
            [
                _detection_from_bbox(
                    text_a, YOLO_CLASS_TEXT, text="系統", source="ocr"
                ),
                _detection_from_bbox(
                    text_b, YOLO_CLASS_TEXT, text="天前", source="ocr"
                ),
            ],
            {**timing_base, "ocr_s": 0.02},
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方79個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (hub.cx, hub.cy)
    assert found[2]["selection_method"] == "efp_path_hit"
    assert found[2]["relative_offset"] == {"dx": 0, "dy": 0}


@pytest.mark.asyncio
async def test_anchor_efp_pick_unique_twin_applies_twin_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """anchor_efp_pick hub + unique in-hub twin → twin center + twin offset."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    hub = _detection_from_bbox(
        (100, 100, 200, 100),
        YOLO_CLASS_TEXT,
        text="空白活頁簿",
        source="uia",
    )
    twin = _detection_from_bbox(
        (140, 130, 40, 20),
        YOLO_CLASS_TEXT,
        text="空自活頁簿",
        source="ocr",
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.02,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.08,
        }
        frame = np.zeros((400, 400, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [hub, twin], timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "miss"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda pool, *, synth, geom_det, recorded_name, recorded_value, **_k: (
            hub,
            (hub.cx, hub.cy),
            "hit",
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y, **_k: ("空白活頁簿", "", tuple(hub.bbox)),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: True,
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空自活頁簿」文字右方20個像素的位置，"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「空白活頁簿」清單項目",
            click_window={
                "hwnd": 5,
                "title": "Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 400, 400],
            },
            vision_mode="uia",
            anchor_text="空白活頁簿",
            control_type="list_item",
            hub_source="uia_efp",
            recorded_efp_name="空白活頁簿",
            recorded_efp_value="",
        )
    assert found is not None
    gx, gy, meta = found
    assert meta["selection_method"] in (
        "uia_yolo_subtarget",
        "uia_yolo_subtarget_efp_ocr",
    )
    assert meta["image_center"] == {"x": twin.cx, "y": twin.cy}
    assert meta["relative_offset"] == {"dx": 20, "dy": 0}
    assert (gx, gy) == (twin.cx + 20, twin.cy)
    assert smt._leaf_bbox_contains_point(hub.bbox, gx, gy)


@pytest.mark.asyncio
async def test_uia_efp_soft_miss_empty_pool_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """uia_efp hub + poisoned CoreInput EFP + empty in-hub YOLO → keep hub."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_leaf = _detection_from_bbox(
        (100, 100, 200, 40),
        YOLO_CLASS_TEXT,
        text="控制台 系統 12 天前",
        source="uia",
    )
    finish_calls: list[int] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append(1)
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [],
            "debug_layers": {},
        }
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_leaf],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_leaf, "landmark_efp_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「控制台」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「控制台 系統 12 天前」按鈕",
            click_window={
                "hwnd": 5,
                "title": "搜尋",
                "process_name": "SearchHost.exe",
                "rect": [0, 0, 600, 400],
            },
            vision_mode="uia",
            anchor_text="控制台 系統 12 天前",
            control_type="button",
            hub_source="uia_efp",
            recorded_efp_name="CoreInput",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (uia_leaf.cx, uia_leaf.cy)
    assert found[2]["selection_method"] == "landmark_efp_hit"
    # Initial deferred YOLO + EMPTY_IN_HUB_YOLO_MAX_EXTRA recaptures.
    assert len(finish_calls) == 1 + smt.EMPTY_IN_HUB_YOLO_MAX_EXTRA


@pytest.mark.asyncio
async def test_landmark_efp_hit_soft_miss_empty_pool_keeps_uia_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """landmark_efp_hit + empty YOLO twin soft-miss must keep UIA without crash."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_hub = _detection_from_bbox(
        (2885, 649, 72, 22),
        YOLO_CLASS_TEXT,
        text="N16",
        source="uia",
    )
    finish_calls: list[int] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append(1)
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [],
            "debug_layers": {},
        }
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_hub],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_hub, "landmark_efp_hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「16」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「N16」資料項目",
            click_window={
                "hwnd": 5,
                "title": "活頁簿1 - Excel",
                "process_name": "EXCEL.EXE",
                "rect": [0, 0, 1920, 1080],
            },
            vision_mode="uia",
            anchor_text="N16",
            control_type="data_item",
            hub_source="uia_efp",
            recorded_efp_name="N16",
            recorded_efp_value="",
        )
    assert found is not None
    assert found[0:2] == (uia_hub.cx, uia_hub.cy)
    assert found[2]["selection_method"] == "landmark_efp_hit"
    assert len(finish_calls) == 1 + smt.EMPTY_IN_HUB_YOLO_MAX_EXTRA


@pytest.mark.asyncio
async def test_empty_in_hub_yolo_retry_then_unique_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """First in-hub pool empty; retry paints a unique twin text → subtarget hit."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_leaf = _detection_from_bbox(
        (100, 100, 200, 40),
        YOLO_CLASS_TEXT,
        text="控制台 系統 12 天前",
        source="uia",
    )
    twin_box = (110, 108, 40, 16)
    finish_n = {"n": 0}

    def fake_grab(*_a, **_k):
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_n["n"] += 1
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        if finish_n["n"] == 1:
            timing = {
                "capture_s": 0.01,
                "yolo_s": 0.05,
                "line_s": 0.0,
                "uia_input_s": 0.0,
                "uia_scrollbar_s": 0.0,
                "uia_text_s": 0.0,
                "ocr_s": 0.0,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.05,
                "_ocr_pending": [],
                "debug_layers": {},
            }
            return [1], ["shot.png"], [(1, frame)], [], timing
        pending = _ocr_pending_for_boxes([(twin_box, YOLO_CLASS_TEXT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "EMPTY_IN_HUB_YOLO_SLEEP_S", 0)
    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_leaf],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_leaf, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_finish_deferred_ocr_pendings",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("unique in-hub text must skip OCR")
        ),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「控制台」文字，並點擊滑鼠一下。",
        hub_source="uia_efp",
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「控制台 系統 12 天前」按鈕",
            click_window={
                "hwnd": 5,
                "title": "搜尋",
                "process_name": "SearchHost.exe",
                "rect": [0, 0, 600, 400],
            },
            vision_mode="uia",
            anchor_text="控制台 系統 12 天前",
            control_type="button",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (130, 116)  # center of twin_box
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert finish_n["n"] == 2  # empty first, then retry paints boxes


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_unique_element_skips_ocr_despite_text_nearby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nearby …文字 inflates OCR plan to both classes; one in-box 圖示 still skips OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes([((14, 14, 12, 12), YOLO_CLASS_ELEMENT)])
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique in-box 圖示 must skip OCR despite text nearby")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_row],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_row, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「資料夾」圖示，並點擊滑鼠一下。",
        nearby_objects=("「龜速的網域」文字",),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「龜速的網域|1」文字",
            click_window={
                "hwnd": 5,
                "title": "資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="龜速的網域|1",
            control_type="text",
        )
    assert found is not None
    assert found[0:2] == (20, 20)  # center of (14,14,12,12)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_unique_text_skips_ocr_despite_icon_nearby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nearby …圖示 inflates OCR plan to both classes; one in-box 文字 still skips OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_btn = _detection_from_bbox(
        (10, 10, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    text_box = (40, 14, 28, 13)
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        # Sibling icon inside the same UIA button must not force OCR.
        pending = _ocr_pending_for_boxes(
            [
                (text_box, YOLO_CLASS_TEXT),
                ((14, 14, 12, 12), YOLO_CLASS_ELEMENT),
            ]
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique in-box 文字 must skip OCR despite icon nearby")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_btn],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_btn, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「取消」文字，並點擊滑鼠一下。",
        nearby_objects=("在「翻譯」圖示的左邊", "在「實心正方形」圖示的右邊"),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「取消」按鈕",
            click_window={
                "hwnd": 5,
                "title": "編輯電腦資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="取消",
            control_type="button",
        )
    assert found is not None
    assert found[0:2] == (54, 20)  # center of (40,14,28,13)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_with_fallback_multiple_texts_finishes_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two in-box text boxes → finish OCR to match 「取消」文字."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_btn = _detection_from_bbox(
        (10, 10, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    cancel_text = _detection_from_bbox(
        (40, 14, 28, 13), YOLO_CLASS_TEXT, text="取消", source="yolo"
    )
    other_text = _detection_from_bbox(
        (80, 14, 28, 13), YOLO_CLASS_TEXT, text="確定", source="yolo"
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        pending = _ocr_pending_for_boxes(
            [
                ((40, 14, 28, 13), YOLO_CLASS_TEXT),
                ((80, 14, 28, 13), YOLO_CLASS_TEXT),
            ]
        )
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [pending],
        }
        frame = np.zeros((80, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(pendings, *, timing_base, vision_path=None):
        deferred_calls.append("finish_deferred")
        timing = dict(timing_base)
        timing["ocr_s"] = 0.02
        if vision_path is not None:
            timing["vision_path"] = vision_path
        return [cancel_text, other_text], timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_btn],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_btn, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「取消」文字，並點擊滑鼠一下。",
        nearby_objects=("在「翻譯」圖示的左邊",),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「取消」按鈕",
            click_window={
                "hwnd": 5,
                "title": "編輯電腦資產",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
            },
            vision_mode="uia",
            anchor_text="取消",
            control_type="button",
        )
    assert found is not None
    assert found[0:2] == (cancel_text.cx, cancel_text.cy)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == ["finish_deferred"]


def test_pending_yolo_boxes_inside_uia_applies_offset() -> None:
    from cua_mcp.select_mouse_target import _pending_yolo_boxes_inside_uia

    uia = _detection_from_bbox(
        (100, 50, 80, 30), YOLO_CLASS_TEXT, text="row", source="uia"
    )
    # Image-local (10,10); with offset (100,50) → screen (110,60) inside UIA.
    pending = _ocr_pending_for_boxes(
        [((10, 10, 12, 12), YOLO_CLASS_ELEMENT)],
        coord_offset=(100, 50),
    )
    matched = _pending_yolo_boxes_inside_uia(uia, [pending], YOLO_CLASS_ELEMENT)
    assert len(matched) == 1
    assert matched[0].bbox == (110, 60, 12, 12)


def test_pending_yolo_detections_hydrates_unlabeled_geometry() -> None:
    """Deferred ocr_boxes become unlabeled YOLO dets; OCR is not finished."""
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_ELEMENT,
        YOLO_CLASS_TEXT,
        _pending_yolo_detections,
    )

    pending = _ocr_pending_for_boxes(
        [
            ((10, 10, 20, 12), YOLO_CLASS_TEXT),
            ((40, 50, 14, 14), YOLO_CLASS_ELEMENT),
            ((1, 1, 8, 8), YOLO_CLASS_INPUT),  # filtered out
        ],
        coord_offset=(100, 200),
    )
    dets = _pending_yolo_detections(
        [pending],
        class_ids=frozenset({YOLO_CLASS_TEXT, YOLO_CLASS_ELEMENT}),
    )
    assert len(dets) == 2
    assert dets[0].bbox == (110, 210, 20, 12)
    assert dets[0].source == "yolo"
    assert dets[0].text in (None, "")
    assert dets[0].class_id == YOLO_CLASS_TEXT
    assert dets[1].bbox == (140, 250, 14, 14)
    assert dets[1].class_id == YOLO_CLASS_ELEMENT
    # Pending left unfinished for soft-miss / subtarget OCR.
    assert len(pending.ocr_boxes) == 3


def test_constellation_yolo_dets_from_deferred_timing_near_synth() -> None:
    """Input-only yolo_raw timing still yields TEXT geometry from _ocr_pending."""
    from cua_mcp.select_mouse_target import (
        YOLO_CLASS_TEXT,
        _constellation_yolo_dets_from_deferred_timing,
        _findall_pool_near_synth,
    )

    # Image-local near synth (75,277) after offset (0,0).
    pending = _ocr_pending_for_boxes(
        [((65, 270, 20, 14), YOLO_CLASS_TEXT)],
        coord_offset=(0, 0),
    )
    timing = {
        "yolo_s": 0.5,
        # Returned finish candidates would be inputs only under defer_ocr.
        "_ocr_pending": [pending],
        "ocr_pending": [pending],
    }
    yolo_dets = _constellation_yolo_dets_from_deferred_timing(timing)
    assert len(yolo_dets) == 1
    assert yolo_dets[0].source == "yolo"
    assert yolo_dets[0].cx == 75
    assert yolo_dets[0].cy == 277

    toolbar = _detection_from_bbox(
        (206, 84, 40, 40), YOLO_CLASS_TEXT, text="貼上", source="uia"
    )
    pool = _findall_pool_near_synth(
        [toolbar, *yolo_dets],
        synth=(75, 277),
        k=20,
    )
    assert pool
    assert pool[0] is yolo_dets[0]
    assert pending.ocr_boxes  # OCR not finished


def test_uia_yolo_subtarget_preferred_class_from_hub_wrapper() -> None:
    from cua_mcp.select_mouse_target import _uia_yolo_subtarget_preferred_class

    assert _uia_yolo_subtarget_preferred_class("「取消」文字") == YOLO_CLASS_TEXT
    assert _uia_yolo_subtarget_preferred_class("「展開節點」圖示") == YOLO_CLASS_ELEMENT
    assert _uia_yolo_subtarget_preferred_class("輸入欄") is None


def test_unique_yolo_box_inside_uia_falls_back_to_debug_layers() -> None:
    """When deferred pending is empty, unique text still comes from debug_layers."""
    from cua_mcp.select_mouse_target import _unique_yolo_box_inside_uia

    uia = _detection_from_bbox(
        (1672, 174, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    vision_timing = {
        "debug_layers": {
            "yolo": [
                {"bbox": [1699, 179, 26, 14], "class_name": "text"},
                {"bbox": [1674, 177, 21, 21], "class_name": "element"},
            ]
        }
    }
    unique = _unique_yolo_box_inside_uia(uia, [], vision_timing, YOLO_CLASS_TEXT)
    assert unique is not None
    assert unique.bbox == (1699, 179, 26, 14)
    assert (unique.cx, unique.cy) == (1712, 186)


@pytest.mark.asyncio
async def test_uia_yolo_subtarget_unique_text_from_debug_layers_without_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel-button case: pending lost, but one debug-layer text still skips OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    uia_btn = _detection_from_bbox(
        (1672, 174, 130, 30), YOLO_CLASS_TEXT, text="取消", source="uia"
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        assert _k.get("defer_ocr") is True
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "uia_first_pending": True,
            # Intentionally no _ocr_pending — matches the live miss path.
            "debug_layers": {
                "yolo": [
                    {"bbox": [1699, 179, 26, 14], "class_name": "text"},
                    {"bbox": [1674, 177, 21, 21], "class_name": "element"},
                ]
            },
        }
        frame = np.zeros((920, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    def fake_finish_deferred(*_a, **_k):
        deferred_calls.append("finish_deferred")
        raise AssertionError("unique debug-layer text must skip OCR")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_btn],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_btn, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_finish_deferred_ocr_pendings", fake_finish_deferred)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）將滑鼠移到「取消」文字，並點擊滑鼠一下。",
        nearby_objects=("在「翻譯」圖示的左邊",),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「取消」按鈕",
            click_window={
                "hwnd": 5,
                "title": "編輯電腦資產",
                "process_name": "app.exe",
                "rect": [92, 67, 1734, 746],
            },
            vision_mode="uia",
            anchor_text="取消",
            control_type="button",
        )
    assert found is not None
    assert found[0:2] == (1712, 186)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert deferred_calls == []


@pytest.mark.asyncio
async def test_uia_hit_without_fallback_still_skips_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure UIA hit with no yolo_ocr_fallback must not finish YOLO."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    uia_row = _detection_from_bbox(
        (20, 20, 40, 20), YOLO_CLASS_TEXT, text="記事本", source="uia"
    )
    finish_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        finish_calls.append("finish")
        raise AssertionError("UIA hit without fallback must skip YOLO")

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [uia_row],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (uia_row, "hit"),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    found = await smt.find_mouse_point(
        "（UIA）將滑鼠移到「記事本」文字",
        click_window={
            "hwnd": 5,
            "title": "記事本",
            "process_name": "notepad.exe",
            "rect": [0, 0, 200, 200],
        },
        vision_mode="uia",
        anchor_text="記事本",
        control_type="text",
    )
    assert found is not None
    assert found[0:2] == (uia_row.cx, uia_row.cy)
    assert found[2]["selection_method"] == "uia_first_unique"
    assert finish_calls == []


@pytest.mark.asyncio
async def test_uia_empty_constellation_desktop_uses_ocr_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty UIA + constellation must not raise click_window miss before YOLO."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    ocr = _detection_from_bbox(
        (80, 80, 40, 20), YOLO_CLASS_TEXT, text="WinMaster7 Console", source="ocr"
    )
    snapshots: list[int] = []
    finish_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_uia(_captured, _window):
        snapshots.append(1)
        return []

    def fake_finish(*_a, **_k):
        finish_calls.append("yolo")
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((200, 200, 3), dtype=np.uint8))],
            [ocr],
            {
                "capture_s": 0.01,
                "yolo_s": 0.1,
                "line_s": 0.0,
                "uia_input_s": 0.0,
                "uia_scrollbar_s": 0.0,
                "uia_text_s": 0.0,
                "ocr_s": 0.2,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.31,
            },
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_uia_only_detections_for_click_window", fake_uia)
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "landmark_efp_miss"),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: {"status": "skipped_desktop", "hwnd": 1},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )

    landmark_geometry = {
        "version": 1,
        "scale": 100.0,
        "landmarks": [{"label": "AnyDesk", "side": "right", "xy": [10.0, 10.0]}],
        "landmark_to_landmark": [],
        "landmark_to_target": [{"from": "AnyDesk", "dx": 0.5, "dy": 0.0}],
        "target_label": "WinMaster7 Console",
    }
    fallback = YoloOcrMoveFallback(
        instruction="（YOLO+OCR）「WinMaster7 Console」文字",
        landmark_geometry=landmark_geometry,
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）「WinMaster7 Console」清單項目",
            click_window={
                "hwnd": 1,
                "title": "Program Manager",
                "process_name": "explorer.exe",
                "class_name": "Progman",
                "rect": [0, 0, 1918, 920],
            },
            vision_mode="uia",
            anchor_text="WinMaster7 Console",
            control_type="list_item",
            landmark_geometry=landmark_geometry,
            recorded_efp_name="WinMaster7 Console",
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    # Phase 4: no budgeted FindAll snapshot for uia_efp identity.
    assert snapshots == []
    assert "yolo" in finish_calls
    assert found is not None
    assert found[2]["target_text"] == "WinMaster7 Console"
    assert found[2]["timing"]["vision_path"] == "yolo_ocr"


@pytest.mark.asyncio
async def test_uia_empty_non_desktop_missing_window_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from cua_mcp.select_mouse_target import CLICK_WINDOW_MISS_MESSAGE

    def fake_grab(*_a, **_k):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        raise ValueError(CLICK_WINDOW_MISS_MESSAGE)

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [])
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: {"status": "skipped_no_match"},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: None,
    )

    with pytest.raises(ValueError, match="Recorded click_window is not on screen"):
        await smt.find_mouse_point(
            "（UIA）「文件」文字",
            click_window={
                "hwnd": 7,
                "title": "Missing App",
                "process_name": "app.exe",
                "class_name": "Chrome_WidgetWin_1",
                "rect": [0, 0, 800, 600],
            },
            vision_mode="uia",
            anchor_text="文件",
            control_type="text",
            landmark_geometry={
                "version": 1,
                "scale": 10.0,
                "landmarks": [],
                "landmark_to_landmark": [],
                "landmark_to_target": [],
            },
            recorded_efp_name="文件",
            recorded_efp_value="",
        )


@pytest.mark.asyncio
async def test_uia_empty_without_ocr_fallback_falls_through_to_yolo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    ocr = _detection_from_bbox(
        (40, 40, 30, 16), YOLO_CLASS_TEXT, text="Chrome", source="ocr"
    )

    def fake_grab(*_a, **_k):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        return (
            [1],
            ["shot.png"],
            [(1, np.zeros((100, 100, 3), dtype=np.uint8))],
            [ocr],
            {
                "capture_s": 0.01,
                "yolo_s": 0.1,
                "line_s": 0.0,
                "uia_input_s": 0.0,
                "uia_scrollbar_s": 0.0,
                "uia_text_s": 0.0,
                "ocr_s": 0.2,
                "icon_ocr_retry_s": 0.0,
                "total_s": 0.31,
            },
        )

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(monkeypatch, smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [])
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: {"status": "already_on_screen", "hwnd": 5},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.resolve_live_ocr_roi_local",
        lambda *_a, **_k: (0, 0, 100, 100),
    )

    found = await smt.find_mouse_point(
        "（UIA）「Chrome」清單項目",
        click_window={
            "hwnd": 5,
            "title": "Program Manager",
            "process_name": "explorer.exe",
            "class_name": "Progman",
            "rect": [0, 0, 100, 100],
        },
        vision_mode="uia",
        anchor_text="Chrome|1",
        control_type="list_item",
    )
    assert found is not None
    assert found[2]["target_text"] == "Chrome"
    assert found[2]["timing"]["vision_path"] == "yolo_ocr"


@pytest.mark.asyncio
async def test_ui_change_retry_preserves_ocr_fallback_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
        _yolo_ocr_fallback_slots,
    )

    seen: list[object] = []
    calls = {"attempt": 0}
    fb1 = YoloOcrMoveFallback(instruction="（YOLO+OCR）「一」文字")
    fb2 = YoloOcrMoveFallback(instruction="（YOLO+OCR）「二」文字")

    async def fake_attempt(*_a, **kwargs):
        calls["attempt"] += 1
        seen.append(kwargs.get("ocr_fallback"))
        if calls["attempt"] == 1:
            return None, _ui_change_fingerprint(0)
        return (11, 22, {"timing": {"select_phase": "select"}}), None

    patch_package_global(monkeypatch, smt, "_find_mouse_point_attempt", fake_attempt)
    patch_package_global(
        monkeypatch,
        smt,
        "_fresh_fingerprint_for_compare",
        lambda _cw: _ui_change_fingerprint(255),
    )
    patch_package_global(monkeypatch, smt, "_ui_change_mad", lambda _a, _b: 0.2)
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_on_screen",
        lambda _cw: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.window_snapshot.ensure_recorded_click_window_maximized",
        lambda _cw: None,
    )

    with bind_yolo_ocr_fallbacks([fb1, fb2]):
        found = await smt.find_mouse_point("將滑鼠移到「目標」文字")
        remaining = _yolo_ocr_fallback_slots.get()

    assert found is not None
    assert calls["attempt"] == 2
    assert seen == [fb1, fb1]
    assert remaining == [fb2]


@pytest.mark.asyncio
async def test_uia_hub_offset_onto_nested_icon_clicks_icon_center_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EFP textbox hub + offset that lands on the twin's nested icon.

    Recording names the UIA textbox with ``左方18個像素`` (click point on the
    nested OCR icon) while the YOLO twin names the icon. Replay must click the
    icon center, not icon center plus the hub-relative offset a second time.
    """
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    efp_name = "帳號|Textbox|txt_ID"
    hub = _detection_from_bbox(
        (903, 400, 150, 13),
        YOLO_CLASS_INPUT,
        text=efp_name,
        source="uia",
    )
    icon = _detection_from_bbox(
        (949, 398, 22, 22),
        YOLO_CLASS_ELEMENT,
        icons=[{"chinese_id": "空心圓圈、單選鈕"}],
        source="ocr",
    )
    assert (hub.cx - 18, hub.cy) == (960, 406)

    def fake_grab(*_a, **_k):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.0,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.05,
            "_ocr_pending": [],
            "debug_layers": {"yolo": []},
        }
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [], timing

    patch_package_global(monkeypatch, smt, "_grab_selected_monitors", fake_grab)
    patch_package_global(
        monkeypatch,
        smt, "_uia_only_detections_for_click_window", lambda *_a, **_k: [hub]
    )
    patch_package_global(
        monkeypatch,
        smt, "_try_uia_first_unique_select", lambda *_a, **_k: (hub, "hit")
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt, "_yolo_boxes_inside_uia_for_classes", lambda *_a, **_k: [icon]
    )
    # Live EFP at the icon center reports the textbox (it sits under the icon).
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda *_a, **_k: (efp_name, "", (903, 400, 150, 13)),
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「空心圓圈、單選鈕」圖示（在輸入欄的裡面），"
            "並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「帳號|Textbox|txt_ID」文字所在的輸入欄"
            "左方18個像素的位置，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "登入系統",
                "process_name": "WM7Ldr.exe",
                "rect": [827, 359, 264, 153],
            },
            vision_mode="uia",
            anchor_text=efp_name,
            control_type="input",
            recorded_efp_name=efp_name,
            recorded_efp_value="",
            hub_source="uia_efp",
        )
    assert found is not None
    assert found[0:2] == (icon.cx, icon.cy)


def test_offset_synth_lands_on_glyph_only_for_element_boxes() -> None:
    from cua_mcp import select_mouse_target as smt

    icon = _detection_from_bbox((949, 398, 22, 22), YOLO_CLASS_ELEMENT, source="ocr")
    text = _detection_from_bbox((949, 398, 22, 22), YOLO_CLASS_TEXT, source="ocr")
    assert smt._offset_synth_lands_on_glyph(icon, (960, 406))
    assert not smt._offset_synth_lands_on_glyph(icon, (940, 406))
    assert not smt._offset_synth_lands_on_glyph(icon, (971, 406))
    assert not smt._offset_synth_lands_on_glyph(text, (960, 406))
    assert not smt._offset_synth_lands_on_glyph(None, (960, 406))


@pytest.mark.asyncio
async def test_yolo_fallthrough_parents_miss_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR unique pick with matching Name/Value but wrong parents → no click."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    ocr = _detection_from_bbox(
        (970, 207, 118, 10),
        YOLO_CLASS_TEXT,
        text="LANNIE-W7X86\\Lannie",
        source="ocr",
    )
    recorded_parents = [
        {"control_type": "tree_item", "name": "Level2 row 17"},
        {"automation_id": "grid_Info"},
    ]

    def fake_finish(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.02,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.08,
        }
        frame = np.zeros((880, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [ocr], timing

    patch_package_global(
        monkeypatch,
        smt,
        "_grab_selected_monitors",
        lambda *_a, **_k: (
            [1],
            ["shot.png"],
            [(1, np.zeros((880, 1918, 3), dtype=np.uint8))],
            0.01,
        ),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "efp_path_miss"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    # Soft Name/Value so select_unique runs; parents still veto at final gate.
    patch_package_global(monkeypatch, smt, "_efp_gate_required_for_hub", lambda **_k: False)
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y, **_k: (
            "Value",
            "LANNIE-W7X86\\Lannie",
            (970, 207, 118, 10),
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: False,
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(
        monkeypatch,
        smt,
        "similarity_match_required",
        lambda: True,
    )

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「LANNIE-W7X86\\Lannie」文字，並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「Value|LANNIE-W7X86\\Lannie」資料項目，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "神網7",
                "process_name": "WM7Ldr.exe",
                "rect": [-8, -8, 1934, 888],
            },
            vision_mode="uia",
            anchor_text="Value|LANNIE-W7X86\\Lannie",
            control_type="data_item",
            hub_source="uia_efp",
            recorded_efp_name="Value",
            recorded_efp_value="LANNIE-W7X86\\Lannie",
            recorded_efp_parents=recorded_parents,
        )
    assert found is None


@pytest.mark.asyncio
async def test_yolo_fallthrough_parents_agree_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR unique pick with matching Name/Value + parents → click."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )

    ocr = _detection_from_bbox(
        (580, 580, 118, 10),
        YOLO_CLASS_TEXT,
        text="LANNIE-W7X86\\Lannie",
        source="ocr",
    )
    recorded_parents = [
        {"control_type": "tree_item", "name": "Level2 row 17"},
    ]

    def fake_finish(*_a, **_k):
        timing = {
            "capture_s": 0.01,
            "yolo_s": 0.05,
            "line_s": 0.0,
            "uia_input_s": 0.0,
            "uia_scrollbar_s": 0.0,
            "uia_text_s": 0.0,
            "ocr_s": 0.02,
            "icon_ocr_retry_s": 0.0,
            "total_s": 0.08,
        }
        frame = np.zeros((880, 1918, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], [ocr], timing

    patch_package_global(
        monkeypatch,
        smt,
        "_grab_selected_monitors",
        lambda *_a, **_k: (
            [1],
            ["shot.png"],
            [(1, np.zeros((880, 1918, 3), dtype=np.uint8))],
            0.01,
        ),
    )
    patch_package_global(monkeypatch, smt, "_finish_captured_mouse_candidates", fake_finish)
    patch_package_global(monkeypatch, smt, "_capture_and_detect_mouse_candidates", fake_finish)
    patch_package_global(
        monkeypatch,
        smt,
        "_try_uia_first_unique_select",
        lambda *_a, **_k: (None, "efp_path_miss"),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_uia_only_detections_for_click_window",
        lambda *_a, **_k: [],
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_verify_geometry_candidates_with_efp",
        lambda *_a, **_k: (None, None, "miss"),
    )
    patch_package_global(monkeypatch, smt, "_efp_gate_required_for_hub", lambda **_k: False)
    patch_package_global(
        monkeypatch,
        smt,
        "_probe_efp_leaf_at",
        lambda x, y, **_k: (
            "Value",
            "LANNIE-W7X86\\Lannie",
            tuple(ocr.bbox),
        ),
    )
    patch_package_global(
        monkeypatch,
        smt,
        "_parents_agree_at_point",
        lambda *_a, **_k: True,
    )
    patch_package_global(monkeypatch, smt, "_run_manager", _quiet_run_manager)
    patch_package_global(monkeypatch, smt, "similarity_match_required", lambda: True)

    fallback = YoloOcrMoveFallback(
        instruction=(
            "（YOLO+OCR）將滑鼠移到「LANNIE-W7X86\\Lannie」文字，並點擊滑鼠一下。"
        ),
    )
    with bind_yolo_ocr_fallbacks([fallback]):
        found = await smt.find_mouse_point(
            "（UIA）將滑鼠移到「Value|LANNIE-W7X86\\Lannie」資料項目，並點擊滑鼠一下。",
            click_window={
                "hwnd": 5,
                "title": "神網7",
                "process_name": "WM7Ldr.exe",
                "rect": [-8, -8, 1934, 888],
            },
            vision_mode="uia",
            anchor_text="Value|LANNIE-W7X86\\Lannie",
            control_type="data_item",
            hub_source="uia_efp",
            recorded_efp_name="Value",
            recorded_efp_value="LANNIE-W7X86\\Lannie",
            recorded_efp_parents=recorded_parents,
        )
    assert found is not None
    assert found[0:2] == (ocr.cx, ocr.cy)


def test_efp_identity_and_parents_agree_at_helpers() -> None:
    from cua_mcp import select_mouse_target as smt

    assert smt._recorded_efp_sidecar_present("Value", "x", None) is True
    assert smt._recorded_efp_sidecar_present(
        "", "", [{"control_type": "tree_item", "name": "Level2 row 17"}]
    ) is True
    assert smt._recorded_efp_sidecar_present("", "", None) is False
    assert smt._recorded_efp_sidecar_present("", "", []) is False

    assert (
        smt._efp_identity_and_parents_agree_at(
            1,
            2,
            recorded_efp_name=None,
            recorded_efp_value=None,
            recorded_efp_parents=None,
            require_name_value=True,
        )
        is True
    )


def test_efp_name_value_matches_accepts_url_value_with_new_session_params() -> None:
    """Constellation verify must not reject a hyperlink whose href only changed session tokens."""
    from cua_mcp.select_mouse_target import _efp_name_value_matches

    recorded = (
        "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&sxsrf=OLD:1"
        "&ei=OLD&start=90&ved=OLD"
    )
    live = (
        "https://www.google.com/search?q=%E5%A4%A9%E6%B0%A3&sxsrf=NEW:2"
        "&ei=NEW&start=90&ved=NEW"
    )
    assert _efp_name_value_matches("第 10 頁", live, "第 10 頁", recorded) is True
    # Same name, different results page → still rejected.
    wrong_page = live.replace("start=90", "start=70")
    assert _efp_name_value_matches("第 10 頁", wrong_page, "第 10 頁", recorded) is False
    # Non-URL Value keeps strict equality.
    assert _efp_name_value_matches("Cell", "Red-Hat11", "Cell", "Red-Hat10") is False


def test_detect_mouse_targets_keeps_side_by_side_overlapping_elements_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Side-by-side icons overlapping by 1–2px stay separate instead of union-merging before OCR."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt

    bgr = np.zeros((100, 120, 3), dtype=np.uint8)
    # Checkbox (15x15 at x=10..25) and adjacent folder (20x20 at x=23..43) overlap by 2px.
    xyxy = np.array(
        [
            [10, 20, 25, 35],
            [23, 18, 43, 38],
        ],
        dtype=np.int32,
    )
    scores = np.array([0.9, 0.9], dtype=np.float32)
    cls_ids = np.array([YOLO_CLASS_ELEMENT, YOLO_CLASS_ELEMENT], dtype=np.int64)

    seen_ocr_boxes: list[tuple[int, int, int, int]] = []

    def fake_recognize(_bgr, boxes, _modes, **_kwargs):
        seen_ocr_boxes.extend(boxes)
        return ["" for _ in boxes], 0, len(boxes)

    patch_package_global(monkeypatch, smt, "run_yolo_onnx_end2end", lambda *_a, **_k: (xyxy, scores, cls_ids))
    patch_package_global(monkeypatch, smt, "_recognize_ocr_boxes", fake_recognize)
    patch_package_global(monkeypatch, smt, "_retry_empty_unknown_icon_ocr", lambda *_a, **_k: 0)

    smt._detect_mouse_targets_from_bgr(bgr, refine_with_uia=False)

    assert set(seen_ocr_boxes) == {(10, 20, 15, 15), (23, 18, 20, 20)}
    assert len(seen_ocr_boxes) == 2
