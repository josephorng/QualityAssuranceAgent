"""select_mouse_target tests: scrollbar creation, similarity prefilters, and landmark targets."""

from __future__ import annotations


import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
    _prefilter_anchors_by_nearby,
)
from cua_mcp.select_ui_element import (
    _assign_exclusive_neighbors_to_anchors,
    _two_nearest_indices,
)
from cua_mcp.yolo_onnx import (
    PICKER_CLASS_UNKNOWN,
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global
from select_mouse_target_support import (
    _asset_grid_checkbox_anchors,
)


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
