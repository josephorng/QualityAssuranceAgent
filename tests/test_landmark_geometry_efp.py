"""EFP Name/Value verify after landmark_geometry candidate picks."""

from __future__ import annotations

from cua_mcp.select_ui_element import UiDetection
from cua_mcp.select_mouse_target import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
    _CONTAINER_EMPTY_EFP_STEP_X,
    _CONTAINER_EMPTY_EFP_STEP_Y,
    _DATA_ITEM_EFP_STEP_X,
    _DATA_ITEM_EFP_STEP_Y,
    _chebyshev_ring_offsets,
    _choose_uia_yolo_subtarget_in_hub,
    _commit_geometry_efp_hit,
    _distance_synth_to_det_bbox,
    _efp_gate_required_for_hub,
    _efp_name_value_matches,
    _filter_yolo_for_near_synth_pool,
    _findall_pool_near_synth,
    _intersect_bbox_xywh,
    _keep_uia_first_on_subtarget_efp_soft_miss,
    _label_similarity,
    _leaf_bbox_contains_point,
    _mouse_select_fields_from_ocr_fallback_instruction,
    _order_geometry_efp_candidates,
    _pad_bbox_xywh,
    _phrase_match_pool,
    _prefer_pool_over_efp_leaf,
    _preferred_yolo_class_for_near_synth,
    _recorded_efp_present,
    _scan_container_empty_point,
    _scan_efp_neighbors_for_name,
    _should_run_constellation_efp,
    _subtarget_hub_for_efp_gate,
    _subtarget_must_ocr_before_efp_fallback,
    _subtarget_should_force_ocr_finish,
    _subtarget_yolo_boxes_in_hub,
    _try_uia_first_unique_select,
    _verify_geometry_candidates_with_efp,
)
from package_patch import patch_package_global


def _det(
    cx: int,
    cy: int,
    *,
    text: str = "",
    class_name: str = "input",
    class_id: int | None = None,
    source: str = "uia",
) -> UiDetection:
    if class_id is None:
        class_id = YOLO_CLASS_INPUT if class_name == "input" else YOLO_CLASS_TEXT
    return UiDetection(
        bbox=(cx - 5, cy - 5, 10, 10),
        cx=cx,
        cy=cy,
        class_id=class_id,
        class_name=class_name,
        text=text,
        source=source,
    )


def _simple_landmark_geometry(
    *,
    landmark_label: str = "LM",
    landmark_xy: tuple[float, float] = (100.0, 100.0),
    target_xy: tuple[float, float] = (150.0, 100.0),
    scale: float = 100.0,
) -> dict:
    """One-landmark constellation whose synth lands at ``target_xy``."""
    dx = (target_xy[0] - landmark_xy[0]) / scale
    dy = (target_xy[1] - landmark_xy[1]) / scale
    return {
        "version": 1,
        "scale": scale,
        "landmarks": [
            {"label": landmark_label, "side": None, "xy": list(landmark_xy)},
        ],
        "landmark_to_landmark": [],
        "landmark_to_target": [
            {"from": landmark_label, "dx": dx, "dy": dy},
        ],
        "target_label": "下載",
    }


def test_recorded_efp_present() -> None:
    assert _recorded_efp_present("下載", "") is True
    assert _recorded_efp_present("", "v") is True
    assert _recorded_efp_present("  ", "") is False
    assert _recorded_efp_present(None, None) is False


def test_efp_gate_required_for_hub_soft_on_input_scrollbar() -> None:
    assert not _efp_gate_required_for_hub(
        anchor="輸入欄",
        control_type_token="input",
        recorded_efp_name="密碼|Textbox|txt_Password",
        recorded_efp_value="",
    )
    assert not _efp_gate_required_for_hub(
        anchor="「密碼|Textbox|txt_Password」文字所在的輸入欄",
        control_type_token="input",
        recorded_efp_name="密碼|Textbox|txt_Password",
        recorded_efp_value="",
    )
    assert not _efp_gate_required_for_hub(
        anchor="「網址與搜尋列」文字所在的輸入欄",
        control_type_token="input",
        recorded_efp_name="網址與搜尋列",
        recorded_efp_value="",
    )
    assert not _efp_gate_required_for_hub(
        anchor="「資料編輯列」輸入欄",
        control_type_token="input",
        recorded_efp_name="資料編輯列",
        recorded_efp_value="",
    )
    assert not _efp_gate_required_for_hub(
        anchor="滾動條",
        control_type_token="scrollbar",
        recorded_efp_name="ScrollbarThumb",
        recorded_efp_value="",
    )
    assert _efp_gate_required_for_hub(
        anchor="「下載」文字",
        control_type_token="text",
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="下載 (已釘選)",
    )
    assert _efp_gate_required_for_hub(
        anchor="「網址與搜尋列」文字",
        control_type_token="text",
        recorded_efp_name="網址與搜尋列",
        recorded_efp_value="",
    )
    assert not _efp_gate_required_for_hub(
        anchor="「下載」文字",
        control_type_token="text",
        recorded_efp_name="",
        recorded_efp_value="",
    )


def test_efp_name_value_matches_rules() -> None:
    assert _efp_name_value_matches("下載 (已釘選)", "下載 (已釘選)", "下載 (已釘選)", "下載 (已釘選)")
    assert _efp_name_value_matches("下載 (已釘選)", "", "下載 (已釘選)", "")
    assert not _efp_name_value_matches("其他", "下載 (已釘選)", "下載 (已釘選)", "下載 (已釘選)")
    assert not _efp_name_value_matches("下載 (已釘選)", "錯", "下載 (已釘選)", "下載 (已釘選)")
    assert _efp_name_value_matches("下載 (已釘選)", "anything", "下載 (已釘選)", "")
    assert _efp_name_value_matches(
        "Outlook - 1 個執行中視窗 - 已釘選",
        "",
        "Outlook - 已釘選",
        "",
    )
    assert _efp_name_value_matches("Outlook", "", "Outlook - 已釘選", "")
    assert not _efp_name_value_matches(
        "Chrome - 1 個執行中視窗 - 已釘選",
        "",
        "Outlook - 已釘選",
        "",
    )
    assert _efp_name_value_matches(
        "下載",
        "下載",
        "下載 (已釘選)",
        "下載 (已釘選)",
    )


def test_order_prefers_geom_then_distance() -> None:
    a = _det(100, 100)
    b = _det(200, 100)
    c = _det(150, 100)
    ordered = _order_geometry_efp_candidates([a, b, c], (140, 100), preferred=b)
    assert ordered[0] is b
    assert ordered[1] is c  # closer to 140 than a
    assert ordered[2] is a


def test_verify_blank_recorded_keeps_geom_det() -> None:
    preferred = _det(10, 10)
    other = _det(50, 50)
    probes: list[tuple[int, int]] = []

    def probe(x: int, y: int):
        probes.append((x, y))
        return ("", None, "", "X", "Y")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [preferred, other],
        synth=(10, 10),
        geom_det=preferred,
        recorded_name="",
        recorded_value="",
        point_probe_fn=probe,
    )
    assert reason == "hit"
    assert det is preferred
    assert point == (10, 10)
    assert probes == []


def test_verify_retries_second_candidate_on_name_mismatch() -> None:
    wrong = _det(10, 10)
    right = _det(40, 10)

    def probe(x: int, y: int):
        if (x, y) == (10, 10):
            return ("label", None, "text", "錯誤", "錯誤")
        return ("label", None, "text", "下載 (已釘選)", "下載 (已釘選)")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [wrong, right],
        synth=(10, 10),
        geom_det=wrong,
        recorded_name="下載 (已釘選)",
        recorded_value="下載 (已釘選)",
        point_probe_fn=probe,
    )
    assert reason == "hit"
    assert det is right
    assert point == (40, 10)


def test_verify_exhaust_returns_miss() -> None:
    a = _det(10, 10)
    b = _det(40, 10)

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "其他")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [a, b],
        synth=(10, 10),
        geom_det=a,
        recorded_name="下載 (已釘選)",
        recorded_value="",
        point_probe_fn=probe,
    )
    assert reason == "miss"
    assert det is None
    assert point is None


def test_verify_miss_logs_live_efp_name_value(monkeypatch) -> None:
    """Miss diagnostics must include live ElementFromPoint Name/Value samples."""
    a = _det(10, 10, text="Word")
    logs: list[str] = []

    def probe(x: int, y: int):
        if (x, y) == (10, 10):
            return ("label", None, "text", "Excel", "")
        return ("label", None, "text", "任務列", "")

    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._log_info",
        lambda msg: logs.append(str(msg)),
    )

    det, point, reason = _verify_geometry_candidates_with_efp(
        [a],
        synth=(12, 10),
        geom_det=None,
        recorded_name="Word - 已釘選",
        recorded_value="",
        point_probe_fn=probe,
    )
    assert reason == "miss"
    assert det is None
    assert point is None
    joined = "\n".join(logs)
    assert "landmark_geometry_efp_miss" in joined
    assert "recorded_name='Word - 已釘選'" in joined
    assert "name='Excel'" in joined
    assert "name='任務列'" in joined
    assert "[pool] point=[10,10]" in joined
    assert "[synth] point=[12,10]" in joined


def test_verify_synth_only_hit() -> None:
    def probe(x: int, y: int):
        assert (x, y) == (99, 88)
        return ("label", None, "text", "文件 (已釘選)", "文件 (已釘選)")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [],
        synth=(99, 88),
        geom_det=None,
        recorded_name="文件 (已釘選)",
        recorded_value="文件 (已釘選)",
        point_probe_fn=probe,
    )
    assert reason == "synth_hit"
    assert det is None
    assert point == (99, 88)


def test_anchor_efp_pool_scan_second_wins() -> None:
    """YOLO/OCR shortlist path: no preferred geom_det; nearer-to-centroid then rest."""
    far_wrong = _det(10, 10)
    near_right = _det(40, 10)
    # Centroid of (10,10) and (40,10) is (25, 10) → near_right is closer.
    synth = (25, 10)

    def probe(x: int, y: int):
        if (x, y) == (40, 10):
            return ("label", None, "text", "下載 (已釘選)", "下載 (已釘選)")
        return ("label", None, "text", "錯誤", "錯誤")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [far_wrong, near_right],
        synth=synth,
        geom_det=None,
        recorded_name="下載 (已釘選)",
        recorded_value="下載 (已釘選)",
        point_probe_fn=probe,
    )
    assert reason == "hit"
    assert det is near_right
    assert point == (40, 10)


def test_anchor_efp_pool_scan_all_miss() -> None:
    a = _det(10, 10)
    b = _det(40, 10)

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [a, b],
        synth=(25, 10),
        geom_det=None,
        recorded_name="下載 (已釘選)",
        recorded_value="",
        point_probe_fn=probe,
    )
    assert reason == "miss"
    assert det is None
    assert point is None


def test_anchor_efp_blank_recorded_skips_probes() -> None:
    a = _det(10, 10)
    probes: list[tuple[int, int]] = []

    def probe(x: int, y: int):
        probes.append((x, y))
        return ("", None, "", "X", "Y")

    # Blank recorded → helper short-circuits; call site keeps unique/LLM.
    assert not _recorded_efp_present("", "")
    det, point, reason = _verify_geometry_candidates_with_efp(
        [a],
        synth=(10, 10),
        geom_det=None,
        recorded_name="",
        recorded_value="",
        point_probe_fn=probe,
    )
    assert reason == "synth_hit"
    assert det is None
    assert point == (10, 10)
    assert probes == []


def test_uia_yolo_subtarget_efp_nearer_wrong_farther_wins() -> None:
    """In-pane YOLO boxes: synth = UIA pane center; first-by-distance wrong Name."""
    pane_center = (2000, 500)
    near_wrong = _det(1990, 400, text="圖片")  # closer to pane center
    far_right = _det(1990, 280, text="下載")

    def probe(x: int, y: int):
        if (x, y) == (1990, 280):
            return ("label", None, "text", "下載 (已釘選)", "下載 (已釘選)")
        return ("label", None, "text", "圖片", "圖片")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [near_wrong, far_right],
        synth=pane_center,
        geom_det=None,
        recorded_name="下載 (已釘選)",
        recorded_value="下載 (已釘選)",
        point_probe_fn=probe,
    )
    assert reason == "hit"
    assert det is far_right
    assert point == (1990, 280)


def test_uia_yolo_subtarget_efp_all_miss() -> None:
    pane_center = (2000, 500)
    a = _det(1990, 400)
    b = _det(1990, 280)

    def probe(x: int, y: int):
        return ("label", None, "text", "圖片", "圖片")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [a, b],
        synth=pane_center,
        geom_det=None,
        recorded_name="下載 (已釘選)",
        recorded_value="下載 (已釘選)",
        point_probe_fn=probe,
    )
    assert reason == "miss"
    assert det is None
    assert point is None


def test_findall_pool_near_synth_prefers_nearest_and_radius() -> None:
    synth = (150, 100)
    near = _det(148, 100, text="")
    mid = _det(200, 100, text="下載")
    far = _det(900, 900, text="下載")  # beyond max(2*100, 200)=200
    yolo_near = UiDetection(
        bbox=(140, 90, 10, 10),
        cx=145,
        cy=95,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="",
        source="yolo",
    )
    pool = _findall_pool_near_synth(
        [far, mid, near, yolo_near],
        synth,
        scale=100.0,
        k=20,
    )
    assert near in pool
    assert mid in pool
    assert far not in pool
    assert yolo_near in pool  # joint UIA+YOLO pool
    assert pool[0] is near or pool[0] is yolo_near


def test_findall_pool_bbox_containment_beats_toolbar_centers() -> None:
    """Large empty pane containing synth ranks above nearer toolbar text centers."""
    synth = (209, 256)
    toolbar = _det(226, 104, text="貼上")
    # Left-nav pane: center far from synth, but bbox contains synth.
    pane = UiDetection(
        bbox=(2, 128, 333, 876),
        cx=168,
        cy=566,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="",
        source="uia",
    )
    assert _distance_synth_to_det_bbox(synth, pane) == 0.0
    assert _distance_synth_to_det_bbox(synth, toolbar) > 0.0
    pool = _findall_pool_near_synth([toolbar, pane], synth, scale=463.0, k=20)
    assert pool[0] is pane
    assert toolbar in pool


def test_findall_pool_k_budget() -> None:
    synth = (0, 0)
    dets = [_det(i * 10, 0, text=f"t{i}") for i in range(30)]
    pool = _findall_pool_near_synth(dets, synth, scale=None, k=5)
    assert len(pool) == 5
    assert pool[0].cx == 0
    assert pool[-1].cx == 40


def test_uia_first_findall_near_synth_efp_wins_without_name_match() -> None:
    """Empty FindAll pane near synth + EFP recovers leaf missing from Name shortlist."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    near_empty = _det(148, 100, text="", class_name="input")
    # Name==下載 but far from synth — would be the only Name shortlist hit.
    far_download = _det(500, 500, text="下載", class_name="text")

    def probe(x: int, y: int):
        if (x, y) == (148, 100):
            return ("label", None, "text", "下載 (已釘選)", "下載 (已釘選)")
        return ("label", None, "text", "其他", "其他")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, near_empty, far_download],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="下載 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is near_empty


def test_uia_first_joint_yolo_leaf_efp_hit() -> None:
    """YOLO box near synth + EFP recovers leaf FindAll Name shortlist would miss."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    toolbar = _det(226, 104, text="貼上", class_name="text")
    yolo_leaf = UiDetection(
        bbox=(65, 270, 20, 14),
        cx=75,
        cy=277,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="",
        source="yolo",
    )
    # Far Name match only — not near synth.
    far_download = _det(500, 500, text="下載", class_name="text")

    def probe(x: int, y: int):
        if (x, y) == (75, 277):
            return ("label", None, "text", "下載 (已釘選)", "下載 (已釘選)")
        return ("label", None, "text", "其他", "其他")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, toolbar, yolo_leaf, far_download],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="下載 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is yolo_leaf


def test_filter_yolo_for_near_synth_keeps_uia() -> None:
    uia = _det(10, 10, text="LM", class_name="text")
    yolo_text = UiDetection(
        bbox=(0, 0, 10, 10),
        cx=5,
        cy=5,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="",
        source="yolo",
    )
    yolo_icon = UiDetection(
        bbox=(20, 20, 10, 10),
        cx=25,
        cy=25,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        text="",
        source="yolo",
    )
    filtered = _filter_yolo_for_near_synth_pool(
        [uia, yolo_text, yolo_icon],
        preferred_yolo_class=YOLO_CLASS_TEXT,
    )
    assert uia in filtered
    assert yolo_text in filtered
    assert yolo_icon not in filtered


def test_preferred_yolo_class_from_bare_match_anchor_and_control_type() -> None:
    """Structured replay: match_anchor=圖片 + control_type=text → TEXT."""
    assert (
        _preferred_yolo_class_for_near_synth("圖片", "text") == YOLO_CLASS_TEXT
    )
    assert (
        _preferred_yolo_class_for_near_synth("圖片", "hyperlink")
        == YOLO_CLASS_TEXT
    )
    assert (
        _preferred_yolo_class_for_near_synth("圖片", "icon") == YOLO_CLASS_ELEMENT
    )
    assert _preferred_yolo_class_for_near_synth("圖片", None) is None


def test_uia_first_text_hub_skips_nearer_yolo_icon() -> None:
    """「…」文字 hub: nearer YOLO icon must not beat farther YOLO text leaf."""
    # Synth lands near both; icon is closer to synth than text.
    geom = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(166.0, 350.0),
        scale=100.0,
    )
    landmark = _det(100, 100, text="LM", class_name="text")
    yolo_icon = UiDetection(
        bbox=(159, 343, 14, 14),
        cx=166,
        cy=350,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        text="",
        source="yolo",
    )
    yolo_text = UiDetection(
        bbox=(180, 343, 26, 13),
        cx=193,
        cy=349,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="",
        source="yolo",
    )

    def probe(x: int, y: int):
        if (x, y) in {(166, 350), (193, 349)}:
            return ("label", None, "text", "圖片 (已釘選)", "圖片 (已釘選)")
        return ("label", None, "text", "其他", "其他")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, yolo_icon, yolo_text],
        anchor="「圖片」文字",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="圖片 (已釘選)",
        recorded_efp_value="圖片 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is yolo_text


def test_uia_first_bare_match_anchor_text_control_skips_nearer_icon() -> None:
    """Replay-shaped args: match_anchor=圖片 + control_type=text filters YOLO."""
    geom = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(166.0, 350.0),
        scale=100.0,
    )
    landmark = _det(100, 100, text="LM", class_name="text")
    yolo_icon = UiDetection(
        bbox=(159, 343, 14, 14),
        cx=166,
        cy=350,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        text="",
        source="yolo",
    )
    yolo_text = UiDetection(
        bbox=(180, 343, 26, 13),
        cx=193,
        cy=349,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="",
        source="yolo",
    )

    def probe(x: int, y: int):
        if (x, y) in {(166, 350), (193, 349)}:
            return ("label", None, "text", "圖片 (已釘選)", "圖片 (已釘選)")
        return ("label", None, "text", "其他", "其他")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, yolo_icon, yolo_text],
        anchor="圖片",
        control_type_token="text",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="圖片 (已釘選)",
        recorded_efp_value="圖片 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is yolo_text


def test_uia_first_icon_hub_skips_nearer_yolo_text() -> None:
    """「…」圖示 hub: nearer YOLO text must not beat farther YOLO element."""
    geom = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(193.0, 349.0),
        scale=100.0,
    )
    landmark = _det(100, 100, text="LM", class_name="text")
    yolo_text = UiDetection(
        bbox=(180, 343, 26, 13),
        cx=193,
        cy=349,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="",
        source="yolo",
    )
    yolo_icon = UiDetection(
        bbox=(159, 343, 14, 14),
        cx=166,
        cy=350,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        text="",
        source="yolo",
    )

    def probe(x: int, y: int):
        if (x, y) in {(166, 350), (193, 349)}:
            return ("label", None, "text", "圖片 (已釘選)", "圖片 (已釘選)")
        return ("label", None, "text", "其他", "其他")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, yolo_text, yolo_icon],
        anchor="「圖片」圖示",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="圖片 (已釘選)",
        recorded_efp_value="圖片 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is yolo_icon


def test_uia_first_ambiguous_hub_keeps_nearer_yolo_icon() -> None:
    """No 文字/圖示 wrapper: both YOLO classes stay eligible; nearer icon wins."""
    geom = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(166.0, 350.0),
        scale=100.0,
    )
    landmark = _det(100, 100, text="LM", class_name="text")
    yolo_icon = UiDetection(
        bbox=(159, 343, 14, 14),
        cx=166,
        cy=350,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        text="",
        source="yolo",
    )
    yolo_text = UiDetection(
        bbox=(180, 343, 26, 13),
        cx=193,
        cy=349,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="",
        source="yolo",
    )

    def probe(x: int, y: int):
        if (x, y) in {(166, 350), (193, 349)}:
            return ("label", None, "text", "圖片 (已釘選)", "圖片 (已釘選)")
        return ("label", None, "text", "其他", "其他")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, yolo_icon, yolo_text],
        anchor="圖片",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="圖片 (已釘選)",
        recorded_efp_value="圖片 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is yolo_icon


def test_verify_prefer_synth_first_snaps_to_matching_pool() -> None:
    """Synth matches first, but a pool det that also EFP-matches wins (snap)."""
    findall = _det(40, 10, text="Launch 檔案總管", class_name="text")

    def probe(x: int, y: int):
        # Both synth and FindAll center expose CoreInput.
        return ("label", None, "text", "CoreInput", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [findall],
        synth=(99, 88),
        geom_det=None,
        recorded_name="CoreInput",
        recorded_value="",
        point_probe_fn=probe,
        prefer_synth_first=True,
    )
    assert reason == "hit"
    assert det is findall
    assert point == (40, 10)


def test_verify_launch_tile_misses_on_raw_coreinput_efp() -> None:
    """Search host CoreInput must not satisfy recorded Launch tile Name."""
    pool = [_det(940, 591, text="資料夾", class_name="element")]

    def probe(x: int, y: int):
        return ("label", (522, 155, 832, 864), "input", "CoreInput", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        pool,
        synth=(940, 591),
        geom_det=None,
        recorded_name="Launch 檔案總管",
        recorded_value="",
        point_probe_fn=probe,
    )
    assert reason == "miss"
    assert det is None
    assert point is None


def test_verify_launch_tile_hits_after_point_child_promote() -> None:
    """Promoted Launch Name (recording child-walk) passes the EFP gate."""
    pool = [_det(940, 591, text="資料夾", class_name="element")]

    def probe(x: int, y: int):
        # uia_text_element_at_point after CoreInput → Launch promote.
        return (
            "Launch 檔案總管",
            (882, 559, 114, 111),
            "hyperlink",
            "Launch 檔案總管",
            "",
        )

    det, point, reason = _verify_geometry_candidates_with_efp(
        pool,
        synth=(940, 591),
        geom_det=None,
        recorded_name="Launch 檔案總管",
        recorded_value="",
        point_probe_fn=probe,
    )
    assert reason == "hit"
    assert det is not None
    assert point == (940, 591)


def test_verify_pool_first_findall_over_synth_coreinput() -> None:
    """Pool-first: FindAll Launch box with CoreInput EFP beats bare synth."""
    geom = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(918.0, 614.0),
        scale=100.0,
    )
    landmark = _det(100, 100, text="LM", class_name="text")
    findall = UiDetection(
        bbox=(861, 559, 114, 111),
        cx=918,
        cy=614,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="Launch 檔案總管",
        source="uia",
    )

    def probe(x: int, y: int):
        # Synth and FindAll center both report CoreInput (EFP channel).
        if (x, y) in {(918, 614), (918, 638), (893, 638)} or (
            abs(x - 918) < 5 and abs(y - 614) < 5
        ):
            return ("label", None, "text", "CoreInput", "")
        if (x, y) == (int(geom["landmarks"][0]["xy"][0]), int(geom["landmarks"][0]["xy"][1])):
            return ("label", None, "text", "其他", "")
        # Default: CoreInput so synth would also match if probed first.
        return ("label", None, "text", "CoreInput", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, findall],
        anchor="Launch 檔案總管",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="CoreInput",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is findall


def test_ocr_fallback_fields_use_twin_anchor() -> None:
    """Soft-miss adopt: OCR twin instruction becomes match_anchor (FindAll/OCR)."""
    fields = _mouse_select_fields_from_ocr_fallback_instruction(
        "（YOLO+OCR）「檔案總管」文字",
        None,
    )
    assert fields["match_anchor"] == "「檔案總管」文字" or "檔案總管" in str(
        fields["match_anchor"]
    )
    # Exact parse: hub unwrap / regex leaves the quoted text form.
    assert "檔案總管" in str(fields["match_anchor"])
    assert fields["recorded_anchor_match"] is False
    # Similarity: UIA hub vs OCR twin stays below threshold (unchanged).
    assert _label_similarity("Launch 檔案總管", "檔案總管") < 0.8


def test_uia_first_findall_near_synth_efp_miss() -> None:
    """Constellation EFP miss + no Name match → landmark_efp_miss."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    near_empty = _det(148, 100, text="", class_name="input")
    # Non-matching Name so continue-into-Name also fails (unique 下載 would hit).
    far_other = _det(500, 500, text="遠端", class_name="text")

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "其他")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, near_empty, far_other],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="下載 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert reason == "landmark_efp_miss"
    assert chosen is None


def test_uia_first_input_hub_efp_miss_continues_efp_path() -> None:
    """Input hubs soft-miss constellation EFP and continue into efp_path."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    named_input = _det(
        148, 100, text="密碼|Textbox|txt_Password", class_name="input"
    )

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "")

    def efp_path(name, value, type_id, parents):
        return ((140, 90, 20, 20), "密碼|Textbox|txt_Password", "", "input")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, named_input],
        anchor="密碼|Textbox|txt_Password",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="input",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="密碼|Textbox|txt_Password",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "密碼" in str(chosen.text or "")


def test_uia_first_labeled_hub_efp_miss_continues_efp_path() -> None:
    """Labeled uia_efp hub: constellation miss still unique-hits via efp_path."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    tree_leaf = _det(200, 120, text="龜速的網域 (3)|1", class_name="text")

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "")

    def efp_path(name, value, type_id, parents):
        return ((190, 110, 20, 20), "龜速的網域 (3)", "1", "text")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, tree_leaf],
        anchor="龜速的網域 (3)|1",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="text",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "龜速的網域 (3)" in str(chosen.text or "")


def test_uia_first_labeled_hub_efp_miss_efp_path_recovery() -> None:
    """Constellation miss + empty snapshot → efp_path recovers the leaf."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    near_empty = _det(148, 100, text="", class_name="input")

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "")

    def efp_path(name, value, type_id, parents):
        assert name == "龜速的網域 (3)"
        return ((195, 115, 30, 20), "龜速的網域 (3)", "1", "tree_item")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, near_empty],
        anchor="龜速的網域 (3)|1",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="text",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "龜速的網域 (3)" in str(chosen.text)


def test_uia_first_labeled_hub_efp_miss_ignores_yolo_name() -> None:
    """After constellation, YOLO/OCR same-Name boxes must not unique-hit Name path."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    yolo_twin = _det(
        200, 120, text="龜速的網域 (3)|1", class_name="text", source="yolo"
    )

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, yolo_twin],
        anchor="龜速的網域 (3)|1",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="text",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="龜速的網域 (3)",
        recorded_efp_value="1",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert reason == "landmark_efp_miss"
    assert chosen is None


def test_uia_first_input_hub_matches_automation_id_tail() -> None:
    """Ancestor-path lookup resolves Name|Textbox|AutomationId input."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    named_input = _det(148, 100, text="傳真號碼|txt_Fax", class_name="input")
    sibling = _det(200, 100, text="連絡電話|txt_Phone", class_name="input")

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "")

    def efp_path(name, value, type_id, parents):
        assert "傳真號碼" in name
        return ((140, 90, 20, 20), "傳真號碼|txt_Fax", "", "input")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, named_input, sibling],
        anchor="傳真號碼|Textbox|txt_Fax",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="input",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="傳真號碼|Textbox|txt_Fax",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert "傳真號碼" in str(chosen.text or "")


def test_phrase_match_pool_keeps_input_and_scrollbar_by_class_name() -> None:
    unlabeled_input = _det(976, 447, text="", class_name="input")
    sibling_text = _det(853, 448, text="密碼", class_name="text")
    scrollbar = _det(50, 50, text="", class_name="scrollbar", class_id=YOLO_CLASS_SCROLLBAR)

    input_pool = _phrase_match_pool(
        [unlabeled_input, sibling_text, scrollbar],
        "密碼|Textbox|txt_Password",
        control_type_token="input",
    )
    assert input_pool == [unlabeled_input]

    scrollbar_pool = _phrase_match_pool(
        [unlabeled_input, sibling_text, scrollbar],
        "滾動條",
        control_type_token="scrollbar",
    )
    assert scrollbar_pool == [scrollbar]


def test_phrase_match_pool_omnibox_named_input_excludes_same_name_text() -> None:
    """An omnibox input hub must not unique-hit a Text leaf with the same Name."""
    omnibox = _det(924, 83, text="網址與搜尋列", class_name="input")
    # Same Name wrongly typed as text (old recording shape).
    text_leaf = _det(924, 83, text="網址與搜尋列", class_name="text")
    pool = _phrase_match_pool(
        [text_leaf, omnibox],
        "網址與搜尋列",
        control_type_token="input",
    )
    assert pool == [omnibox]


def test_uia_first_input_hub_soft_miss_does_not_unique_hit_sibling_text() -> None:
    """Unlabeled Edit + same-Name Text must not commit the Text after soft EFP."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    sibling_text = _det(853, 448, text="密碼", class_name="text")
    unlabeled_input = _det(976, 447, text="", class_name="input")

    def probe(x: int, y: int):
        return ("label", None, "text", "其他", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, sibling_text, unlabeled_input],
        anchor="密碼|Textbox|txt_Password",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="input",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="密碼|Textbox|txt_Password",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    # Constellation ran; efp_path miss → preserve landmark_efp_miss.
    assert reason == "landmark_efp_miss"
    assert chosen is None


def test_uia_first_geom_unavailable_continues_efp_path() -> None:
    """Missing landmarks → no synth; efp_path still commits."""
    geom = _simple_landmark_geometry(landmark_label="MISSING")
    only = _det(148, 100, text="下載", class_name="text")

    def efp_path(name, value, type_id, parents):
        return ((140, 90, 20, 20), "下載", "", "text")

    chosen, reason = _try_uia_first_unique_select(
        [only],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=lambda x, y: ("", None, "", "X", "Y"),
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None


def test_uia_first_blank_efp_skips_uia_identity() -> None:
    """Blank EFP Name/Value does not run uia_efp identity path."""
    geom = _simple_landmark_geometry()
    landmark = _det(100, 100, text="LM", class_name="text")
    only_download = _det(500, 500, text="下載", class_name="text")
    probes: list[tuple[int, int]] = []

    def probe(x: int, y: int):
        probes.append((x, y))
        return ("label", None, "text", "下載 (已釘選)", "下載 (已釘選)")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, only_download],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="",
        recorded_efp_value="",
        point_probe_fn=probe,
    )
    assert chosen is None
    assert reason == "no_efp_identity"
    assert probes == []


def test_uia_first_empty_pool_synth_hit() -> None:
    """No FindAll centers in radius → one EFP at synth point."""
    landmark = _det(100, 100, text="LM", class_name="text")
    # Synth far from every detection center so radius filter empties the pool.
    # radius = max(2*50, 200) = 200; landmark dist to (800,800) >> 200.
    geom_far = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(800.0, 800.0),
        scale=50.0,
    )

    def probe(x: int, y: int):
        assert (x, y) == (800, 800)
        return ("label", None, "text", "下載 (已釘選)", "下載 (已釘選)")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom_far,
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="下載 (已釘選)",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_synth_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (800, 800)


def test_chebyshev_ring_counts() -> None:
    assert len(_chebyshev_ring_offsets(1)) == 8
    assert len(_chebyshev_ring_offsets(2)) == 16
    assert (0, -1) in _chebyshev_ring_offsets(1)
    assert (0, -2) in _chebyshev_ring_offsets(2)


def test_scan_efp_neighbors_skips_occupied_bbox_then_hits() -> None:
    """Tall synth cell bbox skips in-cell ring points; next leaf is K10."""
    synth = (500, 400)
    # Cell covers ring-1 up (500,380); K10 is first free cardinal on ring 2.
    k11_bbox = (480, 380, 40, 40)  # y=[380,420) → (500,380) occupied
    k10_point = (500, 360)  # (0, -2) * step_y
    live_points: list[tuple[int, int]] = []

    def probe(x: int, y: int):
        live_points.append((x, y))
        if (x, y) == synth:
            return ("K11", k11_bbox, "data_item", "K11", "")
        if (x, y) == k10_point:
            return ("K10", (480, 350, 40, 20), "data_item", "K10", "")
        return ("other", (x - 5, y - 5, 10, 10), "data_item", "other", "")

    hit = _scan_efp_neighbors_for_name(
        synth,
        "K10",
        "",
        point_probe_fn=probe,
        step_x=_DATA_ITEM_EFP_STEP_X,
        step_y=_DATA_ITEM_EFP_STEP_Y,
    )
    assert hit == k10_point
    # Seed + live probes; (500, 380) must not be live-probed.
    assert live_points[0] == synth
    assert (500, 380) not in live_points
    assert k10_point in live_points


def test_uia_first_data_item_neighbor_hit() -> None:
    """Constellation miss at K11 → neighbor scan finds K10 (FindFirst absent)."""
    landmark = _det(100, 100, text="LM", class_name="text")
    synth_xy = (800, 800)
    geom_far = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(float(synth_xy[0]), float(synth_xy[1])),
        scale=50.0,
    )
    k11_bbox = (780, 780, 40, 40)  # y=[780,820) → (800,780) occupied
    k10_point = (800, 760)  # (0, -2) * 20

    def probe(x: int, y: int):
        # Pool/synth verify path + neighbor scan share this probe.
        if (x, y) == synth_xy:
            return ("K11", k11_bbox, "data_item", "K11", "")
        if (x, y) == k10_point:
            return ("K10", (780, 750, 40, 20), "data_item", "K10", "")
        # Other pool centers (landmark) miss Name.
        return ("LM", (x - 5, y - 5, 10, 10), "text", "LM", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="K10",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=geom_far,
        recorded_efp_name="K10",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_neighbor_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == k10_point


def test_uia_first_data_item_name_findfirst_hit_before_scan() -> None:
    """Pool/synth miss + FindFirst hit commits without needing neighbor scan."""
    landmark = _det(100, 100, text="LM", class_name="text")
    synth_xy = (800, 800)
    geom_far = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(float(synth_xy[0]), float(synth_xy[1])),
        scale=50.0,
    )
    scan_calls = {"n": 0}

    def probe(x: int, y: int):
        # Wrong cell at synth — would force a neighbor walk without FindFirst.
        if (x, y) == synth_xy:
            return ("K15", (780, 780, 40, 40), "data_item", "K15", "")
        scan_calls["n"] += 1
        return ("LM", (x - 5, y - 5, 10, 10), "text", "LM", "")

    def lookup(name: str, value: str = ""):
        assert name == "N15"
        assert value == ""
        return ((2900, 630, 72, 22), "N15", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="N15",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=geom_far,
        recorded_efp_name="N15",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        data_item_lookup_fn=lookup,
    )
    assert reason == "uia_data_item_name_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (2936, 641)
    assert chosen.uia_control_type == "data_item"
    assert scan_calls["n"] == 0


def test_uia_first_data_item_findfirst_miss_then_neighbor_hit() -> None:
    """FindFirst miss still allows scan-EFP neighbor hit."""
    landmark = _det(100, 100, text="LM", class_name="text")
    synth_xy = (800, 800)
    geom_far = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(float(synth_xy[0]), float(synth_xy[1])),
        scale=50.0,
    )
    k11_bbox = (780, 780, 40, 40)
    k10_point = (800, 760)

    def probe(x: int, y: int):
        if (x, y) == synth_xy:
            return ("K11", k11_bbox, "data_item", "K11", "")
        if (x, y) == k10_point:
            return ("K10", (780, 750, 40, 20), "data_item", "K10", "")
        return ("LM", (x - 5, y - 5, 10, 10), "text", "LM", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="K10",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=geom_far,
        recorded_efp_name="K10",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        data_item_lookup_fn=lambda _name: None,
    )
    assert reason == "landmark_efp_neighbor_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == k10_point


def test_uia_first_data_item_findfirst_and_neighbor_miss() -> None:
    """FindFirst miss + neighbor miss → landmark_efp_miss."""
    landmark = _det(100, 100, text="LM", class_name="text")
    synth_xy = (800, 800)
    geom_far = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(float(synth_xy[0]), float(synth_xy[1])),
        scale=50.0,
    )

    def probe(x: int, y: int):
        if (x, y) == synth_xy:
            return ("K15", (780, 780, 40, 40), "data_item", "K15", "")
        return ("OTHER", (x - 5, y - 5, 10, 10), "data_item", "OTHER", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="N15",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=geom_far,
        recorded_efp_name="N15",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        data_item_lookup_fn=lambda _name: None,
    )
    assert reason == "landmark_efp_miss"
    assert chosen is None


def test_uia_first_data_item_geom_unavailable_findfirst_hit() -> None:
    """No synth geometry → FindFirst can still resolve the cell."""
    # Landmark label missing from detections → geom unavailable.
    orphan = _det(50, 50, text="OTHER", class_name="text")

    def lookup(name: str, value: str = ""):
        assert name == "N15"
        assert value == ""
        return ((1000, 600, 70, 20), "N15", "")

    chosen, reason = _try_uia_first_unique_select(
        [orphan],
        anchor="N15",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=_simple_landmark_geometry(
            landmark_label="MISSING",
            landmark_xy=(100.0, 100.0),
            target_xy=(1000.0, 600.0),
        ),
        recorded_efp_name="N15",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=lambda *_a: ("x", None, "text", "x", ""),
        data_item_lookup_fn=lookup,
    )
    assert reason == "uia_data_item_name_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (1035, 610)


def test_uia_first_data_item_value_mismatch_does_not_commit() -> None:
    """Recorded Value present but lookup returns wrong live Value → no hit."""
    orphan = _det(50, 50, text="OTHER", class_name="text")
    calls: list[tuple[str, str]] = []

    def lookup(name: str, value: str = ""):
        calls.append((name, value))
        # Simulate FindFirst-style first column cell (wrong row).
        return ((446, 110, 130, 22), "電腦名稱", "Lannie_CentOS8")

    chosen, reason = _try_uia_first_unique_select(
        [orphan],
        anchor="電腦名稱|Red-Hat10",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=_simple_landmark_geometry(
            landmark_label="MISSING",
            landmark_xy=(100.0, 100.0),
            target_xy=(511.0, 190.0),
        ),
        recorded_efp_name="電腦名稱",
        recorded_efp_value="Red-Hat10",
        hub_source="uia_efp",
        point_probe_fn=lambda *_a: ("x", None, "text", "x", ""),
        data_item_lookup_fn=lookup,
    )
    assert calls and all(c == ("電腦名稱", "Red-Hat10") for c in calls)
    assert reason != "uia_data_item_name_hit"
    assert chosen is None


def test_uia_first_data_item_unique_value_hit_geom_unavailable() -> None:
    """Geom unavailable + Name FindAll Value filter → correct grid cell."""
    orphan = _det(50, 50, text="OTHER", class_name="text")

    def lookup(name: str, value: str = ""):
        assert name == "電腦名稱"
        assert value == "Red-Hat10"
        return ((446, 179, 130, 22), "電腦名稱", "Red-Hat10")

    chosen, reason = _try_uia_first_unique_select(
        [orphan],
        anchor="電腦名稱|Red-Hat10",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=_simple_landmark_geometry(
            landmark_label="MISSING",
            landmark_xy=(100.0, 100.0),
            target_xy=(511.0, 190.0),
        ),
        recorded_efp_name="電腦名稱",
        recorded_efp_value="Red-Hat10",
        hub_source="uia_efp",
        point_probe_fn=lambda *_a: ("x", None, "text", "x", ""),
        data_item_lookup_fn=lookup,
    )
    assert reason == "uia_data_item_name_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (511, 190)
    assert chosen.text == "電腦名稱|Red-Hat10"


def test_uia_first_efp_path_hit_and_parents_gate() -> None:
    parents = [{"control_type": "tree", "name": "導覽"}]
    leaf = ((100, 200, 40, 20), "下載", "下載", "tree_item")

    def efp_path(name, value, type_id, parents_arg):
        assert parents_arg == parents
        return leaf

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        recorded_efp_name="下載",
        recorded_efp_value="下載",
        hub_source="uia_efp",
        recorded_efp_parents=parents,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (120, 210)


def test_should_run_constellation_efp_hub_source_gate() -> None:
    geom = _simple_landmark_geometry()
    assert _should_run_constellation_efp(
        hub_source="uia_efp",
        landmark_geometry=geom,
        recorded_efp_name="K11",
        recorded_efp_value="",
        anchor="K11",
    )
    # Legacy findall / missing hub_source never enable constellation.
    assert not _should_run_constellation_efp(
        hub_source="findall",
        landmark_geometry=geom,
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="下載 (已釘選)",
        anchor="下載",
    )
    assert not _should_run_constellation_efp(
        hub_source=None,
        landmark_geometry=geom,
        recorded_efp_name="下載 (已釘選)",
        recorded_efp_value="下載 (已釘選)",
        anchor="下載",
    )
    assert not _should_run_constellation_efp(
        hub_source=None,
        landmark_geometry=geom,
        recorded_efp_name="NVIDIA GeForce Overlay",
        recorded_efp_value="",
        anchor="WinMaster7 Console",
    )


def test_uia_first_skips_constellation_efp_when_hub_disagrees() -> None:
    """Poisoned overlay EFP must not false-hit; fall through to Name shortlist."""
    geom = _simple_landmark_geometry(
        landmark_label="側欄地標",
        landmark_xy=(50.0, 50.0),
        target_xy=(172.0, 67.0),
        scale=100.0,
    )
    landmark = _det(50, 50, text="側欄地標", class_name="text")
    hub = UiDetection(
        bbox=(167, 62, 10, 10),
        cx=172,
        cy=67,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="WinMaster7 Console",
        source="uia",
        uia_control_type="list_item",
    )
    sibling = UiDetection(
        bbox=(282, 51, 10, 10),
        cx=287,
        cy=56,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="SourceAsk",
        source="uia",
        uia_control_type="list_item",
    )
    # Fullscreen overlay — would be dist=0 from synth and match poisoned EFP.
    overlay = UiDetection(
        bbox=(0, 0, 2560, 1600),
        cx=1280,
        cy=800,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="NVIDIA GeForce Overlay",
        source="uia",
    )

    def probe(x: int, y: int):
        return (
            "label",
            None,
            "text",
            "NVIDIA GeForce Overlay",
            "",
        )

    chosen, reason = _try_uia_first_unique_select(
        [landmark, hub, sibling, overlay],
        anchor="WinMaster7 Console",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="list_item",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="NVIDIA GeForce Overlay",
        recorded_efp_value="",
        hub_source=None,
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert reason != "landmark_efp_hit"
    assert reason != "landmark_efp_synth_hit"
    assert chosen is None
    assert reason == "efp_path_miss"


def test_uia_first_missing_hub_source_skips_constellation_efp() -> None:
    """Missing hub_source never hard-runs constellation even with EFP Name."""
    geom = _simple_landmark_geometry(
        landmark_label="側欄地標",
        landmark_xy=(50.0, 50.0),
        target_xy=(172.0, 67.0),
        scale=100.0,
    )
    landmark = _det(50, 50, text="側欄地標", class_name="text")
    hub = UiDetection(
        bbox=(167, 62, 10, 10),
        cx=172,
        cy=67,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="WinMaster7 Console",
        source="uia",
        uia_control_type="list_item",
    )
    overlay = UiDetection(
        bbox=(0, 0, 2560, 1600),
        cx=1280,
        cy=800,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="NVIDIA GeForce Overlay",
        source="uia",
    )

    def probe(x: int, y: int):
        return ("label", None, "text", "NVIDIA GeForce Overlay", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, hub, overlay],
        anchor="WinMaster7 Console",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="list_item",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="NVIDIA GeForce Overlay",
        recorded_efp_value="",
        hub_source=None,
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: None,
    )
    assert reason != "landmark_efp_hit"
    assert reason != "landmark_efp_synth_hit"
    assert chosen is None
    assert reason == "efp_path_miss"


def test_uia_first_efp_path_parents_agree_hit() -> None:
    parents = [
        {"control_type": "tree", "name": "導覽", "automation_id": "ProperTreeHost"}
    ]

    def efp_path(name, value, type_id, parents_arg):
        assert name == "文件"
        return ((60, 290, 40, 30), "文件", "", "text")

    chosen, reason = _try_uia_first_unique_select(
        [],
        anchor="文件",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="text",
        recorded_anchor=True,
        hub_source="uia_efp",
        recorded_efp_name="文件",
        recorded_efp_parents=parents,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert chosen.cx == 80


def test_uia_first_constellation_parents_chain_miss_falls_to_efp_path() -> None:
    geom = _simple_landmark_geometry(
        landmark_label="側欄地標",
        landmark_xy=(50.0, 50.0),
        target_xy=(200.0, 200.0),
        scale=100.0,
    )
    landmark = _det(50, 50, text="側欄地標", class_name="text")
    cell = UiDetection(
        bbox=(190, 190, 20, 20),
        cx=200,
        cy=200,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="K11",
        source="uia_efp",
        uia_control_type="data_item",
    )
    parents = [{"control_type": "table", "name": "Sheet1"}]
    path_leaf = ((300, 300, 20, 20), "K11", "", "data_item")

    def probe(x: int, y: int):
        if abs(x - 200) <= 5 and abs(y - 200) <= 5:
            return ("K11", (190, 190, 20, 20), "data_item", "K11", "")
        return ("", None, None, "", "")

    def parents_probe(x: int, y: int):
        # Disagree at constellation center; agree after path lookup center.
        if abs(x - 200) <= 5:
            return [{"control_type": "pane", "name": "wrong"}]
        return list(parents)

    def efp_path(name, value, type_id, parents_arg):
        return path_leaf

    chosen, reason = _try_uia_first_unique_select(
        [landmark, cell],
        anchor="K11",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="data_item",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="K11",
        recorded_efp_value="",
        hub_source="uia_efp",
        recorded_efp_parents=parents,
        point_probe_fn=probe,
        parents_probe_fn=parents_probe,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "efp_path_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (310, 310)


def test_uia_first_constellation_parents_prefix_commits() -> None:
    """A shorter live parent chain that matches in order still commits."""
    geom = _simple_landmark_geometry(
        landmark_label="側欄地標",
        landmark_xy=(50.0, 50.0),
        target_xy=(200.0, 200.0),
        scale=100.0,
    )
    landmark = _det(50, 50, text="側欄地標", class_name="text")
    cell = UiDetection(
        bbox=(190, 190, 20, 20),
        cx=200,
        cy=200,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="K11",
        source="uia_efp",
        uia_control_type="data_item",
    )
    parents = [
        {"control_type": "table", "name": "Sheet1"},
        {"control_type": "window", "name": "活頁簿1 - Excel"},
    ]

    def probe(x: int, y: int):
        if abs(x - 200) <= 5 and abs(y - 200) <= 5:
            return ("K11", (190, 190, 20, 20), "data_item", "K11", "")
        return ("", None, None, "", "")

    def parents_probe(x: int, y: int):
        if abs(x - 200) <= 5 and abs(y - 200) <= 5:
            return [{"control_type": "table", "name": "Sheet1"}]
        return list(parents)

    def efp_path(*_args, **_kwargs):
        raise AssertionError("prefix agree must not fall through to efp_path")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, cell],
        anchor="K11",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="data_item",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="K11",
        recorded_efp_value="",
        hub_source="uia_efp",
        recorded_efp_parents=parents,
        point_probe_fn=probe,
        parents_probe_fn=parents_probe,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (200, 200)


def test_uia_first_uia_efp_hub_source_runs_constellation_efp() -> None:
    """uia_efp hub_source enables hard constellation-EFP (Excel-style cell)."""
    geom = _simple_landmark_geometry(
        landmark_label="側欄地標",
        landmark_xy=(50.0, 50.0),
        target_xy=(200.0, 200.0),
        scale=100.0,
    )
    landmark = _det(50, 50, text="側欄地標", class_name="text")
    cell = UiDetection(
        bbox=(190, 190, 20, 20),
        cx=200,
        cy=200,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="K11",
        source="uia_efp",
        uia_control_type="data_item",
    )

    def probe(x: int, y: int):
        if abs(x - 200) <= 5 and abs(y - 200) <= 5:
            return ("K11", (190, 190, 20, 20), "data_item", "K11", "")
        return ("", None, None, "", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, cell],
        anchor="K11",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        filter_by_control_type=True,
        control_type_token="data_item",
        recorded_anchor=True,
        landmark_geometry=geom,
        recorded_efp_name="K11",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == (200, 200)
    assert chosen.text == "K11"


def test_findall_pool_near_synth_drops_oversize_overlay() -> None:
    icon = _det(172, 67, text="WinMaster7 Console", class_name="text")
    sibling = _det(287, 56, text="SourceAsk", class_name="text")
    overlay = UiDetection(
        bbox=(0, 0, 2560, 1600),
        cx=1280,
        cy=800,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="NVIDIA GeForce Overlay",
        source="uia",
    )
    pool = _findall_pool_near_synth(
        [icon, sibling, overlay],
        (172, 67),
        scale=100.0,
        k=20,
    )
    assert overlay not in pool
    assert icon in pool
    assert sibling in pool


def test_uia_first_oversize_overlay_does_not_win_efp_even_if_name_matches() -> None:
    """When EFP agrees with hub, fullscreen overlay still must not pool-win."""
    geom = _simple_landmark_geometry(
        landmark_label="側欄地標",
        landmark_xy=(50.0, 50.0),
        target_xy=(172.0, 67.0),
        scale=100.0,
    )
    landmark = _det(50, 50, text="側欄地標", class_name="text")
    hub = _det(172, 67, text="下載", class_name="text")
    sibling = _det(287, 56, text="鄰居", class_name="text")
    overlay = UiDetection(
        bbox=(0, 0, 2560, 1600),
        cx=1280,
        cy=800,
        class_id=YOLO_CLASS_INPUT,
        class_name="input",
        text="下載",
        source="uia",
    )

    def probe(x: int, y: int):
        # Every point reports the recorded Name — overlay would false-hit
        # without the oversize filter.
        return ("label", None, "text", "下載", "")

    chosen, reason = _try_uia_first_unique_select(
        [overlay, landmark, hub, sibling],
        anchor="下載",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        landmark_geometry=geom,
        recorded_efp_name="下載",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is hub
    assert chosen is not overlay


def test_prefer_pool_over_efp_leaf_helpers() -> None:
    leaf = (228, 108, 125, 24)
    assert _leaf_bbox_contains_point(leaf, 238, 119) is True
    assert _leaf_bbox_contains_point(leaf, 290, 120) is True
    assert _leaf_bbox_contains_point(leaf, 100, 119) is False

    glyph = UiDetection(
        bbox=(233, 113, 10, 11),
        cx=238,
        cy=119,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    text_hub = UiDetection(
        bbox=(228, 108, 125, 24),
        cx=290,
        cy=120,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="龜速的網域 (3)|1",
        source="uia",
    )
    assert _prefer_pool_over_efp_leaf(glyph, leaf) is True
    assert _prefer_pool_over_efp_leaf(text_hub, leaf) is False
    # Glyph center outside leaf → still snap (not row-chrome-on-leaf).
    outside = UiDetection(
        bbox=(50, 50, 10, 10),
        cx=55,
        cy=55,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    assert _prefer_pool_over_efp_leaf(outside, leaf) is False


def test_commit_keeps_icon_pool_inside_efp_leaf() -> None:
    """Tree-row chrome icon: Name/Value verifies row; click stays on glyph."""
    glyph = UiDetection(
        bbox=(233, 113, 10, 11),
        cx=238,
        cy=119,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    leaf_bbox = (228, 108, 125, 24)
    det, point, reason = _commit_geometry_efp_hit(
        pool_det=glyph,
        leaf_bbox=leaf_bbox,
        live_name="龜速的網域 (3)",
        live_value="1",
        probe_xy=(238, 119),
        recorded_name="龜速的網域 (3)",
        recorded_value="1",
        via="pool",
    )
    assert reason == "hit"
    assert det is glyph
    assert point == (238, 119)


def test_verify_keeps_expand_node_icon_instead_of_leaf_snap() -> None:
    """Soft-EFP twin path: probe 展開節點 → match row Name/Value → keep icon."""
    glyph = UiDetection(
        bbox=(233, 113, 10, 11),
        cx=238,
        cy=119,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    leaf_bbox = (228, 108, 125, 24)

    def probe(x: int, y: int):
        if (x, y) == (238, 119):
            return (
                "龜速的網域 (3)",
                leaf_bbox,
                "tree_item",
                "龜速的網域 (3)",
                "1",
            )
        return ("other", None, "text", "other", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [glyph],
        synth=(238, 119),
        geom_det=None,
        recorded_name="龜速的網域 (3)",
        recorded_value="1",
        point_probe_fn=probe,
    )
    assert reason == "hit"
    assert det is glyph
    assert point == (238, 119)
    assert det.bbox != leaf_bbox


def test_verify_snaps_hit_to_efp_leaf_bbox() -> None:
    """Large FindAll row + matching EFP leaf bbox → commit leaf geometry."""
    # Tree-row hub (wide); Value cell is the true EFP leaf under row center.
    row = UiDetection(
        bbox=(648, 1284, 1622, 36),
        cx=1459,
        cy=1302,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="Level2 row 4",
        source="uia",
    )
    leaf_bbox = (872, 1284, 1398, 36)

    def probe(x: int, y: int):
        if (x, y) == (1459, 1302):
            return ("Value", leaf_bbox, "data_item", "Value", "RufusYan")
        return ("other", None, "text", "other", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [row],
        synth=(1459, 1302),
        geom_det=None,
        recorded_name="Value",
        recorded_value="RufusYan",
        point_probe_fn=probe,
    )
    assert reason == "hit"
    assert det is not None
    assert det is not row
    assert det.bbox == leaf_bbox
    assert point == (872 + 1398 // 2, 1284 + 36 // 2)
    assert "RufusYan" in str(det.text or "")


def test_uia_first_landmark_efp_hit_snaps_to_leaf_bbox() -> None:
    """landmark_efp_hit hub is the EFP Value cell, not the FindAll tree row."""
    geom = _simple_landmark_geometry(
        landmark_xy=(100.0, 100.0),
        target_xy=(1459.0, 1302.0),
        scale=100.0,
    )
    landmark = _det(100, 100, text="LM", class_name="text")
    row = UiDetection(
        bbox=(648, 1284, 1622, 36),
        cx=1459,
        cy=1302,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="Level2 row 4",
        source="uia",
    )
    leaf_bbox = (872, 1284, 1398, 36)

    def probe(x: int, y: int):
        if (x, y) == (1459, 1302):
            return ("Value", leaf_bbox, "data_item", "Value", "RufusYan")
        return ("other", None, "text", "other", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark, row],
        anchor="Value|RufusYan",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="data_item",
        landmark_geometry=geom,
        recorded_efp_name="Value",
        recorded_efp_value="RufusYan",
        hub_source="uia_efp",
        point_probe_fn=probe,
    )
    assert reason == "landmark_efp_hit"
    assert chosen is not None
    assert chosen is not row
    assert chosen.bbox == leaf_bbox
    assert (chosen.cx, chosen.cy) == (872 + 1398 // 2, 1284 + 36 // 2)


def test_keep_uia_first_on_subtarget_efp_soft_miss_reasons() -> None:
    assert _keep_uia_first_on_subtarget_efp_soft_miss("landmark_efp_hit") is True
    assert _keep_uia_first_on_subtarget_efp_soft_miss("landmark_efp_synth_hit") is True
    assert _keep_uia_first_on_subtarget_efp_soft_miss("landmark_efp_neighbor_hit") is True
    assert _keep_uia_first_on_subtarget_efp_soft_miss("uia_data_item_name_hit") is True
    assert _keep_uia_first_on_subtarget_efp_soft_miss("efp_path_hit") is True
    assert _keep_uia_first_on_subtarget_efp_soft_miss("hit") is False
    assert _keep_uia_first_on_subtarget_efp_soft_miss("uia_first_unique") is False
    assert _keep_uia_first_on_subtarget_efp_soft_miss("") is False
    # Legacy findall is not a soft-miss keep path.
    assert (
        _keep_uia_first_on_subtarget_efp_soft_miss("hit", hub_source="findall")
        is False
    )
    assert (
        _keep_uia_first_on_subtarget_efp_soft_miss("hit", hub_source="uia_efp")
        is False
    )


def test_pad_bbox_and_efp_gate_hub() -> None:
    leaf = (228, 108, 125, 24)
    assert _pad_bbox_xywh(leaf, 12) == (216, 96, 149, 48)
    uia_hub = UiDetection(
        bbox=(228, 108, 125, 24),
        cx=290,
        cy=120,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="龜速的網域 (3)|1",
        source="uia",
    )
    gate = _subtarget_hub_for_efp_gate(leaf_bbox=leaf, uia_hub=uia_hub, pad=12)
    assert gate.bbox == (216, 96, 149, 48)
    gate_fallback = _subtarget_hub_for_efp_gate(
        leaf_bbox=None, uia_hub=uia_hub, pad=12
    )
    assert gate_fallback.bbox == (216, 96, 149, 48)


def test_intersect_bbox_xywh_cases() -> None:
    assert _intersect_bbox_xywh((10, 10, 100, 50), (10, 10, 100, 50)) == (
        10,
        10,
        100,
        50,
    )
    # FindAll button contained in CoreInput pane → intersection = button.
    findall = (697, 114, 788, 56)
    core = (675, 49, 832, 810)
    assert _intersect_bbox_xywh(findall, core) == findall
    # Partial overlap.
    assert _intersect_bbox_xywh((0, 0, 50, 50), (25, 25, 50, 50)) == (
        25,
        25,
        25,
        25,
    )
    assert _intersect_bbox_xywh((0, 0, 10, 10), (20, 20, 10, 10)) is None


def test_subtarget_must_ocr_before_efp_fallback() -> None:
    assert (
        _subtarget_must_ocr_before_efp_fallback(
            preferred_cls=YOLO_CLASS_TEXT,
            unique_box=None,
            efp_fallback=_det(100, 100, text="CoreInput"),
            pending_count=0,
            in_hub_count=0,
            ocr_already_finished=False,
        )
        is True
    )
    assert (
        _subtarget_must_ocr_before_efp_fallback(
            preferred_cls=YOLO_CLASS_TEXT,
            unique_box=None,
            efp_fallback=None,
            pending_count=0,
            in_hub_count=1,
            ocr_already_finished=False,
        )
        is True
    )
    assert (
        _subtarget_must_ocr_before_efp_fallback(
            preferred_cls=YOLO_CLASS_TEXT,
            unique_box=None,
            efp_fallback=_det(100, 100),
            pending_count=0,
            in_hub_count=3,
            ocr_already_finished=True,
        )
        is False
    )


def test_efp_gate_ocr_picks_expand_node_not_nearer_folder() -> None:
    """EFP Name/Value hits both row icons; OCR twin picks 展開節點."""
    leaf = (228, 108, 125, 24)
    uia_hub = UiDetection(
        bbox=leaf,
        cx=290,
        cy=120,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="龜速的網域 (3)|1",
        source="uia",
    )
    gate = _subtarget_hub_for_efp_gate(leaf_bbox=leaf, uia_hub=uia_hub, pad=12)
    folder = UiDetection(
        bbox=(247, 111, 20, 19),
        cx=257,
        cy=120,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "資料夾"}],
        source="yolo",
    )
    expand = UiDetection(
        bbox=(233, 114, 10, 11),
        cx=238,
        cy=119,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    # Nearer folder would win pure EFP distance; OCR must override.
    chosen, method = _choose_uia_yolo_subtarget_in_hub(
        hub=gate,
        labeled_detections=[folder, expand],
        anchor="「展開節點」圖示",
        preferred_cls=YOLO_CLASS_ELEMENT,
        efp_fallback=folder,
    )
    assert method == "uia_yolo_subtarget_efp_ocr"
    assert chosen is expand
    assert chosen is not folder


def test_efp_gate_ocr_miss_falls_back_to_efp_pool() -> None:
    leaf = (228, 108, 125, 24)
    uia_hub = UiDetection(
        bbox=leaf,
        cx=290,
        cy=120,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        source="uia",
    )
    gate = _subtarget_hub_for_efp_gate(leaf_bbox=leaf, uia_hub=uia_hub, pad=12)
    folder = UiDetection(
        bbox=(247, 111, 20, 19),
        cx=257,
        cy=120,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "資料夾"}],
        source="yolo",
    )
    other = UiDetection(
        bbox=(233, 114, 10, 11),
        cx=238,
        cy=119,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "關閉"}],
        source="yolo",
    )
    chosen, method = _choose_uia_yolo_subtarget_in_hub(
        hub=gate,
        labeled_detections=[folder, other],
        anchor="「展開節點」圖示",
        preferred_cls=YOLO_CLASS_ELEMENT,
        efp_fallback=folder,
    )
    assert method == "uia_yolo_subtarget_efp"
    assert chosen is folder


def test_efp_gate_ocr_ignores_match_outside_padded_leaf() -> None:
    leaf = (228, 108, 125, 24)
    uia_hub = UiDetection(
        bbox=leaf,
        cx=290,
        cy=120,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        source="uia",
    )
    gate = _subtarget_hub_for_efp_gate(leaf_bbox=leaf, uia_hub=uia_hub, pad=12)
    outside = UiDetection(
        bbox=(50, 50, 10, 10),
        cx=55,
        cy=55,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "展開節點"}],
        source="yolo",
    )
    folder = UiDetection(
        bbox=(247, 111, 20, 19),
        cx=257,
        cy=120,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        icons=[{"chinese_id": "資料夾"}],
        source="yolo",
    )
    assert _leaf_bbox_contains_point(gate.bbox, 55, 55) is False
    chosen, method = _choose_uia_yolo_subtarget_in_hub(
        hub=gate,
        labeled_detections=[outside, folder],
        anchor="「展開節點」圖示",
        preferred_cls=YOLO_CLASS_ELEMENT,
        efp_fallback=folder,
    )
    assert method == "uia_yolo_subtarget_efp"
    assert chosen is folder


def test_efp_gate_unique_unlabeled_skips_ocr() -> None:
    leaf = (228, 108, 125, 24)
    uia_hub = UiDetection(
        bbox=leaf,
        cx=290,
        cy=120,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        source="uia",
    )
    gate = _subtarget_hub_for_efp_gate(leaf_bbox=leaf, uia_hub=uia_hub, pad=12)
    only = UiDetection(
        bbox=(233, 114, 10, 11),
        cx=238,
        cy=119,
        class_id=YOLO_CLASS_ELEMENT,
        class_name="element",
        source="yolo",
    )
    chosen, method = _choose_uia_yolo_subtarget_in_hub(
        hub=gate,
        labeled_detections=[],
        anchor="「展開節點」圖示",
        preferred_cls=YOLO_CLASS_ELEMENT,
        efp_fallback=only,
        unique_unlabeled=only,
    )
    assert method == "uia_yolo_subtarget"
    assert chosen is only


def test_subtarget_should_force_ocr_finish_predicates() -> None:
    assert _subtarget_should_force_ocr_finish(pending_count=0, in_hub_count=2)
    assert _subtarget_should_force_ocr_finish(pending_count=0, in_hub_count=3)
    assert not _subtarget_should_force_ocr_finish(pending_count=0, in_hub_count=0)
    assert not _subtarget_should_force_ocr_finish(pending_count=0, in_hub_count=1)
    assert not _subtarget_should_force_ocr_finish(pending_count=1, in_hub_count=2)
    assert not _subtarget_should_force_ocr_finish(pending_count=2, in_hub_count=2)


def test_subtarget_yolo_boxes_in_hub_uses_debug_when_pending_empty() -> None:
    """Unified pool falls back to debug_layers so multi-box force OCR can fire."""
    hub = UiDetection(
        bbox=(220, 100, 140, 40),
        cx=290,
        cy=120,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        source="uia",
    )
    # Image-local boxes whose centers fall inside hub (monitor origin 0,0).
    timing = {
        "debug_layers": {
            "yolo": [
                {"class_name": "element", "bbox": [233, 114, 10, 11]},
                {"class_name": "element", "bbox": [247, 111, 20, 19]},
                {"class_name": "text", "bbox": [280, 110, 50, 14]},
            ]
        }
    }
    pool = _subtarget_yolo_boxes_in_hub(
        hub, [], timing, frozenset({YOLO_CLASS_ELEMENT})
    )
    assert len(pool) == 2
    assert _subtarget_should_force_ocr_finish(
        pending_count=0, in_hub_count=len(pool)
    )


def test_verify_list_container_keeps_empty_synth_point() -> None:
    """Items View list: EFP at synth matches hub → keep synth, no center snap."""
    list_bbox = (100, 100, 400, 300)
    synth = (180, 250)  # empty background inside list

    def probe(x: int, y: int):
        if (x, y) == synth:
            return ("項目檢視", list_bbox, "list", "項目檢視", "")
        return ("other", None, "text", "other", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [],
        synth=synth,
        geom_det=None,
        recorded_name="項目檢視",
        recorded_value="",
        point_probe_fn=probe,
        control_type_token="list",
    )
    assert reason == "synth_hit"
    assert det is None
    assert point == synth


def test_verify_pane_container_keeps_empty_synth_point() -> None:
    """Small pane container: empty synth stays at probe point."""
    pane_bbox = (50, 50, 80, 60)
    synth = (70, 80)

    def probe(x: int, y: int):
        if (x, y) == synth:
            return ("內容區", pane_bbox, "pane", "內容區", "")
        return ("other", None, "text", "other", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [],
        synth=synth,
        geom_det=None,
        recorded_name="內容區",
        recorded_value="",
        point_probe_fn=probe,
        control_type_token="pane",
    )
    assert reason == "synth_hit"
    assert point == synth


def test_verify_non_container_still_snaps_to_leaf_center() -> None:
    """data_item / button keep leaf-center snap (not empty-space synth)."""
    leaf_bbox = (200, 200, 40, 20)
    pool = UiDetection(
        bbox=(190, 190, 80, 40),
        cx=230,
        cy=210,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="Value|cell",
        source="uia",
    )

    def probe(x: int, y: int):
        if (x, y) == (230, 210):
            return ("Value", leaf_bbox, "data_item", "Value", "cell")
        return ("other", None, "text", "other", "")

    det, point, reason = _verify_geometry_candidates_with_efp(
        [pool],
        synth=(230, 210),
        geom_det=None,
        recorded_name="Value",
        recorded_value="cell",
        point_probe_fn=probe,
        control_type_token="data_item",
    )
    assert reason == "hit"
    assert det is not None
    assert det.bbox == leaf_bbox
    assert point == (200 + 40 // 2, 200 + 20 // 2)

    button_leaf = (10, 10, 60, 24)

    def probe_btn(x: int, y: int):
        if (x, y) == (40, 22):
            return ("確定", button_leaf, "button", "確定", "")
        return ("other", None, "text", "other", "")

    btn_pool = UiDetection(
        bbox=(5, 5, 80, 40),
        cx=40,
        cy=22,
        class_id=YOLO_CLASS_TEXT,
        class_name="text",
        text="確定",
        source="uia",
    )
    det2, point2, reason2 = _verify_geometry_candidates_with_efp(
        [btn_pool],
        synth=(40, 22),
        geom_det=None,
        recorded_name="確定",
        recorded_value="",
        point_probe_fn=probe_btn,
        control_type_token="button",
    )
    assert reason2 == "hit"
    assert det2 is not None
    assert det2.bbox == button_leaf
    assert point2 == (10 + 60 // 2, 10 + 24 // 2)


def test_verify_geometry_skips_name_value_hit_when_parents_disagree() -> None:
    """Duplicate Name/Value: parents miss on first pool box, second agrees."""
    wrong = _det(
        100, 200, text="LANNIE-W7X86\\Lannie", class_name="text", source="ocr"
    )
    right = _det(
        600, 590, text="LANNIE-W7X86\\Lannie", class_name="text", source="ocr"
    )
    leaf_wrong = (80, 190, 40, 20)
    leaf_right = (580, 580, 40, 20)
    recorded_parents = [
        {"control_type": "tree_item", "name": "Level2 row 17"},
        {"automation_id": "grid_Info"},
    ]

    def probe(x: int, y: int):
        if (x, y) == (wrong.cx, wrong.cy):
            return ("Value", leaf_wrong, "data_item", "Value", "LANNIE-W7X86\\Lannie")
        if (x, y) == (right.cx, right.cy):
            return ("Value", leaf_right, "data_item", "Value", "LANNIE-W7X86\\Lannie")
        return ("other", None, "text", "other", "")

    def parents_probe(x: int, y: int):
        if (x, y) == (
            leaf_wrong[0] + leaf_wrong[2] // 2,
            leaf_wrong[1] + leaf_wrong[3] // 2,
        ) or (x, y) == (wrong.cx, wrong.cy):
            return [{"control_type": "tree_item", "name": "Level2 row 1"}]
        if (x, y) == (
            leaf_right[0] + leaf_right[2] // 2,
            leaf_right[1] + leaf_right[3] // 2,
        ) or (x, y) == (right.cx, right.cy):
            return list(recorded_parents)
        return []

    det, point, reason = _verify_geometry_candidates_with_efp(
        [wrong, right],
        synth=(wrong.cx, wrong.cy),
        geom_det=None,
        recorded_name="Value",
        recorded_value="LANNIE-W7X86\\Lannie",
        point_probe_fn=probe,
        control_type_token="data_item",
        recorded_efp_parents=recorded_parents,
        parents_probe_fn=parents_probe,
    )
    assert reason == "hit"
    assert det is not None
    assert det.bbox == leaf_right
    assert point == (
        leaf_right[0] + leaf_right[2] // 2,
        leaf_right[1] + leaf_right[3] // 2,
    )


def test_verify_geometry_parents_miss_alone_returns_miss() -> None:
    """Single Name/Value match with disagreeing parents → miss."""
    only = _det(
        100, 200, text="LANNIE-W7X86\\Lannie", class_name="text", source="ocr"
    )
    leaf = (80, 190, 40, 20)
    recorded_parents = [
        {"control_type": "tree_item", "name": "Level2 row 17"},
    ]

    def probe(x: int, y: int):
        if (x, y) == (only.cx, only.cy):
            return ("Value", leaf, "data_item", "Value", "LANNIE-W7X86\\Lannie")
        return ("other", None, "text", "other", "")

    def parents_probe(_x: int, _y: int):
        return [{"control_type": "tree_item", "name": "Level2 row 1"}]

    det, point, reason = _verify_geometry_candidates_with_efp(
        [only],
        synth=(only.cx, only.cy),
        geom_det=None,
        recorded_name="Value",
        recorded_value="LANNIE-W7X86\\Lannie",
        point_probe_fn=probe,
        control_type_token="data_item",
        recorded_efp_parents=recorded_parents,
        parents_probe_fn=parents_probe,
    )
    assert (det, point, reason) == (None, None, "miss")


def test_scan_container_empty_skips_child_then_hits() -> None:
    """Occupied synth child bbox skipped; ring finds empty host background."""
    container = (100, 100, 400, 300)
    synth = (200, 200)
    child_bbox = (180, 180, 50, 50)  # covers ring-1 toward (200-32, 200)
    empty_pt = (200 - _CONTAINER_EMPTY_EFP_STEP_X, 200)  # cardinal left ring 1
    # Ensure empty_pt is outside child and inside container.
    assert not _leaf_bbox_contains_point(child_bbox, *empty_pt)
    assert _leaf_bbox_contains_point(container, *empty_pt)

    def probe(x: int, y: int):
        if (x, y) == synth:
            return ("檔案A", child_bbox, "list_item", "檔案A", "")
        if (x, y) == empty_pt:
            return ("項目檢視", container, "list", "項目檢視", "")
        return ("other", (x - 4, y - 4, 8, 8), "list_item", "other", "")

    hit = _scan_container_empty_point(
        synth,
        container,
        "項目檢視",
        "",
        point_probe_fn=probe,
        step_x=_CONTAINER_EMPTY_EFP_STEP_X,
        step_y=_CONTAINER_EMPTY_EFP_STEP_Y,
    )
    assert hit == empty_pt


def test_uia_first_list_empty_synth_hit() -> None:
    """Constellation synth still on empty list background → synth_hit."""
    list_bbox = (100, 80, 500, 400)
    synth_xy = (320, 350)
    geom = _simple_landmark_geometry(target_xy=synth_xy)
    landmark = _det(100, 100, text="LM", class_name="text")

    def probe(x: int, y: int):
        if (x, y) == synth_xy:
            return ("項目檢視", list_bbox, "list", "項目檢視", "")
        return ("other", None, "text", "other", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="項目檢視",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="list",
        landmark_geometry=geom,
        recorded_efp_name="項目檢視",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: (
            list_bbox,
            "項目檢視",
            "",
            "list",
        ),
    )
    assert reason == "landmark_efp_synth_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == synth_xy


def test_uia_first_list_occupied_scan_hit() -> None:
    """Synth on list child → empty-space scan finds host background."""
    list_bbox = (100, 80, 500, 400)
    synth_xy = (200, 200)
    child_bbox = (180, 180, 50, 50)
    empty_pt = (200 - _CONTAINER_EMPTY_EFP_STEP_X, 200)
    geom = _simple_landmark_geometry(target_xy=synth_xy)
    landmark = _det(100, 100, text="LM", class_name="text")

    def probe(x: int, y: int):
        if (x, y) == synth_xy:
            return ("檔案A", child_bbox, "list_item", "檔案A", "")
        if (x, y) == empty_pt:
            return ("項目檢視", list_bbox, "list", "項目檢視", "")
        return ("other", (x - 4, y - 4, 8, 8), "list_item", "other", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="項目檢視",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="list",
        landmark_geometry=geom,
        recorded_efp_name="項目檢視",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: (
            list_bbox,
            "項目檢視",
            "",
            "list",
        ),
    )
    assert reason == "landmark_efp_synth_hit"
    assert chosen is not None
    assert (chosen.cx, chosen.cy) == empty_pt


def test_uia_first_list_occupied_scan_miss_skips_efp_path() -> None:
    """Occupied synth + empty scan miss → landmark_efp_miss (no center click)."""
    list_bbox = (100, 80, 500, 400)
    synth_xy = (200, 200)
    child_bbox = (100, 80, 500, 400)  # whole container occupied as child leaf
    geom = _simple_landmark_geometry(target_xy=synth_xy)
    landmark = _det(100, 100, text="LM", class_name="text")
    path_calls: list[tuple] = []

    def probe(x: int, y: int):
        return ("檔案A", child_bbox, "list_item", "檔案A", "")

    def efp_path(*args, **kwargs):
        path_calls.append(args)
        return (list_bbox, "項目檢視", "", "list")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="項目檢視",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="list",
        landmark_geometry=geom,
        recorded_efp_name="項目檢視",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=efp_path,
    )
    assert reason == "landmark_efp_miss"
    assert chosen is None
    # Bbox resolve used efp_path once; center-click path must not run again.
    assert len(path_calls) == 1


def test_uia_first_pane_occupied_scan_miss_skips_efp_path() -> None:
    """Pane container: empty-scan miss skips efp_path center → YOLO twin."""
    pane_bbox = (40, 40, 120, 90)
    synth_xy = (80, 70)
    geom = _simple_landmark_geometry(target_xy=synth_xy)
    landmark = _det(100, 100, text="LM", class_name="text")

    def probe(x: int, y: int):
        return ("子控制項", (70, 60, 30, 20), "button", "子控制項", "")

    chosen, reason = _try_uia_first_unique_select(
        [landmark],
        anchor="內容區",
        nearby_hints=[],
        nearby_labels=[],
        nearby_phrases=[],
        control_type_token="pane",
        landmark_geometry=geom,
        recorded_efp_name="內容區",
        recorded_efp_value="",
        hub_source="uia_efp",
        point_probe_fn=probe,
        efp_path_lookup_fn=lambda *_a, **_k: (
            pane_bbox,
            "內容區",
            "",
            "pane",
        ),
    )
    assert reason == "landmark_efp_miss"
    assert chosen is None
