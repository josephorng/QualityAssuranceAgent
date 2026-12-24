"""select_mouse_target tests: find_mouse_point replay with landmarks, misses, constellations, and synth points."""

from __future__ import annotations


import pytest

from cua_mcp.select_mouse_target import (
    _detection_from_bbox,
)
from cua_mcp.yolo_onnx import (
    YOLO_CLASS_INPUT,
    YOLO_CLASS_SCROLLBAR,
    YOLO_CLASS_TEXT,
)
from package_patch import patch_package_global
from select_mouse_target_support import (
    _GEOMETRY_NEARBY,
    _GRID_NEARBY,
    _TIED_NEARBY,
    _geometry_landmark_scene,
    _grid_icon_scene,
    _install_find_mouse_point_fakes,
    _patch_detect_passthrough,
    _quiet_run_manager,
    _recorded_input_geometry,
    _recorded_linux_text_geometry,
    _recorded_offset_geometry,
    _tied_icon_scene,
    _ui_change_fingerprint,
)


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
