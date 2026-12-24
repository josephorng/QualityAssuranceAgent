"""UIA probe tests: tree walks, EFP leaf promotion, parents, and OCR clip rects."""

from __future__ import annotations


from src.recorder.uia_probe import (
    efp_payload_is_behind_flyout_fallthrough,
    efp_payload_opens_uia_hub,
)
from package_patch import patch_package_global
from uia_probe_support import (
    _unlabeled_textbox_wrapper_efp,
)


def test_non_flyout_efp_leaf_still_opens_hub() -> None:
    """Ordinary labeled leaves remain hub-openable (non-flyout path unchanged)."""
    leaf = {
        "name": "G8",
        "value": "",
        "control_type": "data_item",
        "bbox": [466, 477, 72, 22],
    }
    assert efp_payload_opens_uia_hub(leaf) is True
    assert efp_payload_is_behind_flyout_fallthrough(leaf, None) is False
    # Empty-container Items View still opens hub when not under a flyout.
    items = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
        "efp_host": {
            "name": "項目檢視",
            "value": "",
            "control_type": "list",
            "bbox": [339, 128, 1101, 876],
        },
    }
    assert efp_payload_opens_uia_hub(items) is True
    assert efp_payload_is_behind_flyout_fallthrough(items, 0) is False


def test_efp_point_children_and_promote_picks_smallest_from_walk(
    monkeypatch,
) -> None:
    from src.recorder import uia_probe as mod

    large = {
        "name": "檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 560, 80, 80],
    }
    small = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "button",
        "bbox": [910, 570, 40, 40],
    }
    el_large = object()
    el_small = object()
    leaf = object()
    walk_roots: list[object] = []
    released: list[object] = []

    def _fake_walk(automation, root, x, y, *, budgets=None):
        walk_roots.append(root)
        return [(el_large, large), (el_small, small)]

    patch_package_global(monkeypatch, mod, "_walk_efp_point_children", _fake_walk)
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))
    patch_package_global(monkeypatch, mod, "_com_addref", lambda ptr: None)

    promoted, children = mod._efp_point_children_and_promote(None, leaf, 920, 590)
    assert walk_roots == [leaf]  # usable hit → no parent climb
    assert promoted is el_small
    assert children[0]["name"] == "Launch 檔案總管"
    assert children[1]["name"] == "檔案總管"
    assert el_large in released and el_small in released


def test_efp_point_children_and_promote_climbs_one_parent(monkeypatch) -> None:
    from src.recorder import uia_probe as mod

    child = {
        "name": "Launch 檔案總管",
        "value": "",
        "control_type": "list_item",
        "bbox": [900, 570, 50, 50],
    }
    leaf = object()
    parent = object()
    child_el = object()
    walk_roots: list[object] = []
    released: list[object] = []

    def _fake_walk(automation, root, x, y, *, budgets=None):
        walk_roots.append(root)
        if root is parent:
            return [(child_el, child)]
        return []

    patch_package_global(monkeypatch, mod, "_walk_efp_point_children", _fake_walk)
    patch_package_global(monkeypatch, mod, "_control_view_parent", lambda _a, _e: parent)
    patch_package_global(
        monkeypatch,
        mod, "_element_bounding_xyxy", lambda _e: (0, 0, 2000, 2000)
    )
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))
    patch_package_global(monkeypatch, mod, "_com_addref", lambda ptr: None)

    promoted, children = mod._efp_point_children_and_promote(None, leaf, 920, 590)
    assert walk_roots == [leaf, parent]
    assert promoted is child_el
    assert children == [child]
    assert parent in released
    assert child_el in released


def test_promote_weak_efp_leaf_element_if_needed_replaces_coreinput(
    monkeypatch,
) -> None:
    """Replay EFP probe helper: CoreInput host → Launch 檔案總管 tile."""
    from src.recorder import uia_probe as mod

    host = object()
    tile = object()
    released: list[object] = []

    def fake_apply(out, element, automation=None):
        out.clear()
        if element is host:
            out.update(
                {
                    "name": "CoreInput",
                    "value": "",
                    "control_type": "input",
                    "bbox": [522, 155, 832, 864],
                }
            )
        else:
            out.update(
                {
                    "name": "Launch 檔案總管",
                    "value": "",
                    "control_type": "hyperlink",
                    "bbox": [882, 559, 114, 111],
                }
            )

    patch_package_global(monkeypatch, mod, "_apply_efp_leaf_fields", fake_apply)
    patch_package_global(
        monkeypatch,
        mod,
        "_efp_point_children_and_promote",
        lambda _a, _e, _x, _y: (
            tile,
            [
                {
                    "name": "Launch 檔案總管",
                    "value": "",
                    "control_type": "hyperlink",
                    "bbox": [882, 559, 114, 111],
                }
            ],
        ),
    )
    patch_package_global(monkeypatch, mod, "_com_release", lambda ptr: released.append(ptr))

    out = mod._promote_weak_efp_leaf_element_if_needed(None, host, 940, 591)
    assert out is tile
    assert host in released


def test_promote_weak_efp_leaf_element_if_needed_keeps_usable_leaf(
    monkeypatch,
) -> None:
    from src.recorder import uia_probe as mod

    leaf_el = object()
    promote_calls: list[tuple] = []

    def fake_apply(out, element, automation=None):
        out.clear()
        out.update(
            {
                "name": "Launch 檔案總管",
                "value": "",
                "control_type": "hyperlink",
                "bbox": [882, 559, 114, 111],
            }
        )

    patch_package_global(monkeypatch, mod, "_apply_efp_leaf_fields", fake_apply)
    patch_package_global(
        monkeypatch,
        mod,
        "_efp_point_children_and_promote",
        lambda *a, **k: promote_calls.append((a, k)) or (None, []),
    )

    out = mod._promote_weak_efp_leaf_element_if_needed(None, leaf_el, 940, 591)
    assert out is leaf_el
    assert promote_calls == []


def test_usable_efp_leaf_skips_point_child_drill() -> None:
    leaf = {
        "name": "G8",
        "value": "",
        "control_type": "data_item",
        "bbox": [466, 477, 72, 22],
    }
    # Impl only drills when opens_uia_hub is false; usable leaves skip.
    assert efp_payload_opens_uia_hub(leaf) is True
    assert not efp_payload_opens_uia_hub(
        {
            "name": "CoreInput",
            "control_type": "input",
            "bbox": [500, 155, 832, 864],
        }
    )


def test_select_uia_field_clip_picks_smallest_containing_caret() -> None:
    from src.recorder.uia_probe import select_uia_field_clip_containing_point

    caret = (150, 100)
    outer = (50, 50, 400, 200)
    inner = (100, 80, 220, 120)
    other = (500, 80, 600, 120)

    def _enumerate(_hwnd: int):
        return [outer, inner, other]

    chosen = select_uia_field_clip_containing_point(
        caret,
        root_hwnd=1,
        enumerate_fn=_enumerate,
        focused_rect_fn=lambda: None,
        window_screen_xywh=(0, 0, 800, 600),
    )
    assert chosen == inner


def test_select_uia_field_clip_rejects_window_sized_document() -> None:
    from src.recorder.uia_probe import select_uia_field_clip_containing_point

    caret = (400, 300)
    sheet = (0, 0, 800, 600)  # whole window Document

    chosen = select_uia_field_clip_containing_point(
        caret,
        root_hwnd=1,
        enumerate_fn=lambda _hwnd: [sheet],
        focused_rect_fn=lambda: None,
        window_screen_xywh=(0, 0, 800, 600),
    )
    assert chosen is None


def test_select_uia_field_clip_includes_focused_edit() -> None:
    from src.recorder.uia_probe import select_uia_field_clip_containing_point

    caret = (120, 90)
    focused = (100, 80, 300, 110)

    chosen = select_uia_field_clip_containing_point(
        caret,
        root_hwnd=1,
        enumerate_fn=lambda _hwnd: [],
        focused_rect_fn=lambda: focused,
        window_screen_xywh=(0, 0, 800, 600),
    )
    assert chosen == focused


def test_sample_uia_ocr_clip_rect_skips_wide_focus() -> None:
    from src.recorder.uia_probe import sample_uia_ocr_clip_rect

    calls: list[tuple[int, int]] = []

    def _select(caret_xy, **_kwargs):
        calls.append(caret_xy)
        return (10, 20, 30, 40)

    assert (
        sample_uia_ocr_clip_rect(
            caret_xy=(50, 50),
            focus_rect=(10, 40, 400, 70),  # wide field, not caret-thin
            select_fn=_select,
        )
        is None
    )
    assert calls == []

    assert sample_uia_ocr_clip_rect(
        caret_xy=(50, 50),
        focus_rect=(50, 40, 51, 60),
        select_fn=_select,
    ) == (10, 20, 30, 40)
    assert calls == [(50, 50)]


def test_walk_visit_score_prefers_near_cursor_and_penalizes_offscreen() -> None:
    from src.recorder.uia_probe import (
        chebyshev_distance_point_to_xyxy,
        walk_visit_score,
    )

    clip = (0, 0, 1000, 1000)
    near = (90, 90, 110, 110)
    far = (800, 800, 820, 820)
    off = (2000, 2000, 2010, 2010)
    cursor = (100, 100)
    assert chebyshev_distance_point_to_xyxy(100, 100, near) == 0
    assert walk_visit_score(near, clip=clip, cursor_xy=cursor) < walk_visit_score(
        far, clip=clip, cursor_xy=cursor
    )
    assert walk_visit_score(off, clip=clip, cursor_xy=cursor) > walk_visit_score(
        far, clip=clip, cursor_xy=cursor
    )
    assert walk_visit_score(None, clip=clip, cursor_xy=cursor) > walk_visit_score(
        off, clip=clip, cursor_xy=cursor
    )


def test_budgeted_priority_walk_stops_on_max_hits_near_cursor_first() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    # Flat siblings under an implicit root: ids 0..4 with bboxes left-to-right.
    boxes = {
        0: (0, 0, 10, 10),
        1: (100, 0, 110, 10),
        2: (200, 0, 210, 10),
        3: (300, 0, 310, 10),
        4: (400, 0, 410, 10),
    }
    children = {n: [] for n in boxes}
    matched: list[int] = []
    released: list[int] = []

    result = run_budgeted_priority_walk(
        list(boxes.keys()),
        node_bbox=lambda n: boxes[n],
        node_matches=lambda _n: True,
        on_match=lambda n: matched.append(n),
        node_children=lambda n: list(children[n]),
        release_node=lambda n: released.append(n),
        clip=(0, 0, 1000, 1000),
        cursor_xy=(205, 5),
        budgets=WalkBudgets(
            max_hits=2,
            max_nodes=100,
            max_seconds=5.0,
            max_children_per_parent=80,
        ),
    )
    assert result.truncated is True
    assert result.stop_reason == "max_hits"
    assert result.hits == 2
    assert matched[0] == 2  # closest to cursor
    assert set(released) == set(boxes.keys())


def test_budgeted_priority_walk_stops_on_max_nodes() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    boxes = {i: (i * 10, 0, i * 10 + 5, 5) for i in range(10)}
    matched: list[int] = []

    result = run_budgeted_priority_walk(
        list(boxes.keys()),
        node_bbox=lambda n: boxes[n],
        node_matches=lambda _n: False,
        on_match=lambda n: matched.append(n),
        node_children=lambda _n: [],
        release_node=lambda _n: None,
        clip=(0, 0, 1000, 1000),
        cursor_xy=None,
        budgets=WalkBudgets(
            max_hits=500,
            max_nodes=3,
            max_seconds=5.0,
            max_children_per_parent=80,
        ),
    )
    assert result.truncated is True
    assert result.stop_reason == "max_nodes"
    assert result.nodes == 3
    assert matched == []


def test_budgeted_priority_walk_sibling_cap_keeps_nearest_children() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    # Root seed is parent 0; it expands to many children. Cap keeps 2 nearest.
    boxes = {
        0: (0, 0, 500, 500),
        1: (10, 10, 20, 20),
        2: (100, 10, 110, 20),
        3: (200, 10, 210, 20),
        4: (300, 10, 310, 20),
    }
    children = {
        0: [1, 2, 3, 4],
        1: [],
        2: [],
        3: [],
        4: [],
    }
    matched: list[int] = []
    visited: list[int] = []

    def _on_match(n: int) -> None:
        matched.append(n)

    def _release(n: int) -> None:
        visited.append(n)

    result = run_budgeted_priority_walk(
        [0],
        node_bbox=lambda n: boxes[n],
        node_matches=lambda n: n != 0,
        on_match=_on_match,
        node_children=lambda n: list(children[n]),
        release_node=_release,
        clip=(0, 0, 1000, 1000),
        cursor_xy=(15, 15),
        budgets=WalkBudgets(
            max_hits=50,
            max_nodes=50,
            max_seconds=5.0,
            max_children_per_parent=2,
        ),
    )
    assert result.truncated is False
    assert result.stop_reason == "complete"
    assert set(matched) == {1, 2}
    # Dropped siblings are released without becoming matches.
    assert 3 not in matched and 4 not in matched
    assert set(visited) >= {0, 1, 2, 3, 4}


def test_budgeted_priority_walk_stops_on_max_seconds() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    boxes = {i: (i, 0, i + 1, 1) for i in range(5)}
    ticks = {"t": 0.0}

    def _clock() -> float:
        # Advance past budget after the first visit check inside the loop.
        ticks["t"] += 1.0
        return float(ticks["t"])

    result = run_budgeted_priority_walk(
        list(boxes.keys()),
        node_bbox=lambda n: boxes[n],
        node_matches=lambda _n: True,
        on_match=lambda _n: None,
        node_children=lambda _n: [],
        release_node=lambda _n: None,
        clip=(0, 0, 100, 100),
        cursor_xy=None,
        budgets=WalkBudgets(
            max_hits=500,
            max_nodes=500,
            max_seconds=0.5,
            max_children_per_parent=80,
        ),
        clock=_clock,
    )
    assert result.truncated is True
    assert result.stop_reason == "max_seconds"


def test_uia_worker_call_runs_and_is_reentrant() -> None:
    from src.recorder.uia_thread import uia_call, uia_worker_is_current_thread

    marker: list[bool] = []

    def _inner() -> str:
        marker.append(uia_worker_is_current_thread())
        return "ok"

    def _outer() -> str:
        assert uia_worker_is_current_thread()
        return uia_call(_inner, timeout_s=2.5) or ""

    assert uia_call(_outer, timeout_s=2.5) == "ok"
    assert marker == [True]


def test_default_walk_budgets_match_short_limits() -> None:
    from src.recorder.uia_probe import (
        WalkBudgets,
        _SNAPSHOT_UIA_ENRICH_TIMEOUT_S,
        _SNAPSHOT_UIA_TIMEOUT_S,
    )

    budgets = WalkBudgets()
    assert budgets.max_hits == 500
    assert budgets.max_nodes == 4000
    assert budgets.max_seconds == 5.0
    assert _SNAPSHOT_UIA_TIMEOUT_S == 5.5
    assert _SNAPSHOT_UIA_ENRICH_TIMEOUT_S == 15.0


def test_default_walk_budgets_reads_agent_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import default_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 10.0, "max_hits": 350, "max_nodes": 2500},
    )
    budgets = default_walk_budgets()
    assert budgets.max_seconds == 10.0
    assert budgets.max_hits == 350
    assert budgets.max_nodes == 2500


def test_hover_walk_budgets_cap_below_settle_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import hover_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 30.0, "max_hits": 2000, "max_nodes": 20000},
    )
    monkeypatch.setattr(
        "src.common.settings.findall_hover_settings",
        lambda: {
            "max_seconds": 2.0,
            "max_hits": 120,
            "max_nodes": 1000,
            "roi_half_px": 400,
        },
    )
    budgets = hover_walk_budgets()
    assert budgets.max_hits == 120
    assert budgets.max_nodes == 1000
    assert budgets.max_seconds == 2.0


def test_hover_walk_budgets_respect_lower_settle_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import hover_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 1.5, "max_hits": 80, "max_nodes": 500},
    )
    monkeypatch.setattr(
        "src.common.settings.findall_hover_settings",
        lambda: {
            "max_seconds": 2.0,
            "max_hits": 120,
            "max_nodes": 1000,
            "roi_half_px": 400,
        },
    )
    budgets = hover_walk_budgets()
    assert budgets.max_hits == 80
    assert budgets.max_nodes == 500
    assert budgets.max_seconds == 1.5


def test_hover_walk_budgets_use_hover_settings(monkeypatch) -> None:
    from src.recorder.uia_probe import hover_cursor_roi_half_px, hover_walk_budgets

    monkeypatch.setattr(
        "src.common.settings.findall_walk_settings",
        lambda: {"max_seconds": 10.0, "max_hits": 500, "max_nodes": 4000},
    )
    monkeypatch.setattr(
        "src.common.settings.findall_hover_settings",
        lambda: {
            "max_seconds": 1.25,
            "max_hits": 60,
            "max_nodes": 450,
            "roi_half_px": 275,
        },
    )
    budgets = hover_walk_budgets()
    assert budgets.max_hits == 60
    assert budgets.max_nodes == 450
    assert budgets.max_seconds == 1.25
    assert hover_cursor_roi_half_px() == 275


def test_cursor_roi_clip_xyxy_clamps_to_root() -> None:
    from src.recorder.uia_probe import cursor_roi_clip_xyxy

    roi = cursor_roi_clip_xyxy(
        (100, 100),
        half_px=50,
        clamp_to=(80, 80, 120, 120),
    )
    assert roi == (80, 80, 120, 120)


def test_budgeted_priority_walk_skips_children_outside_clip() -> None:
    from src.recorder.uia_probe import WalkBudgets, run_budgeted_priority_walk

    boxes = {
        0: (0, 0, 20, 20),
        1: (5, 5, 10, 10),  # inside clip
        2: (500, 500, 510, 510),  # outside clip — should not enqueue
    }
    children = {0: [1, 2], 1: [], 2: []}
    matched: list[int] = []
    released: list[int] = []

    result = run_budgeted_priority_walk(
        [0],
        node_bbox=lambda n: boxes[n],
        node_matches=lambda n: n != 0,
        on_match=lambda n: matched.append(n),
        node_children=lambda n: list(children[n]),
        release_node=lambda n: released.append(n),
        clip=(0, 0, 50, 50),
        cursor_xy=(8, 8),
        budgets=WalkBudgets(
            max_hits=50,
            max_nodes=50,
            max_seconds=5.0,
            max_children_per_parent=80,
        ),
    )
    assert result.stop_reason == "complete"
    assert matched == [1]
    assert 2 in released
    assert 2 not in matched


def test_snapshot_uia_hover_subtree_uses_hover_budgets_and_roi(monkeypatch) -> None:
    from src.recorder import uia_probe as uia

    captured: dict = {}

    def _fake_snap(hwnd, **kwargs):
        captured.update(kwargs)
        captured["hwnd"] = hwnd
        return {"window": [0, 0, 10, 10], "inputs": [], "scrollbars": [], "texts": []}

    patch_package_global(monkeypatch, uia, "snapshot_uia_screen", _fake_snap)
    patch_package_global(
        monkeypatch,
        uia,
        "hover_walk_budgets",
        lambda: uia.WalkBudgets(
            max_hits=120, max_nodes=1000, max_seconds=2.0, max_children_per_parent=80
        ),
    )
    patch_package_global(monkeypatch, uia, "hover_cursor_roi_half_px", lambda: 400)
    out = uia.snapshot_uia_hover_subtree(55, 100, 200)
    assert out is not None
    assert captured["hwnd"] == 55
    assert captured["cursor_xy"] == (100, 200)
    assert captured["wait"] is False
    assert captured["cursor_roi_half_px"] == 400
    assert captured["budgets"].max_hits == 120
    assert captured["budgets"].max_nodes == 1000
    assert captured["budgets"].max_seconds == 2.0


def test_snapshot_uia_timeouts_derived_from_budgets() -> None:
    from src.recorder.uia_probe import (
        WalkBudgets,
        snapshot_uia_timeouts_for_budgets,
    )

    budgets = WalkBudgets(max_seconds=10.0, max_hits=300, max_nodes=2000)
    assert snapshot_uia_timeouts_for_budgets(budgets, enrich=False) == 10.5
    assert snapshot_uia_timeouts_for_budgets(budgets, enrich=True) == 20.0
    short = WalkBudgets(max_seconds=5.0, max_hits=500, max_nodes=4000)
    assert snapshot_uia_timeouts_for_budgets(short, enrich=True) == 15.0


def test_snapshot_uia_screen_wait_false_skips_when_busy() -> None:
    from src.recorder import uia_probe as uia

    assert uia._SNAPSHOT_FINDALL_LOCK.acquire(blocking=False)
    try:
        assert uia.snapshot_uia_screen(1, wait=False) is None
        assert uia.snapshot_uia_hover_subtree(1, 10, 20) is None
    finally:
        uia._SNAPSHOT_FINDALL_LOCK.release()


def test_uia_text_element_at_point_marshals_impl(monkeypatch) -> None:
    from src.recorder import uia_probe as uia_mod
    from src.recorder.uia_probe import (
        _uia_text_element_at_point_impl,
        uia_text_element_at_point,
    )

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    expected = ("Label", (10, 20, 30, 40), "text", "Label", "")
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _uia_text_element_at_point_impl
        assert args == (11, 22)
        return expected

    monkeypatch.setattr("src.recorder.uia_thread.uia_call", fake_uia_call)
    assert uia_text_element_at_point(11, 22) == expected
    assert len(calls) == 1


def test_uia_focused_element_snapshot_marshals_impl(monkeypatch) -> None:
    from src.recorder import uia_probe as uia_mod
    from src.recorder.uia_probe import (
        _uia_focused_element_snapshot_impl,
        uia_focused_element_snapshot,
    )

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    expected = {"name": "Docs", "bbox": [1, 2, 3, 4], "control_type": "tree_item"}
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _uia_focused_element_snapshot_impl
        assert args == ()
        return expected

    monkeypatch.setattr("src.recorder.uia_thread.uia_call", fake_uia_call)
    assert uia_focused_element_snapshot() == expected
    assert len(calls) == 1


def test_enumerate_ocr_clip_field_screen_xyxy_marshals_impl(monkeypatch) -> None:
    from src.recorder import uia_probe as uia_mod
    from src.recorder.uia_probe import (
        _enumerate_ocr_clip_field_screen_xyxy_impl,
        enumerate_ocr_clip_field_screen_xyxy,
    )

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    expected = [(10, 20, 30, 40), (50, 60, 70, 80)]
    calls: list[tuple] = []

    def fake_uia_call(fn, *args, timeout_s=2.5):
        calls.append((fn, args, timeout_s))
        assert fn is _enumerate_ocr_clip_field_screen_xyxy_impl
        assert args == (99,)
        return expected

    monkeypatch.setattr("src.recorder.uia_thread.uia_call", fake_uia_call)
    assert enumerate_ocr_clip_field_screen_xyxy(99) == expected
    assert len(calls) == 1


def test_parents_chains_agree_single_mismatch_with_strong_deeper_anchor() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    recorded_search = [
        {
            "control_type": "hyperlink",
            "name": "Top apps",
            "automation_id": "LocalTopApps56dfd24d807868",
        },
        {"control_type": "pane", "automation_id": "root"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "搜尋",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    live_search = [
        {
            "control_type": "hyperlink",
            "name": "熱門應用程式",
            "automation_id": "LocalTopAppsddfe65f49eaf28",
        },
        {"control_type": "pane", "automation_id": "root"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "搜尋",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    # Exact Step 16 SearchHost case: localized + dynamic-id hyperlink wrapper
    # backed by pane(root) + document("搜尋", RootWebArea).
    assert parents_chains_agree(recorded_search, live_search)

    # Backed by matching automation_id + control_type alone when live stops early.
    assert parents_chains_agree(recorded_search, live_search[:2])

    # Mismatched control_type on the volatile wrapper must still reject.
    live_wrong_ct = [
        {
            "control_type": "button",
            "name": "熱門應用程式",
            "automation_id": "LocalTopAppsddfe65f49eaf28",
        },
        *live_search[1:],
    ]
    assert not parents_chains_agree(recorded_search, live_wrong_ct)

    # Item-level discriminators (tree_item, list_item, ...) must never tolerate
    # a mismatch even with a strong deeper anchor.
    assert not parents_chains_agree(
        [
            {"control_type": "list_item", "name": "Row 1"},
            {"control_type": "window", "name": "Main Window"},
        ],
        [
            {"control_type": "list_item", "name": "Row 2"},
            {"control_type": "window", "name": "Main Window"},
        ],
    )
    # Sibling combo identity is not a volatile wrapper. 保管人 Open must not
    # agree with 放置部門 Open just because the later form panes match.
    assert not parents_chains_agree(
        [
            {"control_type": "combo_box"},
            {
                "control_type": "combo_box",
                "name": "保管人|ComboBox|txt_PC_Custodian",
                "automation_id": "txt_PC_Custodian",
            },
            {"control_type": "pane", "automation_id": "EditPanel"},
            {"name": "編輯電腦資產"},
        ],
        [
            {"control_type": "combo_box"},
            {
                "control_type": "combo_box",
                "name": "放置部門|ComboBox|txt_PC_OU",
                "automation_id": "txt_PC_OU",
            },
            {"control_type": "pane", "automation_id": "EditPanel"},
            {"name": "編輯電腦資產"},
        ],
    )

    # Single-node chain or Desktop-root-only tail has no strong deeper anchor.
    assert not parents_chains_agree(
        [{"control_type": "hyperlink", "name": "Top apps"}],
        [{"control_type": "hyperlink", "name": "熱門應用程式"}],
    )
    assert not parents_chains_agree(
        [
            {"control_type": "hyperlink", "name": "Top apps"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
        [
            {"control_type": "hyperlink", "name": "熱門應用程式"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
    )

    # Two mismatched ancestors must reject.
    live_two_mismatches = [
        live_search[0],
        {"control_type": "pane", "automation_id": "root"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "Other Page",
            "automation_id": "RootWebArea",
        },
    ]
    assert not parents_chains_agree(recorded_search, live_two_mismatches)


def test_parents_chains_agree_skips_extra_live_generic_wrappers() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    # Expanded YouTube guide「更多」: live inserts header-entry/header/guide
    # generic groups before the document node that the recorded chain has
    # earlier; skipping the extra unnamed wrappers must realign, not reject.
    recorded = [
        {"control_type": "group"},
        {"control_type": "group"},
        {"control_type": "group"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "weather - YouTube",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    live_expanded = [
        {"control_type": "group", "automation_id": "header-entry"},
        {"control_type": "group", "automation_id": "header"},
        {"control_type": "group", "automation_id": "guide"},
        {"control_type": "group"},
        {"control_type": "group"},
        {
            "control_type": "document",
            "name": "weather - YouTube",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    assert parents_chains_agree(recorded, live_expanded)

    # A genuinely different document still rejects after the skipped wrappers.
    live_other_doc = [
        *live_expanded[:-2],
        {
            "control_type": "document",
            "name": "Other - YouTube",
            "automation_id": "RootWebArea",
        },
        {"control_type": "pane"},
    ]
    assert not parents_chains_agree(recorded, live_other_doc)


def test_parents_chains_agree_tolerates_generic_list_row_after_agreed_parent() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    recorded_header = [
        {"control_type": "group", "name": "Column Headers"},
        {"control_type": "tree_item", "name": "清單 row 1"},
        {"automation_id": "grid_PC"},
        {"control_type": "pane", "automation_id": "wmPanel_PC"},
        {"control_type": "pane", "automation_id": "panel_PC"},
    ]
    live_header = [
        {"control_type": "group", "name": "Column Headers"},
        {"control_type": "tree_item", "name": "清單 row 5"},
        {"automation_id": "grid_PC"},
        {"control_type": "pane", "automation_id": "wmPanel_PC"},
        {"control_type": "pane", "automation_id": "panel_PC"},
    ]
    # Full chain, 4-node chain, and truncated 2-node synth climb all agree.
    assert parents_chains_agree(recorded_header, live_header)
    assert parents_chains_agree(recorded_header, live_header[:4])
    assert parents_chains_agree(recorded_header, live_header[:2])

    # Immediate row parent (no agreed usable ancestor before it) must still reject.
    assert not parents_chains_agree(
        [
            {"control_type": "tree_item", "name": "清單 row 1"},
            {"automation_id": "grid_PC"},
            {"control_type": "pane", "automation_id": "wmPanel_PC"},
        ],
        [
            {"control_type": "tree_item", "name": "清單 row 5"},
            {"automation_id": "grid_PC"},
            {"control_type": "pane", "automation_id": "wmPanel_PC"},
        ],
    )

    # Conflicting deeper automation_id after generic row mismatch must reject.
    live_wrong_grid = [
        {"control_type": "group", "name": "Column Headers"},
        {"control_type": "tree_item", "name": "清單 row 5"},
        {"automation_id": "grid_Other"},
        {"control_type": "pane", "automation_id": "wmPanel_PC"},
    ]
    assert not parents_chains_agree(recorded_header, live_wrong_grid)

    # Non-generic tree_item names must still reject even after Column Headers.
    assert not parents_chains_agree(
        [
            {"control_type": "group", "name": "Column Headers"},
            {"control_type": "tree_item", "name": "工程部 (12)"},
            {"automation_id": "grid_PC"},
        ],
        [
            {"control_type": "group", "name": "Column Headers"},
            {"control_type": "tree_item", "name": "研發部 (0)"},
            {"automation_id": "grid_PC"},
        ],
    )


def test_parents_chains_agree_tolerates_top_level_window_app_suffix_match() -> None:
    from src.recorder.uia_probe import parents_chains_agree

    recorded_notepad = [
        {"automation_id": "MenuBar"},
        {"control_type": "pane"},
        {"control_type": "pane"},
        {"name": "*123456789下午 0150 20261223 - 記事本"},
        {"control_type": "pane", "name": "桌面 1"},
    ]
    live_notepad = [
        {"automation_id": "MenuBar"},
        {"control_type": "pane"},
        {"control_type": "pane"},
        {"name": "*123456789下午 0154 20261223 - 記事本"},
        {"control_type": "pane", "name": "桌面 1"},
    ]
    assert parents_chains_agree(recorded_notepad, live_notepad)

    # Different app suffix must still reject.
    live_other_app = [
        {"automation_id": "MenuBar"},
        {"control_type": "pane"},
        {"control_type": "pane"},
        {"name": "*123456789下午 0154 20261223 - Word"},
        {"control_type": "pane", "name": "桌面 1"},
    ]
    assert not parents_chains_agree(recorded_notepad, live_other_app)

    # Non-window node sharing a " - " suffix must still reject.
    assert not parents_chains_agree(
        [
            {"control_type": "list_item", "name": "Item A - 記事本"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
        [
            {"control_type": "list_item", "name": "Item B - 記事本"},
            {"control_type": "pane", "name": "桌面 1"},
        ],
    )


def test_parents_chain_and_leaf_meta_at_point_promote_weak_efp_host(
    monkeypatch,
) -> None:
    import ctypes
    from src.recorder import uia_probe as uia_mod

    class _FakeOle32:
        def CoInitializeEx(self, _reserved, _coinit):
            return uia_mod._S_FALSE

        def CoCreateInstance(self, _clsid, _outer, _ctx, _iid, out_ptr):
            out_ptr._obj.value = 111
            return uia_mod._S_OK

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    monkeypatch.setattr(
        ctypes,
        "windll",
        type("W", (), {"ole32": _FakeOle32()})(),
        raising=False,
    )
    patch_package_global(monkeypatch, uia_mod, "_guid_from_string", lambda _s: ctypes.c_int(0))
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _ptr: None)

    raw_host = ctypes.c_void_p(222)
    promoted_leaf = ctypes.c_void_p(333)
    promote_calls: list[tuple[int, int, int]] = []

    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_from_point",
        lambda _auto, x, y: raw_host,
    )

    def fake_promote(_auto, el, x, y):
        promote_calls.append((int(el.value), int(x), int(y)))
        return promoted_leaf

    patch_package_global(
        monkeypatch,
        uia_mod, "_promote_weak_efp_leaf_element_if_needed", fake_promote
    )

    seen_chain_el: list[int] = []

    def fake_parents_chain(_auto, el):
        seen_chain_el.append(int(el.value))
        return [{"control_type": "hyperlink", "name": "熱門應用程式"}]

    patch_package_global(monkeypatch, uia_mod, "_element_parents_chain", fake_parents_chain)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_control_type",
        lambda el: 50005 if int(el.value) == 333 else 50033,
    )
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_element_toggle_state",
        lambda el: "on" if int(el.value) == 333 else None,
    )

    chain = uia_mod._parents_chain_at_point_impl(940, 629)
    meta = uia_mod._efp_leaf_meta_at_point_impl(940, 629)

    assert chain == [{"control_type": "hyperlink", "name": "熱門應用程式"}]
    assert seen_chain_el == [333]
    assert meta == {"control_type": "hyperlink", "toggle_state": "on"}
    assert promote_calls == [(222, 940, 629), (222, 940, 629)]


def test_promote_efp_same_bbox_named_wrapper_opens_hub() -> None:
    from src.recorder.uia_probe import (
        efp_payload_opens_uia_hub,
        promote_efp_same_bbox_named_wrapper,
    )

    for field_name, bbox in (
        ("財產編號|Textbox|txt_PC_AssetSN", [215, 274, 1353, 21]),
        ("機殼序號|Textbox|txt_PC_CaseSN", [215, 309, 1353, 21]),
        ("機型廠牌|Textbox|txt_Define4", [215, 554, 1353, 21]),
    ):
        payload = _unlabeled_textbox_wrapper_efp(name=field_name, bbox=bbox)
        assert efp_payload_opens_uia_hub(payload) is False
        assert promote_efp_same_bbox_named_wrapper(payload) is True
        assert payload["name"] == field_name
        assert payload["control_type"] == "input"
        assert payload["bbox"] == bbox
        assert payload["parents"][0]["name"] == field_name
        assert payload["efp_host"]["control_type"] == "tree_item"
        assert efp_payload_opens_uia_hub(payload) is True
        assert promote_efp_same_bbox_named_wrapper(payload) is False
        assert payload["name"] == field_name


def test_promote_efp_same_bbox_named_wrapper_allows_one_pixel_drift() -> None:
    from src.recorder.uia_probe import promote_efp_same_bbox_named_wrapper

    payload = _unlabeled_textbox_wrapper_efp(
        parent_bbox=[216, 273, 1353, 22],
    )
    assert promote_efp_same_bbox_named_wrapper(payload) is True
    payload = _unlabeled_textbox_wrapper_efp(
        parent_bbox=[217, 274, 1353, 21],
    )
    assert promote_efp_same_bbox_named_wrapper(payload) is False


def test_promote_efp_same_bbox_named_wrapper_rejects_larger_hosts() -> None:
    from src.recorder.uia_probe import promote_efp_same_bbox_named_wrapper

    payload = _unlabeled_textbox_wrapper_efp()
    payload["parents"] = [
        {
            "control_type": "pane",
            "automation_id": "EditPanel",
            "name": "編輯電腦資產|Textbox|panel",
            "bbox": [115, 134, 1531, 649],
        }
    ]
    assert promote_efp_same_bbox_named_wrapper(payload) is False

    grid = {
        "name": "電腦名稱",
        "value": "SERVER2019-L",
        "bbox": [446, 271, 130, 22],
        "control_type": "data_item",
        "parents": [
            {
                "control_type": "tree_item",
                "name": "清單 row 8",
                "bbox": [406, 270, 1330, 24],
            }
        ],
    }
    assert promote_efp_same_bbox_named_wrapper(grid) is False

    window = _unlabeled_textbox_wrapper_efp()
    window["parents"] = [
        {
            "control_type": "window",
            "name": "編輯電腦資產|Textbox|wm",
            "bbox": [215, 274, 1353, 21],
        }
    ]
    assert promote_efp_same_bbox_named_wrapper(window) is False


def test_promote_efp_same_bbox_named_wrapper_skips_open_combo_and_empty_name() -> None:
    from src.recorder.uia_probe import promote_efp_same_bbox_named_wrapper

    combo = {
        "name": "",
        "value": "Lannie",
        "bbox": [215, 204, 1349, 21],
        "control_type": "combo_box",
        "parents": [
            {
                "control_type": "combo_box",
                "name": "保管人|ComboBox|txt_PC_Custodian",
                "bbox": [215, 204, 1349, 21],
            }
        ],
    }
    assert promote_efp_same_bbox_named_wrapper(combo) is False
    assert combo.get("name") == ""
    assert combo["value"] == "Lannie"

    unnamed = _unlabeled_textbox_wrapper_efp(name="")
    unnamed["parents"][0]["name"] = ""
    assert promote_efp_same_bbox_named_wrapper(unnamed) is False


def test_promote_efp_same_bbox_named_wrapper_promotes_hyperlink_parent() -> None:
    """Chrome menu row: unnamed group leaf under a same-bbox hyperlink parent.

    Shape from recording_20261223_005509 event_011: the leaf is an unnamed
    ``group``, its only point-child is a same-bbox ``group`` named ``設定``,
    and the immediate parent is a ``hyperlink`` (``設定`` / ``endpoint``) at
    the identical bbox. The parent itself qualifies as a usable labeled
    leaf, so the wrapper promote lends its Name/control_type and the leaf
    opens the UIA hub instead of falling back to YOLO+OCR.
    """
    from src.recorder.uia_probe import (
        efp_payload_opens_uia_hub,
        promote_efp_same_bbox_named_wrapper,
    )

    bbox = [3376, 936, 345, 48]
    payload = {
        "bbox": list(bbox),
        "control_type": "group",
        "parents": [
            {
                "control_type": "hyperlink",
                "name": "設定",
                "automation_id": "endpoint",
                "bbox": list(bbox),
            }
        ],
        "efp_host": {"control_type": "group", "bbox": list(bbox)},
        "children": [
            {
                "name": "設定",
                "value": "",
                "bbox": list(bbox),
                "control_type": "group",
            }
        ],
    }
    assert efp_payload_opens_uia_hub(payload) is False
    assert promote_efp_same_bbox_named_wrapper(payload) is True
    assert payload["name"] == "設定"
    assert payload["control_type"] == "hyperlink"
    assert payload["bbox"] == bbox
    assert payload["efp_host"]["control_type"] == "group"
    assert efp_payload_opens_uia_hub(payload) is True
    # Already-open leaves are unchanged on a second pass.
    assert promote_efp_same_bbox_named_wrapper(payload) is False
    assert payload["name"] == "設定"
    assert payload["control_type"] == "hyperlink"


def test_promote_efp_same_bbox_named_wrapper_usable_leaf_parent_types() -> None:
    """Other usable-leaf parents (button/menu_item) promote; drift/larger do not."""
    from src.recorder.uia_probe import (
        efp_payload_opens_uia_hub,
        promote_efp_same_bbox_named_wrapper,
    )

    bbox = [100, 200, 120, 32]

    def _group_leaf(parent: dict) -> dict:
        return {"bbox": list(bbox), "control_type": "group", "parents": [parent]}

    for parent_type, parent_name in (("button", "確定"), ("menu_item", "設定")):
        payload = _group_leaf(
            {
                "control_type": parent_type,
                "name": parent_name,
                "bbox": list(bbox),
            }
        )
        assert efp_payload_opens_uia_hub(payload) is False
        assert promote_efp_same_bbox_named_wrapper(payload) is True
        assert payload["name"] == parent_name
        assert payload["control_type"] == parent_type
        assert efp_payload_opens_uia_hub(payload) is True

    # Parent bbox drifted by 2px: no longer the same wrapper row.
    drifted = _group_leaf(
        {
            "control_type": "hyperlink",
            "name": "設定",
            "automation_id": "endpoint",
            "bbox": [bbox[0] + 2, bbox[1], bbox[2], bbox[3]],
        }
    )
    assert promote_efp_same_bbox_named_wrapper(drifted) is False

    # Larger hyperlink host covering the leaf must not steal the click.
    larger = _group_leaf(
        {
            "control_type": "hyperlink",
            "name": "設定",
            "automation_id": "endpoint",
            "bbox": [bbox[0], bbox[1], bbox[2] + 80, bbox[3]],
        }
    )
    assert promote_efp_same_bbox_named_wrapper(larger) is False
    assert not efp_payload_opens_uia_hub(larger)


def test_uia_text_element_at_point_promotes_same_bbox_wrapper(monkeypatch) -> None:
    import ctypes
    from src.recorder import uia_probe as uia_mod

    class _FakeOle32:
        def CoInitializeEx(self, _reserved, _coinit):
            return uia_mod._S_FALSE

        def CoCreateInstance(self, _clsid, _outer, _ctx, _iid, out_ptr):
            out_ptr._obj.value = 111
            return uia_mod._S_OK

    patch_package_global(monkeypatch, uia_mod, "os", type("O", (), {"name": "nt"})())
    monkeypatch.setattr(
        ctypes,
        "windll",
        type("W", (), {"ole32": _FakeOle32()})(),
        raising=False,
    )
    patch_package_global(monkeypatch, uia_mod, "_guid_from_string", lambda _s: ctypes.c_int(0))
    patch_package_global(monkeypatch, uia_mod, "_com_release", lambda _ptr: None)
    leaf = ctypes.c_void_p(222)
    patch_package_global(monkeypatch, uia_mod, "_element_from_point", lambda _auto, _x, _y: leaf)
    patch_package_global(
        monkeypatch,
        uia_mod,
        "_promote_weak_efp_leaf_element_if_needed",
        lambda _a, el, _x, _y: el,
    )

    def fake_apply(out, _element, _automation=None):
        out.clear()
        out.update(_unlabeled_textbox_wrapper_efp())

    patch_package_global(monkeypatch, uia_mod, "_apply_efp_leaf_fields", fake_apply)
    hit = uia_mod._uia_text_element_at_point_impl(500, 285)
    assert hit == (
        "財產編號|Textbox|txt_PC_AssetSN",
        (215, 274, 1353, 21),
        "input",
        "財產編號|Textbox|txt_PC_AssetSN",
        "",
    )
