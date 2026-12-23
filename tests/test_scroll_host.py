"""Recorded ``scroll_host``: matcher, capture propagation, replay host/fallback."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.recorder import scroll_host as sh
from package_patch import patch_package_global


def _host(**extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "control_type": "pane",
        "automation_id": "ItemsViewPane",
        "class_name": "UIItemsView",
        "name": "項目檢視",
        "sibling_index": 1,
        "axes": ["vertical"],
        "source": "scroll_pattern",
        "window": {"class_name": "CabinetWClass", "process_name": "explorer.exe"},
        "chain": [
            {"control_type": "pane", "class_name": "ShellTabWindowClass", "sibling_index": 0},
            {"control_type": "window", "class_name": "CabinetWClass"},
        ],
        "chain_complete": True,
    }
    base.update(extra)
    return base


# ---------------------------------------------------------------- matcher


def test_normalize_requires_an_identifying_key() -> None:
    assert sh.normalize_scroll_host(None) is None
    assert sh.normalize_scroll_host({"name": "only a name", "axes": ["vertical"]}) is None
    out = sh.normalize_scroll_host(_host(axes=["horizontal", "vertical", "bogus"]))
    assert out is not None
    assert out["axes"] == ["vertical", "horizontal"]
    assert out["chain_complete"] is True
    assert out["chain"][-1] == {"control_type": "window", "class_name": "CabinetWClass"}


def test_normalize_drops_long_dynamic_names_and_caps_chain() -> None:
    long_name = "x" * (sh.SCROLL_HOST_NAME_MAX_CHARS + 1)
    chain = [{"control_type": "pane", "sibling_index": i} for i in range(20)]
    out = sh.normalize_scroll_host(_host(name=long_name, chain=chain))
    assert out is not None
    assert "name" not in out
    assert len(out["chain"]) == sh.SCROLL_HOST_CHAIN_MAX


def test_score_rejects_other_automation_id_but_tolerates_changed_name() -> None:
    spec = sh.scroll_host_node(_host())
    same = dict(spec, name="常用 (34 個項目)")
    assert sh.score_scroll_node(spec, same) is not None
    other = dict(spec, automation_id="SomethingElse")
    assert sh.score_scroll_node(spec, other) is None
    other_type = dict(spec, control_type="list")
    assert sh.score_scroll_node(spec, other_type) is None
    # Exact name and sibling index only add to the score.
    exact = sh.score_scroll_node(spec, dict(spec))
    drifted = sh.score_scroll_node(spec, dict(spec, name="x", sibling_index=5))
    assert exact is not None and drifted is not None and exact > drifted


def test_pick_unique_best_and_changed_name() -> None:
    host = _host()
    rows = [
        {"control_type": "pane", "automation_id": "Other", "class_name": "UIItemsView"},
        {
            "control_type": "pane",
            "automation_id": "ItemsViewPane",
            "class_name": "UIItemsView",
            "name": "renamed",
            "sibling_index": 1,
        },
    ]
    assert sh.pick_scroll_candidate(host, rows) == 1


def test_pick_ambiguous_returns_none() -> None:
    host = _host(automation_id="", class_name="")
    host.pop("automation_id")
    host.pop("class_name")
    rows = [
        {"control_type": "pane", "sibling_index": 1},
        {"control_type": "pane", "sibling_index": 1},
    ]
    assert sh.pick_scroll_candidate(host, rows) is None
    assert sh.pick_scroll_candidate(host, []) is None


def test_pick_breaks_ties_with_window_relative_bbox() -> None:
    host = _host(rel_bbox=[100, 200, 800, 600])
    host.pop("automation_id")
    host.pop("class_name")
    rows = [
        {"control_type": "pane", "sibling_index": 1, "rel_bbox": [102, 201, 800, 600]},
        {"control_type": "pane", "sibling_index": 1, "rel_bbox": [900, 40, 800, 600]},
    ]
    assert sh.pick_scroll_candidate(host, rows) == 0
    # Two near candidates are still ambiguous.
    rows[1]["rel_bbox"] = [104, 203, 800, 600]
    assert sh.pick_scroll_candidate(host, rows) is None


def test_levels_need_a_chain_that_reaches_the_window() -> None:
    host = sh.normalize_scroll_host(_host())
    assert host is not None
    levels = sh.scroll_host_levels(host)
    assert levels is not None
    # Window root is resolved from its hwnd, so it is not a level.
    assert [lv["control_type"] for lv in levels] == ["pane", "pane"]
    assert levels[0]["class_name"] == "ShellTabWindowClass"
    assert levels[-1]["automation_id"] == "ItemsViewPane"
    truncated = sh.normalize_scroll_host(_host(chain_complete=False))
    assert truncated is not None
    assert sh.scroll_host_levels(truncated) is None


# ------------------------------------------------------- capture / merge


def test_signal_verify_fields_carries_scroll_host() -> None:
    from src.recorder.verify_signals import signal_verify_fields

    host = _host()
    before = {"scroll": {"vertical": 0.0}, "scroll_source": "scroll_pattern"}
    after = {
        "scroll": {"vertical": 40.0},
        "scroll_source": "scroll_pattern",
        "scroll_host": host,
    }
    fields = signal_verify_fields(before, after, kind="scroll")
    assert fields["scroll"] == {"vertical": 40.0}
    assert fields["scroll_host"]["automation_id"] == "ItemsViewPane"
    assert fields["scroll_host"]["chain"][0]["class_name"] == "ShellTabWindowClass"

    # No host, no key (older recordings stay unchanged).
    plain = signal_verify_fields(
        before,
        {"scroll": {"vertical": 40.0}, "scroll_source": "scroll_pattern"},
        kind="scroll",
    )
    assert "scroll_host" not in plain

    # A host for the other axis is not attached to this assertion.
    other_axis = signal_verify_fields(
        before,
        {**after, "scroll_host": _host(axes=["horizontal"])},
        kind="scroll",
    )
    assert "scroll_host" not in other_axis


def test_merge_and_strip_scroll_host_in_capture() -> None:
    from src.recorder.capture import _merge_scroll_into_signals, _without_scroll_fields

    host = _host()
    merged = _merge_scroll_into_signals(
        {"foreground": {"class_name": "x"}},
        {"vertical": 12.0},
        scroll_source="scroll_pattern",
        scroll_host=host,
    )
    assert merged is not None
    assert merged["scroll_host"] == host
    stripped = _without_scroll_fields(merged)
    assert stripped is not None
    assert "scroll_host" not in stripped
    assert "scroll" not in stripped and "scroll_source" not in stripped
    # Replacing the sample without a host drops the stale one.
    replaced = _merge_scroll_into_signals(merged, {"vertical": 1.0}, scroll_source="scroll_pattern")
    assert replaced is not None
    assert "scroll_host" not in replaced


def test_scroll_host_observation_cache_matches_point_and_axes() -> None:
    from src.recorder import verify_signals

    verify_signals._scroll_host_obs.clear()
    try:
        host = _host()
        verify_signals.note_scroll_host_observation((100, 200), host, at=10.0)
        assert verify_signals.latest_scroll_host(
            [(110, 205)], not_before=5.0, not_after=11.0, axes={"vertical"}
        ) == host
        assert (
            verify_signals.latest_scroll_host(
                [(110, 205)], not_before=5.0, not_after=11.0, axes={"horizontal"}
            )
            is None
        )
        assert verify_signals.latest_scroll_host([(900, 900)], not_before=5.0) is None
        assert verify_signals.latest_scroll_host([(110, 205)], not_before=11.0) is None
    finally:
        verify_signals._scroll_host_obs.clear()


def test_collect_scroll_position_host_reports_supplying_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.recorder import verify_signals

    leaf, pane, window = object(), object(), object()
    parents = {id(leaf): pane, id(pane): window, id(window): None}
    patch_package_global(monkeypatch, verify_signals, "_uia_parent", lambda _w, el: parents[id(el)])
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda _el: None)
    patch_package_global(monkeypatch, verify_signals, "_uia_range_value_axis_value", lambda _el: None)
    patch_package_global(monkeypatch, verify_signals, "_uia_range_value_raw", lambda _el: None)
    patch_package_global(monkeypatch, verify_signals, "_uia_value_pattern_axis_value", lambda _el: None)
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_scroll_pattern_percents",
        lambda el: {"vertical": 33.0} if el is pane else None,
    )
    chosen, source, depth, axes = verify_signals._collect_scroll_position_host(
        leaf, object(), 8
    )
    assert chosen == {"vertical": 33.0}
    assert source == verify_signals.SCROLL_SOURCE_SCROLL_PATTERN
    assert depth == 1
    assert axes == ["vertical"]
    # The 2-tuple wrapper is unchanged for existing callers.
    assert verify_signals._collect_scroll_position(leaf, object(), 8) == (
        {"vertical": 33.0},
        verify_signals.SCROLL_SOURCE_SCROLL_PATTERN,
    )


def test_collect_scroll_position_ignores_slider_range_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chrome's side-panel resize handle is a Slider with RangeValue 0."""
    from src.recorder import verify_signals

    slider, pane = object(), object()
    parents = {id(slider): pane, id(pane): None}
    patch_package_global(monkeypatch, verify_signals, "_uia_parent", lambda _w, el: parents[id(el)])
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda _el: None)
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_control_type_id",
        lambda el: 50015 if el is slider else 50033,
    )
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_range_value_axis_value",
        lambda el: ("vertical", 0.0) if el is slider else None,
    )
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_range_value_raw",
        lambda el: 0.0 if el is slider else None,
    )
    patch_package_global(monkeypatch, verify_signals, "_uia_value_pattern_axis_value", lambda _el: None)
    patch_package_global(
        monkeypatch,
        verify_signals,
        "_uia_scroll_pattern_percents",
        lambda el: {"vertical": 47.2} if el is pane else None,
    )
    chosen, source, depth, axes = verify_signals._collect_scroll_position_host(
        slider, object(), 8
    )
    assert chosen == {"vertical": 47.2}
    assert source == verify_signals.SCROLL_SOURCE_SCROLL_PATTERN
    assert depth == 1
    assert axes == ["vertical"]


# ------------------------------------------------------------- resolver


class _Node:
    def __init__(self, node: dict[str, Any], *children: "_Node") -> None:
        self.node = node
        self.children = list(children)


def _install_fake_tree(
    monkeypatch: pytest.MonkeyPatch, root: _Node
) -> list[_Node]:
    """Patch the child walk to serve ``root``; returns the released elements."""
    from src.recorder import verify_signals

    released: list[_Node] = []

    def _children(
        _walker: Any, element: _Node, want_type: str, *, keep_all: bool = False
    ) -> list[tuple[_Node, dict[str, Any], bool]]:
        out: list[tuple[_Node, dict[str, Any], bool]] = []
        counters: dict[str, int] = {}
        for child in element.children:
            token = child.node.get("control_type", "")
            index = counters.get(token, 0)
            counters[token] = index + 1
            if not want_type or token == want_type:
                out.append((child, {**child.node, "sibling_index": index}, True))
            elif keep_all:
                out.append((child, {"control_type": token, "sibling_index": index}, False))
        return out

    patch_package_global(monkeypatch, verify_signals, "_scroll_host_children", _children)
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda el: released.append(el))
    patch_package_global(monkeypatch, verify_signals, "_scroll_host_supports", lambda *_a: True)
    patch_package_global(monkeypatch, verify_signals, "_uia_element_xywh", lambda _el: None)
    return released


def _tree(items_automation_id: str = "ItemsViewPane") -> tuple[_Node, _Node]:
    target = _Node(
        {
            "control_type": "pane",
            "automation_id": items_automation_id,
            "class_name": "UIItemsView",
            "name": "常用 (99 個項目)",
        }
    )
    decoy = _Node(
        {"control_type": "pane", "automation_id": "NavPane", "class_name": "NavTree"}
    )
    shell = _Node(
        {"control_type": "pane", "class_name": "ShellTabWindowClass"}, decoy, target
    )
    return _Node({"control_type": "window", "class_name": "CabinetWClass"}, shell), target


def test_descend_finds_host_despite_changed_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.recorder import verify_signals

    root, target = _tree()
    _install_fake_tree(monkeypatch, root)
    host = sh.normalize_scroll_host(_host())
    assert host is not None
    levels = sh.scroll_host_levels(host)
    assert levels is not None
    found = verify_signals._descend_scroll_host(object(), root, None, host, levels)
    assert found is target


def test_descend_returns_none_when_chain_does_not_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.recorder import verify_signals

    root, _target = _tree(items_automation_id="Renamed")
    _install_fake_tree(monkeypatch, root)
    host = sh.normalize_scroll_host(_host())
    assert host is not None
    levels = sh.scroll_host_levels(host)
    assert levels is not None
    assert verify_signals._descend_scroll_host(object(), root, None, host, levels) is None


def test_search_finds_host_when_chain_is_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.recorder import verify_signals

    root, target = _tree()
    _install_fake_tree(monkeypatch, root)
    host = sh.normalize_scroll_host(_host(chain_complete=False))
    assert host is not None
    assert verify_signals._search_scroll_host(object(), root, None, host) is target


def test_candidate_rows_skips_unsupported_and_ambiguous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.recorder import verify_signals

    released: list[Any] = []
    patch_package_global(monkeypatch, verify_signals, "_com_release", lambda el: released.append(el))
    patch_package_global(monkeypatch, verify_signals, "_uia_element_xywh", lambda _el: None)
    host = sh.normalize_scroll_host(_host(automation_id="", class_name=""))
    assert host is not None
    host.pop("automation_id", None)
    host.pop("class_name", None)

    a, b = object(), object()
    node = {"control_type": "pane", "sibling_index": 1}
    # Only one supports the recorded source: it wins.
    patch_package_global(monkeypatch, verify_signals, "_scroll_host_supports", lambda el, _h: el is a)
    assert verify_signals._scroll_host_candidate_rows(
        [(a, node, 0.0), (b, dict(node), 0.0)], None, host
    ) is a
    assert b in released
    # Both support and score the same: no clear winner, nothing returned.
    released.clear()
    patch_package_global(monkeypatch, verify_signals, "_scroll_host_supports", lambda *_a: True)
    assert (
        verify_signals._scroll_host_candidate_rows(
            [(a, node, 0.0), (b, dict(node), 0.0)], None, host
        )
        is None
    )
    assert set(map(id, released)) == {id(a), id(b)}


# --------------------------------------------------------------- replay


def test_replay_after_signals_passes_recorded_host_only_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.recorder import verify_signals

    calls: list[dict[str, Any]] = []

    def _fields(**kwargs: Any) -> dict[str, Any]:
        calls.append(dict(kwargs))
        return {"scroll": {"vertical": 40.0}}

    patch_package_global(monkeypatch, verify_signals, "read_uia_fields", _fields)
    patch_package_global(monkeypatch, verify_signals, "_cursor_xy", lambda: (5, 6))
    patch_package_global(monkeypatch, verify_signals, "last_scroll_pin_xy", lambda: (7, 8))

    host = _host()
    sample = verify_signals.capture_replay_after_signals(
        {"scroll": {"vertical": 40.0}, "scroll_host": host}
    )
    assert sample["scroll"] == {"vertical": 40.0}
    assert calls[-1]["scroll_host"] == host
    assert calls[-1]["want_scroll"] is True

    verify_signals.capture_replay_after_signals({"scroll": {"vertical": 40.0}})
    assert "scroll_host" not in calls[-1]


def test_scroll_assertion_snap_uses_host_then_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.recorder import verify_signals

    set_calls: list[dict[str, Any]] = []
    read_calls: list[dict[str, Any]] = []
    patch_package_global(monkeypatch, verify_signals, "scroll_target_xy", lambda: None)
    patch_package_global(
        monkeypatch,
        verify_signals,
        "set_scroll_percents",
        lambda **kw: set_calls.append(dict(kw)) or True,
    )
    patch_package_global(
        monkeypatch,
        verify_signals,
        "read_scroll_percents",
        lambda **kw: read_calls.append(dict(kw)) or {"vertical": 16.0},
    )
    live = {"scroll": {"vertical": 16.0}}

    # No pin and no host: cannot probe, the miss stands.
    assert (
        verify_signals._scroll_assertion_satisfied({"vertical": 16.8}, live) is False
    )
    assert set_calls == []

    # With the recorded host the probe runs even without a pin.
    host = _host()
    assert verify_signals._scroll_assertion_satisfied(
        {"vertical": 16.8}, live, scroll_source="scroll_pattern", scroll_host=host
    )
    assert set_calls[0]["scroll_host"] == host
    assert read_calls[0]["scroll_host"] == host

    # A plain match never touches set/read.
    set_calls.clear()
    assert verify_signals._scroll_assertion_satisfied({"vertical": 16.0}, live, scroll_host=host)
    assert set_calls == []


def test_set_and_read_scroll_percents_forward_host(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.recorder import verify_signals
    import src.recorder.uia_thread as uia_thread

    seen: list[dict[str, Any]] = []

    def _call(fn: Any, **kwargs: Any) -> Any:
        seen.append({"fn": fn.__name__, **kwargs})
        return (True, None, None) if fn.__name__.startswith("_set") else {"vertical": 5.0}

    monkeypatch.setattr(uia_thread, "uia_call", _call)
    patch_package_global(monkeypatch, verify_signals, "last_scroll_pin_xy", lambda: None)
    patch_package_global(monkeypatch, verify_signals, "_cursor_xy", lambda: None)
    host = _host()

    # No point at all: only a recorded host can still do the work.
    assert verify_signals.set_scroll_percents(vertical=5.0) is False
    assert seen == []
    assert verify_signals.set_scroll_percents(vertical=5.0, scroll_host=host) is True
    assert seen[-1]["scroll_host"] == host and seen[-1]["cursor_xy"] is None

    assert verify_signals.read_scroll_percents() == {}
    assert verify_signals.read_scroll_percents(scroll_host=host) == {"vertical": 5.0}
    assert seen[-1]["scroll_host"] == host

    # With a point and no host the worker call is exactly as before.
    verify_signals.read_scroll_percents(cursor_xy=(1, 2))
    assert "scroll_host" not in seen[-1]
    verify_signals.set_scroll_percents(cursor_xy=(1, 2), vertical=1.0)
    assert "scroll_host" not in seen[-1]


def _brain() -> Any:
    from src.brain.module import BrainModule

    brain = BrainModule.__new__(BrainModule)
    brain.manager = MagicMock()
    brain.manager.log_info = MagicMock()
    brain._hand = MagicMock()
    brain._hand.capture_after_for_last_action = AsyncMock(return_value=None)
    return brain


@pytest.mark.asyncio
async def test_retry_set_recorded_scroll_forwards_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain = _brain()
    calls: list[dict[str, Any]] = []
    patch_package_global(
        monkeypatch,
        "src.brain.module.set_scroll_percents",
        lambda **kw: calls.append(dict(kw)) or True,
    )
    host = _host()
    assert await brain._retry_set_recorded_scroll(
        {"scroll": {"vertical": 30.0}, "scroll_host": host}
    )
    assert calls[0]["scroll_host"] == host
    calls.clear()
    assert await brain._retry_set_recorded_scroll({"scroll": {"vertical": 30.0}})
    assert "scroll_host" not in calls[0]


def test_drag_settle_prefers_host_and_defaults_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import hand_tools

    monkeypatch.setattr(hand_tools.pyautogui, "moveTo", lambda *a, **k: None)
    monkeypatch.setattr(hand_tools.pyautogui, "mouseDown", lambda **k: None)
    monkeypatch.setattr(hand_tools.pyautogui, "mouseUp", lambda **k: None)
    reads: list[dict[str, Any]] = []
    sets: list[dict[str, Any]] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.read_scroll_percents",
        lambda **kw: reads.append(dict(kw)) or {"vertical": 13.0},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.set_scroll_percents",
        lambda **kw: sets.append(dict(kw)) or True,
    )
    patch_package_global(monkeypatch, "src.recorder.verify_signals.remember_scroll_pin", lambda _xy: None)

    kwargs: dict[str, Any] = dict(
        track_bbox=(1722, 494, 20, 356),
        start_percent=0.0,
        end_percent=13.0,
        pin_xy=(1732, 672),
        duration=0.0,
        max_steps=1,
    )
    hand_tools.drag_scrollbar_to_scroll_percent(1732, 672, **kwargs)
    assert "scroll_host" not in sets[-1] and "scroll_host" not in reads[-1]

    host = _host()
    hand_tools.drag_scrollbar_to_scroll_percent(1732, 672, scroll_host=host, **kwargs)
    assert sets[-1]["scroll_host"] == host
    assert reads[-1]["scroll_host"] == host
    # The live drag loop keeps sampling the pin only.
    assert "scroll_host" not in reads[0]


def _chrome_side_panel_host() -> dict[str, Any]:
    return {
        "control_type": "group",
        "class_name": "chat-history",
        "sibling_index": 0,
        "axes": ["vertical", "horizontal"],
        "source": "scroll_pattern",
        "rel_bbox": [1163, 229, 754, 660],
        "window": {"class_name": "Chrome_WidgetWin_1", "process_name": "chrome.exe"},
        "chain": [
            {
                "control_type": "group",
                "automation_id": "chat-history",
                "class_name": "chat-history-scroll-container max-height",
                "sibling_index": 0,
            },
            {
                "control_type": "document",
                "automation_id": "RootWebArea",
                "name": "Gemini Chrome :: 新對話",
            },
        ],
        "chain_complete": False,
    }


def test_incomplete_chain_subroot_and_bbox_helpers() -> None:
    from src.recorder.scroll_host import (
        scroll_host_bbox_center,
        scroll_host_display_label,
        scroll_host_levels,
        scroll_host_subroot_levels,
    )

    host = _chrome_side_panel_host()
    assert scroll_host_levels(host) is None
    sub = scroll_host_subroot_levels(host)
    assert sub is not None
    subroot, levels = sub
    assert subroot["control_type"] == "document"
    assert subroot["automation_id"] == "RootWebArea"
    assert levels[-1]["class_name"] == "chat-history"
    assert scroll_host_bbox_center(host, -8, -8) == (1532, 551)
    assert scroll_host_display_label(host) == "chat-history"


def test_instruction_for_drag_emits_scroll_host_when_no_scrollbar_detected() -> None:
    from src.recorder.analyze import instruction_for_drag, is_scroll_host_instruction

    host = _chrome_side_panel_host()
    before = {"scroll": {"vertical": 20.0}, "scroll_source": "scroll_pattern", "scroll_host": host}
    after = {"scroll": {"vertical": 78.0}, "scroll_source": "scroll_pattern", "scroll_host": host}
    vision = {"candidates": [{"class": "文字", "text": "Advanced cookiesettings", "center": [207, 795]}]}
    dest = {"candidates": [{"class": "文字", "text": "Configure", "center": [1544, 709]}]}

    phrase = instruction_for_drag(vision, dest, signals_before=before, signals_after=after)
    assert phrase == "在「chat-history」元件滾動到垂直 78%位置"
    assert is_scroll_host_instruction(phrase)

    # Without scroll_host, falls back to normal drag instruction.
    before_no_host = {"scroll": {"vertical": 20.0}}
    after_no_host = {"scroll": {"vertical": 78.0}}
    fallback = instruction_for_drag(
        vision, dest, signals_before=before_no_host, signals_after=after_no_host
    )
    assert fallback is not None and not is_scroll_host_instruction(fallback)


def test_compile_tool_calls_direct_scroll_host() -> None:
    from src.recorder.compile_tool_calls import compile_tool_calls
    from src.recorder.models import RecordedEvent

    host = _chrome_side_panel_host()
    event = RecordedEvent(index=1, timestamp_utc="2026-12-18T01:33:53Z", kind="drag")
    analysis = {
        "window_verify": {
            "scroll": {"vertical": 78.0},
            "scroll_source": "scroll_pattern",
            "scroll_host": host,
        }
    }
    goal = "在「chat-history」元件滾動到垂直 78%位置"
    calls = compile_tool_calls(event, goal, analysis=analysis)
    assert calls is not None and len(calls) == 1
    assert calls[0]["name"] == "scroll"
    args = calls[0]["arguments"]
    assert args["clicks"] == 0
    assert args["scroll_host"] == host
    assert args["vertical"] == 78.0
    assert args["scroll_source"] == "scroll_pattern"


def test_scroll_host_to_position_uia_success_and_wheel_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cua_mcp import hand_tools

    host = _chrome_side_panel_host()
    moved: list[tuple[int, int]] = []
    scrolled: list[int] = []
    monkeypatch.setattr(hand_tools.pyautogui, "moveTo", lambda x, y, **k: moved.append((int(x), int(y))))
    monkeypatch.setattr(hand_tools.pyautogui, "scroll", lambda amt: scrolled.append(int(amt)))
    patch_package_global(monkeypatch, "src.recorder.verify_signals.resolve_scroll_host_bbox", lambda _h: (1155, 221, 754, 660))
    patch_package_global(monkeypatch, "src.recorder.verify_signals.remember_scroll_pin", lambda _xy: None)

    # 1) UIA SetScrollPercent succeeds directly.
    patch_package_global(monkeypatch, "src.recorder.verify_signals.set_scroll_percents", lambda **kw: True)
    patch_package_global(monkeypatch, "src.recorder.verify_signals.read_scroll_percents", lambda **kw: {"vertical": 78.0})
    res_uia = hand_tools.scroll_host_to_position(
        scroll_host=host, vertical=78.0, scroll_source="scroll_pattern"
    )
    assert res_uia["ok"] is True
    assert res_uia["uia_set"] is True
    assert moved[-1] == (1532, 551)
    assert scrolled == []

    # 2) UIA SetScrollPercent rejected -> falls back to closed-loop wheel scroll.
    patch_package_global(monkeypatch, "src.recorder.verify_signals.set_scroll_percents", lambda **kw: False)
    readings = iter([{"vertical": 20.0}, {"vertical": 50.0}, {"vertical": 78.0}, {"vertical": 78.0}])
    patch_package_global(monkeypatch, "src.recorder.verify_signals.read_scroll_percents", lambda **kw: next(readings))
    res_wheel = hand_tools.scroll_host_to_position(
        scroll_host=host, vertical=78.0, scroll_source="scroll_pattern"
    )
    assert res_wheel["ok"] is True
    assert res_wheel["uia_set"] is False
    assert res_wheel["wheel_fallback"] is True
    assert len(scrolled) == 2

