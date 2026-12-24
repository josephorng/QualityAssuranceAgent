"""Unit and end-to-end tests for toggle-state subtarget OCR and follow-up cancellation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from cua_mcp.select_mouse_target import (
    YOLO_CLASS_ELEMENT,
    YOLO_CLASS_TEXT,
    UiDetection,
    _detection_from_bbox,
    _in_hub_opposite_toggle_icon,
    _subtarget_should_force_ocr_finish,
    _toggle_subtarget_opposite_icon_id,
)
from src.brain.module import BrainModule
from src.hand.module import ExecutionResult
from package_patch import patch_package_global


def _det(
    bbox: tuple[int, int, int, int],
    *,
    class_id: int = YOLO_CLASS_ELEMENT,
    class_name: str = "element",
    source: str = "yolo",
    icons: list[dict[str, Any]] | None = None,
) -> UiDetection:
    x, y, w, h = bbox
    return UiDetection(
        bbox=bbox,
        cx=x + w // 2,
        cy=y + h // 2,
        class_id=class_id,
        class_name=class_name,
        source=source,
        icons=icons,
    )


def test_toggle_subtarget_opposite_icon_id() -> None:
    assert _toggle_subtarget_opposite_icon_id("「展開節點」圖示") == "收合節點"
    assert _toggle_subtarget_opposite_icon_id("「收合節點」圖示") == "展開節點"
    assert _toggle_subtarget_opposite_icon_id("「方框、矩形框線」圖示") == "已勾選方框"
    assert _toggle_subtarget_opposite_icon_id("「已勾選方框」圖示") == "方框、矩形框線"
    assert _toggle_subtarget_opposite_icon_id("展開節點") == "收合節點"
    assert _toggle_subtarget_opposite_icon_id("「資料夾」圖示") is None
    assert _toggle_subtarget_opposite_icon_id("「確定」文字") is None
    assert _toggle_subtarget_opposite_icon_id("") is None


def test_subtarget_should_force_ocr_finish_single_box_for_toggle() -> None:
    assert not _subtarget_should_force_ocr_finish(
        pending_count=0, in_hub_count=1, require_ocr_single_box=False
    )
    assert _subtarget_should_force_ocr_finish(
        pending_count=0, in_hub_count=1, require_ocr_single_box=True
    )
    assert not _subtarget_should_force_ocr_finish(
        pending_count=0, in_hub_count=0, require_ocr_single_box=True
    )
    assert not _subtarget_should_force_ocr_finish(
        pending_count=1, in_hub_count=1, require_ocr_single_box=True
    )


def test_in_hub_opposite_toggle_icon_matches_exact_opposite_only() -> None:
    hub = _det((100, 100, 200, 30), class_id=YOLO_CLASS_TEXT, class_name="text", source="uia")
    collapsed = _det((108, 108, 14, 14), icons=[{"chinese_id": "收合節點"}])
    checked = _det((108, 108, 14, 14), icons=[{"chinese_id": "已勾選方框"}])
    folder = _det((130, 108, 16, 16), icons=[{"chinese_id": "資料夾"}])
    outside = _det((500, 500, 14, 14), icons=[{"chinese_id": "收合節點"}])

    assert (
        _in_hub_opposite_toggle_icon(
            hub,
            [collapsed, folder, outside],
            "收合節點",
            ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
        )
        is collapsed
    )
    assert (
        _in_hub_opposite_toggle_icon(
            hub,
            [checked, folder],
            "已勾選方框",
            ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
        )
        is checked
    )
    # Non-opposite icon does not match.
    assert (
        _in_hub_opposite_toggle_icon(
            hub,
            [folder],
            "收合節點",
            ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
        )
        is None
    )
    # Icon outside hub does not match.
    assert (
        _in_hub_opposite_toggle_icon(
            hub,
            [outside],
            "收合節點",
            ocr_class_ids=frozenset({YOLO_CLASS_ELEMENT}),
        )
        is None
    )


def test_try_replay_cached_tools_cancels_following_click_on_skip_flag() -> None:
    executed: list[str] = []

    class FakeHand:
        async def execute_tool_command(self, cmd: Any) -> ExecutionResult:
            executed.append(cmd.action)
            if cmd.action == "move_mouse":
                return ExecutionResult(
                    ok=True,
                    action="move_mouse",
                    args={
                        "x": 115,
                        "y": 115,
                        "skip_following_actions": True,
                        "skip_reason": "already_in_state:收合節點",
                    },
                    message="moved",
                )
            return ExecutionResult(ok=True, action=cmd.action, args={}, message="ok")

    class FakeEye:
        async def capture_separated_images(self) -> list[str]:
            return []

    brain = BrainModule.__new__(BrainModule)
    brain._hand = FakeHand()
    brain._eye = FakeEye()
    brain._step_transcript_counter = 0
    brain._script_step_index = 0
    brain._step_skipped_following_actions = False
    brain._replay_press_point_window = None
    brain._step_close_windows_ok = False
    brain.manager = SimpleNamespace(
        log_info=lambda *_a, **_k: None,
        log_error=lambda *_a, **_k: None,
    )

    async def _norm_name(name: str, _args: dict[str, Any]) -> str:
        return name

    async def _flush() -> None:
        return None

    brain._cached_calls_omitting_disabled_click_window = lambda calls: calls
    brain._normalize_tool_arguments = lambda args: dict(args or {})
    brain._normalize_tool_name = _norm_name
    brain._enrich_tool_arguments = lambda _n, args, _g: args
    brain._mark_pending_after_capture = lambda: None
    brain._save_step_messages = lambda _m: None
    brain._flush_eye_pending_saves = _flush
    brain.sanitize_execution_result = lambda r: {"ok": r.ok, "action": r.action}

    cached_calls = [
        {"name": "move_mouse", "arguments": {"instruction": "「展開節點」圖示"}},
        {"name": "click", "arguments": {"button": "left"}},
    ]
    status = asyncio.run(brain._try_replay_cached_tools("expand node", cached_calls))

    assert status == "ok"
    assert executed == ["move_mouse"]
    assert brain._step_skipped_following_actions is True


_TOGGLE_ELEMENT_BOX = (14, 14, 12, 12)  # center (20, 20) inside the UIA row


async def _find_toggle_target(
    monkeypatch: pytest.MonkeyPatch,
    *,
    target_icon: str,
    ocr_icon: str,
) -> tuple[list[str], Any]:
    """One in-hub element under a UIA row; deferred OCR labels it ``ocr_icon``."""
    import numpy as np

    from cua_mcp import select_mouse_target as smt
    from src.recorder.uia_replay_repair import (
        YoloOcrMoveFallback,
        bind_yolo_ocr_fallbacks,
    )
    from select_mouse_target_support import _ocr_pending_for_boxes, _quiet_run_manager

    uia_row = _detection_from_bbox(
        (10, 10, 120, 28), YOLO_CLASS_TEXT, text="龜速的網域|1", source="uia"
    )
    deferred_calls: list[str] = []

    def fake_grab(*_a, **_k):
        frame = np.zeros((80, 160, 3), dtype=np.uint8)
        return [1], ["shot.png"], [(1, frame)], 0.01

    def fake_finish(*_a, **_k):
        pending = _ocr_pending_for_boxes([(_TOGGLE_ELEMENT_BOX, YOLO_CLASS_ELEMENT)])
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
        labeled = _detection_from_bbox(
            _TOGGLE_ELEMENT_BOX,
            YOLO_CLASS_ELEMENT,
            icons=[{"chinese_id": ocr_icon}],
        )
        return [labeled], {"capture_s": 0.01, "ocr_s": 0.0, "total_s": 0.05}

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
        instruction=f"（YOLO+OCR）將滑鼠移到「{target_icon}」圖示，並點擊滑鼠一下。",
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
    return deferred_calls, found


@pytest.mark.asyncio
async def test_toggle_icon_unique_element_runs_ocr_and_clicks_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """展開節點 target + 展開節點 seen: OCR still runs; normal click, no cancel flag."""
    deferred_calls, found = await _find_toggle_target(
        monkeypatch, target_icon="展開節點", ocr_icon="展開節點"
    )
    assert deferred_calls == ["finish_deferred"]
    assert found is not None
    assert found[0:2] == (20, 20)
    assert found[2]["selection_method"] == "uia_yolo_subtarget"
    assert "skip_following_actions" not in found[2]


@pytest.mark.asyncio
async def test_expand_target_with_collapse_seen_moves_and_cancels_following(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """展開節點 target + 收合節點 seen: move to glyph, flag follow-up cancel."""
    deferred_calls, found = await _find_toggle_target(
        monkeypatch, target_icon="展開節點", ocr_icon="收合節點"
    )
    assert deferred_calls == ["finish_deferred"]
    assert found is not None
    assert found[0:2] == (20, 20)
    assert found[2]["selection_method"] == "uia_yolo_subtarget_already_in_state"
    assert found[2]["skip_following_actions"] is True
    assert found[2]["skip_reason"] == "already_in_state:收合節點"


@pytest.mark.asyncio
async def test_checkbox_target_with_checked_seen_moves_and_cancels_following(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """方框、矩形框線 target + 已勾選方框 seen: move to glyph, flag follow-up cancel."""
    deferred_calls, found = await _find_toggle_target(
        monkeypatch, target_icon="方框、矩形框線", ocr_icon="已勾選方框"
    )
    assert deferred_calls == ["finish_deferred"]
    assert found is not None
    assert found[0:2] == (20, 20)
    assert found[2]["selection_method"] == "uia_yolo_subtarget_already_in_state"
    assert found[2]["skip_following_actions"] is True
    assert found[2]["skip_reason"] == "already_in_state:已勾選方框"
