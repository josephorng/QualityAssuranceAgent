"""Recording-time YOLO+OCR twin under analysis.yolo_ocr_fallback."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.recorder.orchestrator import _write_event_analysis
from src.recorder.models import RecordedEvent
from src.recorder.uia_replay_repair import build_yolo_ocr_fallback_from_vision


def _click_event() -> RecordedEvent:
    return RecordedEvent.from_dict(
        {
            "index": 3,
            "timestamp_utc": "2026-10-21T00:00:00+00:00",
            "kind": "click",
            "button": "left",
            "click_window": {
                "hwnd": 5,
                "title": "App",
                "process_name": "app.exe",
                "rect": [0, 0, 200, 200],
                "class_name": "AppWindow",
            },
        }
    )


def test_build_yolo_ocr_fallback_from_vision_builds_twin() -> None:
    event = _click_event()
    vision = {
        "used_vision": True,
        "vision_path": "uia",
        "candidates": [
            {
                "bbox": [10, 20, 40, 16],
                "center": [30, 28],
                "class_name": "text",
                "text": "檔案",
                "uia_control_type": "button",
            }
        ],
        "candidate_text": "檔案",
        "yolo_ocr_fallback_vision": {
            "used_vision": True,
            "vision_path": "yolo_ocr",
            "candidates": [
                {
                    "bbox": [12, 22, 36, 14],
                    "center": [30, 29],
                    "class_name": "text",
                    "text": "檔案",
                }
            ],
            "candidate_text": "檔案",
            "local_cursor": (30, 29),
        },
    }
    fallback = build_yolo_ocr_fallback_from_vision(event, vision)
    assert fallback is not None
    assert fallback["instruction"].startswith("（YOLO+OCR）")
    assert "檔案" in fallback["instruction"]
    move = next(call for call in fallback["tool_calls"] if call["name"] == "move_mouse")
    assert move["arguments"]["vision_mode"] == "yolo_ocr"


def test_write_event_analysis_persists_and_preserves_fallback(tmp_path: Path) -> None:
    run = tmp_path / "recording"
    (run / "analysis").mkdir(parents=True)
    (run / "events").mkdir()
    analysis_path = run / "analysis" / "event_003.json"
    event = _click_event()
    (run / "events" / "event_003.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False),
        encoding="utf-8",
    )
    vision = {
        "used_vision": True,
        "vision_path": "uia",
        "candidates": [
            {
                "bbox": [10, 20, 40, 16],
                "center": [30, 28],
                "class_name": "text",
                "text": "檔案",
                "uia_control_type": "button",
            }
        ],
        "candidate_text": "檔案",
        "yolo_ocr_fallback_vision": {
            "used_vision": True,
            "vision_path": "yolo_ocr",
            "candidates": [
                {
                    "bbox": [12, 22, 36, 14],
                    "center": [30, 29],
                    "class_name": "text",
                    "text": "檔案OCR",
                }
            ],
            "candidate_text": "檔案OCR",
            "local_cursor": (30, 29),
        },
    }
    _write_event_analysis(
        analysis_path,
        event=event,
        result={},
        instruction="（UIA）將滑鼠移到「檔案」按鈕，並點擊滑鼠一下。",
        vision=vision,
        expected_outcome=None,
        use_expected_outcome=False,
        elapsed_since_previous=None,
        text_resolution=None,
        run_dir=run,
    )
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["instruction"].startswith("（UIA）")
    assert saved["yolo_ocr_fallback"]["instruction"].startswith("（YOLO+OCR）")
    assert "檔案OCR" in saved["yolo_ocr_fallback"]["instruction"]

    # Re-write without a twin vision; previous OCR fallback must stay.
    _write_event_analysis(
        analysis_path,
        event=event,
        result={},
        instruction="（UIA）將滑鼠移到「檔案」按鈕，並點擊滑鼠一下。",
        vision={
            "used_vision": True,
            "vision_path": "uia",
            "candidates": vision["candidates"],
            "candidate_text": "檔案",
        },
        expected_outcome=None,
        use_expected_outcome=False,
        elapsed_since_previous=None,
        text_resolution=None,
        run_dir=run,
    )
    saved_again = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert (
        saved_again["yolo_ocr_fallback"]["instruction"]
        == saved["yolo_ocr_fallback"]["instruction"]
    )


def test_twin_still_names_nested_icon_when_uia_primary_is_efp_input(
    tmp_path: Path,
) -> None:
    """UIA step names the EFP textbox; the YOLO+OCR twin keeps the inner icon."""
    from src.recorder.analyze import rebuild_pointer_instruction
    from uia_primary_fixture import EFP_NAME, ICON_LABEL, uia_vision

    event = _click_event()
    vision = uia_vision()
    twin = build_yolo_ocr_fallback_from_vision(event, vision)
    assert twin is not None
    assert twin["instruction"].startswith("（YOLO+OCR）將滑鼠移到「" + ICON_LABEL + "」圖示")
    move = next(call for call in twin["tool_calls"] if call["name"] == "move_mouse")
    assert move["arguments"]["vision_mode"] == "yolo_ocr"
    assert move["arguments"]["anchor_text"] == ICON_LABEL

    run = tmp_path / "recording"
    (run / "analysis").mkdir(parents=True)
    (run / "events").mkdir()
    (run / "events" / "event_003.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False), encoding="utf-8"
    )
    instruction = rebuild_pointer_instruction(event, vision)
    assert instruction is not None
    analysis_path = run / "analysis" / "event_003.json"
    _write_event_analysis(
        analysis_path,
        event=event,
        result={},
        instruction=instruction,
        vision=vision,
        expected_outcome=None,
        use_expected_outcome=False,
        elapsed_since_previous=None,
        text_resolution=None,
        run_dir=run,
    )
    saved = json.loads(analysis_path.read_text(encoding="utf-8"))
    assert saved["instruction"].startswith("（UIA）")
    assert EFP_NAME in saved["instruction"]
    assert ICON_LABEL not in saved["instruction"].split("左方")[0]
    uia_move = next(c for c in saved["tool_calls"] if c["name"] == "move_mouse")
    assert uia_move["arguments"]["hub_source"] == "uia_efp"
    assert saved["yolo_ocr_fallback"]["instruction"].startswith("（YOLO+OCR）")
    assert ICON_LABEL in saved["yolo_ocr_fallback"]["instruction"]


# ---------------------------------------------------------------------------
# In-hub twin: anchors recorded inside the UIA element
# ---------------------------------------------------------------------------

_HUB_BBOX = [816, 559, 114, 111]


def _far_and_in_hub_vision(*, with_in_hub: bool, checked: bool) -> dict:
    """UIA vision whose whole-screen twin anchors on a far landmark."""
    vision: dict = {
        "used_vision": True,
        "vision_path": "uia",
        "candidates": [
            {
                "bbox": list(_HUB_BBOX),
                "center": [873, 614],
                "class_name": "text",
                "text": "Launch 檔案總管",
                "uia_control_type": "hyperlink",
            }
        ],
        "candidate_text": "Launch 檔案總管",
        "yolo_ocr_fallback_vision": {
            "used_vision": True,
            "vision_path": "yolo_ocr",
            "candidates": [
                {
                    "bbox": [526, 604, 60, 16],
                    "center": [556, 612],
                    "class_name": "text",
                    "text": "LINE",
                }
            ],
            "candidate_text": "LINE",
            "local_cursor": (873, 616),
        },
    }
    if checked:
        vision["in_hub_twin_checked"] = True
    if with_in_hub:
        vision["in_hub_twin_vision"] = {
            "used_vision": True,
            "vision_path": "yolo_ocr",
            "hub_bbox": list(_HUB_BBOX),
            "candidates": [
                {
                    "bbox": [845, 621, 58, 16],
                    "center": [874, 629],
                    "class_name": "text",
                    "text": "檔案總管",
                }
            ],
            "candidate_text": "檔案總管",
            "local_cursor": (873, 616),
        }
    return vision


def test_in_hub_twin_vision_keeps_only_detections_inside_hub() -> None:
    from cua_mcp.select_ui_element import UiDetection
    from src.recorder.vision_context import (
        _in_hub_twin_vision_from_detections,
        _persistable_in_hub_twin,
    )

    bgr = np.zeros((800, 1000, 3), dtype=np.uint8)
    hub = tuple(_HUB_BBOX)
    far_line = UiDetection(
        bbox=(526, 604, 60, 16), cx=556, cy=612, class_id=0, class_name="text",
        text="LINE", source="ocr",
    )
    label = UiDetection(
        bbox=(845, 621, 58, 16), cx=874, cy=629, class_id=0, class_name="text",
        text="檔案總管", source="ocr",
    )
    icon = UiDetection(
        bbox=(855, 574, 38, 35), cx=874, cy=591, class_id=1, class_name="element",
        icons=[{"chinese_id": "資料夾"}], source="yolo",
    )

    twin = _in_hub_twin_vision_from_detections(
        bgr, [far_line, label, icon], hub, 873, 616
    )
    assert twin is not None
    assert twin["hub_bbox"] == list(_HUB_BBOX)
    bx, by, bw, bh = hub
    for cand in twin["candidates"]:
        cx, cy = cand["center"]
        assert bx <= cx < bx + bw and by <= cy < by + bh
    assert "LINE" not in {c.get("text") for c in twin["candidates"]}
    block = _persistable_in_hub_twin(twin)
    assert block is not None and block["hub_bbox"] == list(_HUB_BBOX)

    # No detection inside the hub: no in-hub twin (never a far landmark).
    assert (
        _in_hub_twin_vision_from_detections(bgr, [far_line], hub, 873, 616) is None
    )


def test_build_in_hub_twin_from_vision_anchors_inside_hub() -> None:
    from src.recorder.uia_replay_repair import (
        build_in_hub_twin_from_vision,
        build_yolo_ocr_fallback_from_vision,
    )

    event = _click_event()
    vision = _far_and_in_hub_vision(with_in_hub=True, checked=True)

    whole = build_yolo_ocr_fallback_from_vision(event, vision)
    assert whole is not None and "LINE" in whole["instruction"]

    in_hub = build_in_hub_twin_from_vision(event, vision)
    assert in_hub is not None
    assert in_hub["instruction"].startswith("（YOLO+OCR）")
    assert "檔案總管" in in_hub["instruction"]
    assert "LINE" not in in_hub["instruction"]
    assert in_hub["hub_bbox"] == list(_HUB_BBOX)

    no_twin = _far_and_in_hub_vision(with_in_hub=False, checked=True)
    assert build_in_hub_twin_from_vision(event, no_twin) is None


def test_write_event_analysis_persists_in_hub_twin_and_slots(tmp_path: Path) -> None:
    from src.recorder.uia_replay_repair import yolo_ocr_fallback_slots

    event = _click_event()
    run = tmp_path / "recording"
    (run / "analysis").mkdir(parents=True)
    (run / "events").mkdir()
    (run / "events" / "event_003.json").write_text(
        json.dumps(event.to_dict(), ensure_ascii=False), encoding="utf-8"
    )
    analysis_path = run / "analysis" / "event_003.json"

    def write(vision: dict) -> dict:
        _write_event_analysis(
            analysis_path,
            event=event,
            result={},
            instruction="（UIA）將滑鼠移到「Launch 檔案總管」超連結，並點擊滑鼠一下。",
            vision=vision,
            expected_outcome=None,
            use_expected_outcome=False,
            elapsed_since_previous=None,
            text_resolution=None,
            run_dir=run,
        )
        return json.loads(analysis_path.read_text(encoding="utf-8"))

    saved = write(_far_and_in_hub_vision(with_in_hub=True, checked=True))
    assert "LINE" in saved["yolo_ocr_fallback"]["instruction"]
    assert saved["in_hub_twin_checked"] is True
    assert "檔案總管" in saved["in_hub_twin"]["instruction"]
    assert "LINE" not in saved["in_hub_twin"]["instruction"]

    slots = yolo_ocr_fallback_slots(run, 3, saved["tool_calls"])
    assert len(slots) == 1 and slots[0] is not None
    assert "LINE" in slots[0].instruction
    assert slots[0].in_hub_checked is True
    assert slots[0].in_hub is not None
    assert "檔案總管" in slots[0].in_hub.instruction

    # Checked recording with no usable in-hub anchor: marker only, no twin.
    saved = write(_far_and_in_hub_vision(with_in_hub=False, checked=True))
    assert "in_hub_twin" not in saved
    assert saved["in_hub_twin_checked"] is True
    slots = yolo_ocr_fallback_slots(run, 3, saved["tool_calls"])
    assert slots[0] is not None
    assert slots[0].in_hub is None and slots[0].in_hub_checked is True

    # Legacy vision (no in-hub info): replay cannot tell, so the flag stays off.
    saved = write(_far_and_in_hub_vision(with_in_hub=False, checked=False))
    assert "in_hub_twin" not in saved and "in_hub_twin_checked" not in saved
    slots = yolo_ocr_fallback_slots(run, 3, saved["tool_calls"])
    assert slots[0] is not None
    assert slots[0].in_hub is None and slots[0].in_hub_checked is False
