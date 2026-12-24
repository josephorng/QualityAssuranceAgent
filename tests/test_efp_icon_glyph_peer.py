"""Icon-font glyph EFP Names (Font Awesome bell) open the UIA hub."""

from __future__ import annotations

from cua_mcp.icon_map import unknown_icon_record
from cua_mcp.select_mouse_target import _detection_from_bbox
from cua_mcp.yolo_onnx import YOLO_CLASS_ELEMENT, YOLO_CLASS_TEXT
from src.recorder.uia_probe import (
    efp_payload_opens_uia_hub,
    is_icon_glyph_uia_label,
    is_usable_efp_leaf_label,
    is_usable_uia_landmark_label,
)
from src.recorder.vision_context import (
    _efp_peer_detection_from_payload,
    format_drag_candidate_anchor,
    select_click_primary_candidate,
)
from src.recorder.vision_context.uia_ranking import _uia_primary_is_not_uia_sourced

_BELL = "\uf0f3"
# 104企業大師 event_007: monitor 2 at (1920, -1), click (3623, 82).
_OFFSET = (1920, -1)
_LOCAL_CLICK = (1703, 83)
_BELL_EFP = {
    "name": _BELL,
    "value": "",
    "bbox": [3611, 68, 22, 25],
    "control_type": "text",
    "parents": [
        {"control_type": "group", "automation_id": "notifyIco", "bbox": [3602, 54, 41, 54]},
    ],
}
_BELL_ICON = {
    "pua": "\ue026",
    "chinese_id": "通知鈴鐺",
    "icon_description": "a bell silhouette inside a circle",
}


def _ocr_bell() -> object:
    return _detection_from_bbox(
        (1690, 54, 32, 39),
        YOLO_CLASS_ELEMENT,
        text="",
        icons=[dict(_BELL_ICON)],
        source="ocr",
    )


def _candidate(det: object, source: str) -> dict:
    return {
        "bbox": list(det.bbox),
        "center": [det.cx, det.cy],
        "class_id": det.class_id,
        "class_name": det.class_name,
        "text": det.text,
        "icons": det.icons,
        "source": source,
        "uia_control_type": det.uia_control_type,
    }


def test_icon_glyph_labels() -> None:
    assert is_icon_glyph_uia_label(_BELL) is True
    assert is_icon_glyph_uia_label("\uf00a\uf0d7") is True
    assert is_icon_glyph_uia_label("\uf00a\uf0d7\uf0f3") is False
    assert is_icon_glyph_uia_label(f"{_BELL} 通知") is False
    assert is_icon_glyph_uia_label("") is False
    assert is_usable_uia_landmark_label(_BELL) is False
    assert is_usable_efp_leaf_label(_BELL) is True
    assert is_usable_efp_leaf_label("x") is False


def test_bell_glyph_leaf_opens_uia_hub() -> None:
    assert efp_payload_opens_uia_hub(dict(_BELL_EFP)) is True


def test_bell_peer_borrows_ocr_icon_and_wins_primary() -> None:
    ocr_bell = _ocr_bell()
    timing: dict = {}
    peer = _efp_peer_detection_from_payload(
        dict(_BELL_EFP),
        monitor_offset=_OFFSET,
        local_x=_LOCAL_CLICK[0],
        local_y=_LOCAL_CLICK[1],
        existing=[],
        timing_out=timing,
        icon_detections=[ocr_bell],
    )
    assert peer is not None
    assert peer.class_id == YOLO_CLASS_TEXT
    assert peer.text == _BELL
    assert peer.bbox == (1691, 69, 22, 25)
    assert peer.icons == [_BELL_ICON]
    assert timing.get("efp_peer_icon_glyph") is True

    peer_cand = _candidate(peer, "uia_efp")
    assert format_drag_candidate_anchor(peer_cand) == "「通知鈴鐺」圖示"
    primary = select_click_primary_candidate(
        [_candidate(ocr_bell, "ocr"), peer_cand], *_LOCAL_CLICK
    )
    assert primary is not None
    assert primary.get("source") == "uia_efp"


def test_ocr_bell_primary_borrowing_peer_icon_stays_uia() -> None:
    ocr_bell = _ocr_bell()
    peer = _efp_peer_detection_from_payload(
        dict(_BELL_EFP),
        monitor_offset=_OFFSET,
        local_x=_LOCAL_CLICK[0],
        local_y=_LOCAL_CLICK[1],
        existing=[],
        icon_detections=[ocr_bell],
    )
    assert peer is not None
    assert _uia_primary_is_not_uia_sourced(ocr_bell, [peer, ocr_bell]) is False


def test_bell_peer_without_overlapping_icon_falls_back_to_unknown() -> None:
    far_icon = _detection_from_bbox(
        (100, 500, 20, 20),
        YOLO_CLASS_ELEMENT,
        text="",
        icons=[dict(_BELL_ICON)],
        source="ocr",
    )
    peer = _efp_peer_detection_from_payload(
        dict(_BELL_EFP),
        monitor_offset=_OFFSET,
        local_x=_LOCAL_CLICK[0],
        local_y=_LOCAL_CLICK[1],
        existing=[],
        icon_detections=[far_icon],
    )
    assert peer is not None
    unknown = unknown_icon_record(pua=_BELL)
    assert peer.icons == [unknown]
    assert (
        format_drag_candidate_anchor(_candidate(peer, "uia_efp"))
        == f"「{unknown['chinese_id']}」圖示"
    )
