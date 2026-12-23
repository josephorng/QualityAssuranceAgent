"""Side orders, candidate caps, icon id sets, and other shared constants."""

from __future__ import annotations

from src.common.nearby_side import (
    LandmarkCell,
    Side,
)


# Closest unique multi-char text/icon on each directed script side
# (four cardinals + four diagonals). INSIDE is reserved for container landmarks.
_DIRECTED_LOCATE_SIDES = frozenset(
    {
        Side.LEFT,
        Side.RIGHT,
        Side.ABOVE,
        Side.BELOW,
        Side.UPPER_LEFT,
        Side.UPPER_RIGHT,
        Side.LOWER_LEFT,
        Side.LOWER_RIGHT,
    }
)
_DIRECTED_SIDE_ORDER = (
    Side.LEFT,
    Side.RIGHT,
    Side.ABOVE,
    Side.BELOW,
    Side.UPPER_LEFT,
    Side.UPPER_RIGHT,
    Side.LOWER_LEFT,
    Side.LOWER_RIGHT,
)
_MIN_NEARBY_TEXT_CANDIDATES = 8
_MIN_NEARBY_ICON_CANDIDATES = 5
# Recording HTML「點擊目標」radio list: closest labeled candidates only.
_MAX_PRIMARY_TARGET_OPTIONS = 10
# Manual steps with no click point need a wider gallery than proximity-ranked picks.
_MAX_PICK_TARGET_OPTIONS = 80
# Recording HTML「附近地標」: max options per directed side (closest to click).
_MAX_NEARBY_LANDMARK_OPTIONS_PER_SIDE = 10
# Prefer at least this many multi-char text neighbors in each directional cell.
_MIN_MULTI_CHAR_TEXT_PER_SIDE = 2
# Cap uniqueness-grow trials (Excel sheets can have hundreds of lookalike peers).
_MAX_UNIQUENESS_GROW_TRIALS = 24
# Keep primary + nearest-N when rebuilding YOLO fallback / dense nearby work.
_NEARBY_COMPILE_CANDIDATE_CAP = 48
_DRAG_OFFSET_THRESHOLD_PX = 5
# OCR boxes hug glyphs; pad so a near-miss click still counts as on-target.
_BBOX_HIT_TOLERANCE_PX = 4
_CONTAINER_LANDMARK_CLASSES = frozenset({"input", "scrollbar"})
# Icons that are themselves the clickable control. Only these beat overlapping
# OCR text in click/drop primary ranking; decorative icons (頭像, Chrome, …)
# lose to any visible text so labels like 「是」 win over misread glyph icons.
_CONTROL_CHROME_ICON_IDS = frozenset(
    {
        "收合節點",
        "展開節點",
        "方框、矩形框線",
        "向下V箭頭",
        "向上V箭頭",
        "空心圓圈、單選鈕",
        "單選鈕核取",
        "已勾選方框",
        "向上雙V箭頭",
        "向下雙V箭頭",
        "加號",
        "網格檢視",
    }
)
# Decorative / branding icons lose to any visible OCR text (including 1-char).
_DECORATIVE_ICON_IDS = frozenset(
    {
        "頭像、使用者頭像",
        "Chrome",
    }
)
# UIA Name/AutomationId strings longer than this (or URL-like) do not count
# toward recording landmark sufficiency. The check lives in uia_probe.
# Sentinel: build_vision_context_at_point uses the event press snapshot unless
# the caller passes a snapshot (including None to force a live FindAll).
_UIA_SNAPSHOT_UNSET = object()
# All eight directed sides used for recording HTML landmark side groups.
_DIRECTIONAL_LANDMARK_CELLS = frozenset(
    {
        LandmarkCell.LEFT,
        LandmarkCell.RIGHT,
        LandmarkCell.ABOVE,
        LandmarkCell.BELOW,
        LandmarkCell.UPPER_LEFT,
        LandmarkCell.UPPER_RIGHT,
        LandmarkCell.LOWER_LEFT,
        LandmarkCell.LOWER_RIGHT,
    }
)
# Tier-0 text landmark preference by where the landmark sits relative to the target.
# Lower rank is preferred: left → right → top → bottom; diagonals/center last.
_TIER0_CELL_RANK: dict[LandmarkCell, int] = {
    LandmarkCell.LEFT: 0,
    LandmarkCell.RIGHT: 1,
    LandmarkCell.ABOVE: 2,
    LandmarkCell.BELOW: 3,
}
_TIER0_NON_CARDINAL_RANK = 4


_VISION_PATHS = frozenset({"uia", "yolo_ocr"})
