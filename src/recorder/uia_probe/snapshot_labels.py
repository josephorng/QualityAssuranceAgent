"""Check whether a UIA snapshot's text labels cover a point or EFP label."""

from __future__ import annotations

from typing import Any

from src.recorder.uia_probe._constants import (
    _SPARSE_LABELED_TEXT_FLOOR,
    RectXywh,
    ScreenXyxy,
)
from src.recorder.uia_probe.labels import (
    is_oversized_uia_rect,
    canonicalize_uia_shell_status_label,
    is_usable_uia_landmark_label,
    ocr_uia_labels_soft_agree,
    is_weak_efp_hub_label,
    resolve_usable_uia_probe_label,
)


def _snapshot_window_xywh(snapshot: dict[str, Any] | None) -> RectXywh | None:
    if not isinstance(snapshot, dict):
        return None
    raw = snapshot.get("window")
    if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
        return None
    try:
        return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    except (TypeError, ValueError):
        return None


def _point_in_screen_xyxy(x: int, y: int, box: ScreenXyxy) -> bool:
    return int(box[0]) <= int(x) < int(box[2]) and int(box[1]) <= int(y) < int(box[3])


def _text_row_screen_xyxy(row: object) -> ScreenXyxy | None:
    if not isinstance(row, dict):
        return None
    box = row.get("bbox")
    if not (isinstance(box, (list, tuple)) and len(box) == 4):
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in box[:4])
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def usable_covering_snapshot_text_labels(
    snapshot: dict[str, Any] | None,
    screen_xy: tuple[int, int] | None,
) -> list[str]:
    """Usable non-oversized ``texts`` labels whose bbox covers ``screen_xy``.

    Ignores pane ``inputs`` — huge WinForms panels must not count as cover.
    """
    if not isinstance(snapshot, dict) or screen_xy is None:
        return []
    texts = snapshot.get("texts")
    if not isinstance(texts, list):
        return []
    try:
        px, py = int(screen_xy[0]), int(screen_xy[1])
    except (TypeError, ValueError, IndexError):
        return []
    window = _snapshot_window_xywh(snapshot)
    labels: list[str] = []
    for row in texts:
        if not isinstance(row, dict):
            continue
        label = str(row.get("text") or "").strip()
        if not is_usable_uia_landmark_label(label) or is_weak_efp_hub_label(label):
            continue
        xyxy = _text_row_screen_xyxy(row)
        if xyxy is None:
            continue
        x1, y1, x2, y2 = xyxy
        xywh = (x1, y1, x2 - x1, y2 - y1)
        if window is not None and is_oversized_uia_rect(xywh, window):
            continue
        if _point_in_screen_xyxy(px, py, xyxy):
            labels.append(label)
    return labels


def count_usable_snapshot_text_labels(snapshot: dict[str, Any] | None) -> int:
    """Count unique usable non-weak labeled ``texts`` rows (not pane inputs)."""
    if not isinstance(snapshot, dict):
        return 0
    texts = snapshot.get("texts")
    if not isinstance(texts, list):
        return 0
    seen: set[str] = set()
    for row in texts:
        if not isinstance(row, dict):
            continue
        label = str(row.get("text") or "").strip()
        if not is_usable_uia_landmark_label(label) or is_weak_efp_hub_label(label):
            continue
        key = canonicalize_uia_shell_status_label(label).casefold()
        if key:
            seen.add(key)
    return len(seen)


def uia_snapshot_has_rich_labels(
    snapshot: dict[str, Any] | None,
    *,
    min_labels: int = _SPARSE_LABELED_TEXT_FLOOR,
) -> bool:
    """True when FindAll ``texts`` alone can supply nearby landmarks."""
    return count_usable_snapshot_text_labels(snapshot) >= int(min_labels)


def efp_cover_label_from_payload(payload: dict[str, Any] | None) -> str:
    """Usable EFP landmark label for the cover gate, or ``\"\"`` when unusable."""
    if not isinstance(payload, dict):
        return ""
    label = resolve_usable_uia_probe_label(
        name=str(payload.get("name") or "").strip(),
        value=str(payload.get("value") or "").strip(),
    )
    if (
        not label
        or not is_usable_uia_landmark_label(label)
        or is_weak_efp_hub_label(label)
    ):
        return ""
    return label


def snapshot_efp_label_covered(
    snapshot: dict[str, Any] | None,
    screen_xy: tuple[int, int] | None,
    efp_label: str,
) -> bool:
    """True when a usable FindAll text under ``screen_xy`` soft-agrees with EFP."""
    needle = str(efp_label or "").strip()
    if not needle:
        return False
    covering = usable_covering_snapshot_text_labels(snapshot, screen_xy)
    if not covering:
        return False
    return any(ocr_uia_labels_soft_agree(label, needle) for label in covering)


def uia_snapshot_covers_efp_at_point(
    snapshot: dict[str, Any] | None,
    screen_xy: tuple[int, int] | None,
    *,
    efp_payload: dict[str, Any] | None = None,
    efp_label: str = "",
) -> bool:
    """Hover/settle cover: agreeing labeled text under the cursor (not panes).

    When ``efp_label`` / payload yields a usable EFP label, require soft-agree.
    When no EFP label is available, any usable covering text counts.
    """
    label = str(efp_label or "").strip() or efp_cover_label_from_payload(efp_payload)
    if label:
        return snapshot_efp_label_covered(snapshot, screen_xy, label)
    return bool(usable_covering_snapshot_text_labels(snapshot, screen_xy))
