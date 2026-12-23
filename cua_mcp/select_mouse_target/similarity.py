"""Label normalization, similarity scores, and exact-match candidate filters."""

from __future__ import annotations

from difflib import SequenceMatcher
import unicodedata

from cua_mcp.select_ui_element import (
    UiDetection,
    _ANCHOR_SUFFIX_BY_CLASS,
    _sort_detections_reading_order,
)
from src.common.run_state import (
    log_info_if_ready as _log_info,
)


# Class-only anchors (no OCR/icons) need these labels so similarity prefilter
# can keep them when the instruction is e.g. 輸入欄 or 滾動條.
_CLASS_MATCH_LABELS: frozenset[str] = frozenset({"input", "scrollbar"})


def _detection_match_labels(det: UiDetection) -> set[str]:
    """Labels used to find similar candidates: OCR text, icon ids, and class labels.

    For ``input`` / ``scrollbar``, also includes the Chinese class name (輸入欄 /
    滾動條) so class-only anchors survive the similarity prefilter.
    """
    labels: set[str] = set()
    text = (det.text or "").strip()
    if text:
        labels.add(text)
    for icon in det.icons or []:
        chinese_id = str(icon.get("chinese_id", "")).strip()
        if chinese_id:
            labels.add(chinese_id)
    if det.class_name in _CLASS_MATCH_LABELS:
        class_label = _ANCHOR_SUFFIX_BY_CLASS.get(det.class_name, "").strip()
        if class_label:
            labels.add(class_label)
    return labels


def _expand_keep_indices_with_similar(
    detections: list[UiDetection],
    keep_indices: list[int],
) -> list[int]:
    """
    Expand ``keep_indices`` with every detection that shares a text/icon label.

    If the model keeps one ``圖片`` text row, also keep other ``圖片`` text rows and
    element rows whose icon label is ``圖片``. Blank detections (no text/icons) are
    never used as similarity seeds and never matched by label overlap.
    """
    if not keep_indices:
        return []

    seed_labels: set[str] = set()
    for idx in keep_indices:
        if 0 <= idx < len(detections):
            seed_labels |= _detection_match_labels(detections[idx])

    if not seed_labels:
        return list(keep_indices)

    kept = set(keep_indices)
    expanded: list[int] = []
    for i, det in enumerate(detections):
        if i in kept or (_detection_match_labels(det) & seed_labels):
            expanded.append(i)
    return expanded


# Quote/bracket pairs that may wrap a hub target name (e.g. 「擷取」文字).
# Pair forms use distinct open/close; ASCII ``"…"`` uses the same glyph twice.
_SIMILARITY_WRAP_PAIRS: tuple[tuple[str, str], ...] = (
    ("「", "」"),
    ("『", "』"),
    ("【", "】"),
    ("〔", "〕"),
    ("[", "]"),
    ('"', '"'),
)

# Whitespace variants stripped at edges before unwrap; pipe added after unwrap.
_SIMILARITY_WHITESPACE = " \t\n\r\f\v\u00a0\u3000"
_SIMILARITY_EDGE_CHARS = _SIMILARITY_WHITESPACE + "|"
_SIMILARITY_SPACE_FOLD = str.maketrans({"\u00a0": " ", "\u3000": " "})
_SIMILARITY_DASH_FOLD = str.maketrans(
    {
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\uff0d": "-",  # fullwidth hyphen-minus
        "\u2500": "-",  # box drawings light horizontal
    }
)
_SIMILARITY_CJK_PUNCT_FOLD = str.maketrans({"。": ".", "、": ","})
_SIMILARITY_LOOKALIKE_FOLD = str.maketrans({"I": "l", "1": "l", "O": "0"})


def _strip_similarity_edges(text: str, chars: str = _SIMILARITY_EDGE_CHARS) -> str:
    """Strip leading/trailing ``chars`` until stable."""
    while True:
        stripped = text.strip(chars)
        if stripped == text:
            return stripped
        text = stripped


def _canonicalize_similarity_text(text: str) -> str:
    """OCR/typography folds applied after hub-wrapper unwrap."""
    text = _strip_similarity_edges(text)
    if not text:
        return ""
    # Pre-NFKC: fold leaders that NFKC would otherwise turn into ``..`` / leave odd.
    text = text.replace("⋯", "…").replace("‥", "…")
    text = unicodedata.normalize("NFKC", text)
    # Post-NFKC: HORIZONTAL ELLIPSIS compatibility-decomposes to ASCII ``...``.
    text = text.replace("...", "…")
    text = text.translate(_SIMILARITY_SPACE_FOLD)
    text = _strip_similarity_edges(text)
    text = text.translate(_SIMILARITY_DASH_FOLD)
    text = text.translate(_SIMILARITY_CJK_PUNCT_FOLD)
    return text.translate(_SIMILARITY_LOOKALIKE_FOLD)


# Trailing words that mean the wrap is a hub class wrapper (``「X」文字``),
# not part of the accessible name. Longer tokens first for startswith checks.
_HUB_UNWRAP_TRAILING_SUFFIXES: tuple[str, ...] = (
    "清單項目",
    "功能表項目",
    "樹狀項目",
    "資料項目",
    "超連結",
    "輸入欄",
    "滾動條",
    "圖示",
    "按鈕",
    "文字",
    "未知",
    "元素",
)


def _hub_unwrap_trailing_ok(suffix: str) -> bool:
    """True when text after a wrap is empty or a hub class suffix (plus junk)."""
    trailing = _strip_similarity_edges(suffix or "", _SIMILARITY_WHITESPACE)
    if not trailing:
        return True
    return any(
        trailing == word or trailing.startswith(word)
        for word in _HUB_UNWRAP_TRAILING_SUFFIXES
    )


def _normalize_recorded_anchor_label(label: str) -> str:
    """Canonicalize a recorded/UIA name without hub-wrapper unwrap.

    Structured ``anchor_text`` values such as ``[檔案] 索引標籤`` must compare
    equal to the live Name string; treating ``[]`` as a hub wrapper would drop
    the role suffix and break exact match. Shell status tails (running-window
    counts, pinned) are stripped before lookalike folds so ``1`` stays a digit.
    """
    from src.recorder.uia_probe import canonicalize_uia_shell_status_label

    text = _strip_similarity_edges(label or "", _SIMILARITY_WHITESPACE)
    if not text:
        return ""
    return _canonicalize_similarity_text(canonicalize_uia_shell_status_label(text))


def _normalize_similarity_label(label: str) -> str:
    """Normalize a label for similarity matching against OCR / hub queries.

    Unwrap hub wrappers so ``「擷取」文字`` compares as ``擷取`` against raw OCR
    (leftmost pair among ``""`` / ``「」`` / ``『』`` / ``【】`` / ``〔〕`` / ``[]``).
    Unwrap only when the wrap sits inside a longer phrase (spatial landmarks) or
    the trailing text is a hub class suffix — so Office names like
    ``[檔案] 索引標籤`` keep their brackets instead of collapsing to ``檔案``.
    Then canonicalize: strip edge whitespace/``|``, fold ellipsis leaders, NFKC
    (then re-fold ASCII ``...``), space/dash/CJK punct folds, and lookalikes
    ``I``/``1``→``l``, ``O``→``0``. Class-only anchors such as ``輸入欄`` /
    ``滾動條`` are unchanged aside from those folds.
    """
    text = _strip_similarity_edges(label or "", _SIMILARITY_WHITESPACE)
    if not text:
        return ""

    best_start: int | None = None
    best_end: int | None = None
    for open_ch, close_ch in _SIMILARITY_WRAP_PAIRS:
        start = text.find(open_ch)
        if start < 0:
            continue
        end = text.find(close_ch, start + len(open_ch))
        if end <= start:
            continue
        if best_start is None or start < best_start:
            best_start, best_end = start, end

    if best_start is not None and best_end is not None:
        prefix = text[:best_start]
        suffix = text[best_end + 1 :]
        # Embedded wraps (``在「註解」按鈕的左邊``) always unwrap. Edge-only wraps
        # unwrap only when the trailing text is a hub class suffix — not when it
        # is more of the accessible name (``[檔案] 索引標籤``).
        if prefix.strip() or _hub_unwrap_trailing_ok(suffix):
            inner = _strip_similarity_edges(
                text[best_start + 1 : best_end], _SIMILARITY_WHITESPACE
            )
            if inner:
                text = inner
    from src.recorder.uia_probe import canonicalize_uia_shell_status_label

    # Shell status before lookalike folds (``1``→``l`` would break running counts).
    return _canonicalize_similarity_text(canonicalize_uia_shell_status_label(text))


def _sequence_ratio(left: str, right: str) -> float:
    """Case-insensitive ``SequenceMatcher`` ratio for already-normalized strings."""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left.casefold(), right.casefold()).ratio()


def _pipe_aware_normalized_similarity(left_n: str, right_n: str) -> float:
    """Full-string similarity, plus Name|Value head/tail when either side has ``|``.

    Compound UIA labels such as ``異動認列|TopTab|Allot`` must match short OCR
    ``異動認列`` (Name) and ``電腦名稱|lannie-Ubuntu26`` must match Value-only OCR.
    Uses the same first-``|`` split as :func:`split_uia_name_value_label`.
    """
    score = _sequence_ratio(left_n, right_n)
    if "|" not in left_n and "|" not in right_n:
        return score

    from src.recorder.uia_probe import split_uia_name_value_label

    left_name, left_value = split_uia_name_value_label(left_n)
    right_name, right_value = split_uia_name_value_label(right_n)
    candidates = [score]
    if left_name:
        candidates.append(_sequence_ratio(left_name, right_n))
        if right_name:
            candidates.append(_sequence_ratio(left_name, right_name))
    if left_value:
        candidates.append(_sequence_ratio(left_value, right_n))
        if right_value:
            candidates.append(_sequence_ratio(left_value, right_value))
    if right_name:
        candidates.append(_sequence_ratio(left_n, right_name))
    if right_value:
        candidates.append(_sequence_ratio(left_n, right_value))
    return max(candidates)


def _label_similarity(a: str, b: str) -> float:
    """Case-insensitive string similarity in ``[0, 1]``."""
    left = (a or "").strip()
    right = (b or "").strip()
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_n = _normalize_similarity_label(left)
    right_n = _normalize_similarity_label(right)
    if not left_n or not right_n:
        return 0.0
    if left_n == right_n:
        return 1.0
    return _pipe_aware_normalized_similarity(left_n, right_n)


def _recorded_anchor_label_similarity(query: str, label: str) -> float:
    """Similarity for structured ``anchor_text`` (no hub-wrapper unwrap)."""
    left = (query or "").strip()
    right = (label or "").strip()
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_n = _normalize_recorded_anchor_label(left)
    right_n = _normalize_recorded_anchor_label(right)
    if not left_n or not right_n:
        return 0.0
    if left_n == right_n:
        return 1.0
    return _pipe_aware_normalized_similarity(left_n, right_n)


def _detection_similarity_to_query(
    det: UiDetection,
    query: str,
    *,
    recorded_anchor: bool = False,
) -> float:
    """Best similarity between ``query`` and a detection's OCR text / icon ids."""
    query = (query or "").strip()
    if not query:
        return 0.0
    score_fn = (
        _recorded_anchor_label_similarity
        if recorded_anchor
        else _label_similarity
    )
    return max(
        (
            score_fn(query, label)
            for label in _detection_match_labels(det)
            if label
        ),
        default=0.0,
    )


def _detection_exact_match_to_query(
    det: UiDetection,
    query: str,
    *,
    recorded_anchor: bool = False,
) -> bool:
    """True when a detection label equals ``query`` after similarity normalization.

    Used on the UIA path where Name/Value strings are deterministic. Wrapper
    forms such as ``「空白活頁簿」文字`` still match raw ``空白活頁簿``.
    When ``recorded_anchor`` is set, skip hub-wrapper unwrap so Office names
    like ``[檔案] 索引標籤`` stay intact on both sides.
    """
    normalize = (
        _normalize_recorded_anchor_label
        if recorded_anchor
        else _normalize_similarity_label
    )
    query_n = normalize(query or "")
    if not query_n:
        return False
    return any(
        normalize(label) == query_n
        for label in _detection_match_labels(det)
        if label
    )


def _anchor_indices_by_exact_match(
    detections: list[UiDetection],
    anchor: str,
    *,
    recorded_anchor: bool = False,
) -> list[int]:
    """Indices whose labels exactly match ``anchor`` after normalization."""
    if not detections or not (anchor or "").strip():
        return []
    return [
        i
        for i, det in enumerate(detections)
        if _detection_exact_match_to_query(
            det, anchor, recorded_anchor=recorded_anchor
        )
    ]


def _prefilter_detections_by_exact_match(
    detections: list[UiDetection],
    anchor: str,
    nearby: list[str],
    *,
    recorded_anchor: bool = False,
) -> tuple[list[int], list[int]]:
    """Anchor/nearby index buckets using normalized exact label equality."""
    anchor_indices = _anchor_indices_by_exact_match(
        detections, anchor, recorded_anchor=recorded_anchor
    )
    anchor_set = set(anchor_indices)
    nearby_indices: list[int] = []
    nearby_seen: set[int] = set()
    for query in nearby:
        if not (query or "").strip():
            continue
        for i in _anchor_indices_by_exact_match(detections, query):
            if i in anchor_set or i in nearby_seen:
                continue
            nearby_indices.append(i)
            nearby_seen.add(i)
    return anchor_indices, nearby_indices


def _filter_mouse_candidates_exact(
    detections: list[UiDetection],
    anchor: str,
    nearby: list[str],
    *,
    recorded_anchor: bool = False,
) -> tuple[list[UiDetection], list[UiDetection]]:
    """Split detections into anchor vs nearby via normalized exact match."""
    if not detections:
        return [], []
    anchor_indices, nearby_indices = _prefilter_detections_by_exact_match(
        detections, anchor, nearby, recorded_anchor=recorded_anchor
    )
    _log_info(
        "_filter_mouse_candidates: exact split "
        f"detections={len(detections)} anchor={len(anchor_indices)} "
        f"nearby={len(nearby_indices)}"
    )
    if not anchor_indices and not nearby_indices:
        return [], []
    anchor_expanded = _expand_keep_indices_with_similar(detections, anchor_indices)
    nearby_expanded = _expand_keep_indices_with_similar(detections, nearby_indices)
    anchor_set = set(anchor_expanded)
    nearby_expanded = [i for i in nearby_expanded if i not in anchor_set]
    return (
        [detections[i] for i in anchor_expanded],
        [detections[i] for i in nearby_expanded],
    )


# Minimum SequenceMatcher score to keep a candidate before the LLM filter.
# 0.5 keeps single-char OCR garbles (e.g. 活頁通Txlsx ↔ 活頁簿1.xlsx ≈ 0.71).
_MOUSE_FILTER_SIMILARITY_THRESHOLD = 0.5


def _detections_label_similar(
    left: UiDetection,
    right: UiDetection,
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> bool:
    """True when any OCR/icon/class label pair scores at least ``threshold``."""
    labels_left = _detection_match_labels(left)
    labels_right = _detection_match_labels(right)
    if not labels_left or not labels_right:
        return False
    for a in labels_left:
        for b in labels_right:
            if _label_similarity(a, b) >= threshold:
                return True
    return False


def _detections_similar_to(
    chosen: UiDetection,
    detections: list[UiDetection],
    *,
    threshold: float = _MOUSE_FILTER_SIMILARITY_THRESHOLD,
) -> list[UiDetection]:
    """
    Return YOLO detections label-similar to ``chosen``, in reading order.

    Peers are sorted top-to-bottom then left-to-right so overlay box numbers and
    LLM candidate ``[index N]`` rows match spatial ordinals (第一 / 第二 / …).
    ``chosen`` is always included when it has match labels. Blank detections
    never match.
    """
    if not _detection_match_labels(chosen):
        return [chosen]

    peers: list[UiDetection] = [chosen]
    seen: set[int] = {id(chosen)}
    for det in detections:
        if id(det) in seen:
            continue
        if not _detections_label_similar(chosen, det, threshold=threshold):
            continue
        peers.append(det)
        seen.add(id(det))
    return _sort_detections_reading_order(peers)
