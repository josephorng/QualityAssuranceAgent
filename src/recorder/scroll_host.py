"""Recorded identity of the UIA element that holds a scroll position.

Recording stores ``scroll_host`` next to ``scroll`` / ``scroll_source`` so replay
can find the same element again without depending on a pinned screen pixel.

Shape (all keys optional except what makes the host identifiable)::

    {
      "axes": ["vertical"],
      "source": "scroll_pattern",
      "control_type": "pane",
      "automation_id": "...",
      "class_name": "...",
      "name": "...",
      "sibling_index": 2,
      "rel_bbox": [x, y, w, h],          # window-relative, tiebreaker only
      "window": {"class_name", "process_name", "title"},
      "chain": [ {node}, ... ],           # host's parent first, top-level window last
      "chain_complete": true,             # chain reaches the top-level window
    }

This module is pure (no UI Automation): normalization, node scoring and
candidate picking. The UIA walk lives in ``verify_signals``.
"""

from __future__ import annotations

from typing import Any

SCROLL_HOST_CHAIN_MAX = 8
SCROLL_HOST_NAME_MAX_CHARS = 80
# A window-relative bbox only breaks ties between equally scored candidates.
SCROLL_HOST_BBOX_TIE_PX = 48
SCROLL_HOST_BBOX_TIE_GAP_PX = 16

_AXES = ("vertical", "horizontal")
_NODE_TEXT_KEYS = ("control_type", "automation_id", "class_name", "name")

# Score weights. A node must at least match its control type.
_W_CONTROL_TYPE = 1.0
_W_AUTOMATION_ID = 3.0
_W_CLASS_NAME = 2.0
_W_SIBLING_INDEX = 1.0
_W_NAME = 0.5


def _text(raw: Any) -> str:
    return str(raw or "").strip()


def normalize_scroll_node(raw: Any) -> dict[str, Any]:
    """Copy a node signature, dropping empty keys. Empty dict when unusable."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for key in _NODE_TEXT_KEYS:
        text = _text(raw.get(key))
        if key == "name" and len(text) > SCROLL_HOST_NAME_MAX_CHARS:
            text = ""
        if text:
            out[key] = text
    index = raw.get("sibling_index")
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        out["sibling_index"] = int(index)
    return out


def _normalize_bbox(raw: Any) -> list[int] | None:
    if not (isinstance(raw, (list, tuple)) and len(raw) == 4):
        return None
    try:
        x, y, w, h = (int(v) for v in raw)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return [x, y, w, h]


def _normalize_window(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for key in ("class_name", "process_name", "title"):
        text = _text(raw.get(key))
        if text:
            out[key] = text
    return out


def normalize_scroll_host(raw: Any) -> dict[str, Any] | None:
    """Return a clean ``scroll_host`` dict, or ``None`` when it is unusable.

    Usable means the host node itself carries at least a control type,
    AutomationId, or class name.
    """
    if not isinstance(raw, dict):
        return None
    node = normalize_scroll_node(raw)
    if not any(key in node for key in ("control_type", "automation_id", "class_name")):
        return None
    out: dict[str, Any] = dict(node)
    axes = [
        axis
        for axis in (raw.get("axes") if isinstance(raw.get("axes"), (list, tuple)) else [])
        if axis in _AXES
    ]
    if axes:
        out["axes"] = sorted(set(axes), key=_AXES.index)
    source = _text(raw.get("source"))
    if source:
        out["source"] = source
    bbox = _normalize_bbox(raw.get("rel_bbox"))
    if bbox is not None:
        out["rel_bbox"] = bbox
    window = _normalize_window(raw.get("window"))
    if window:
        out["window"] = window
    chain: list[dict[str, Any]] = []
    raw_chain = raw.get("chain")
    if isinstance(raw_chain, (list, tuple)):
        for item in raw_chain[:SCROLL_HOST_CHAIN_MAX]:
            sig = normalize_scroll_node(item)
            if sig:
                chain.append(sig)
    if chain:
        out["chain"] = chain
        out["chain_complete"] = bool(raw.get("chain_complete"))
    return out


def scroll_host_node(host: dict[str, Any]) -> dict[str, Any]:
    """The host's own node signature (no chain / window / bbox)."""
    return normalize_scroll_node(host)


def scroll_host_levels(host: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Node specs to descend, top-down, from below the window root to the host.

    Returns ``None`` when the recorded chain does not reach the top-level window
    (too deep to follow from the root); the caller then searches descendants for
    the host node instead.
    """
    chain = host.get("chain")
    if not isinstance(chain, list) or not chain or not host.get("chain_complete"):
        return None
    # chain[-1] is the top-level window itself, resolved from its hwnd.
    parents_below_root = list(reversed(chain[:-1]))
    return [*parents_below_root, scroll_host_node(host)]


def scroll_host_subroot_levels(
    host: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Sub-root spec and top-down levels for an incomplete chain (e.g. RootWebArea).

    When ``chain_complete`` is False and the outermost recorded ancestor is a
    ``document`` (or has ``automation_id == 'RootWebArea'``), replay can find
    that sub-root and descend the recorded chain instead of running a full BFS.
    """
    if host.get("chain_complete"):
        return None
    chain = host.get("chain")
    if not isinstance(chain, list) or not chain:
        return None
    outer = chain[-1]
    if not isinstance(outer, dict):
        return None
    outer_type = _text(outer.get("control_type")).lower()
    outer_aid = _text(outer.get("automation_id"))
    if outer_type != "document" and outer_aid != "RootWebArea":
        return None
    parents_below_subroot = list(reversed(chain[:-1]))
    return outer, [*parents_below_subroot, scroll_host_node(host)]


def scroll_host_bbox_center(
    host: dict[str, Any],
    root_left: int,
    root_top: int,
) -> tuple[int, int] | None:
    """Screen-space center of ``host['rel_bbox']`` mapped onto a live window."""
    bbox = _normalize_bbox(host.get("rel_bbox"))
    if bbox is None:
        return None
    rx, ry, rw, rh = bbox
    return (int(root_left) + rx + rw // 2, int(root_top) + ry + rh // 2)


def scroll_host_display_label(host: dict[str, Any]) -> str:
    """Short human-readable label for a recorded ``scroll_host``."""
    if not isinstance(host, dict):
        return "滾動區域"
    for key in ("name", "automation_id", "class_name", "control_type"):
        val = _text(host.get(key))
        if val:
            return val[:SCROLL_HOST_NAME_MAX_CHARS]
    return "滾動區域"


def score_scroll_node(spec: dict[str, Any], candidate: dict[str, Any]) -> float | None:
    """How well ``candidate`` matches the recorded node ``spec``.

    ``None`` is a hard mismatch (different control type, or both sides name a
    different AutomationId / class). ``Name`` and ``sibling_index`` only add to
    the score: Explorer names are localized and dynamic.
    """
    spec_type = _text(spec.get("control_type"))
    cand_type = _text(candidate.get("control_type"))
    if spec_type and cand_type and spec_type != cand_type:
        return None
    score = 0.0
    if spec_type and cand_type:
        score += _W_CONTROL_TYPE
    for key, weight in (
        ("automation_id", _W_AUTOMATION_ID),
        ("class_name", _W_CLASS_NAME),
    ):
        want = _text(spec.get(key))
        have = _text(candidate.get(key))
        if want and have:
            if want != have:
                return None
            score += weight
    if (
        isinstance(spec.get("sibling_index"), int)
        and spec.get("sibling_index") == candidate.get("sibling_index")
    ):
        score += _W_SIBLING_INDEX
    want_name = _text(spec.get("name"))
    if want_name and want_name == _text(candidate.get("name")):
        score += _W_NAME
    return score


def _bbox_distance(left: Any, right: Any) -> int | None:
    a = _normalize_bbox(left)
    b = _normalize_bbox(right)
    if a is None or b is None:
        return None
    return max(abs(a[i] - b[i]) for i in range(4))


def pick_scroll_candidate(
    host: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> int | None:
    """Index of the clear best candidate for ``host``, else ``None``.

    Each candidate is a node signature plus optional ``path_score`` (sum of the
    ancestor level scores) and ``rel_bbox``. Equal top scores are broken by
    window-relative bbox distance only when one candidate is clearly closest.
    """
    spec = scroll_host_node(host)
    scored: list[tuple[float, int]] = []
    for index, candidate in enumerate(candidates):
        node_score = score_scroll_node(spec, candidate)
        if node_score is None:
            continue
        path = candidate.get("path_score")
        total = node_score + (float(path) if isinstance(path, (int, float)) else 0.0)
        scored.append((total, index))
    if not scored:
        return None
    best = max(total for total, _ in scored)
    top = [index for total, index in scored if abs(total - best) < 1e-9]
    if len(top) == 1:
        return top[0]
    want_bbox = host.get("rel_bbox")
    ranked: list[tuple[int, int]] = []
    for index in top:
        distance = _bbox_distance(want_bbox, candidates[index].get("rel_bbox"))
        if distance is not None:
            ranked.append((distance, index))
    if not ranked:
        return None
    ranked.sort()
    if ranked[0][0] > SCROLL_HOST_BBOX_TIE_PX:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < SCROLL_HOST_BBOX_TIE_GAP_PX:
        return None
    return ranked[0][1]
