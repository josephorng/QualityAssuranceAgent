"""ElementFromPoint identity, parents, and leaf metadata checks at a point."""

from __future__ import annotations

from typing import Any

from src.common.run_state import (
    log_info_if_ready as _log_info,
)


def _recorded_efp_present(name: str | None, value: str | None) -> bool:
    return bool(str(name or "").strip() or str(value or "").strip())


def _normalize_hub_source(hub_source: str | None) -> str | None:
    """Return ``uia_efp`` or ``None`` for missing/unknown (findall dropped)."""
    text = str(hub_source or "").strip().lower()
    if text == "uia_efp":
        return text
    return None


def _is_uia_family_source(source: str | None) -> bool:
    """True for FindAll / EFP UIA sources (not YOLO/OCR deferred boxes)."""
    text = str(source or "").strip().lower()
    return text in ("", "uia", "uia_efp")


def _should_run_constellation_efp(
    *,
    hub_source: str | None,
    landmark_geometry: dict[str, Any] | None,
    recorded_efp_name: str | None,
    recorded_efp_value: str | None,
    anchor: str,
) -> bool:
    """True when UIA-first should hard-run constellation-EFP verify.

    New format only: ``hub_source=uia_efp`` with landmark geometry and recorded
    EFP Name/Value. Missing ``hub_source`` does not soft-agree into constellation.
    """
    del anchor  # legacy soft-agree removed; kept for call-site compatibility
    if landmark_geometry is None or not _recorded_efp_present(
        recorded_efp_name, recorded_efp_value
    ):
        return False
    return _normalize_hub_source(hub_source) == "uia_efp"


def _efp_name_value_matches(
    live_name: str,
    live_value: str,
    recorded_name: str,
    recorded_value: str,
) -> bool:
    """True when live EFP matches recorded Name/Value.

    Name agrees after stripping disposable Windows shell-status tails
    (`` - 已釘選``, `` - N 個執行中視窗``, `` (已釘選)``, …). Value is
    strip-equal / URL-session equal, or the same shell-status agree when
    both sides carry those tails.
    """
    from src.recorder.uia_probe import (
        uia_shell_status_names_agree,
        uia_value_matches,
    )

    rn = str(recorded_name or "").strip()
    rv = str(recorded_value or "").strip()
    ln = str(live_name or "").strip()
    lv = str(live_value or "").strip()
    if not rn and not rv:
        return True
    if rn and not uia_shell_status_names_agree(ln, rn):
        return False
    if rv and not uia_value_matches(rv, lv):
        if not (lv and uia_shell_status_names_agree(lv, rv)):
            return False
    return True


def _parents_agree_at_point(
    cx: int,
    cy: int,
    recorded_efp_parents: list[dict[str, str]] | None,
    *,
    parents_probe_fn: Any | None = None,
    log_prefix: str = "move_mouse",
) -> bool:
    """True when live parents at ``(cx, cy)`` agree with recorded ancestors.

    Empty recorded chain never vetoes (same as UIA-first). Probe errors veto.
    """
    from src.recorder.uia_probe import parents_chain_at_point, parents_chains_agree
    from src.recorder.uia_probe.parents import _normalize_parents_chain

    parents = _normalize_parents_chain(recorded_efp_parents)
    if not parents:
        return True
    try:
        if parents_probe_fn is not None:
            live = parents_probe_fn(int(cx), int(cy))
        else:
            live = parents_chain_at_point(int(cx), int(cy))
    except Exception as exc:
        _log_info(
            f"{log_prefix} parents_probe error "
            f"center=[{int(cx)},{int(cy)}] err={exc!r}"
        )
        return False
    ok = parents_chains_agree(parents, live)
    if not ok:
        _log_info(
            f"{log_prefix} parents_chain_miss "
            f"center=[{int(cx)},{int(cy)}] "
            f"recorded={parents!r} live={_normalize_parents_chain(live)!r}"
        )
    return ok


def _efp_leaf_meta_agree_at(
    cx: int,
    cy: int,
    *,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    hwnd: int | None = None,
    leaf_meta_probe_fn: Any | None = None,
    tree_match_fn: Any | None = None,
    log_prefix: str = "move_mouse",
) -> bool:
    """Validate live EFP ``control_type`` and TogglePattern presence at ``(cx, cy)``.

    Exact toggle state (``on``/``off``) is advisory/logged so a checkbox starting
    in the opposite state is not rejected before clicking.
    """
    rec_ct = str(recorded_efp_control_type or "").strip().lower()
    rec_toggle = str(recorded_efp_toggle_state or "").strip().lower()
    if not rec_ct and not rec_toggle:
        return True

    def _try_tree_fallback(reason: str) -> bool:
        if not rec_ct:
            return False
        try:
            if tree_match_fn is not None:
                ok = bool(
                    tree_match_fn(
                        int(cx),
                        int(cy),
                        control_type=rec_ct,
                        parents=recorded_efp_parents,
                        toggle_state=rec_toggle,
                    )
                )
            elif hwnd is not None and int(hwnd or 0) > 0:
                from src.recorder.uia_probe import efp_tree_match_at_point

                ok = efp_tree_match_at_point(
                    int(hwnd),
                    int(cx),
                    int(cy),
                    control_type=rec_ct,
                    parents=recorded_efp_parents,
                    toggle_state=rec_toggle,
                )
            else:
                return False
        except Exception as exc:
            _log_info(
                f"{log_prefix} efp_tree_fallback error "
                f"center=[{int(cx)},{int(cy)}] err={exc!r}"
            )
            return False
        if ok:
            _log_info(
                f"{log_prefix} efp_tree_fallback_hit "
                f"center=[{int(cx)},{int(cy)}] "
                f"reason={reason!r} recorded={rec_ct!r}"
            )
        return ok

    try:
        if leaf_meta_probe_fn is not None:
            meta = leaf_meta_probe_fn(int(cx), int(cy))
        else:
            from src.recorder.uia_probe import efp_leaf_meta_at_point

            meta = efp_leaf_meta_at_point(int(cx), int(cy))
    except Exception as exc:
        _log_info(
            f"{log_prefix} leaf_meta_probe error "
            f"center=[{int(cx)},{int(cy)}] err={exc!r}"
        )
        return False
    live_meta = meta if isinstance(meta, dict) else {}
    live_ct = str(live_meta.get("control_type") or "").strip().lower()
    live_toggle = str(live_meta.get("toggle_state") or "").strip().lower()
    if rec_ct and live_ct and live_ct != rec_ct:
        _log_info(
            f"{log_prefix} efp_control_type_miss "
            f"center=[{int(cx)},{int(cy)}] "
            f"recorded={rec_ct!r} live={live_ct!r}"
        )
        if _try_tree_fallback("efp_control_type_miss"):
            return True
        return False
    if rec_toggle:
        if not live_toggle:
            _log_info(
                f"{log_prefix} efp_toggle_pattern_miss "
                f"center=[{int(cx)},{int(cy)}] "
                f"recorded_toggle={rec_toggle!r}"
            )
            if _try_tree_fallback("efp_toggle_pattern_miss"):
                return True
            return False
        if live_toggle != rec_toggle:
            _log_info(
                f"{log_prefix} efp_toggle_state_diff "
                f"center=[{int(cx)},{int(cy)}] "
                f"recorded_toggle={rec_toggle!r} live_toggle={live_toggle!r}"
            )
    return True


def _efp_identity_and_parents_agree_at(
    cx: int,
    cy: int,
    *,
    recorded_efp_name: str | None = None,
    recorded_efp_value: str | None = None,
    recorded_efp_parents: list[dict[str, str]] | None = None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
    hwnd: int | None = None,
    point_probe_fn: Any | None = None,
    parents_probe_fn: Any | None = None,
    leaf_meta_probe_fn: Any | None = None,
    tree_match_fn: Any | None = None,
    require_name_value: bool = True,
    log_prefix: str = "move_mouse",
) -> bool:
    """Validate live EFP Name/Value, parents, control_type, and TogglePattern.

    When ``require_name_value`` is True and recorded Name/Value is present,
    live ElementFromPoint must match. Non-empty recorded parents always veto
    on disagreement (UIA-first contract). Returns True when nothing recorded
    needs checking.
    """
    has_identity = _recorded_efp_present(recorded_efp_name, recorded_efp_value)
    if require_name_value and has_identity:
        live_name, live_value, _leaf = _probe_efp_leaf_at(
            int(cx), int(cy), point_probe_fn=point_probe_fn
        )
        if not _efp_name_value_matches(
            live_name,
            live_value,
            str(recorded_efp_name or ""),
            str(recorded_efp_value or ""),
        ):
            _log_info(
                f"{log_prefix} efp_name_value_miss "
                f"center=[{int(cx)},{int(cy)}] "
                f"recorded_name={str(recorded_efp_name or '')!r} "
                f"recorded_value={str(recorded_efp_value or '')!r} "
                f"live_name={live_name!r} live_value={live_value!r}"
            )
            return False
    if not _parents_agree_at_point(
        int(cx),
        int(cy),
        recorded_efp_parents,
        parents_probe_fn=parents_probe_fn,
        log_prefix=log_prefix,
    ):
        return False
    return _efp_leaf_meta_agree_at(
        int(cx),
        int(cy),
        recorded_efp_control_type=recorded_efp_control_type,
        recorded_efp_toggle_state=recorded_efp_toggle_state,
        recorded_efp_parents=recorded_efp_parents,
        hwnd=hwnd,
        leaf_meta_probe_fn=leaf_meta_probe_fn,
        tree_match_fn=tree_match_fn,
        log_prefix=log_prefix,
    )


def _recorded_efp_sidecar_present(
    recorded_efp_name: str | None,
    recorded_efp_value: str | None,
    recorded_efp_parents: list[dict[str, str]] | None,
    recorded_efp_control_type: str | None = None,
    recorded_efp_toggle_state: str | None = None,
) -> bool:
    """True when cache replay carried EFP Name/Value, parents, control_type, or toggle."""
    if _recorded_efp_present(recorded_efp_name, recorded_efp_value):
        return True
    if str(recorded_efp_control_type or "").strip():
        return True
    if str(recorded_efp_toggle_state or "").strip():
        return True
    from src.recorder.uia_probe.parents import _normalize_parents_chain

    return bool(_normalize_parents_chain(recorded_efp_parents))


def _scrollbar_identity_probe(
    x: int,
    y: int,
    *,
    parents_probe_fn: Any | None = None,
) -> tuple[str, Any, str, str, str] | None:
    """Probe a scrollbar part and report the ScrollBar ancestor's identity.

    A point on the thumb or page area resolves to a child part, not the hub.
    The hub is the ScrollBar ancestor, so this climbs the live parent chain and
    returns the ``uia_text_element_at_point`` 5-tuple shape
    ``(label, bbox, control_type, name, value)`` with the ScrollBar's Name, an
    empty Value, and the ScrollBar track bbox. Returns ``None`` when no
    ScrollBar ancestor (with bbox) is found.
    """
    from src.recorder.uia_probe import parents_chain_at_point
    from src.recorder.uia_probe.parents import (
        _efp_parent_signature_is_scrollbar,
        _normalize_parent_bbox_xywh,
    )

    chain_probe = parents_probe_fn or parents_chain_at_point
    try:
        chain = chain_probe(int(x), int(y)) or []
    except Exception:
        return None
    for sig in chain:
        if not isinstance(sig, dict):
            continue
        if not _efp_parent_signature_is_scrollbar(sig):
            continue
        bbox = _normalize_parent_bbox_xywh(sig.get("bbox"))
        if bbox is None:
            return None
        name = str(sig.get("name") or "").strip()
        return ("", tuple(bbox), "scrollbar", name, "")
    return None


def _probe_efp_name_value_at(
    x: int,
    y: int,
    *,
    point_probe_fn: Any | None = None,
) -> tuple[str, str]:
    """Live ElementFromPoint Name/Value at a screen point."""
    name, value, _bbox = _probe_efp_leaf_at(x, y, point_probe_fn=point_probe_fn)
    return name, value


def _probe_efp_leaf_at(
    x: int,
    y: int,
    *,
    point_probe_fn: Any | None = None,
) -> tuple[str, str, tuple[int, int, int, int] | None]:
    """Live ElementFromPoint Name/Value and optional leaf bbox xywh."""
    probe = point_probe_fn
    if probe is None:
        from src.recorder.uia_probe import uia_text_element_at_point

        probe = uia_text_element_at_point
    try:
        probed = probe(int(x), int(y))
    except Exception:
        return "", "", None
    if not isinstance(probed, tuple) or len(probed) < 5:
        return "", "", None
    name = str(probed[3] or "").strip()
    value = str(probed[4] or "").strip()
    bbox: tuple[int, int, int, int] | None = None
    raw_box = probed[1] if len(probed) > 1 else None
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            bx, by, bw, bh = (int(v) for v in raw_box[:4])
        except (TypeError, ValueError):
            bx = by = bw = bh = 0
        if bw > 0 and bh > 0:
            bbox = (bx, by, bw, bh)
    return name, value, bbox
