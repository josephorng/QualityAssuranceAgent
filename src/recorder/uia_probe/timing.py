"""FindAll and ElementFromPoint timing counters."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator



_findall_timing_samples: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "findall_timing_samples",
    default=None,
)


@contextmanager
def bind_findall_timing() -> Iterator[list[dict[str, Any]]]:
    """Accumulate ``findall_s`` / ``findall_count`` for each UIA enumerate walk."""
    samples: list[dict[str, Any]] = []
    token = _findall_timing_samples.set(samples)
    try:
        yield samples
    finally:
        _findall_timing_samples.reset(token)


def _note_findall_timing(
    *,
    elapsed_s: float,
    count: int,
    truncated: bool = False,
    stop_reason: str = "",
) -> None:
    samples = _findall_timing_samples.get()
    if samples is not None:
        row: dict[str, Any] = {
            "findall_s": round(float(elapsed_s), 3),
            "findall_count": int(count),
            "walk_truncated": bool(truncated),
        }
        reason = str(stop_reason or "").strip()
        if reason:
            row["walk_stop_reason"] = reason
        samples.append(row)


def summarize_findall_timing(
    samples: list[dict[str, Any]] | None,
) -> tuple[float, int, int]:
    """Return ``(total_seconds, call_count, total_hits)`` for FindAll samples."""
    if not samples:
        return 0.0, 0, 0
    total_s = 0.0
    total_hits = 0
    for row in samples:
        try:
            total_s += float(row.get("findall_s") or 0.0)
        except (TypeError, ValueError):
            pass
        try:
            total_hits += int(row.get("findall_count") or 0)
        except (TypeError, ValueError):
            pass
    return float(total_s), int(len(samples)), int(total_hits)


def attach_findall_timing(
    snapshot: dict[str, Any] | None,
    samples: list[dict[str, Any]] | None,
    *,
    wall_s: float | None = None,
) -> dict[str, Any] | None:
    """Stamp ``findall_s`` / hit counters onto a UIA snapshot dict.

    Prefers summed walk samples when present; otherwise falls back to ``wall_s``
    so seed/settle/hover always persist an elapsed time even when the enumerate
    path did not emit samples.
    """
    if not isinstance(snapshot, dict):
        return snapshot
    total_s, calls, hits = summarize_findall_timing(samples)
    if calls <= 0:
        if wall_s is None:
            return snapshot
        try:
            total_s = float(wall_s)
        except (TypeError, ValueError):
            return snapshot
        hits = 0
        for key in ("texts", "inputs", "scrollbars"):
            raw = snapshot.get(key)
            if isinstance(raw, list):
                hits += len(raw)
    out = dict(snapshot)
    out["findall_s"] = round(float(total_s), 3)
    out["findall_count"] = int(hits)
    truncated = any(
        bool(row.get("walk_truncated"))
        for row in (samples or ())
        if isinstance(row, dict)
    )
    if truncated:
        out["walk_truncated"] = True
        reasons = [
            str(row.get("walk_stop_reason") or "").strip()
            for row in (samples or ())
            if isinstance(row, dict)
        ]
        reasons = [reason for reason in reasons if reason]
        if reasons:
            out["walk_stop_reason"] = reasons[-1]
    return out


def _merge_findall_timing_fields(
    base: dict[str, Any],
    extra: dict[str, Any] | None,
) -> dict[str, Any]:
    """Sum ``findall_s`` / counts when replacing a snapshot after refetch."""
    out = dict(base)
    if not isinstance(extra, dict):
        return out
    try:
        base_s = float(out.get("findall_s") or 0.0)
    except (TypeError, ValueError):
        base_s = 0.0
    try:
        extra_s = float(extra.get("findall_s") or 0.0)
    except (TypeError, ValueError):
        extra_s = 0.0
    out["findall_s"] = round(base_s + extra_s, 3)
    try:
        base_n = int(out.get("findall_count") or 0)
    except (TypeError, ValueError):
        base_n = 0
    try:
        extra_n = int(extra.get("findall_count") or 0)
    except (TypeError, ValueError):
        extra_n = 0
    # Prefer the replacement walk's leaf count when it found more labels.
    out["findall_count"] = max(base_n, extra_n)
    if extra.get("walk_truncated"):
        out["walk_truncated"] = True
        reason = str(extra.get("walk_stop_reason") or "").strip()
        if reason:
            out["walk_stop_reason"] = reason
    return out


_element_from_point_samples: ContextVar[list[float] | None] = ContextVar(
    "element_from_point_samples",
    default=None,
)


@contextmanager
def bind_element_from_point_timing() -> Iterator[list[float]]:
    """Accumulate wall times for each ``uia_text_element_at_point`` call."""
    samples: list[float] = []
    token = _element_from_point_samples.set(samples)
    try:
        yield samples
    finally:
        _element_from_point_samples.reset(token)


def _note_element_from_point_elapsed(seconds: float) -> None:
    samples = _element_from_point_samples.get()
    if samples is not None:
        samples.append(float(seconds))


def summarize_element_from_point_timing(
    samples: list[float] | None,
) -> tuple[float, int]:
    """Return ``(total_seconds, call_count)`` for recorded ElementFromPoint probes."""
    if not samples:
        return 0.0, 0
    return float(sum(samples)), int(len(samples))
