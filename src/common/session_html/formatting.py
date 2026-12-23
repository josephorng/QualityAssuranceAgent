"""Report paths, tool-argument formatting, timestamps, and status text."""

from __future__ import annotations

import ast
import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from src.common.session_html._constants import (
    _HTML_NAME,
    _RECORDING_HTML_NAME,
    _INDEX_HTML_NAME,
)


def session_html_path(run_root: Path) -> Path:
    return run_root / _HTML_NAME


def recording_html_path(run_root: Path) -> Path:
    return run_root / _RECORDING_HTML_NAME


def runs_index_html_path(runs_root: Path) -> Path:
    return Path(runs_root) / _INDEX_HTML_NAME


def _hand_csv_path(run_root: Path) -> Path:
    return run_root / "hand.csv"


def _coerce_args(value: Any) -> Any:
    """Parse an args value that may be a JSON string, a Python ``repr`` dict, or already structured.

    ``hand.csv`` stores args via ``csv.DictWriter`` (Python repr with single quotes), so plain
    ``json.loads`` fails. Try JSON first, then ``ast.literal_eval``.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except (ValueError, json.JSONDecodeError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _flatten_args_pairs(args: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Flatten nested args into ``(key, value)`` pairs for table rendering."""
    pairs: list[tuple[str, str]] = []

    if isinstance(args, dict):
        for key, value in args.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                pairs.extend(_flatten_args_pairs(value, full_key))
            elif isinstance(value, list):
                if not value:
                    pairs.append((full_key, "（空）"))
                else:
                    for index, item in enumerate(value):
                        item_key = f"{full_key}[{index}]"
                        if isinstance(item, (dict, list)):
                            pairs.extend(_flatten_args_pairs(item, item_key))
                        else:
                            pairs.append((item_key, str(item)))
            else:
                pairs.append((full_key, str(value)))
        return pairs

    if isinstance(args, list):
        for index, item in enumerate(args):
            item_key = f"{prefix}[{index}]" if prefix else f"[{index}]"
            if isinstance(item, (dict, list)):
                pairs.extend(_flatten_args_pairs(item, item_key))
            else:
                pairs.append((item_key, str(item)))
        return pairs

    if args is None:
        return []
    return [("值", str(args))]


_INSTRUCTION_ARG_KEYS = frozenset(
    {"instruction", "start_instruction", "destination_instruction"}
)
_INSTRUCTION_ARG_LABELS = {
    "instruction": "指令",
    "start_instruction": "起點指令",
    "destination_instruction": "終點指令",
}


def _instruction_meta_pairs(args: Any) -> list[tuple[str, str]]:
    """Return ``(label, value)`` pairs for instruction fields stored in tool args."""
    if not isinstance(args, dict):
        return []

    pairs: list[tuple[str, str]] = []
    for key in ("instruction", "start_instruction", "destination_instruction"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            pairs.append((_INSTRUCTION_ARG_LABELS[key], value.strip()))
    return pairs


def _yolo_ocr_twin_instruction(analysis: Any, *, primary: str = "") -> str:
    """Return the durable YOLO+OCR twin instruction, if it differs from ``primary``."""
    if not isinstance(analysis, dict):
        return ""
    fallback = analysis.get("yolo_ocr_fallback")
    if not isinstance(fallback, dict):
        return ""
    twin = fallback.get("instruction")
    if not isinstance(twin, str):
        return ""
    text = twin.strip()
    if not text:
        return ""
    if primary.strip() and text == primary.strip():
        return ""
    return text


def _yolo_ocr_twin_summary_html(twin: str) -> str:
    """Muted summary line for the YOLO+OCR twin under the primary instruction."""
    if not twin:
        return ""
    return (
        f'<span class="instruction-yolo-twin">'
        f"YOLO+OCR 備援：{escape(twin)}"
        f"</span>"
    )


def _args_without_instructions(args: Any) -> Any:
    if not isinstance(args, dict):
        return args
    return {key: value for key, value in args.items() if key not in _INSTRUCTION_ARG_KEYS}


def _render_instruction_meta_html(pairs: list[tuple[str, str]]) -> str:
    if not pairs:
        return ""
    return "".join(
        f"<dt>{escape(label)}</dt><dd>{escape(value)}</dd>" for label, value in pairs
    )


def _render_args_html(args: dict[str, Any] | Any) -> str:
    """Render args as a key/value table inside a collapsed ``<details>`` block."""
    pairs = _flatten_args_pairs(args)
    if pairs:
        rows = "".join(
            f"<tr><th>{escape(key)}</th><td>{escape(value)}</td></tr>" for key, value in pairs
        )
        body = f'<table class="args-table"><tbody>{rows}</tbody></table>'
    else:
        body = '<p class="args-empty">（無）</p>'
    return f'<details class="args"><summary>參數</summary>{body}</details>'


def _timestamp_text(timestamp: datetime | str | None) -> str:
    """Format a timestamp for display, e.g. ``2026-07-17 14:30:32 (UTC+08:00)``.

    Parses ISO 8601 input, converts timezone-aware values to local time, and drops microseconds.
    Falls back to the raw string when it cannot be parsed.
    """
    if timestamp is None:
        return ""
    if isinstance(timestamp, datetime):
        dt: datetime | None = timestamp
    else:
        text = str(timestamp).strip()
        if not text:
            return ""
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return text

    if dt.tzinfo is not None:
        dt = dt.astimezone()
        offset = dt.strftime("%z")
        formatted = dt.strftime("%Y-%m-%d %H:%M:%S")
        if offset:
            return f"{formatted} (UTC{offset[:3]}:{offset[3:]})"
        return formatted
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _parse_aware_timestamp(timestamp: datetime | str | None) -> datetime | None:
    """Parse an ISO timestamp that carries a timezone. Naive values are dropped."""
    if isinstance(timestamp, datetime):
        return timestamp if timestamp.tzinfo is not None else None
    if not isinstance(timestamp, str):
        return None
    text = timestamp.strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed


def _timestamp_clock(timestamp: datetime | str | None) -> str:
    """Local clock with milliseconds, e.g. ``11:15:44.157``."""
    parsed = _parse_aware_timestamp(timestamp)
    if parsed is None:
        if isinstance(timestamp, str) and timestamp.strip():
            return timestamp.strip()
        return ""
    local = parsed.astimezone()
    return local.strftime("%H:%M:%S.") + f"{local.microsecond // 1000:03d}"


def _timestamp_detail(timestamp: datetime | str | None) -> str:
    """Local datetime with milliseconds and offset, for a tooltip."""
    parsed = _parse_aware_timestamp(timestamp)
    if parsed is None:
        return _timestamp_clock(timestamp)
    local = parsed.astimezone()
    clock = local.strftime("%Y-%m-%d %H:%M:%S.") + f"{local.microsecond // 1000:03d}"
    offset = local.strftime("%z")
    if offset:
        return f"{clock} (UTC{offset[:3]}:{offset[3:]})"
    return clock


def _recording_step_time_badge(
    event: dict[str, Any],
    next_event: dict[str, Any] | None,
    stopped_at_utc: str | None,
) -> str:
    """Start/end clocks for the checkboxes-and-badges row.

    Start is this step's ``timestamp_utc``. End is the next step's start, or
    the recording stop time when this is the last step.
    """
    start_raw = event.get("timestamp_utc")
    start = start_raw.strip() if isinstance(start_raw, str) and start_raw.strip() else None
    end: str | None = None
    end_note = ""
    if isinstance(next_event, dict):
        raw_next = next_event.get("timestamp_utc")
        if isinstance(raw_next, str) and raw_next.strip():
            end = raw_next.strip()
            end_note = "結束為下一步的開始時間"
    if end is None and isinstance(stopped_at_utc, str) and stopped_at_utc.strip():
        end = stopped_at_utc.strip()
        end_note = "結束為錄製停止時間"
    start_clock = _timestamp_clock(start) if start else "—"
    end_clock = _timestamp_clock(end) if end else "—"
    title_parts: list[str] = []
    if start:
        title_parts.append(f"開始 {_timestamp_detail(start)}")
    if end:
        title_parts.append(f"結束 {_timestamp_detail(end)}")
    if end_note:
        title_parts.append(end_note)
    title = "&#10;".join(escape(part, quote=True) for part in title_parts)
    label = escape(f"{start_clock} → {end_clock}")
    title_attr = f' title="{title}"' if title else ""
    return f'<span class="badge neutral step-time"{title_attr}>{label}</span>'


def _status_text(ok: bool) -> str:
    return "成功" if ok else "失敗"


def _parse_csv_bool(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes"}
