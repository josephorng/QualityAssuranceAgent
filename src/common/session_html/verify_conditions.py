"""Window/scroll verify condition rows, miss detection, and their panels."""

from __future__ import annotations

import re
from html import escape, unescape
from typing import Any



_WINDOW_VERIFY_LABELS: dict[str, str] = {
    "appeared": "視窗出現",
    "disappeared": "視窗消失",
    "state": "視窗狀態",
    "foreground": "前景視窗",
    "click_window": "點擊視窗",
    "clipboard": "剪貼簿",
    "ready": "輸入前就緒",
    "caret": "插入點",
    "focused": "焦點元素",
    "scroll": "捲動位置",
    "combo_value": "下拉選單值",
}


def _format_window_verify_identity(entry: dict[str, Any]) -> str:
    title = str(entry.get("title") or "").strip() or "—"
    class_name = str(entry.get("class_name") or "").strip()
    process = str(entry.get("process_name") or "").strip()
    change = str(entry.get("change") or "").strip()
    parts = [title]
    detail = " / ".join(part for part in (class_name, process) if part)
    if detail:
        parts.append(f"({detail})")
    if change:
        parts.append(f"[{change}]")
    return " ".join(parts)


def _format_scroll_verify_value(
    value: Any,
    *,
    scroll_source: str | None = None,
) -> str | None:
    """Format recorded scroll for the verify checklist.

    ``scroll_pattern`` values are percents; ``range_value`` / ``value_pattern``
    are absolute SetValue numbers and must not get a ``%`` suffix.
    """
    from src.recorder.verify_signals import scroll_source_uses_absolute_value

    suffix = "" if scroll_source_uses_absolute_value(scroll_source) else "%"
    if isinstance(value, dict) and value:
        parts: list[str] = []
        for axis, label in (("vertical", "垂直"), ("horizontal", "水平")):
            raw = value.get(axis)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            parts.append(f"{label} {float(raw):.1f}{suffix}")
        return escape(" / ".join(parts)) if parts else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return escape(f"{float(value):.1f}{suffix}")


def _format_window_verify_value(
    key: str,
    value: Any,
    *,
    scroll_source: str | None = None,
) -> str | None:
    if key in {"appeared", "disappeared", "state"}:
        if not isinstance(value, list):
            return None
        lines = [
            _format_window_verify_identity(item)
            for item in value
            if isinstance(item, dict)
        ]
        return "<br>".join(escape(line) for line in lines) if lines else None
    if key in {"foreground", "click_window"}:
        if not isinstance(value, dict) or not value:
            return None
        return escape(_format_window_verify_identity(value))
    if key == "clipboard":
        text = "" if value is None else str(value)
        preview = text if len(text) <= 120 else f"{text[:117]}..."
        return f'<span class="mono">{escape(preview)}</span>'
    if key == "ready":
        if not isinstance(value, dict) or not value:
            return None
        parts: list[str] = []
        caret_html = _format_window_verify_value("caret", value.get("caret"))
        if caret_html:
            parts.append(f"插入點（輸入前）: {caret_html}")
        focused_html = _format_window_verify_value("focused", value.get("focused"))
        if focused_html:
            parts.append(f"焦點（輸入前）: {focused_html}")
        return "<br>".join(parts) if parts else None
    if key == "caret":
        if not isinstance(value, dict):
            return None
        class_name = str(value.get("class_name") or "").strip()
        process_name = str(value.get("process_name") or "").strip()
        if not class_name or not process_name:
            return None
        return escape(f"{class_name} / {process_name}")
    if key == "focused":
        if not isinstance(value, dict) or not value:
            return None
        parts: list[str] = []
        if "name" in value:
            parts.append(f"name={value.get('name')!r}")
        if "control_type" in value:
            parts.append(f"control_type={value.get('control_type')!r}")
        if "value" in value:
            parts.append(f"value={value.get('value')!r}")
        return (
            f'<span class="mono">{escape(", ".join(parts))}</span>' if parts else None
        )
    if key == "scroll":
        return _format_scroll_verify_value(value, scroll_source=scroll_source)
    if key == "combo_value":
        text = "" if value is None else str(value).strip()
        if not text:
            return None
        preview = text if len(text) <= 120 else f"{text[:117]}..."
        return f'<span class="mono">{escape(preview)}</span>'
    return None


def _window_verify_condition_rows(
    predicate: dict[str, Any] | None,
    disabled: Any,
) -> list[tuple[str, int | None, str, str, bool]]:
    """Return ``(key, index, label, value_html, enabled)`` for each check."""
    from src.recorder.window_snapshot import window_verify_condition_enabled
    from src.recorder.window_snapshot.verify_selectors import _ITEMIZED_VERIFY_KEYS

    if not isinstance(predicate, dict) or not predicate:
        return []
    scroll_source_raw = predicate.get("scroll_source")
    scroll_source = (
        scroll_source_raw.strip()
        if isinstance(scroll_source_raw, str) and scroll_source_raw.strip()
        else None
    )
    rows: list[tuple[str, int | None, str, str, bool]] = []
    for key, label in _WINDOW_VERIFY_LABELS.items():
        if key not in predicate:
            continue
        value = predicate.get(key)
        if key in _ITEMIZED_VERIFY_KEYS and isinstance(value, list):
            for index, item in enumerate(value):
                if key in {"appeared", "disappeared", "state"}:
                    if not isinstance(item, dict):
                        continue
                    text = _format_window_verify_identity(item)
                    formatted = escape(text) if text else None
                else:
                    text = str(item).strip()
                    formatted = escape(text) if text else None
                if not formatted:
                    continue
                rows.append(
                    (
                        key,
                        index,
                        label,
                        formatted,
                        window_verify_condition_enabled(disabled, key, index),
                    )
                )
            continue
        formatted = _format_window_verify_value(
            key,
            value,
            scroll_source=scroll_source if key == "scroll" else None,
        )
        if not formatted:
            continue
        rows.append(
            (
                key,
                None,
                label,
                formatted,
                window_verify_condition_enabled(disabled, key, None),
            )
        )
    return rows


def window_verify_check_rows(
    analysis: dict[str, Any] | None,
) -> list[tuple[str, int | None, str, str, bool]]:
    """Plain-text window and signal checks for one recorded step.

    Each row is ``(key, index, label, value, enabled)``. ``index`` is set for
    itemized conditions. Unchecked rows are the ones replay skips. Includes a
    synthetic ``click_window`` row when locate tool args carry that identity
    even if ``window_verify`` omitted it.
    """
    if not isinstance(analysis, dict):
        return []
    from src.recorder.window_snapshot import effective_window_verify_predicate

    disabled = analysis.get("window_verify_disabled")
    rows = _window_verify_condition_rows(
        effective_window_verify_predicate(analysis),
        disabled,
    )
    return [
        (key, index, label, _html_to_plain(value_html), enabled)
        for key, index, label, value_html, enabled in rows
    ]


def _html_to_plain(value_html: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", value_html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return unescape(text).strip()


_WINDOW_VERIFY_MISS_RE = re.compile(
    r"^window verify missed (?:(ready)\s+)?([a-z_]+)(?::\s*(.*))?$",
    re.DOTALL,
)


def _window_verify_miss(reason: Any) -> tuple[str, str] | None:
    """Parse ``window verify missed <key>: <detail>`` from a replay failure.

    Pre-type readiness failures look like
    ``window verify missed ready caret: EXCEL7 / EXCEL.EXE``; those map to the
    ``ready`` checklist row (not a top-level caret row).
    """
    if not isinstance(reason, str):
        return None
    match = _WINDOW_VERIFY_MISS_RE.match(reason.strip())
    if match is None:
        return None
    ready_prefix, key, detail = match.group(1), match.group(2), (match.group(3) or "").strip()
    if ready_prefix == "ready":
        # Keep the inner field in the detail so the ready row can still match.
        inner = f"{key}: {detail}" if detail else key
        return "ready", inner
    return key, detail


def _step_verify_failed(verify: Any, status: Any) -> bool:
    if isinstance(verify, dict):
        if verify.get("accomplished") is False:
            return True
        if verify.get("branch") in {
            "retry",
            "goto",
            "skip",
            "abort",
            "smart",
            "stop",
            "replan",
            "backtrack",
        }:
            return True
    if isinstance(status, str) and status.strip().lower() in {"failed", "verify_failed", "error"}:
        return True
    return False


def _predicate_item(predicate: dict[str, Any], key: str, index: int | None) -> Any:
    value = predicate.get(key)
    if index is None:
        return value
    if isinstance(value, list) and 0 <= index < len(value):
        return value[index]
    return None


def _detail_matches_verify_item(detail: str, item: Any) -> bool:
    """True when a miss reason's detail names this recorded condition."""
    if isinstance(item, str):
        return bool(detail) and detail == item.strip()
    if not isinstance(item, dict) or not detail:
        return False
    # Ready body: ``caret: CLASS / EXE`` or ``focused`` / ``focused: …``.
    if "caret" in item or "focused" in item:
        if detail in {"caret", "focused"}:
            return detail in item
        if detail.startswith("caret:") and isinstance(item.get("caret"), dict):
            caret = item["caret"]
            class_name = str(caret.get("class_name") or "").strip()
            process_name = str(caret.get("process_name") or "").strip()
            needle = detail.split(":", 1)[1].strip()
            if class_name and process_name and needle == f"{class_name} / {process_name}":
                return True
            return class_name in detail and process_name in detail
        if detail.startswith("focused") and isinstance(item.get("focused"), dict):
            return True
    title = str(item.get("title") or "").strip()
    if title and detail == title:
        return True
    identity = _format_window_verify_identity(item)
    if detail == identity:
        return True
    class_name = str(item.get("class_name") or "").strip()
    process_name = str(item.get("process_name") or "").strip()
    if class_name and process_name and detail == f"{class_name} / {process_name}":
        return True
    if class_name and class_name not in detail:
        return False
    if process_name and process_name not in detail:
        return False
    if title and title not in detail:
        return False
    return bool(class_name or process_name or title)


def _mismatched_verify_condition(
    *,
    rows: list[tuple[str, int | None, str, str, bool]],
    predicate: dict[str, Any] | None,
    reason: Any,
    step_failed: bool,
) -> tuple[str, int | None, str] | None:
    """Return ``(key, index, summary)`` for the check a failed replay missed.

    Window-verify reasons name one field. A vision failure highlights the
    enabled expected-outcome row. Disabled checks are never highlighted.
    """
    recorded = predicate if isinstance(predicate, dict) else {}
    miss = _window_verify_miss(reason)
    if miss is not None:
        key, detail = miss
        enabled = [row for row in rows if row[0] == key and row[4]]
        chosen: tuple[str, int | None, str, str] | None = None
        if len(enabled) == 1:
            chosen = enabled[0][0], enabled[0][1], enabled[0][2], enabled[0][3]
        else:
            for row_key, index, label, value_html, _enabled in enabled:
                plain = _html_to_plain(value_html)
                item = _predicate_item(recorded, row_key, index)
                title_hit = bool(detail) and (
                    detail == plain or plain.startswith(f"{detail} ") or plain.startswith(f"{detail}(")
                )
                if title_hit or _detail_matches_verify_item(detail, item):
                    chosen = (row_key, index, label, value_html)
                    break
        if chosen is None:
            return None
        row_key, index, label, value_html = chosen
        return (row_key, index, _verify_miss_summary(label, row_key, _html_to_plain(value_html)))
    if not step_failed:
        return None
    for key, index, label, _value_html, enabled in rows:
        if key == "expected_outcome" and enabled:
            return (key, index, _verify_miss_summary(label, key, ""))
    return None


def _verify_miss_summary(label: str, key: str, plain: str) -> str:
    if key == "expected_outcome" or not plain:
        return f"不符：{label}"
    short = plain if len(plain) <= 60 else f"{plain[:57]}…"
    return f"不符：{label} · {short}"


def _render_verify_condition_row_html(
    *,
    key: str,
    index: int | None,
    label: str,
    value_html: str,
    enabled: bool,
    readonly: bool = False,
    mismatch: bool = False,
) -> str:
    index_attr = f' data-verify-index="{index}"' if index is not None else ""
    checked_attr = " checked" if enabled else ""
    disabled_attr = " disabled" if readonly else ""
    off_class = "" if enabled else " is-off"
    mismatch_class = " is-mismatch" if mismatch else ""
    return (
        f'<li class="verify-condition-row{off_class}{mismatch_class}">'
        f"<label>"
        f'<input type="checkbox" class="use-verify-condition" '
        f'data-verify-key="{escape(key, quote=True)}"{index_attr}{checked_attr}{disabled_attr}>'
        f'<span class="verify-condition-label">{escape(label)}</span>'
        f'<span class="verify-condition-value">{value_html}</span>'
        f"</label>"
        f"</li>"
    )


def _render_verify_conditions_panel_html(
    *,
    analysis: dict[str, Any] | None,
    expected_outcome: str,
    use_expected_outcome: bool,
    readonly: bool = False,
    verify: Any = None,
    status: Any = None,
) -> tuple[str, str]:
    """Checklist of replay checks for this recorded step. Unchecked items are skipped.

    Returns the panel HTML and a short miss summary (empty when nothing mismatched).
    Includes a synthetic ``click_window`` row when locate tool args carry that
    identity even if ``window_verify`` omitted it.
    """
    from src.recorder.window_snapshot import effective_window_verify_predicate

    predicate = (
        effective_window_verify_predicate(analysis)
        if isinstance(analysis, dict)
        else {}
    )
    disabled = analysis.get("window_verify_disabled") if isinstance(analysis, dict) else None
    rows = _window_verify_condition_rows(predicate, disabled)
    outcome_text = expected_outcome.strip()
    if use_expected_outcome or outcome_text:
        value_html = escape(outcome_text) if outcome_text else "（已啟用，但文字為空）"
        rows.append(("expected_outcome", None, "畫面預期結果", value_html, use_expected_outcome))

    reason = verify.get("reason") if isinstance(verify, dict) else None
    mismatch = _mismatched_verify_condition(
        rows=rows,
        predicate=predicate,
        reason=reason,
        step_failed=_step_verify_failed(verify, status),
    )
    mismatch_key = mismatch[0] if mismatch is not None else None
    mismatch_index = mismatch[1] if mismatch is not None else None
    miss_summary = mismatch[2] if mismatch is not None else ""

    if not rows:
        body = (
            '<p class="verify-conditions-empty">'
            "無視窗／訊號驗證條件（動作成功且未啟用畫面驗證時直接前進）"
            "</p>"
        )
    else:
        items = "".join(
            _render_verify_condition_row_html(
                key=key,
                index=index,
                label=label,
                value_html=value_html,
                enabled=enabled,
                readonly=readonly,
                mismatch=key == mismatch_key and index == mismatch_index,
            )
            for key, index, label, value_html, enabled in rows
        )
        body = f'<ul class="verify-conditions-list">{items}</ul>'
    readonly_class = " is-readonly" if readonly else ""
    panel = (
        f'<div class="verify-conditions{readonly_class}">'
        f'<div class="verify-conditions-title">驗證條件'
        f'<span class="verify-conditions-status" aria-live="polite"></span>'
        f"</div>"
        f"{body}"
        f"</div>"
    )
    return panel, miss_summary


def _render_session_verify_conditions_html(
    analysis: dict[str, Any] | None,
    *,
    verify: Any = None,
    status: Any = None,
) -> tuple[str, str]:
    """Read-only copy of the recording's verify checklist for a replay step."""
    if not isinstance(analysis, dict):
        return "", ""
    expected_outcome = ""
    raw_outcome = analysis.get("expected_outcome")
    if isinstance(raw_outcome, str) and raw_outcome.strip():
        expected_outcome = raw_outcome.strip()
    from src.recorder.analyze import use_expected_outcome_enabled

    return _render_verify_conditions_panel_html(
        analysis=analysis,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome_enabled(analysis),
        readonly=True,
        verify=verify,
        status=status,
    )
