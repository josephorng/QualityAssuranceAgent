"""Time profile tab, page navigation, and summary cards."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from src.common.script_helper import (
    _load_json_dict,
)
from src.common.session_html.run_dirs import (
    _load_run_report,
)
from src.common.session_html.recording_data import (
    _load_recording_analysis,
    _recording_elapsed_wait_seconds,
)


def _format_seconds_precise(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    seconds = max(0.0, float(value))
    if seconds >= 60:
        minutes = int(seconds // 60)
        rem = seconds - minutes * 60
        return f"{minutes}m {rem:.1f}s"
    return f"{seconds:.2f}s"


def _step_gap_after_seconds(step: dict[str, Any], next_step: dict[str, Any] | None) -> float | None:
    """Idle wall time after ``step`` until ``next_step`` starts, if known."""
    raw = step.get("gap_after_seconds")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0.0, float(raw))
    if next_step is None:
        return None
    timing = step.get("timing") if isinstance(step.get("timing"), dict) else {}
    next_timing = (
        next_step.get("timing") if isinstance(next_step.get("timing"), dict) else {}
    )
    finished = timing.get("finished_at_utc")
    started = next_timing.get("started_at_utc")
    if not isinstance(finished, str) or not isinstance(started, str):
        return None
    try:
        finished_dt = datetime.fromisoformat(finished.replace("Z", "+00:00"))
        started_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
    except ValueError:
        return None
    return round(max(0.0, (started_dt - finished_dt).total_seconds()), 3)


def _format_roi_xywh(raw: Any) -> str | None:
    """Format an image-local ``[x, y, w, h]`` ROI for time-profile labels."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x, y, w, h = (int(v) for v in raw)
    except (TypeError, ValueError):
        return None
    return f"ROI xywh=({x}, {y}, {w}, {h})"


def _format_detail_ocr_reuse_meta(detail: dict[str, Any]) -> str:
    """HTML snippet for OCR reuse and UIA text-assist counts on an OCR row."""
    parts: list[str] = []
    reused = detail.get("ocr_reused")
    fresh = detail.get("ocr_fresh")
    if isinstance(reused, int) and not isinstance(reused, bool):
        parts.append(f"skipped {int(reused)}")
        if isinstance(fresh, int) and not isinstance(fresh, bool):
            parts.append(f"read {int(fresh)}")
    orphans = detail.get("uia_text_orphans")
    uia_skipped = detail.get("uia_text_ocr_skipped")
    if isinstance(orphans, int) and not isinstance(orphans, bool):
        parts.append(f"UIA orphans +{int(orphans)}")
    if isinstance(uia_skipped, int) and not isinstance(uia_skipped, bool):
        parts.append(f"UIA text skipped OCR {int(uia_skipped)}")
    if not parts:
        return ""
    return f'<span class="roi-meta">{escape(" · ".join(parts))}</span>'


def _format_detail_roi_meta(detail: dict[str, Any]) -> str:
    """HTML snippet describing YOLO/OCR ROI rectangles on a detail row."""
    parts: list[str] = []
    rois_raw = detail.get("rois")
    if isinstance(rois_raw, list) and len(rois_raw) > 1:
        formatted = [_format_roi_xywh(item) for item in rois_raw]
        labeled = [item for item in formatted if item]
        if labeled:
            parts.append("; ".join(labeled))
    else:
        single = _format_roi_xywh(detail.get("roi"))
        if single is None and isinstance(rois_raw, list) and rois_raw:
            single = _format_roi_xywh(rois_raw[0])
        if single is not None:
            parts.append(single)
    pad = detail.get("roi_pad")
    if isinstance(pad, (int, float)) and parts:
        parts.append(f"pad={int(pad)}")
    if not parts:
        return ""
    return f'<span class="roi-meta">{escape(" · ".join(parts))}</span>'


def _percent_of(part: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return round(100.0 * part / total, 1)


def _render_percent_bar(pct: float) -> str:
    width = max(0.0, min(100.0, float(pct)))
    return (
        f'<span class="time-profile-bar" title="{width:.1f}%">'
        f'<span style="width:{width:.1f}%"></span></span>'
    )


def _yolo_ocr_seconds_from_payload(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    """Prefer ``*_s`` fields, then fall back to ``*_elapsed_ms``."""
    yolo_s: float | None = None
    ocr_s: float | None = None
    yolo_raw = payload.get("yolo_s")
    if isinstance(yolo_raw, (int, float)) and not isinstance(yolo_raw, bool):
        yolo_s = float(yolo_raw)
    else:
        yolo_ms = payload.get("yolo_elapsed_ms")
        if isinstance(yolo_ms, (int, float)) and not isinstance(yolo_ms, bool):
            yolo_s = float(yolo_ms) / 1000.0
    ocr_raw = payload.get("ocr_s")
    if isinstance(ocr_raw, (int, float)) and not isinstance(ocr_raw, bool):
        ocr_s = float(ocr_raw)
    else:
        ocr_ms = payload.get("ocr_elapsed_ms")
        if isinstance(ocr_ms, (int, float)) and not isinstance(ocr_ms, bool):
            ocr_s = float(ocr_ms) / 1000.0
    return yolo_s, ocr_s


def _load_yolo_ocr_timings(run_root: Path) -> dict[str, Any]:
    """Sum YOLO/OCR elapsed seconds from ``yolo_ocr/*.json`` when present."""
    folder = run_root / "yolo_ocr"
    if not folder.is_dir():
        return {"file_count": 0, "yolo_seconds": 0.0, "ocr_seconds": 0.0, "has_data": False}

    yolo_seconds = 0.0
    ocr_seconds = 0.0
    file_count = 0
    has_data = False
    for path in sorted(folder.glob("*.json")):
        payload = _load_json_dict(path)
        if payload is None:
            continue
        file_count += 1
        yolo_s, ocr_s = _yolo_ocr_seconds_from_payload(payload)
        if yolo_s is not None:
            yolo_seconds += yolo_s
            has_data = True
        if ocr_s is not None:
            ocr_seconds += ocr_s
            has_data = True
    return {
        "file_count": file_count,
        "yolo_seconds": round(yolo_seconds, 3),
        "ocr_seconds": round(ocr_seconds, 3),
        "has_data": has_data,
    }


def _render_report_page_nav(
    *,
    nav_href: str,
    run_id: str,
    kind_label: str,
    run_label: str | None = None,
    include_rebuild: bool = False,
) -> str:
    """Back link plus optional rebuild and delete-this-folder controls."""
    label = run_label if run_label is not None else run_id
    run_id_attr = escape(run_id, quote=True)
    label_attr = escape(label, quote=True)
    kind_attr = escape(kind_label, quote=True)
    href_attr = escape(nav_href, quote=True)
    rebuild = ""
    if include_rebuild:
        rebuild = (
            f'<button type="button" class="rebuild-page" '
            f'data-run-id="{run_id_attr}" '
            f'title="依目前分析重新產生報告頁" '
            f'aria-label="重新產生報告">'
            f"重新產生報告</button>"
        )
    return (
        '<p class="nav">'
        f'<a href="{href_attr}">← 報告列表</a>'
        f'<span class="nav-actions">'
        f"{rebuild}"
        f'<button type="button" class="delete-page" '
        f'data-run-id="{run_id_attr}" '
        f'data-run-label="{label_attr}" '
        f'data-kind-label="{kind_attr}" '
        f'data-index-href="{href_attr}" '
        f'title="刪除{escape(kind_label)}" '
        f'aria-label="刪除{escape(kind_label)} {escape(label)}">'
        f"🗑 刪除{escape(kind_label)}</button>"
        f"</span>"
        "</p>\n"
    )


def _render_page_tabs_nav(*, active: str = "steps", include_playback: bool = False) -> str:
    steps_active = " active" if active == "steps" else ""
    profile_active = " active" if active == "profile" else ""
    steps_selected = "true" if active == "steps" else "false"
    profile_selected = "true" if active == "profile" else "false"
    playback = ""
    if include_playback:
        playback_active = " active" if active == "playback" else ""
        playback_selected = "true" if active == "playback" else "false"
        playback = (
            f'<button type="button" class="{playback_active.strip()}" data-tab="playback" role="tab" '
            f'aria-selected="{playback_selected}" aria-controls="tab-playback">播放</button>'
        )
    return (
        '<nav class="tabs" role="tablist" aria-label="報告內容">'
        f'<button type="button" class="{steps_active.strip()}" data-tab="steps" role="tab" '
        f'aria-selected="{steps_selected}" aria-controls="tab-steps">步驟</button>'
        f'<button type="button" class="{profile_active.strip()}" data-tab="profile" role="tab" '
        f'aria-selected="{profile_selected}" aria-controls="tab-profile">時間分析</button>'
        f"{playback}"
        "</nav>"
    )


def _render_summary_cards(cards: list[tuple[str, str]]) -> str:
    if not cards:
        return ""
    items = "".join(
        f'<div class="time-profile-card">'
        f'<p class="label">{escape(label)}</p>'
        f'<p class="value">{escape(value)}</p>'
        f"</div>"
        for label, value in cards
    )
    return f'<div class="time-profile-summary">{items}</div>'


def _render_category_breakdown_table(
    rows: list[tuple[str, float]],
    *,
    total_seconds: float | None,
) -> str:
    if not rows:
        return ""
    base = float(total_seconds) if isinstance(total_seconds, (int, float)) and total_seconds > 0 else 0.0
    if base <= 0:
        base = sum(max(0.0, seconds) for _, seconds in rows)
    body_rows: list[str] = []
    for label, seconds in rows:
        pct = _percent_of(seconds, base) if base > 0 else 0.0
        body_rows.append(
            "<tr>"
            f"<td>{escape(label)}</td>"
            f'<td class="num">{escape(_format_seconds_precise(seconds))}</td>'
            f'<td class="num">{pct:.1f}%</td>'
            f"<td>{_render_percent_bar(pct)}</td>"
            "</tr>"
        )
    return (
        "<h2>類別總覽</h2>\n"
        '<table class="time-profile-table">'
        "<thead><tr>"
        '<th>類別</th><th class="num">時間</th><th class="num">占比</th><th>分布</th>'
        "</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def _render_session_time_profile_html(run_root: Path, report: dict[str, Any]) -> str:
    steps_raw = report.get("steps")
    steps = [step for step in steps_raw if isinstance(step, dict)] if isinstance(steps_raw, list) else []
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    vision = _load_yolo_ocr_timings(run_root)

    has_step_timing = any(
        isinstance(step.get("timing_summary"), dict)
        or (
            isinstance(step.get("timing"), dict)
            and isinstance(step["timing"].get("duration_seconds"), (int, float))
        )
        for step in steps
    )
    if not has_step_timing and not vision["has_data"]:
        return (
            '<div class="time-profile">'
            '<p class="empty">尚無時間資料。</p>'
            "</div>"
        )

    total_seconds = summary.get("total_duration_seconds")
    if not isinstance(total_seconds, (int, float)):
        total_seconds = None
    step_count = summary.get("step_count")
    if not isinstance(step_count, int):
        step_count = len(steps)
    avg_seconds = summary.get("avg_step_seconds")
    if not isinstance(avg_seconds, (int, float)) and isinstance(total_seconds, (int, float)) and step_count:
        avg_seconds = round(float(total_seconds) / step_count, 3)
    failed_steps = summary.get("failed_step_count")
    if not isinstance(failed_steps, int):
        failed_steps = 0

    gap_seconds = summary.get("inter_step_gap_seconds")
    if not isinstance(gap_seconds, (int, float)):
        gap_rolled = 0.0
        gap_found = False
        for index, step in enumerate(steps):
            next_step = steps[index + 1] if index + 1 < len(steps) else None
            gap = _step_gap_after_seconds(step, next_step)
            if gap is None:
                continue
            gap_rolled += gap
            gap_found = True
        gap_seconds = round(gap_rolled, 3) if gap_found else None
    avg_gap_seconds = summary.get("avg_inter_step_gap_seconds")
    if (
        not isinstance(avg_gap_seconds, (int, float))
        and isinstance(gap_seconds, (int, float))
        and len(steps) > 1
    ):
        avg_gap_seconds = round(float(gap_seconds) / (len(steps) - 1), 3)

    cards: list[tuple[str, str]] = [
        ("總時間", _format_seconds_precise(total_seconds) if total_seconds is not None else "—"),
        ("步驟數", str(step_count)),
        ("平均每步", _format_seconds_precise(avg_seconds) if isinstance(avg_seconds, (int, float)) else "—"),
    ]
    if isinstance(gap_seconds, (int, float)):
        cards.append(("步驟間隙合計", _format_seconds_precise(gap_seconds)))
    if isinstance(avg_gap_seconds, (int, float)):
        cards.append(("平均間隙", _format_seconds_precise(avg_gap_seconds)))
    if failed_steps:
        cards.append(("失敗步驟", str(failed_steps)))
    if vision["has_data"]:
        cards.append(("YOLO 檔案數", str(vision["file_count"])))

    category_keys = [
        ("execution_llm_seconds", "執行 LLM"),
        ("verify_llm_seconds", "驗證 LLM"),
        ("tool_execution_seconds", "工具執行"),
        ("screenshot_seconds", "截圖 / 準備"),
        ("waiting_seconds", "等待"),
        ("other_seconds", "其他 / 未分類"),
    ]
    category_rows: list[tuple[str, float]] = []
    for key, label in category_keys:
        value = summary.get(key)
        if isinstance(value, (int, float)):
            category_rows.append((label, float(value)))
        else:
            rolled = 0.0
            found = False
            for step in steps:
                timing_summary = step.get("timing_summary")
                if not isinstance(timing_summary, dict):
                    continue
                raw = timing_summary.get(key)
                if isinstance(raw, (int, float)):
                    rolled += float(raw)
                    found = True
            if found:
                category_rows.append((label, round(rolled, 3)))

    if isinstance(gap_seconds, (int, float)):
        category_rows.append(("步驟間隙", float(gap_seconds)))

    if vision["has_data"]:
        category_rows.append(("YOLO（yolo_ocr）", float(vision["yolo_seconds"])))
        category_rows.append(("OCR（yolo_ocr）", float(vision["ocr_seconds"])))

    ranked: list[tuple[int, dict[str, Any], float]] = []
    for index, step in enumerate(steps, start=1):
        timing = step.get("timing") if isinstance(step.get("timing"), dict) else {}
        timing_summary = (
            step.get("timing_summary") if isinstance(step.get("timing_summary"), dict) else {}
        )
        duration = timing_summary.get("total_seconds")
        if not isinstance(duration, (int, float)):
            duration = timing.get("duration_seconds")
        if isinstance(duration, (int, float)):
            ranked.append((index, step, float(duration)))
    ranked.sort(key=lambda item: item[2], reverse=True)

    slowest_html = ""
    if ranked:
        top = ranked[: min(5, len(ranked))]
        rows_html = []
        for index, step, duration in top:
            goal = step.get("goal") if isinstance(step.get("goal"), str) else ""
            goal_text = goal.strip() or "—"
            if len(goal_text) > 80:
                goal_text = goal_text[:77] + "…"
            rows_html.append(
                "<tr>"
                f'<td class="num">{index}</td>'
                f"<td>{escape(goal_text)}</td>"
                f'<td class="num">{escape(_format_seconds_precise(duration))}</td>'
                "</tr>"
            )
        slowest_html = (
            "<h2>最慢步驟</h2>\n"
            '<table class="time-profile-table">'
            '<thead><tr><th class="num">#</th><th>指令</th><th class="num">時間</th></tr></thead>'
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
        )

    per_step_parts: list[str] = []
    for index, step in enumerate(steps, start=1):
        goal = step.get("goal") if isinstance(step.get("goal"), str) else ""
        goal_text = goal.strip() or "—"
        if len(goal_text) > 100:
            goal_text = goal_text[:97] + "…"
        timing = step.get("timing") if isinstance(step.get("timing"), dict) else {}
        timing_summary = (
            step.get("timing_summary") if isinstance(step.get("timing_summary"), dict) else {}
        )
        total = timing_summary.get("total_seconds")
        if not isinstance(total, (int, float)):
            total = timing.get("duration_seconds")
        meta_bits = [_format_seconds_precise(total) if isinstance(total, (int, float)) else "—"]
        for key, short in (
            ("execution_llm_seconds", "執行LLM"),
            ("verify_llm_seconds", "驗證LLM"),
            ("tool_execution_seconds", "工具"),
            ("screenshot_seconds", "截圖"),
            ("waiting_seconds", "等待"),
            ("other_seconds", "其他"),
        ):
            value = timing_summary.get(key)
            if isinstance(value, (int, float)) and value > 0:
                meta_bits.append(f"{short} {_format_seconds_precise(value)}")
        profile = step.get("time_profile")
        phase_rows = ""
        if isinstance(profile, list) and profile:
            phase_body = []
            for entry in profile:
                if not isinstance(entry, dict):
                    continue
                label = (
                    entry.get("label")
                    if isinstance(entry.get("label"), str)
                    else str(entry.get("kind") or "—")
                )
                kind = entry.get("kind") if isinstance(entry.get("kind"), str) else "—"
                duration = entry.get("duration_seconds")
                phase_body.append(
                    "<tr>"
                    f"<td>{escape(kind)}</td>"
                    f"<td>{escape(label)}</td>"
                    f'<td class="num">{escape(_format_seconds_precise(duration))}</td>'
                    "</tr>"
                )
                details = entry.get("details")
                if isinstance(details, list):
                    for detail in details:
                        if not isinstance(detail, dict):
                            continue
                        detail_kind = (
                            detail.get("kind")
                            if isinstance(detail.get("kind"), str)
                            else "—"
                        )
                        detail_label = (
                            detail.get("label")
                            if isinstance(detail.get("label"), str)
                            else str(detail_kind)
                        )
                        detail_duration = detail.get("duration_seconds")
                        roi_meta = _format_detail_roi_meta(detail)
                        reuse_meta = _format_detail_ocr_reuse_meta(detail)
                        phase_body.append(
                            '<tr class="time-profile-detail">'
                            f"<td>{escape(detail_kind)}</td>"
                            f"<td>↳ {escape(detail_label)}{roi_meta}{reuse_meta}</td>"
                            f'<td class="num">'
                            f"{escape(_format_seconds_precise(detail_duration))}"
                            "</td>"
                            "</tr>"
                        )
            if phase_body:
                phase_rows = (
                    '<table class="time-profile-table phase-table">'
                    '<thead><tr><th>階段</th><th>說明</th><th class="num">時間</th></tr></thead>'
                    f"<tbody>{''.join(phase_body)}</tbody>"
                    "</table>"
                )
        if not phase_rows:
            phase_rows = (
                '<p class="empty" style="padding:0 1rem 1rem;">此步驟沒有細部時間剖面。</p>'
            )
        per_step_parts.append(
            f'<details class="time-profile-step">'
            f"<summary>"
            f"<span>步驟 {index} · {escape(goal_text)}</span>"
            f'<span class="step-meta">{escape(" · ".join(meta_bits))}</span>'
            f"</summary>"
            f"{phase_rows}"
            f"</details>"
        )
        next_step = steps[index] if index < len(steps) else None
        gap_after = _step_gap_after_seconds(step, next_step)
        if gap_after is not None and next_step is not None:
            per_step_parts.append(
                f'<div class="time-profile-gap">'
                f"<span>步驟間隙 {index} → {index + 1}</span>"
                f'<span class="gap-meta">{escape(_format_seconds_precise(gap_after))}</span>'
                f"</div>"
            )

    note = (
        '<p class="time-profile-note">'
        "執行 / 驗證 LLM、工具與截圖時間來自步驟訊息時間戳；"
        "「等待」含本步固定間隔或 window-verify 輪詢從牆鐘剩餘拆出的部分；"
        "舊 run 若仍有 deferred_settle 標記亦計入；"
        "不與「其他」重複計算；"
        "「步驟間隙」是上一步 finished_at 到下一步 started_at 的牆鐘空檔（不計入任一步的 duration）；"
        "move_mouse 與 drag 工具列會展開 YOLO / OCR / 選取等內部階段"
        "（drag 分起點與終點，來自工具結果的 timing）；"
        "YOLO / Input line refine / UIA input refine / OCR 列會附帶影像座標 ROI xywh"
        "（視窗閘控區域，若有）；"
        "OCR 列另附 skipped / read 物件數（略過的與新讀的，若有），"
        "以及 UIA orphans（多出的 UIA 文字）與 UIA text skipped OCR"
        "（已有 UIA 標籤而略過 OCR 的 YOLO 文字框數，若有）；"
        "YOLO / OCR（yolo_ocr）合計來自本 run 的 <code>yolo_ocr/</code> sidecar（若有），"
        "為整次執行合計，未對應到單一指令。"
        "</p>"
    )
    per_step_section = (
        ("<h2>逐步明細</h2>\n" + "\n".join(per_step_parts)) if per_step_parts else ""
    )
    return (
        '<div class="time-profile">'
        f"{note}"
        f"{_render_summary_cards(cards)}"
        f"{_render_category_breakdown_table(category_rows, total_seconds=total_seconds if isinstance(total_seconds, (int, float)) else None)}"
        f"{slowest_html}"
        f"{per_step_section}"
        "</div>"
    )


def _recording_float_seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 0:
        return None
    return float(value)


def _time_profile_duration_by_kind(
    profile: list[Any] | None,
    kind: str,
) -> float | None:
    if not isinstance(profile, list):
        return None
    total = 0.0
    found = False
    for entry in profile:
        if not isinstance(entry, dict) or entry.get("kind") != kind:
            continue
        duration = _recording_float_seconds(entry.get("duration_seconds"))
        if duration is None:
            continue
        total += duration
        found = True
    return round(total, 3) if found else None


def _findall_s_from_analysis_or_event(
    profile: list[Any] | None,
    event: dict[str, Any] | None,
) -> float | None:
    """Recording-time FindAll elapsed: analysis vision entry, else event snapshot."""
    if isinstance(profile, list):
        for entry in profile:
            if not isinstance(entry, dict) or entry.get("kind") != "vision":
                continue
            findall_s = _recording_float_seconds(entry.get("findall_s"))
            if findall_s is not None:
                return findall_s
    if isinstance(event, dict):
        snap = event.get("uia_snapshot")
        if isinstance(snap, dict):
            return _recording_float_seconds(snap.get("findall_s"))
    return None


def _render_recording_analysis_timing_html(
    run_root: Path,
    events: list[dict[str, Any]],
) -> str:
    """Render wall-clock / per-event timings for the analyze pass."""
    report = _load_run_report(run_root)
    analysis_timing = (
        report.get("analysis_timing") if isinstance(report, dict) else None
    )
    vision_files = _load_yolo_ocr_timings(run_root)

    event_rows: list[dict[str, Any]] = []
    vision_sum = 0.0
    vision_count = 0
    instruction_sum = 0.0
    instruction_count = 0
    text_choice_sum = 0.0
    text_choice_count = 0
    findall_sum = 0.0
    findall_count = 0
    for index, event in enumerate(events):
        event_index = event.get("index")
        if not isinstance(event_index, int):
            event_index = index + 1
        analysis = _load_recording_analysis(run_root, event_index)
        instruction = ""
        profile = None
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str):
                instruction = raw_instruction.strip()
            profile = analysis.get("time_profile")
        vision_s = _time_profile_duration_by_kind(profile, "vision")
        text_s = _time_profile_duration_by_kind(profile, "text_choice_llm")
        instruction_s = _time_profile_duration_by_kind(profile, "instruction")
        findall_s = _findall_s_from_analysis_or_event(profile, event)
        if vision_s is not None:
            vision_sum += vision_s
            vision_count += 1
        if text_s is not None:
            text_choice_sum += text_s
            text_choice_count += 1
        if instruction_s is not None:
            instruction_sum += instruction_s
            instruction_count += 1
        if findall_s is not None:
            findall_sum += findall_s
            findall_count += 1
        event_rows.append(
            {
                "index": event_index,
                "instruction": instruction or "—",
                "vision": vision_s,
                "findall": findall_s,
                "text_choice": text_s,
                "instruction_s": instruction_s,
            }
        )

    has_analysis_timing = isinstance(analysis_timing, dict) and bool(
        analysis_timing.get("phases") or analysis_timing.get("duration_seconds") is not None
    )
    has_event_timing = any(
        row["vision"] is not None
        or row["findall"] is not None
        or row["text_choice"] is not None
        or row["instruction_s"] is not None
        for row in event_rows
    )
    if not has_analysis_timing and not has_event_timing and not vision_files["has_data"]:
        return ""

    cards: list[tuple[str, str]] = []
    category_rows: list[tuple[str, float]] = []
    total_seconds: float | None = None
    if has_analysis_timing and isinstance(analysis_timing, dict):
        total_raw = analysis_timing.get("duration_seconds")
        if isinstance(total_raw, (int, float)):
            total_seconds = float(total_raw)
        cards.append(
            (
                "分析總長",
                _format_seconds_precise(total_seconds)
                if total_seconds is not None
                else "—",
            )
        )
        summary = analysis_timing.get("summary")
        if isinstance(summary, dict):
            for key, label in (
                ("vision_seconds", "視覺階段"),
                ("text_choice_seconds", "文字選擇"),
                ("instruction_seconds", "指令生成"),
                ("yolo_ocr_retry_seconds", "YOLO/OCR 重試"),
                ("assemble_seconds", "寫入分析"),
                ("coalesce_seconds", "事件合併"),
                ("tool_cache_rebuild_seconds", "工具快取"),
            ):
                value = summary.get(key)
                if isinstance(value, (int, float)):
                    category_rows.append((label, float(value)))
        phases = analysis_timing.get("phases")
        if not category_rows and isinstance(phases, list):
            for phase in phases:
                if not isinstance(phase, dict):
                    continue
                label = phase.get("label") or phase.get("kind") or "phase"
                duration = _recording_float_seconds(phase.get("duration_seconds"))
                if duration is None:
                    continue
                category_rows.append((str(label), duration))

    if findall_count:
        cards.append(("FindAll 合計 (錄製)", _format_seconds_precise(findall_sum)))
    if vision_count:
        cards.append(("視覺合計 (事件)", _format_seconds_precise(vision_sum)))
    if instruction_count:
        cards.append(("指令合計 (事件)", _format_seconds_precise(instruction_sum)))
    if text_choice_count:
        cards.append(("文字選擇合計", _format_seconds_precise(text_choice_sum)))
    if vision_files["has_data"]:
        cards.append(("YOLO 檔案數", str(vision_files["file_count"])))
        category_rows.append(("YOLO（yolo_ocr）", float(vision_files["yolo_seconds"])))
        category_rows.append(("OCR（yolo_ocr）", float(vision_files["ocr_seconds"])))

    table_rows: list[str] = []
    for row in event_rows:
        instruction = row["instruction"]
        if len(instruction) > 80:
            instruction = instruction[:77] + "…"
        table_rows.append(
            "<tr>"
            f'<td class="num">{row["index"]}</td>'
            f"<td>{escape(instruction)}</td>"
            f'<td class="num">{escape(_format_seconds_precise(row["findall"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["vision"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["text_choice"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["instruction_s"]))}</td>'
            "</tr>"
        )

    note = (
        '<p class="time-profile-note">'
        "以下是「錄製分析」過程的耗時：FindAll 為錄製當下的 UIA 列舉耗時（寫在 "
        "uia_snapshot），視覺階段（含 UIA / YOLO+OCR 或快取命中）、"
        "文字選擇 LLM、以及指令生成（決定性規則或 LLM）。"
        "階段時間是 wall-clock；各事件合計在平行執行時可能大於階段時間。"
        "</p>"
    )
    parts = [
        '<div class="time-profile analysis-time-profile">',
        "<h2>分析過程時間</h2>",
        note,
    ]
    if cards:
        parts.append(_render_summary_cards(cards))
    if category_rows:
        parts.append(
            _render_category_breakdown_table(
                category_rows,
                total_seconds=total_seconds,
            )
        )
    if table_rows:
        parts.append("<h3>各事件分析耗時</h3>")
        parts.append(
            '<table class="time-profile-table">'
            "<thead><tr>"
            '<th class="num">#</th><th>指令</th>'
            '<th class="num">FindAll</th><th class="num">視覺</th>'
            '<th class="num">文字選擇</th><th class="num">指令</th>'
            "</tr></thead>"
            f"<tbody>{''.join(table_rows)}</tbody>"
            "</table>"
        )
    parts.append("</div>")
    return "\n".join(parts)


def _render_recording_time_profile_html(
    run_root: Path,
    events: list[dict[str, Any]],
    manifest: dict[str, Any] | None,
) -> str:
    analysis_section = _render_recording_analysis_timing_html(run_root, events)
    if not events:
        if analysis_section:
            return analysis_section
        return (
            '<div class="time-profile">'
            '<p class="empty">尚無時間資料。</p>'
            "</div>"
        )

    started = None
    stopped = None
    if isinstance(manifest, dict):
        started = manifest.get("started_at_utc")
        stopped = manifest.get("stopped_at_utc")
    span_seconds: float | None = None
    if isinstance(started, str) and isinstance(stopped, str):
        try:
            start_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
            stop_dt = datetime.fromisoformat(stopped.replace("Z", "+00:00"))
            span_seconds = max(0.0, (stop_dt - start_dt).total_seconds())
        except ValueError:
            span_seconds = None

    rows: list[dict[str, Any]] = []
    elapsed_sum = 0.0
    elapsed_count = 0
    hold_sum = 0.0
    hold_count = 0
    for index, event in enumerate(events):
        event_index = event.get("index")
        if not isinstance(event_index, int):
            event_index = index + 1
        analysis = _load_recording_analysis(run_root, event_index)
        instruction = ""
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str):
                instruction = raw_instruction.strip()
        elapsed = None
        if isinstance(analysis, dict):
            elapsed = _recording_float_seconds(analysis.get("elapsed_since_previous_seconds"))
        if elapsed is None and index > 0:
            wait = _recording_elapsed_wait_seconds(events[index - 1], event, analysis)
            if wait is not None:
                elapsed = float(wait)
        hold = _recording_float_seconds(event.get("duration_seconds"))
        if elapsed is not None:
            elapsed_sum += elapsed
            elapsed_count += 1
        if hold is not None:
            hold_sum += hold
            hold_count += 1
        rows.append(
            {
                "index": event_index,
                "instruction": instruction or "—",
                "elapsed": elapsed,
                "hold": hold,
            }
        )

    avg_gap = round(elapsed_sum / elapsed_count, 3) if elapsed_count else None
    cards: list[tuple[str, str]] = [
        ("錄製總長", _format_seconds_precise(span_seconds) if span_seconds is not None else "—"),
        ("事件數", str(len(events))),
        ("平均等待", _format_seconds_precise(avg_gap) if avg_gap is not None else "—"),
        ("等待合計", _format_seconds_precise(elapsed_sum) if elapsed_count else "—"),
    ]
    if hold_count:
        cards.append(("Hold/Wait 合計", _format_seconds_precise(hold_sum)))

    category_rows: list[tuple[str, float]] = []
    if elapsed_count:
        category_rows.append(("等待", round(elapsed_sum, 3)))
    if hold_count:
        category_rows.append(("Hold / Wait", round(hold_sum, 3)))

    table_rows = []
    for row in rows:
        instruction = row["instruction"]
        if len(instruction) > 80:
            instruction = instruction[:77] + "…"
        table_rows.append(
            "<tr>"
            f'<td class="num">{row["index"]}</td>'
            f"<td>{escape(instruction)}</td>"
            f'<td class="num">{escape(_format_seconds_precise(row["elapsed"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["hold"]))}</td>'
            "</tr>"
        )

    note = (
        '<p class="time-profile-note">'
        "「等待」是與上一事件的間隔（可轉成腳本等待指令）；"
        "Hold/Wait 來自長按或明確等待事件的 duration。"
        "上方「分析過程時間」另列出視覺 / 文字選擇 / 指令生成的分析耗時；"
        "回放路徑的細部 LLM / 工具耗時請看執行報告（session_steps）。"
        "</p>"
    )
    recorded_section = (
        '<div class="time-profile">'
        "<h2>錄製時間軸</h2>\n"
        f"{note}"
        f"{_render_summary_cards(cards)}"
        f"{_render_category_breakdown_table(category_rows, total_seconds=span_seconds)}"
        "<h3>各事件時間</h3>\n"
        '<table class="time-profile-table">'
        "<thead><tr>"
        '<th class="num">#</th><th>指令</th>'
        '<th class="num">等待</th><th class="num">Hold/Wait</th>'
        "</tr></thead>"
        f"<tbody>{''.join(table_rows)}</tbody>"
        "</table>"
        "</div>"
    )
    if analysis_section:
        return f"{analysis_section}\n{recorded_section}"
    return recorded_section
