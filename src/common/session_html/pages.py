"""Write the session, recording, and runs index pages (they refresh each other)."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from src.common.script_helper import (
    recording_event_json_paths,
)
from src.common.session_html._constants import (
    _RECORDING_HTML_NAME,
)
from src.common.session_html.styles import (
    _STYLE,
    _INDEX_STYLE,
)
from src.common.session_html.page_scripts import (
    _PAGE_TABS_SCRIPT,
    _DELETE_PAGE_SCRIPT,
    _REBUILD_PAGE_SCRIPT,
    _RECORDING_PLAYBACK_SCRIPT,
    _INDEX_SCRIPT,
)
from src.common.session_html.recording_script import (
    _RECORDING_SCRIPT,
)
from src.common.session_html.formatting import (
    session_html_path,
    recording_html_path,
    runs_index_html_path,
)
from src.common.session_html.screenshots import (
    _with_prior_live_overlay_args,
)
from src.common.session_html.session_data import (
    _load_session_report_data,
    _baseline_path_from_group,
    _verify_live_path_from_group,
    _resolve_run_recording_dir,
    _recording_baselines_by_step,
    _recording_baseline_for_group,
    _recording_edit_targets_by_step,
    _recording_target_for_group,
    _recording_analysis_for_group,
    _load_instruction_groups,
)
from src.common.session_html.session_render import (
    _render_hand_operation_html,
    _render_instruction_group_html,
)
from src.common.session_html.run_dirs import (
    _format_duration_seconds,
    _load_run_report,
    _resolve_index_script_name,
    _resolve_index_run_datetime,
    _sort_attr,
    _render_index_row,
    _iter_report_run_dirs,
    _iter_smart_report_run_dirs,
    _is_smart_run_dir,
    _iter_recording_source_dirs,
    _primary_runs_index_root,
    _reports_index_href,
    _default_recordings_root_for_index,
    _merge_recording_report_dirs,
    _href_relative_to_index,
)
from src.common.session_html.recording_data import (
    _load_session_manifest,
    _recording_duration_seconds,
    _resolve_recording_datetime,
    _load_recording_events,
)
from src.common.session_html.recording_editor import (
    _recording_add_dialog_html,
    _render_recording_event_html,
)
from src.common.session_html.time_profile import (
    _render_report_page_nav,
    _render_page_tabs_nav,
    _render_session_time_profile_html,
    _render_recording_time_profile_html,
)
from src.common.session_html.playback import (
    _recording_playback_frames,
    _session_playback_frames,
    _render_recording_playback_html,
)


def _render_recording_index_row(run_root: Path, *, index_dir: Path) -> str:
    run_id = run_root.name
    html_path = run_root / _RECORDING_HTML_NAME
    has_page = html_path.is_file()
    manifest = _load_session_manifest(run_root)
    report = _load_run_report(run_root)
    run_time_raw = _resolve_recording_datetime(run_root, manifest)
    run_time = escape(run_time_raw)
    run_id_title = escape(run_id, quote=True)
    label = escape(run_id)
    label_attr = escape(run_id, quote=True)
    incomplete = not has_page or manifest is None

    event_count: int | None = None
    if isinstance(manifest, dict) and isinstance(manifest.get("event_count"), int):
        event_count = manifest["event_count"]
    elif isinstance(report, dict) and isinstance(report.get("recorded"), int):
        event_count = report["recorded"]

    analyzed_count: int | None = None
    error_count: int | None = None
    if isinstance(report, dict):
        if isinstance(report.get("cached"), int):
            analyzed_count = report["cached"]
        elif isinstance(report.get("instructions"), list):
            analyzed_count = len(report["instructions"])
        errors = report.get("errors")
        if isinstance(errors, list):
            error_count = len(errors)

    duration_raw = _recording_duration_seconds(manifest)
    duration = _format_duration_seconds(duration_raw)

    def _count_text(value: Any) -> str:
        return escape(str(value)) if isinstance(value, int) else "—"

    if has_page:
        href = escape(
            _href_relative_to_index(html_path, index_dir),
            quote=True,
        )
        name_html = f'<a href="{href}" title="{run_id_title}">{label}</a>'
    else:
        name_html = f'<span class="incomplete-recording" title="{run_id_title}">{label}</span>'
    if incomplete:
        name_html += (
            ' <span class="badge neutral" title="錄製未完成或缺少報告頁">'
            "未完成</span>"
        )

    return (
        "<tr>"
        f'<td class="select-col" data-label="選取" data-sort="">'
        f'<input type="checkbox" class="select-run" data-run-id="{run_id_title}" '
        f'data-run-label="{label_attr}" '
        f'aria-label="選取錄製 {run_id_title}"></td>'
        f'<td data-label="錄製"{_sort_attr(run_id)}>{name_html}</td>'
        f'<td data-label="時間"{_sort_attr(run_time_raw)}>{run_time}</td>'
        f'<td data-label="事件"{_sort_attr(event_count)}>{_count_text(event_count)}</td>'
        f'<td data-label="已分析"{_sort_attr(analyzed_count)}>{_count_text(analyzed_count)}</td>'
        f'<td data-label="錯誤"{_sort_attr(error_count)}>{_count_text(error_count)}</td>'
        f'<td data-label="耗時"{_sort_attr(duration_raw)}>{escape(duration)}</td>'
        f'<td data-label="操作" class="actions" data-sort="">'
        f'<button type="button" class="bug-run" data-run-id="{run_id_title}" '
        f'data-run-label="{label_attr}" '
        f'title="回報 bug" '
        f'aria-label="回報 bug {run_id_title}">🐛</button>'
        f'<button type="button" class="delete-run" data-run-id="{run_id_title}" '
        f'data-run-label="{label_attr}" '
        f'title="刪除錄製" aria-label="刪除錄製 {run_id_title}">🗑</button></td>'
        "</tr>"
    )


def _render_bulk_bar() -> str:
    return (
        '<div class="bulk-bar" role="toolbar" aria-label="批次操作">'
        '<span class="bulk-count">已選 0 筆</span>'
        '<button type="button" class="bulk-bug" disabled>🐛 回報選取</button>'
        '<button type="button" class="bulk-delete" disabled>🗑 刪除選取</button>'
        "</div>"
    )


def _render_runs_tab_panel(
    run_dirs: list[Path],
    *,
    tab_id: str = "runs",
    hidden: bool = False,
) -> str:
    is_smart = tab_id == "smart"
    noun = "智能模式報告" if is_smart else "報告"
    name_column = "目標" if is_smart else "執行"
    select_aria = "全選智能模式報告" if is_smart else "全選報告"
    open_hint = "點選目標開啟步驟紀錄" if is_smart else "點選執行名稱開啟步驟紀錄"
    if run_dirs:
        rows = "".join(_render_index_row(run_dir) for run_dir in run_dirs)
        intro = (
            f"共 {len(run_dirs)} 筆{noun}。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；"
            f"{open_hint}；"
            "點選欄位標題可排序；🐛 可回報 bug；"
            "垃圾桶可刪除整份報告資料夾。"
        )
        body = (
            f'<p class="intro">{intro}</p>\n'
            f"{_render_bulk_bar()}"
            '<table class="reports">'
            "<thead><tr>"
            '<th class="no-sort select-col" title="全選">'
            f'<input type="checkbox" class="select-all" aria-label="{select_aria}">'
            "</th>"
            f'<th data-type="text">{name_column}</th>'
            '<th data-type="text">時間</th>'
            '<th data-type="text">結束原因</th>'
            '<th data-type="num">步驟</th>'
            '<th data-type="num">工具</th>'
            '<th data-type="num">失敗步驟</th>'
            '<th data-type="num">失敗工具</th>'
            '<th data-type="num">耗時</th>'
            '<th class="no-sort">操作</th>'
            "</tr></thead>"
            f"<tbody>{rows}</tbody>"
            "</table>"
        )
    else:
        body = (
            f'<p class="intro">共 0 筆{noun}。完成一次'
            f'{"智能模式" if is_smart else ""}執行後，報告會出現在此列表。</p>\n'
            f'<p class="empty">尚無{noun}。完成一次'
            f'{"智能模式" if is_smart else ""}執行後，報告會出現在此列表。</p>'
        )
    hidden_attr = " hidden" if hidden else ""
    return (
        f'<section class="tab-panel" data-tab="{tab_id}" id="tab-{tab_id}"{hidden_attr}>\n'
        f"{body}\n"
        f"</section>"
    )

def _render_recordings_tab_panel(
    recording_dirs: list[Path], *, index_dir: Path
) -> str:
    if recording_dirs:
        rows = "".join(
            _render_recording_index_row(run_dir, index_dir=index_dir)
            for run_dir in recording_dirs
        )
        intro = (
            f"共 {len(recording_dirs)} 筆錄製。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；"
            "點選錄製名稱開啟事件紀錄；未完成的錄製仍可刪除整個資料夾；"
            "點選欄位標題可排序；🐛 可回報 bug；"
            "垃圾桶可刪除整份錄製資料夾。"
        )
        body = (
            f'<p class="intro">{intro}</p>\n'
            f"{_render_bulk_bar()}"
            '<table class="reports">'
            "<thead><tr>"
            '<th class="no-sort select-col" title="全選">'
            '<input type="checkbox" class="select-all" aria-label="全選錄製">'
            "</th>"
            '<th data-type="text">錄製</th>'
            '<th data-type="text">時間</th>'
            '<th data-type="num">事件</th>'
            '<th data-type="num">已分析</th>'
            '<th data-type="num">錯誤</th>'
            '<th data-type="num">耗時</th>'
            '<th class="no-sort">操作</th>'
            "</tr></thead>"
            f"<tbody>{rows}</tbody>"
            "</table>"
        )
    else:
        body = (
            '<p class="intro">共 0 筆錄製。完成一次錄製後，紀錄會出現在此列表。</p>\n'
            '<p class="empty">尚無錄製。完成一次錄製後，紀錄會出現在此列表。</p>'
        )
    return (
        f'<section class="tab-panel" data-tab="recordings" id="tab-recordings" hidden>\n'
        f"{body}\n"
        f"</section>"
    )


def _recording_page_sources(run_dir: Path) -> list[Path]:
    """Files that change the contents of ``recording_steps.html``."""
    sources = [Path(__file__), run_dir / "session.json"]
    sources.extend(recording_event_json_paths(run_dir))
    for folder_name, pattern in (("analysis", "event_*.json"), ("yolo_ocr", "*.json")):
        folder = run_dir / folder_name
        if folder.is_dir():
            sources.extend(path for path in folder.glob(pattern) if path.is_file())
    return sources


def _recording_page_is_current(run_dir: Path) -> bool:
    """True when ``recording_steps.html`` is at least as new as its inputs."""
    html_path = recording_html_path(run_dir)
    try:
        html_mtime = html_path.stat().st_mtime
    except OSError:
        return False
    newest = 0.0
    for source in _recording_page_sources(run_dir):
        try:
            newest = max(newest, source.stat().st_mtime)
        except OSError:
            continue
    return html_mtime >= newest


def _backfill_recording_html(runs_root: Path) -> None:
    for run_dir in _iter_recording_source_dirs(runs_root):
        if _recording_page_is_current(run_dir):
            continue
        write_recording_html_from_run(run_dir, update_index=False)


def _write_reports_index_redirect(index_dir: Path, primary_runs_root: Path) -> Path:
    """Point a recordings-dir ``index.html`` at the index that lists every report."""
    href = _href_relative_to_index(runs_index_html_path(primary_runs_root), index_dir)
    target = f"{href}#recordings"
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        f'<meta http-equiv="refresh" content="0; url={target}">\n'
        "<title>工作階段報告列表</title>\n"
        "</head>\n<body>\n"
        f'<p><a href="{target}">前往報告列表</a></p>\n'
        "</body>\n</html>\n"
    )
    path = runs_index_html_path(index_dir)
    path.write_text(html, encoding="utf-8")
    return path


def write_runs_index_html(
    runs_root: Path,
    *,
    recordings_root: Path | None = None,
    backfill: bool = True,
) -> Path:
    """Build ``index.html`` with tabs for agent runs, smart mode, and recordings.

    ``backfill`` rewrites a recording page only when it is missing or older than
    that recording's data or this module. Pass ``backfill=False`` to leave
    recording pages untouched.
    """
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    primary_runs_root = _primary_runs_index_root(runs_root)
    if primary_runs_root is not None:
        return _write_reports_index_redirect(runs_root, primary_runs_root)
    if recordings_root is None:
        recordings_root = _default_recordings_root_for_index(runs_root)
    else:
        recordings_root = Path(recordings_root)
    recordings_root.mkdir(parents=True, exist_ok=True)

    if backfill:
        _backfill_recording_html(runs_root)
        if recordings_root.resolve() != runs_root.resolve():
            _backfill_recording_html(recordings_root)

    run_dirs = _iter_report_run_dirs(runs_root)
    smart_dirs = _iter_smart_report_run_dirs(runs_root)
    recording_dirs = _merge_recording_report_dirs(runs_root, recordings_root)
    tabs = (
        '<nav class="tabs" role="tablist" aria-label="報告類型">'
        '<button type="button" class="active" data-tab="runs" role="tab" aria-selected="true"'
        ' aria-controls="tab-runs">執行報告</button>'
        '<button type="button" data-tab="smart" role="tab" aria-selected="false"'
        ' aria-controls="tab-smart">智能模式</button>'
        '<button type="button" data-tab="recordings" role="tab" aria-selected="false"'
        ' aria-controls="tab-recordings">錄製紀錄</button>'
        "</nav>"
    )
    body = (
        f"{tabs}\n"
        f"{_render_runs_tab_panel(run_dirs)}\n"
        f"{_render_runs_tab_panel(smart_dirs, tab_id='smart', hidden=True)}\n"
        f"{_render_recordings_tab_panel(recording_dirs, index_dir=runs_root)}\n"
    )
    script = f"<script>\n{_INDEX_SCRIPT}\n</script>\n"
    title = "工作階段報告列表"
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>\n{_INDEX_STYLE}\n</style>\n"
        "</head>\n<body>\n"
        f"<h1>{escape(title)}</h1>\n"
        f"{body}"
        f"{script}"
        "</body>\n</html>\n"
    )

    path = runs_index_html_path(runs_root)
    path.write_text(html, encoding="utf-8")
    return path


def _resolve_session_title(run_root: Path) -> str:
    """Build the page title from source script name and run datetime."""
    report = _load_run_report(run_root)
    script_name = _resolve_index_script_name(run_root, report)
    run_time = _resolve_index_run_datetime(run_root, report)
    if run_time and run_time != "—":
        return f"{script_name} · {run_time}"
    return script_name


def _resolve_recording_title(run_root: Path) -> str:
    manifest = _load_session_manifest(run_root)
    run_time = _resolve_recording_datetime(run_root, manifest)
    if run_time and run_time != "—":
        return f"{run_root.name} · {run_time}"
    return run_root.name


def _render_smart_cycles_html(
    report: dict[str, Any],
    *,
    run_root: Path,
    instruction_groups: list[dict[str, Any]],
) -> str:
    cycles = report.get("smart_cycles")
    if not isinstance(cycles, list) or not cycles:
        return ""
    goal = report.get("smart_goal")
    goal_html = (
        f'<p class="intro">智能模式目標：{escape(str(goal))}</p>\n'
        if isinstance(goal, str) and goal.strip()
        else ""
    )
    blocks: list[str] = [goal_html, '<section class="smart-cycles"><h2>Plan → Act → Verify</h2>']
    actor_group_index = 0
    shown = 0
    for cycle in cycles:
        if not isinstance(cycle, dict):
            continue
        shown += 1
        number = cycle.get("cycle", "?")
        plan = cycle.get("plan") if isinstance(cycle.get("plan"), dict) else {}
        act = cycle.get("act") if isinstance(cycle.get("act"), dict) else {}
        verify = cycle.get("verify") if isinstance(cycle.get("verify"), dict) else {}
        instruction = plan.get("instruction") or act.get("instruction") or "—"
        verify_branch = verify.get("branch") or "—"
        act_ok = act.get("ok")
        badge = "ok" if act_ok else ("fail" if act_ok is False else "neutral")
        tools_html = ""
        if act:
            group = (
                instruction_groups[actor_group_index]
                if actor_group_index < len(instruction_groups)
                else None
            )
            actor_group_index += 1
            if isinstance(group, dict):
                operations = (
                    group.get("operations") if isinstance(group.get("operations"), list) else []
                )
                operation_count = len(operations)
                if operations:
                    live_ops = _with_prior_live_overlay_args(operations)
                    items = "".join(
                        _render_hand_operation_html(run_root=run_root, operation=operation)
                        for operation in live_ops
                    )
                    operations_html = f'<ul class="hand-ops">{items}</ul>'
                else:
                    operations_html = (
                        '<p class="args-empty" style="padding: 1rem 1.5rem;">'
                        "（無手部動作）</p>"
                    )
                tools_html = (
                    f'<div class="executed-tools">'
                    f"<h3>Executed tools ({operation_count})</h3>"
                    f"{operations_html}"
                    f"</div>"
                )
        blocks.append(
            f'<details class="instruction-group" id="smart-cycle-{shown}">'
            f"<summary>"
            f'<span class="instruction-number">{escape(str(number))}.</span>'
            f'<span class="instruction-title">{escape(str(instruction))}</span>'
            f'<span class="badge {badge}">{escape(str(verify_branch))}</span>'
            f"</summary>"
            f'<div class="meta smart-cycle-meta"><dl>'
            f"<dt>Plan</dt><dd>{escape(str(plan.get('rationale') or plan.get('status') or '—'))}</dd>"
            f"<dt>Expected</dt><dd>{escape(str(plan.get('expected_outcome') or '—'))}</dd>"
            f"<dt>Act</dt><dd>{escape(str(act.get('reason') or ('ok' if act_ok else 'fail' if act_ok is False else '—')))}</dd>"
            f"<dt>Verify</dt><dd>{escape(str(verify.get('reason') or verify.get('outcome') or '—'))}</dd>"
            f"<dt>Updated state</dt><dd>{escape(str(verify.get('updated_state') or '—'))}</dd>"
            f"</dl></div>"
            f"{tools_html}"
            f"</details>"
        )
    blocks.append("</section>")
    return "\n".join(blocks)


def write_session_html_from_run(run_root: Path, *, update_index: bool = True) -> Path:
    """Build ``session_steps.html`` from ``hand.csv`` in a single pass (O(n)).

    Screenshots are referenced relatively (e.g. ``eye/<file>.png``) so the report stays tiny; keep
    the run folder together when sharing. Safe to call repeatedly and for rebuilding old runs, and
    handles both headered ``hand.csv`` files and legacy header-less ones.

    When the run replayed a recording, each matched step includes the same editors as
    ``recording_steps.html``. Those controls write back to the recording folder.
    """
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    instruction_groups = _load_instruction_groups(run_root)
    report = _load_session_report_data(run_root)
    smart_cycles = report.get("smart_cycles") if isinstance(report, dict) else None
    smart_actor_count = (
        sum(
            1
            for cycle in smart_cycles
            if isinstance(cycle, dict) and isinstance(cycle.get("act"), dict) and cycle.get("act")
        )
        if isinstance(smart_cycles, list)
        else 0
    )
    remaining_groups = instruction_groups[min(smart_actor_count, len(instruction_groups)) :]
    report_payload = report if isinstance(report, dict) else None
    recording_dir = _resolve_run_recording_dir(run_root, report_payload)
    recording_baselines = _recording_baselines_by_step(
        run_root,
        report_payload,
        remaining_groups,
    )
    edit_targets = _recording_edit_targets_by_step(
        run_root,
        report_payload,
        remaining_groups,
    )
    recording_analyses = {
        step_index: target["analysis"]
        for step_index, target in edit_targets.items()
        if isinstance(target.get("analysis"), dict)
    }
    groups_html = [
        _render_instruction_group_html(
            run_root=run_root,
            goal=group["goal"],
            operations=group["operations"],
            step_number=index,
            expected_outcome=group.get("expected_outcome"),
            verify=group.get("verify"),
            status=group.get("status"),
            verify_live_path=_verify_live_path_from_group(group),
            baseline_after_path=(
                _baseline_path_from_group(group)
                or _recording_baseline_for_group(group, recording_baselines)
            ),
            recording_analysis=_recording_analysis_for_group(group, recording_analyses),
            recording_target=_recording_target_for_group(group, edit_targets),
        )
        for index, group in enumerate(remaining_groups, start=smart_actor_count + 1)
    ]
    smart_html = _render_smart_cycles_html(
        report if isinstance(report, dict) else {},
        run_root=run_root,
        instruction_groups=instruction_groups,
    )

    toolbar = (
        _render_session_recording_toolbar(recording_dir)
        if recording_dir is not None
        else ""
    )
    steps_body = smart_html + "\n" + "\n".join(groups_html)
    profile_body = _render_session_time_profile_html(
        run_root,
        report if isinstance(report, dict) else {},
    )
    tabs = _render_page_tabs_nav(include_playback=True)
    playback_body = _render_recording_playback_html(
        _session_playback_frames(
            run_root=run_root,
            instruction_groups=instruction_groups,
            smart_cycles=smart_cycles,
            smart_actor_count=smart_actor_count,
        )
    )
    body = (
        f"{tabs}\n"
        f'<section class="tab-panel" data-tab="steps" id="tab-steps" role="tabpanel">\n'
        f"{toolbar}\n"
        f"{steps_body}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="profile" id="tab-profile" role="tabpanel" hidden>\n'
        f"{profile_body}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="playback" id="tab-playback" role="tabpanel" hidden>\n'
        f"{playback_body}\n"
        f"</section>"
    )

    title = escape(_resolve_session_title(run_root))
    nav_href = _reports_index_href(
        run_root,
        fragment="#smart" if _is_smart_run_dir(run_root) else "#runs",
    )
    intro = "依使用者指令分組的手部動作紀錄。點選指令可展開底下的動作列表。"
    page_script = f"{_PAGE_TABS_SCRIPT}\n{_DELETE_PAGE_SCRIPT}\n{_RECORDING_PLAYBACK_SCRIPT}"
    add_dialog = ""
    if recording_dir is not None:
        intro += " 此執行來自錄製，可在此直接修改對應的錄製步驟。"
        page_script = (
            f"{_PAGE_TABS_SCRIPT}\n{_DELETE_PAGE_SCRIPT}\n"
            f"{_RECORDING_SCRIPT}\n{_RECORDING_PLAYBACK_SCRIPT}"
        )
        add_dialog = _recording_add_dialog_html()
    nav = _render_report_page_nav(
        nav_href=nav_href,
        run_id=run_root.name,
        kind_label="報告",
        run_label=_resolve_session_title(run_root),
    )
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        f"<style>\n{_STYLE}\n</style>\n"
        "</head>\n<body>\n"
        f"{nav}"
        f"<h1>{title}</h1>\n"
        f'<p class="intro">{intro}</p>\n'
        f"{body}\n"
        f"{add_dialog}\n"
        f"<script>\n{page_script}\n</script>\n"
        "</body>\n</html>\n"
    )

    path = session_html_path(run_root)
    path.write_text(html, encoding="utf-8")
    if update_index:
        # Post-run / session writes only need the listing refreshed; skip scanning
        # every recording folder to repair recording_steps.html (that is for
        # intentional full index rebuilds with backfill=True).
        write_runs_index_html(run_root.parent, backfill=False)
    return path


def _render_session_recording_toolbar(recording: Path) -> str:
    run_id_attr = escape(recording.name, quote=True)
    return (
        f'<div class="recording-toolbar" data-run-id="{run_id_attr}">'
        f'<label class="select-all-steps-label">'
        f'<input type="checkbox" class="verify-all-steps" aria-label="全部驗證" '
        f'title="取消勾選會關閉所有步驟的驗證；勾選會全部開啟">'
        f"全部驗證</label>"
        '<button type="button" class="add-recording-step" '
        'title="新增步驟" aria-label="新增步驟">新增步驟</button>'
        "</div>"
    )


def _session_page_sources(run_root: Path) -> list[Path]:
    """Files that change the contents of ``session_steps.html``."""
    sources = [Path(__file__), run_root / "hand.csv", run_root / "report.json"]
    steps_dir = run_root / "steps"
    if steps_dir.is_dir():
        sources.extend(path for path in steps_dir.glob("*.json") if path.is_file())
    recording = _resolve_run_recording_dir(run_root, _load_run_report(run_root))
    if recording is not None:
        sources.extend(_recording_page_sources(recording))
    return sources


def _session_page_is_current(run_root: Path) -> bool:
    """True when ``session_steps.html`` is at least as new as its inputs."""
    html_path = session_html_path(run_root)
    try:
        html_mtime = html_path.stat().st_mtime
    except OSError:
        return False
    newest = 0.0
    for source in _session_page_sources(run_root):
        try:
            newest = max(newest, source.stat().st_mtime)
        except OSError:
            continue
    return html_mtime >= newest


def refresh_session_html_if_stale(run_root: Path) -> bool:
    """Rewrite ``session_steps.html`` when the run or its recording is newer."""
    run_root = Path(run_root)
    if not run_root.is_dir():
        return False
    if not (run_root / "hand.csv").is_file() and not (run_root / "report.json").is_file():
        return False
    if _session_page_is_current(run_root):
        return False
    write_session_html_from_run(run_root, update_index=False)
    return True


def write_recording_html_from_run(run_root: Path, *, update_index: bool = True) -> Path:
    """Build ``recording_steps.html`` from recorded events and optional analysis."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    events = _load_recording_events(run_root)
    manifest = _load_session_manifest(run_root)
    final_after_screenshot: str | None = None
    stopped_at_utc: str | None = None
    if isinstance(manifest, dict):
        raw_final_after = manifest.get("final_after_screenshot")
        if isinstance(raw_final_after, str) and raw_final_after.strip():
            final_after_screenshot = raw_final_after.strip()
        raw_stopped = manifest.get("stopped_at_utc")
        if isinstance(raw_stopped, str) and raw_stopped.strip():
            stopped_at_utc = raw_stopped.strip()
    events_html = [
        _render_recording_event_html(
            run_root=run_root,
            event=event,
            next_event=events[index + 1] if index + 1 < len(events) else None,
            display_index=index + 1,
            final_after_screenshot=final_after_screenshot,
            stopped_at_utc=stopped_at_utc,
        )
        for index, event in enumerate(events)
    ]
    title = escape(_resolve_recording_title(run_root))
    steps_inner = "\n".join(events_html) if events_html else '<p class="empty">尚無錄製事件。</p>'
    copy_all_disabled = "" if events_html else " disabled"
    run_id_attr = escape(run_root.name, quote=True)
    toolbar = (
        f'<div class="recording-toolbar" data-run-id="{run_id_attr}">'
        f'<label class="select-all-steps-label">'
        f'<input type="checkbox" class="select-all-steps" aria-label="全選步驟"'
        f"{copy_all_disabled}>"
        f"全選</label>"
        f'<label class="select-all-steps-label">'
        f'<input type="checkbox" class="verify-all-steps" aria-label="全部驗證"'
        f' title="取消勾選會關閉所有步驟的驗證；勾選會全部開啟"'
        f"{copy_all_disabled}>"
        f"全部驗證</label>"
        f'<span class="bulk-step-count">已選 0 筆</span>'
        f'<button type="button" class="bulk-delete-steps" disabled '
        f'title="刪除選取的步驟" aria-label="刪除選取的步驟">刪除選取</button>'
        f'<button type="button" class="copy-all-instructions"{copy_all_disabled} '
        'title="複製全部指令" aria-label="複製全部指令">複製全部指令</button>'
        '<button type="button" class="rename-recording" '
        'title="重新命名" aria-label="重新命名">重新命名</button>'
        '<button type="button" class="add-recording-step" '
        'title="新增步驟" aria-label="新增步驟">新增步驟</button>'
        "</div>"
    )
    tabs = _render_page_tabs_nav(include_playback=True)
    nav_href = _reports_index_href(run_root, fragment="#recordings")
    nav = _render_report_page_nav(
        nav_href=nav_href,
        run_id=run_root.name,
        kind_label="錄製",
        run_label=_resolve_recording_title(run_root),
        include_rebuild=True,
    )
    profile_body = _render_recording_time_profile_html(run_root, events, manifest)
    playback_body = _render_recording_playback_html(
        _recording_playback_frames(run_root, events, final_after_screenshot)
    )
    body = (
        f"{tabs}\n"
        f'<section class="tab-panel" data-tab="steps" id="tab-steps" role="tabpanel">\n'
        f"{toolbar}\n"
        f"{steps_inner}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="profile" id="tab-profile" role="tabpanel" hidden>\n'
        f"{profile_body}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="playback" id="tab-playback" role="tabpanel" hidden>\n'
        f"{playback_body}\n"
        f"</section>"
    )
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        f"<style>\n{_STYLE}\n.empty {{ color: #8c959f; font-style: italic; }}\n</style>\n"
        "</head>\n<body>\n"
        f"{nav}"
        f"<h1>{title}</h1>\n"
        '<p class="intro">依錄製事件排列的操作紀錄。點選事件可展開細節與截圖。</p>\n'
        f"{body}\n"
        f"{_recording_add_dialog_html()}\n"
        f"<script>\n{_PAGE_TABS_SCRIPT}\n{_DELETE_PAGE_SCRIPT}\n"
        f"{_REBUILD_PAGE_SCRIPT}\n{_RECORDING_SCRIPT}\n{_RECORDING_PLAYBACK_SCRIPT}\n"
        f"</script>\n"
        "</body>\n</html>\n"
    )

    path = recording_html_path(run_root)
    path.write_text(html, encoding="utf-8")
    if update_index:
        parent = run_root.parent.resolve()
        write_runs_index_html(parent)
        try:
            from src.common.settings import resolve_recordings_dir, resolve_runs_dir

            recordings = resolve_recordings_dir()
            primary = resolve_runs_dir()
            if parent == recordings and parent != primary:
                write_runs_index_html(primary, recordings_root=recordings)
        except Exception:
            pass
    return path
