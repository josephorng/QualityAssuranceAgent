"""CustomTkinter dialogs that follow the active theme (same look as the main hub)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Chinese labels for report.json analysis_timing.summary keys (dialog + tests).
_ANALYSIS_TIMING_SUMMARY_LABELS: tuple[tuple[str, str], ...] = (
    ("coalesce_seconds", "事件合併"),
    ("vision_seconds", "視覺階段"),
    ("text_choice_seconds", "文字選擇"),
    ("instruction_seconds", "指令生成"),
    ("assemble_seconds", "寫入分析"),
    ("yolo_ocr_retry_seconds", "YOLO/OCR 重試"),
    ("tool_cache_rebuild_seconds", "工具快取"),
)

_EVENT_ANALYSIS_NAME_RE = re.compile(r"^event_(\d+)\.json$", re.IGNORECASE)


def is_ctk_window(widget: Any) -> bool:
    try:
        from customtkinter import CTk, CTkToplevel

        return isinstance(widget, (CTk, CTkToplevel))
    except ImportError:
        return False


def show_ctk_message(
    master: Any,
    title: str,
    message: str,
    *,
    kind: str = "info",
) -> None:
    """Modal OK dialog; ``kind`` is ``info``, ``warning``, or ``error`` (accent only)."""
    import customtkinter as ctk

    dialog = ctk.CTkToplevel(master)
    dialog.title(title)
    dialog.resizable(False, False)
    dialog.attributes("-topmost", True)
    dialog.after(120, lambda: dialog.attributes("-topmost", False))
    try:
        dialog.transient(master.winfo_toplevel())
    except Exception:
        pass

    inner = ctk.CTkFrame(dialog, fg_color="transparent")
    inner.pack(fill="both", expand=True, padx=22, pady=22)

    ctk.CTkLabel(
        master=inner,
        text=message,
        wraplength=420,
        justify="left",
        font=ctk.CTkFont(size=14),
    ).pack(anchor="w", pady=(0, 18))

    def _close() -> None:
        dialog.destroy()

    dialog.protocol("WM_DELETE_WINDOW", _close)

    btn = ctk.CTkButton(master=inner, text="確定", width=120, height=36, command=_close)
    if kind == "warning":
        btn.configure(fg_color="#B8860B", hover_color="#DAA520")
    elif kind == "error":
        btn.configure(fg_color="#C0392B", hover_color="#E74C3C")
    btn.pack()

    try:
        dialog.grab_set()
    except Exception:
        pass

    dialog.update_idletasks()
    w, h = dialog.winfo_reqwidth(), dialog.winfo_reqheight()
    sw, sh = dialog.winfo_screenwidth(), dialog.winfo_screenheight()
    dialog.geometry(f"+{(sw - w) // 2}+{(sh - h) // 2}")

    root = master.winfo_toplevel()
    root.wait_window(dialog)


def confirm_ctk_message(
    master: Any,
    title: str,
    message: str,
    *,
    confirm_text: str = "刪除",
    cancel_text: str = "取消",
) -> bool:
    """Modal yes/no dialog. Returns True when the confirm button is pressed."""
    import customtkinter as ctk

    result = {"ok": False}
    dialog = ctk.CTkToplevel(master)
    dialog.title(title)
    dialog.resizable(False, False)
    dialog.attributes("-topmost", True)
    try:
        dialog.transient(master.winfo_toplevel())
    except Exception:
        pass

    inner = ctk.CTkFrame(dialog, fg_color="transparent")
    inner.pack(fill="both", expand=True, padx=22, pady=22)
    ctk.CTkLabel(
        master=inner,
        text=message,
        wraplength=420,
        justify="left",
        font=ctk.CTkFont(size=14),
    ).pack(anchor="w", pady=(0, 18))

    row = ctk.CTkFrame(inner, fg_color="transparent")
    row.pack()

    def _confirm() -> None:
        result["ok"] = True
        dialog.destroy()

    def _cancel() -> None:
        dialog.destroy()

    dialog.protocol("WM_DELETE_WINDOW", _cancel)
    ctk.CTkButton(
        master=row,
        text=confirm_text,
        width=120,
        height=36,
        fg_color="#C0392B",
        hover_color="#E74C3C",
        command=_confirm,
    ).pack(side="left", padx=(0, 8))
    ctk.CTkButton(
        master=row,
        text=cancel_text,
        width=120,
        height=36,
        command=_cancel,
    ).pack(side="left")

    try:
        dialog.grab_set()
    except Exception:
        pass
    dialog.update_idletasks()
    w, h = dialog.winfo_reqwidth(), dialog.winfo_reqheight()
    sw, sh = dialog.winfo_screenwidth(), dialog.winfo_screenheight()
    dialog.geometry(f"+{(sw - w) // 2}+{(sh - h) // 2}")
    try:
        dialog.lift()
    except Exception:
        pass
    master.winfo_toplevel().wait_window(dialog)
    return result["ok"]


def prompt_script_continue_or_end(
    master: Any,
    message: str,
) -> bool:
    """Return True to keep adding runtime steps to the open script, False to end the session."""
    import customtkinter as ctk

    result = {"continue": False}

    dialog = ctk.CTkToplevel(master)
    dialog.title("電腦使用代理")
    dialog.resizable(False, False)
    dialog.attributes("-topmost", True)
    dialog.after(120, lambda: dialog.attributes("-topmost", False))
    try:
        dialog.transient(master.winfo_toplevel())
    except Exception:
        pass

    inner = ctk.CTkFrame(dialog, fg_color="transparent")
    inner.pack(fill="both", expand=True, padx=22, pady=22)

    body = message.strip()
    if body:
        body += "\n\n"
    body += "要繼續逐步新增指令到目前腳本，還是結束此工作階段？"
    ctk.CTkLabel(
        master=inner,
        text=body,
        wraplength=420,
        justify="left",
        font=ctk.CTkFont(size=14),
    ).pack(anchor="w", pady=(0, 18))

    btn_row = ctk.CTkFrame(inner, fg_color="transparent")
    btn_row.pack()

    def on_continue() -> None:
        result["continue"] = True
        dialog.destroy()

    def on_end() -> None:
        result["continue"] = False
        dialog.destroy()

    dialog.protocol("WM_DELETE_WINDOW", on_end)

    ctk.CTkButton(
        master=btn_row, text="繼續新增", width=120, height=36, command=on_continue
    ).pack(side="left", padx=(0, 10))
    ctk.CTkButton(
        master=btn_row, text="結束工作階段", width=120, height=36, command=on_end
    ).pack(side="left")

    try:
        dialog.grab_set()
    except Exception:
        pass

    dialog.update_idletasks()
    w, h = dialog.winfo_reqwidth(), dialog.winfo_reqheight()
    sw, sh = dialog.winfo_screenwidth(), dialog.winfo_screenheight()
    dialog.geometry(f"+{(sw - w) // 2}+{(sh - h) // 2}")

    root = master.winfo_toplevel()
    root.wait_window(dialog)
    return bool(result["continue"])


def _timing_float_seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return max(0.0, float(value))


def format_timing_seconds(value: Any) -> str:
    """Format seconds for the analysis finish dialog (``X.XXs`` / ``—``)."""
    seconds = _timing_float_seconds(value)
    if seconds is None:
        return "—"
    if seconds >= 60:
        minutes = int(seconds // 60)
        rem = seconds - minutes * 60
        return f"{minutes}m {rem:.1f}s"
    return f"{seconds:.2f}s"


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
        duration = _timing_float_seconds(entry.get("duration_seconds"))
        if duration is None:
            continue
        total += duration
        found = True
    return round(total, 3) if found else None


def parse_analysis_timing_phases(
    analysis_timing: dict[str, Any] | None,
) -> dict[str, Any]:
    """Structured phase breakdown for the analysis finish dialog.

    Returns ``total``, ``phases`` (``label`` / ``seconds`` / ``pct``), and
    ``slowest`` (``label`` / ``seconds``). Empty when no usable durations.
    """
    empty: dict[str, Any] = {
        "total": None,
        "phases": [],
        "slowest": None,
    }
    if not isinstance(analysis_timing, dict):
        return empty
    total = _timing_float_seconds(analysis_timing.get("duration_seconds"))
    if total is None:
        summary = analysis_timing.get("summary")
        if isinstance(summary, dict):
            total = _timing_float_seconds(summary.get("total_seconds"))

    phase_rows: list[tuple[str, float]] = []
    summary = analysis_timing.get("summary")
    if isinstance(summary, dict):
        for key, label in _ANALYSIS_TIMING_SUMMARY_LABELS:
            value = _timing_float_seconds(summary.get(key))
            if value is None:
                continue
            phase_rows.append((label, value))
    if not phase_rows:
        phases = analysis_timing.get("phases")
        if isinstance(phases, list):
            for phase in phases:
                if not isinstance(phase, dict):
                    continue
                label_raw = phase.get("label") or phase.get("kind")
                duration = _timing_float_seconds(phase.get("duration_seconds"))
                if not isinstance(label_raw, str) or not label_raw.strip() or duration is None:
                    continue
                phase_rows.append((label_raw.strip(), duration))

    if total is None and not phase_rows:
        return empty

    denom = total if total is not None and total > 0 else None
    slowest_label: str | None = None
    slowest_seconds = -1.0
    parsed_phases: list[dict[str, Any]] = []
    for label, seconds in phase_rows:
        if seconds > slowest_seconds:
            slowest_seconds = seconds
            slowest_label = label
        pct = round(100.0 * seconds / denom) if denom is not None else None
        parsed_phases.append(
            {
                "label": label,
                "seconds": seconds,
                "pct": pct,
                "fraction": (
                    min(1.0, max(0.0, seconds / denom)) if denom is not None else 0.0
                ),
            }
        )
    slowest = None
    if slowest_label is not None and slowest_seconds >= 0:
        slowest = {"label": slowest_label, "seconds": slowest_seconds}
    return {
        "total": total,
        "phases": parsed_phases,
        "slowest": slowest,
    }


def format_analysis_timing_summary(analysis_timing: dict[str, Any] | None) -> str:
    """Phase breakdown text for the analysis finish dialog.

    Returns an empty string when ``analysis_timing`` has no usable durations.
    """
    parsed = parse_analysis_timing_phases(analysis_timing)
    phases = parsed.get("phases") or []
    if parsed.get("total") is None and not phases:
        return ""

    lines = ["時間分析"]
    total = parsed.get("total")
    if total is not None:
        lines.append(f"總長 {format_timing_seconds(total)}")
    for phase in phases:
        label = str(phase.get("label") or "")
        seconds = phase.get("seconds")
        pct = phase.get("pct")
        if pct is not None:
            lines.append(f"{label} {format_timing_seconds(seconds)} ({pct}%)")
        else:
            lines.append(f"{label} {format_timing_seconds(seconds)}")
    slowest = parsed.get("slowest")
    if isinstance(slowest, dict):
        lines.append(
            f"最慢階段：{slowest.get('label')} "
            f"{format_timing_seconds(slowest.get('seconds'))}"
        )
    return "\n".join(lines)


def collect_recording_analysis_timing_rows(run_dir: Path | str | None) -> list[dict[str, Any]]:
    """Load per-event analysis timing rows from ``analysis/event_NNN.json``.

    Each row has ``index``, ``instruction``, ``vision``, ``text_choice``,
    ``instruction_s``, ``assemble``, and ``total`` (sum of analysis phases present).
    """
    if run_dir is None:
        return []
    analysis_dir = Path(run_dir) / "analysis"
    if not analysis_dir.is_dir():
        return []

    files: list[tuple[int, Path]] = []
    try:
        children = list(analysis_dir.iterdir())
    except OSError:
        return []
    for path in children:
        if not path.is_file():
            continue
        match = _EVENT_ANALYSIS_NAME_RE.match(path.name)
        if not match:
            continue
        files.append((int(match.group(1)), path))
    files.sort(key=lambda item: item[0])

    rows: list[dict[str, Any]] = []
    for event_index, path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        instruction = ""
        raw_instruction = payload.get("instruction")
        if isinstance(raw_instruction, str):
            instruction = raw_instruction.strip()
        profile = payload.get("time_profile")
        vision = _time_profile_duration_by_kind(profile, "vision")
        text_choice = _time_profile_duration_by_kind(profile, "text_choice_llm")
        instruction_s = _time_profile_duration_by_kind(profile, "instruction")
        assemble = _time_profile_duration_by_kind(profile, "assemble")
        parts = [vision, text_choice, instruction_s, assemble]
        total = round(sum(p for p in parts if p is not None), 3) if any(
            p is not None for p in parts
        ) else None
        if (
            vision is None
            and text_choice is None
            and instruction_s is None
            and assemble is None
        ):
            # Keep a row when instruction exists so the table still lists the step.
            if not instruction:
                continue
        rows.append(
            {
                "index": event_index,
                "instruction": instruction or "—",
                "vision": vision,
                "text_choice": text_choice,
                "instruction_s": instruction_s,
                "assemble": assemble,
                "total": total,
            }
        )
    return rows


def _event_timing_slowest(
    rows: list[dict[str, Any]] | None,
) -> tuple[int | None, float | None]:
    if not rows:
        return None, None
    slowest_index: int | None = None
    slowest_total = -1.0
    for row in rows:
        total = _timing_float_seconds(row.get("total"))
        if total is not None and total > slowest_total:
            slowest_total = total
            index = row.get("index")
            slowest_index = index if isinstance(index, int) else None
    if slowest_index is None or slowest_total < 0:
        return None, None
    return slowest_index, slowest_total


def format_event_timing_table(rows: list[dict[str, Any]] | None) -> str:
    """Plain-text table of per-event analysis timings (tests / fallback)."""
    if not rows:
        return ""
    slowest_index, slowest_total = _event_timing_slowest(rows)

    header = (
        f"{'':1}{'#':>3}  {'指令':<28}  {'視覺':>8}  "
        f"{'文字選擇':>8}  {'指令時':>8}  {'合計':>8}"
    )
    lines = ["各事件分析耗時", header, "-" * len(header)]
    for row in rows:
        index = row.get("index")
        index_text = f"{index}" if isinstance(index, int) else "?"
        instruction = str(row.get("instruction") or "—")
        if len(instruction) > 28:
            instruction = instruction[:25] + "…"
        mark = "*" if isinstance(index, int) and index == slowest_index else " "
        lines.append(
            f"{mark}{index_text:>3}  {instruction:<28}  "
            f"{format_timing_seconds(row.get('vision')):>8}  "
            f"{format_timing_seconds(row.get('text_choice')):>8}  "
            f"{format_timing_seconds(row.get('instruction_s')):>8}  "
            f"{format_timing_seconds(row.get('total')):>8}"
        )
    if slowest_index is not None and slowest_total is not None:
        lines.append(
            f"最慢事件：#{slowest_index} {format_timing_seconds(slowest_total)}"
        )
    return "\n".join(lines)


def _truncate_instruction(text: str, max_chars: int = 48) -> str:
    cleaned = text.strip() or "—"
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1] + "…"


def _style_timing_treeview(style: Any, *, dark: bool) -> str:
    """Configure a themed Treeview style; returns the style name."""
    name = "TimingProfile.Treeview"
    heading = f"{name}.Heading"
    if dark:
        bg, fg, field, sel_bg, sel_fg = "#2B2B2B", "#E8E8E8", "#1F1F1F", "#3A3218", "#F5D76E"
        head_bg, head_fg = "#333333", "#C8C8C8"
    else:
        bg, fg, field, sel_bg, sel_fg = "#FFFFFF", "#1F1F1F", "#F7F7F7", "#FFF4D6", "#7A5A00"
        head_bg, head_fg = "#ECECEC", "#444444"
    style.configure(
        name,
        background=bg,
        foreground=fg,
        fieldbackground=field,
        borderwidth=0,
        rowheight=24,
        font=("Segoe UI", 10),
    )
    style.configure(
        heading,
        background=head_bg,
        foreground=head_fg,
        relief="flat",
        font=("Segoe UI", 10, "bold"),
    )
    style.map(
        name,
        background=[("selected", sel_bg)],
        foreground=[("selected", sel_fg)],
    )
    style.map(heading, relief=[("active", "flat")])
    return name


def _build_event_timing_tree(
    parent: Any,
    rows: list[dict[str, Any]],
    *,
    height_rows: int = 5,
) -> Any:
    """Create a real ttk.Treeview table for per-event analysis timings."""
    import customtkinter as ctk
    from tkinter import ttk

    slowest_index, _slowest_total = _event_timing_slowest(rows)
    dark = str(ctk.get_appearance_mode()).lower() == "dark"
    style = ttk.Style(parent)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    tree_style = _style_timing_treeview(style, dark=dark)

    wrap = ctk.CTkFrame(parent, fg_color="transparent")
    wrap.pack(fill="x", padx=4, pady=(0, 4))

    columns = ("index", "instruction", "vision", "text_choice", "instruction_s", "total")
    tree = ttk.Treeview(
        wrap,
        columns=columns,
        show="headings",
        height=height_rows,
        style=tree_style,
        selectmode="browse",
    )
    tree.heading("index", text="#", anchor="e")
    tree.heading("instruction", text="指令", anchor="w")
    tree.heading("vision", text="視覺", anchor="e")
    tree.heading("text_choice", text="文字選擇", anchor="e")
    tree.heading("instruction_s", text="指令時", anchor="e")
    tree.heading("total", text="合計", anchor="e")

    tree.column("index", width=44, minwidth=36, anchor="e", stretch=False)
    tree.column("instruction", width=260, minwidth=140, anchor="w", stretch=True)
    tree.column("vision", width=72, minwidth=64, anchor="e", stretch=False)
    tree.column("text_choice", width=80, minwidth=72, anchor="e", stretch=False)
    tree.column("instruction_s", width=72, minwidth=64, anchor="e", stretch=False)
    tree.column("total", width=72, minwidth=64, anchor="e", stretch=False)

    scroll = ttk.Scrollbar(wrap, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    tree.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")

    slow_bg = "#3A3218" if dark else "#FFF4D6"
    slow_fg = "#F5D76E" if dark else "#7A5A00"
    tree.tag_configure("slowest", background=slow_bg, foreground=slow_fg)

    for row_data in rows:
        index = row_data.get("index")
        index_text = f"{index}" if isinstance(index, int) else "?"
        tags = ("slowest",) if isinstance(index, int) and index == slowest_index else ()
        tree.insert(
            "",
            "end",
            values=(
                index_text,
                _truncate_instruction(str(row_data.get("instruction") or "—")),
                format_timing_seconds(row_data.get("vision")),
                format_timing_seconds(row_data.get("text_choice")),
                format_timing_seconds(row_data.get("instruction_s")),
                format_timing_seconds(row_data.get("total")),
            ),
            tags=tags,
        )
    return tree


def _render_analysis_timing_profile(
    parent: Any,
    *,
    analysis_timing: dict[str, Any] | None,
    event_timings: list[dict[str, Any]] | None,
) -> bool:
    """Build the widget-based time profile section. Returns True if anything rendered."""
    import customtkinter as ctk

    parsed = parse_analysis_timing_phases(analysis_timing)
    phases = list(parsed.get("phases") or [])
    rows = list(event_timings or [])
    if parsed.get("total") is None and not phases and not rows:
        return False

    mono = ctk.CTkFont(family="Consolas", size=12)
    label_font = ctk.CTkFont(size=12)
    muted = ("gray30", "gray70")
    accent = ("#B8860B", "#DAA520")

    ctk.CTkLabel(
        master=parent,
        text="時間分析",
        font=ctk.CTkFont(size=13, weight="bold"),
        text_color=muted,
    ).pack(anchor="w", pady=(0, 6))

    profile = ctk.CTkFrame(parent, fg_color=("gray92", "gray17"), corner_radius=10)
    profile.pack(fill="x", pady=(0, 14))
    body = ctk.CTkFrame(profile, fg_color="transparent")
    body.pack(fill="both", expand=True, padx=10, pady=10)

    # Compact phase summary (usually few rows; scroll only if many).
    phase_host: Any = body
    if len(phases) > 4:
        phase_host = ctk.CTkScrollableFrame(
            body,
            height=96,
            fg_color="transparent",
        )
        phase_host.pack(fill="x")

    total = parsed.get("total")
    if total is not None:
        ctk.CTkLabel(
            master=phase_host,
            text=f"總長 {format_timing_seconds(total)}",
            font=ctk.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 6), padx=2)

    for phase in phases:
        row = ctk.CTkFrame(phase_host, fg_color="transparent")
        row.pack(fill="x", pady=2, padx=2)
        ctk.CTkLabel(
            master=row,
            text=str(phase.get("label") or ""),
            width=108,
            anchor="w",
            font=label_font,
        ).pack(side="left")
        bar = ctk.CTkProgressBar(master=row, width=220, height=10)
        bar.pack(side="left", padx=(8, 8))
        bar.set(float(phase.get("fraction") or 0.0))
        pct = phase.get("pct")
        value_text = format_timing_seconds(phase.get("seconds"))
        if pct is not None:
            value_text = f"{value_text}  ({pct}%)"
        ctk.CTkLabel(
            master=row,
            text=value_text,
            width=120,
            anchor="w",
            font=mono,
            text_color=muted,
        ).pack(side="left")

    slowest = parsed.get("slowest")
    if isinstance(slowest, dict):
        ctk.CTkLabel(
            master=body,
            text=(
                f"最慢階段：{slowest.get('label')} "
                f"{format_timing_seconds(slowest.get('seconds'))}"
            ),
            font=label_font,
            text_color=accent,
            anchor="w",
        ).pack(fill="x", pady=(6, 0), padx=2)

    if not rows:
        return True

    if phases or total is not None:
        ctk.CTkFrame(body, height=1, fg_color=("gray80", "gray30")).pack(
            fill="x", pady=(10, 8), padx=2
        )

    ctk.CTkLabel(
        master=body,
        text="各事件分析耗時",
        font=ctk.CTkFont(size=13, weight="bold"),
        text_color=muted,
        anchor="w",
    ).pack(fill="x", pady=(0, 4), padx=2)

    _build_event_timing_tree(body, rows, height_rows=5)

    slowest_index, slowest_total = _event_timing_slowest(rows)
    if slowest_index is not None and slowest_total is not None:
        ctk.CTkLabel(
            master=body,
            text=f"最慢事件：#{slowest_index} {format_timing_seconds(slowest_total)}",
            font=label_font,
            text_color=accent,
            anchor="w",
        ).pack(fill="x", pady=(6, 0), padx=2)
    return True


def format_recording_analysis_done_message(
    *,
    recorded: int,
    cached: int,
    skipped: int,
    yolo_ocr_failed: int | None = None,
    yolo_ocr_retried: int = 0,
    yolo_ocr_recovered: int = 0,
) -> str:
    """Body text for the recording-analysis finish dialog.

    ``yolo_ocr_failed`` is the number of pointer steps that still have no YOLO/OCR
    target after the end-of-analysis retry. Omit it (``None``) when analysis was
    cancelled before that pass.
    """
    lines = [
        f"錄製 {recorded} 個事件。",
        f"已寫入快取 {cached} 筆，略過 {skipped} 筆。",
    ]
    if yolo_ocr_failed is not None:
        line = f"YOLO/OCR 未偵測到目標：{yolo_ocr_failed} 個步驟。"
        if yolo_ocr_retried:
            line = (
                f"YOLO/OCR 未偵測到目標：{yolo_ocr_failed} 個步驟"
                f"（已自動重新偵測 {yolo_ocr_retried} 個，修復 {yolo_ocr_recovered} 個）。"
            )
        lines.append(line)
    return "\n".join(lines)


def prompt_append_recording_instructions(
    master: Any,
    message: str,
    *,
    folder_name: str = "",
    allow_append: bool = True,
    analysis_timing: dict[str, Any] | None = None,
    event_timings: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Ask what to do with generated recording instructions.

    Returns ``(choice, folder_name)``. ``choice`` is ``append``, ``add_queue``,
    ``open_review``, or ``close`` (closing the dialog counts as close).
    ``folder_name`` is the trimmed value from the recording-folder field (may be empty).
    Optional ``analysis_timing`` / ``event_timings`` show the analysis time profile.
    """
    import customtkinter as ctk

    result: dict[str, str] = {"choice": "close", "folder_name": folder_name.strip()}

    dialog = ctk.CTkToplevel(master)
    dialog.title("錄製分析完成")
    dialog.resizable(False, False)
    dialog.attributes("-topmost", True)
    dialog.after(120, lambda: dialog.attributes("-topmost", False))
    try:
        dialog.transient(master.winfo_toplevel())
    except Exception:
        pass

    inner = ctk.CTkFrame(dialog, fg_color="transparent")
    inner.pack(fill="both", expand=True, padx=22, pady=22)

    ctk.CTkLabel(
        master=inner,
        text=message,
        wraplength=620,
        justify="left",
        font=ctk.CTkFont(size=14),
    ).pack(anchor="w", pady=(0, 14))

    _render_analysis_timing_profile(
        inner,
        analysis_timing=analysis_timing,
        event_timings=event_timings,
    )

    ctk.CTkLabel(
        master=inner,
        text="錄製資料夾名稱",
        font=ctk.CTkFont(size=13),
        text_color=("gray30", "gray70"),
    ).pack(anchor="w", pady=(0, 6))
    name_entry = ctk.CTkEntry(
        master=inner,
        width=620,
        height=36,
        font=ctk.CTkFont(size=14),
        placeholder_text="例如：開啟神網",
    )
    name_entry.pack(fill="x", pady=(0, 18))
    if folder_name.strip():
        name_entry.insert(0, folder_name.strip())

    btn_row = ctk.CTkFrame(inner, fg_color="transparent")
    btn_row.pack()

    def _finish(choice: str) -> None:
        name = name_entry.get().strip()
        original = folder_name.strip()
        if name and name != original:
            illegal = '\\/:*?"<>|'
            if name in {".", ".."} or any(ch in name for ch in illegal) or len(name) > 191:
                show_ctk_message(
                    dialog,
                    "錄製分析完成",
                    '資料夾名稱無效（不可為 . 或 ..，也不可含 \\ / : * ? " < > |）。',
                    kind="warning",
                )
                return
        result["choice"] = choice
        result["folder_name"] = name
        dialog.destroy()

    def on_append() -> None:
        _finish("append")

    def on_add_queue() -> None:
        _finish("add_queue")

    def on_open_review() -> None:
        _finish("open_review")

    def on_close() -> None:
        _finish("close")

    dialog.protocol("WM_DELETE_WINDOW", on_close)

    if allow_append:
        ctk.CTkButton(
            master=btn_row, text="加入腳本", width=120, height=36, command=on_append
        ).pack(side="left", padx=(0, 10))
    ctk.CTkButton(
        master=btn_row, text="加入佇列", width=120, height=36, command=on_add_queue
    ).pack(side="left", padx=(0, 10))
    ctk.CTkButton(
        master=btn_row, text="開啟錄製紀錄", width=140, height=36, command=on_open_review
    ).pack(side="left", padx=(0, 10))
    ctk.CTkButton(master=btn_row, text="關閉", width=120, height=36, command=on_close).pack(
        side="left"
    )

    try:
        dialog.grab_set()
    except Exception:
        pass

    def _focus_name() -> None:
        name_entry.focus_set()
        try:
            name_entry.select_range(0, "end")
        except Exception:
            pass

    dialog.after(80, _focus_name)

    dialog.update_idletasks()
    w, h = dialog.winfo_reqwidth(), dialog.winfo_reqheight()
    sw, sh = dialog.winfo_screenwidth(), dialog.winfo_screenheight()
    dialog.geometry(f"+{(sw - w) // 2}+{(sh - h) // 2}")

    root = master.winfo_toplevel()
    root.wait_window(dialog)
    choice = result["choice"]
    if choice not in ("append", "add_queue", "open_review", "close"):
        choice = "close"
    return choice, result.get("folder_name", "")


def prompt_unsaved_script_changes(
    master: Any,
    *,
    message: str = "腳本內容已變更，但尚未儲存。要儲存變更嗎？",
    save_button_text: str = "儲存",
) -> str:
    """Warn that the script editor has unsaved edits.

    Returns ``save``, ``discard``, or ``cancel`` (closing the dialog counts as cancel).
    """
    import customtkinter as ctk

    result = {"choice": "cancel"}

    dialog = ctk.CTkToplevel(master)
    dialog.title("尚未儲存")
    dialog.resizable(False, False)
    dialog.attributes("-topmost", True)
    dialog.after(120, lambda: dialog.attributes("-topmost", False))
    try:
        dialog.transient(master.winfo_toplevel())
    except Exception:
        pass

    inner = ctk.CTkFrame(dialog, fg_color="transparent")
    inner.pack(fill="both", expand=True, padx=22, pady=22)

    ctk.CTkLabel(
        master=inner,
        text=message,
        wraplength=420,
        justify="left",
        font=ctk.CTkFont(size=14),
    ).pack(anchor="w", pady=(0, 18))

    btn_row = ctk.CTkFrame(inner, fg_color="transparent")
    btn_row.pack()

    def on_save() -> None:
        result["choice"] = "save"
        dialog.destroy()

    def on_discard() -> None:
        result["choice"] = "discard"
        dialog.destroy()

    def on_cancel() -> None:
        result["choice"] = "cancel"
        dialog.destroy()

    dialog.protocol("WM_DELETE_WINDOW", on_cancel)

    ctk.CTkButton(
        master=btn_row, text=save_button_text, width=100, height=36, command=on_save
    ).pack(side="left", padx=(0, 10))
    ctk.CTkButton(
        master=btn_row, text="不要儲存", width=100, height=36, command=on_discard
    ).pack(side="left", padx=(0, 10))
    ctk.CTkButton(master=btn_row, text="取消", width=100, height=36, command=on_cancel).pack(
        side="left"
    )

    try:
        dialog.grab_set()
    except Exception:
        pass

    dialog.update_idletasks()
    w, h = dialog.winfo_reqwidth(), dialog.winfo_reqheight()
    sw, sh = dialog.winfo_screenwidth(), dialog.winfo_screenheight()
    dialog.geometry(f"+{(sw - w) // 2}+{(sh - h) // 2}")

    root = master.winfo_toplevel()
    root.wait_window(dialog)
    choice = result["choice"]
    return choice if choice in ("save", "discard", "cancel") else "cancel"
