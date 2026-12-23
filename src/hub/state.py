"""Hub constants, ``hub_ui.json`` persistence, worker arguments, and path helpers."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.agent_settings_dialog import clamp_script_font_size
from src.common.io_utils import read_json
from src.common.script_helper import (
    is_runnable_script_path,
)
from src.common.settings import (
    load_settings,
)


# Step-mode runtime command transcript (append during run); not hub UI preferences.
_RUNTIME_COMMAND_TRANSCRIPT_NAME = "runtime_commands_cache.txt"
_RUNTIME_COMMAND_LABEL = "逐步執行命令"
_SMART_GOAL_CACHE_NAME = "smart_goal_cache.txt"
_SMART_GOAL_CACHE_LABEL = "智能模式目標暫存"
_HUB_UI_STATE_NAME = "hub_ui.json"
_HUB_UI_VERSION = 3
_MODE_TAB_SINGLE = "單一腳本"
_MODE_TAB_QUEUE = "佇列執行"
_MODE_TAB_SMART = "智能模式"
_HUB_HIDE_SETTLE_SECONDS = 0.4

_RECORDING_FOLDER_RENAME_ERRORS = {
    "invalid run name": "資料夾名稱無效（不可為空白，也不可含 \\ / : * ? \" < > |）。",
    "a folder with that name already exists": "已有相同名稱的資料夾。",
    "run folder not found": "找不到錄製資料夾。",
    "invalid run id": "找不到錄製資料夾。",
    "name must be a string": "資料夾名稱無效。",
}


def _recording_folder_rename_error_text(exc: BaseException) -> str:
    text = str(exc).strip()
    return _RECORDING_FOLDER_RENAME_ERRORS.get(text, f"無法重新命名資料夾：{text}")


def _resolved_path_key(path: Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def _path_is_recording_folder(path: Path, folder_key: str) -> bool:
    """True when ``path`` is the recording folder (or legacy script.txt inside it)."""
    key = _resolved_path_key(path)
    if key == folder_key:
        return True
    resolved = Path(key)
    return resolved.name == "script.txt" and str(resolved.parent) == folder_key


def _default_hub_ui_dict() -> dict[str, Any]:
    return {
        "version": _HUB_UI_VERSION,
        "appearance_dark": True,
        "script_font_size": 14,
        "selected_monitor_indices": [],
        "last_script_path": None,
        "last_smart_goal_path": None,
        "selected_mode": _MODE_TAB_SINGLE,
        "use_tool_cache": False,
        "recording_hotkey_enabled": True,
        "skip_verification": False,
        "queue_script_paths": [],
        "queue_script_enabled": [],
    }


def _coerce_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [x for x in value if isinstance(x, str) and x.strip()]


def _coerce_bool_list(value: Any) -> list[bool]:
    if not isinstance(value, list):
        return []
    return [bool(x) for x in value]


def _coerce_int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    out: list[int] = []
    for x in value:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def _normalize_hub_ui_state(raw: Any) -> dict[str, Any]:
    base = _default_hub_ui_dict()
    if not isinstance(raw, dict):
        return base
    base["version"] = int(raw.get("version", _HUB_UI_VERSION))
    base["appearance_dark"] = bool(raw.get("appearance_dark", True))
    if "script_font_size" in raw:
        base["script_font_size"] = clamp_script_font_size(raw.get("script_font_size"))
    elif "ui_scale" in raw:
        # Migrate legacy whole-app scale into editor point size (base 14).
        try:
            legacy_scale = float(raw.get("ui_scale") or 1.0)
        except (TypeError, ValueError):
            legacy_scale = 1.0
        base["script_font_size"] = clamp_script_font_size(14 * legacy_scale)
    else:
        base["script_font_size"] = 14
    base["selected_monitor_indices"] = _coerce_int_list(raw.get("selected_monitor_indices"))
    lsp = raw.get("last_script_path")
    base["last_script_path"] = lsp if isinstance(lsp, str) or lsp is None else None
    lsg = raw.get("last_smart_goal_path")
    base["last_smart_goal_path"] = lsg if isinstance(lsg, str) or lsg is None else None
    selected_mode = raw.get("selected_mode")
    if selected_mode in (_MODE_TAB_SINGLE, _MODE_TAB_QUEUE, _MODE_TAB_SMART):
        base["selected_mode"] = selected_mode
    base["use_tool_cache"] = bool(raw.get("use_tool_cache", False))
    base["recording_hotkey_enabled"] = bool(raw.get("recording_hotkey_enabled", True))
    base["skip_verification"] = bool(
        raw.get("skip_verification", raw.get("queue_skip_verification", False))
    )
    base["queue_script_paths"] = _coerce_str_list(raw.get("queue_script_paths"))
    enabled = _coerce_bool_list(raw.get("queue_script_enabled"))
    if len(enabled) != len(base["queue_script_paths"]):
        enabled = [True] * len(base["queue_script_paths"])
    base["queue_script_enabled"] = enabled
    return base


def _read_hub_ui_state() -> dict[str, Any]:
    try:
        path = Path(load_settings().runs_dir) / _HUB_UI_STATE_NAME
        return _normalize_hub_ui_state(read_json(path, {}))
    except (OSError, ValueError, TypeError):
        return _default_hub_ui_dict()


def _hub_ui_state_path() -> Path:
    return Path(load_settings().runs_dir) / _HUB_UI_STATE_NAME


@dataclass
class _WorkerArgs:
    run_mode: str
    eye_monitor_indices: list[int]
    script_raw: str
    script_disk_path: Path | None
    run_folder_name: str | None = None
    use_tool_cache: bool = False
    skip_verification: bool = False
    queue_paths: list[Path] | None = None
    # Original UI indices aligned with queue_paths (for mid-queue starts / status icons).
    queue_path_indices: list[int] | None = None
    smart_goal: str = ""
    # 0-based script step to jump to before the first process_step.
    start_step_index: int = 0
    # 0-based script step to pause before (one-shot); None = no breakpoint.
    pause_at_step_index: int | None = None

    @property
    def step_mode(self) -> bool:
        """Backward-compatible alias for runtime command mode."""
        return self.run_mode == "runtime"


def _path_is_runnable_with_timeout(path: Path, timeout_s: float = 2.0) -> tuple[bool, float]:
    """Check runnable path without hanging the UI on dead UNC / slow disks."""
    box: list[bool] = [False]

    def _work() -> None:
        try:
            box[0] = bool(is_runnable_script_path(path))
        except Exception:
            box[0] = False

    t0 = time.perf_counter()
    thread = threading.Thread(target=_work, daemon=True, name="path-runnable-check")
    thread.start()
    thread.join(timeout_s)
    elapsed = time.perf_counter() - t0
    if thread.is_alive():
        return False, elapsed
    return box[0], elapsed
