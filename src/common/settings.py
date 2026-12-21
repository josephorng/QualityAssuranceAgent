from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict

from src.common.io_utils import read_json, write_json
from cua_mcp.vision_backend import (
    normalize_triton_http_url,
    triton_crnn_model_name,
    triton_yolo_model_name,
)

AGENT_SETTINGS_KEYS = (
    "llm_backend",
    "brain_lm",
    "ollama_host",
    "vision_backend",
    "triton_http_url",
    "uia_findall_max_seconds",
    "uia_findall_max_hits",
    "uia_findall_max_nodes",
    "uia_findall_hover_max_seconds",
    "uia_findall_hover_max_hits",
    "uia_findall_hover_max_nodes",
    "uia_findall_hover_roi_half_px",
    "uia_element_from_point_timeout_s",
    "script_max_step_retries",
    "script_retry_wait_seconds",
)

# FindAll density knobs stay in AGENT_SETTINGS_KEYS / defaults for replay walks,
# but are hidden from settings UI after recording FindAll was removed (Phase 2).
AGENT_SETTINGS_SCHEMA: tuple[tuple[str, str, str], ...] = (
    ("llm_backend", "LLM 後端", "option"),
    ("vision_backend", "Vision 後端", "option"),
)

# Recording FindAll / budgeted ControlView walk (agent_settings.json).
UIA_FINDALL_MAX_SECONDS_DEFAULT = 5.0
UIA_FINDALL_MAX_SECONDS_MIN = 1.0
UIA_FINDALL_MAX_SECONDS_MAX = 60.0
UIA_FINDALL_MAX_HITS_DEFAULT = 500
UIA_FINDALL_MAX_HITS_MIN = 50
UIA_FINDALL_MAX_HITS_MAX = 2000
UIA_FINDALL_MAX_NODES_DEFAULT = 4000
UIA_FINDALL_MAX_NODES_MIN = 200
UIA_FINDALL_MAX_NODES_MAX = 20_000
# Idle hover FindAll (tighter than settle; agent_settings.json).
UIA_FINDALL_HOVER_MAX_SECONDS_DEFAULT = 2.0
UIA_FINDALL_HOVER_MAX_SECONDS_MIN = 0.5
UIA_FINDALL_HOVER_MAX_SECONDS_MAX = 30.0
UIA_FINDALL_HOVER_MAX_HITS_DEFAULT = 120
UIA_FINDALL_HOVER_MAX_HITS_MIN = 20
UIA_FINDALL_HOVER_MAX_HITS_MAX = 1000
UIA_FINDALL_HOVER_MAX_NODES_DEFAULT = 1000
UIA_FINDALL_HOVER_MAX_NODES_MIN = 100
UIA_FINDALL_HOVER_MAX_NODES_MAX = 10_000
UIA_FINDALL_HOVER_ROI_HALF_PX_DEFAULT = 400
UIA_FINDALL_HOVER_ROI_HALF_PX_MIN = 50
UIA_FINDALL_HOVER_ROI_HALF_PX_MAX = 2000
# Idle/press ElementFromPoint Name/Value probe wait (agent_settings.json).
UIA_ELEMENT_FROM_POINT_TIMEOUT_S_DEFAULT = 10.0
UIA_ELEMENT_FROM_POINT_TIMEOUT_S_MIN = 1.0
UIA_ELEMENT_FROM_POINT_TIMEOUT_S_MAX = 60.0
# Scripted playback max retries per step (agent_settings.json; total attempts = 1 + retries).
SCRIPT_MAX_STEP_RETRIES_DEFAULT = 2
SCRIPT_MAX_STEP_RETRIES_MIN = 0
SCRIPT_MAX_STEP_RETRIES_MAX = 20
# Pause duration before retrying a failed script step (agent_settings.json).
SCRIPT_RETRY_WAIT_SECONDS_DEFAULT = 30
SCRIPT_RETRY_WAIT_SECONDS_MIN = 10
SCRIPT_RETRY_WAIT_SECONDS_MAX = 120
_UIA_FINDALL_NUMERIC_KEYS = frozenset(
    {
        "uia_findall_max_seconds",
        "uia_findall_max_hits",
        "uia_findall_max_nodes",
        "uia_findall_hover_max_seconds",
        "uia_findall_hover_max_hits",
        "uia_findall_hover_max_nodes",
        "uia_findall_hover_roi_half_px",
    }
)
_UIA_NUMERIC_KEYS = _UIA_FINDALL_NUMERIC_KEYS | frozenset(
    {
        "uia_element_from_point_timeout_s",
        "script_max_step_retries",
        "script_retry_wait_seconds",
    }
)

# One-click FindAll 走訪 tab scenarios (fill settle + hover fields).
UIA_FINDALL_SCENARIO_PRESETS: tuple[dict[str, Any], ...] = (
    {
        "id": "balanced",
        "label": "預設平衡",
        "settle": {
            "uia_findall_max_seconds": 5.0,
            "uia_findall_max_hits": 500,
            "uia_findall_max_nodes": 4000,
        },
        "hover": {
            "uia_findall_hover_max_seconds": 2.0,
            "uia_findall_hover_max_hits": 120,
            "uia_findall_hover_max_nodes": 1000,
            "uia_findall_hover_roi_half_px": 400,
        },
    },
    {
        "id": "slow_vm",
        "label": "慢速 VM",
        "settle": {
            "uia_findall_max_seconds": 10.0,
            "uia_findall_max_hits": 350,
            "uia_findall_max_nodes": 2500,
        },
        "hover": {
            "uia_findall_hover_max_seconds": 3.0,
            "uia_findall_hover_max_hits": 100,
            "uia_findall_hover_max_nodes": 800,
            "uia_findall_hover_roi_half_px": 400,
        },
    },
    {
        "id": "light",
        "label": "輕量防卡",
        "settle": {
            "uia_findall_max_seconds": 8.0,
            "uia_findall_max_hits": 200,
            "uia_findall_max_nodes": 1500,
        },
        "hover": {
            "uia_findall_hover_max_seconds": 2.0,
            "uia_findall_hover_max_hits": 80,
            "uia_findall_hover_max_nodes": 600,
            "uia_findall_hover_roi_half_px": 300,
        },
    },
)

VISION_BACKEND_CHOICES = frozenset({"triton_192_168_0_17"})
_LEGACY_VISION_BACKEND_ALIASES = {
    "auto": "triton_192_168_0_17",
    "local": "triton_192_168_0_17",
    "triton": "triton_192_168_0_17",
    "triton_local": "triton_192_168_0_17",
}

# Fixed Triton host per vision preset (edited only via vision choice in the hub dialog).
VISION_BACKEND_PRESETS: dict[str, dict[str, str]] = {
    "triton_192_168_0_17": {
        "triton_http_url": "http://192.168.0.17:9000",
    },
}

# Fixed model/host pairs per backend (edited only via backend choice in the hub dialog).
BACKEND_PRESETS: dict[str, dict[str, str]] = {
    "vllm_server": {
        "llm_backend": "vllm_server",
        "brain_lm": "google/gemma-4-26B-A4B-it",
        "ollama_host": "http://192.168.4.134:8000",
    },
}

# Legacy Ollama / short names all resolve to the sole Gemma 4 vLLM preset.
_LEGACY_LLM_BACKEND_ALIASES: dict[str, str] = {
    "ollama": "vllm_server",
    "ollama_local": "vllm_server",
    "ollama_local_12b": "vllm_server",
    "ollama_server": "vllm_server",
    "vllm": "vllm_server",
}

_LEGACY_CONSTANTS_PATH = "constants.json"
_AGENT_SETTINGS_FILENAME = "agent_settings.json"

_LLM_PROBE_TIMEOUT_SECONDS = 2.5
_LLM_MODEL_ALIVE_TIMEOUT_SECONDS = 15.0
_VISION_MODEL_ALIVE_TIMEOUT_SECONDS = 5.0


_USER_DATA_APP_NAME = "ComputerUseAgent"
_DEFAULT_RUNS_NAME = "runs"
_DEFAULT_RECORDINGS_NAME = "recordings"


def is_frozen_app() -> bool:
    """True when running as a Nuitka/PyInstaller binary."""
    return bool(getattr(sys, "frozen", False) or globals().get("__compiled__") is not None)


def application_root() -> Path:
    """Project root in dev; directory containing the exe when frozen (Nuitka/PyInstaller)."""
    if is_frozen_app():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def user_documents_dir() -> Path:
    """User Documents folder (Windows known folder when available)."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", wintypes.BYTE * 8),
                ]

            # FOLDERID_Documents = {FDD39AD0-238F-46AF-ADB4-6C85480369C7}
            folder_id = _GUID(
                0xFDD39AD0,
                0x238F,
                0x46AF,
                (wintypes.BYTE * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7),
            )
            path_ptr = ctypes.c_wchar_p()
            hr = ctypes.windll.shell32.SHGetKnownFolderPath(
                ctypes.byref(folder_id), 0, None, ctypes.byref(path_ptr)
            )
            if hr == 0 and path_ptr.value:
                path = Path(path_ptr.value)
                ctypes.windll.ole32.CoTaskMemFree(path_ptr)
                return path
            if path_ptr:
                ctypes.windll.ole32.CoTaskMemFree(path_ptr)
        except (AttributeError, OSError, ValueError, TypeError):
            pass
    return Path.home() / "Documents"


def default_runs_dir() -> Path:
    """Frozen: Documents/<app>/runs; dev: <project>/runs."""
    if is_frozen_app():
        return user_documents_dir() / _USER_DATA_APP_NAME / _DEFAULT_RUNS_NAME
    return application_root() / _DEFAULT_RUNS_NAME


def default_recordings_dir() -> Path:
    """Frozen: Documents/<app>/recordings; dev: <project>/recordings."""
    if is_frozen_app():
        return user_documents_dir() / _USER_DATA_APP_NAME / _DEFAULT_RECORDINGS_NAME
    return application_root() / _DEFAULT_RECORDINGS_NAME


def _resolve_named_dir(
    configured: str | Path | None,
    *,
    settings_value,
    default_name: str,
    default_dir,
) -> Path:
    """Absolute path for a data directory setting.

    Absolute configured paths are used as-is. Empty or the default folder name
    uses ``default_dir``. Other relative paths resolve against :func:`application_root`.
    """
    raw = str(settings_value() if configured is None else configured).strip()
    if not raw or raw in (".", default_name):
        return default_dir().resolve()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = application_root() / path
    return path.resolve()


def resolve_runs_dir(configured: str | Path | None = None) -> Path:
    """Resolve ``runs_dir`` to an absolute path."""
    return _resolve_named_dir(
        configured,
        settings_value=lambda: Settings().runs_dir,
        default_name=_DEFAULT_RUNS_NAME,
        default_dir=default_runs_dir,
    )


def resolve_recordings_dir(configured: str | Path | None = None) -> Path:
    """Resolve ``recordings_dir`` to an absolute path."""
    return _resolve_named_dir(
        configured,
        settings_value=lambda: Settings().recordings_dir,
        default_name=_DEFAULT_RECORDINGS_NAME,
        default_dir=default_recordings_dir,
    )


def reports_serve_root(
    runs_root: str | Path | None = None,
    recordings_root: str | Path | None = None,
) -> Path:
    """HTTP document root for report pages (common parent when dirs are siblings)."""
    runs = Path(runs_root).resolve() if runs_root is not None else resolve_runs_dir()
    recordings = (
        Path(recordings_root).resolve()
        if recordings_root is not None
        else resolve_recordings_dir()
    )
    if runs.parent == recordings.parent:
        return runs.parent
    return runs


ROOT_DIR = application_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    llm_backend: str = "vllm_server"
    ollama_host: str = BACKEND_PRESETS["vllm_server"]["ollama_host"]
    brain_lm: str = BACKEND_PRESETS["vllm_server"]["brain_lm"]
    runs_dir: str = _DEFAULT_RUNS_NAME
    recordings_dir: str = _DEFAULT_RECORDINGS_NAME
    log_level: str = "INFO"
    triton_http_url: str = VISION_BACKEND_PRESETS["triton_192_168_0_17"]["triton_http_url"]
    vision_backend: str = "triton_192_168_0_17"
    triton_timeout_seconds: float = 20.0
    triton_max_inflight: int = 3
    smart_max_cycles: int = 50
    smart_max_recovery_attempts: int = 3
    # Scripted playback: stop the run after N attempts on the same script line (0 = unlimited).
    script_max_step_attempts: int = 3
    # continue_only_on_fail steps: wall-clock wait for the target to disappear (seconds).
    script_continue_only_on_fail_timeout_seconds: int = 600
    # Nested smart recovery when script verify returns branch=smart.
    script_smart_recovery_max_cycles: int = 3
    script_smart_recovery_max_per_step: int = 2


def canonicalize_llm_backend(backend: str) -> str:
    """Map legacy Ollama / short names to the sole ``vllm_server`` preset."""
    key = str(backend).strip().lower()
    return _LEGACY_LLM_BACKEND_ALIASES.get(key, key)


def canonicalize_vision_backend(backend: str) -> str:
    """Return a known vision preset key (e.g. ``triton_192_168_0_17``)."""
    key = str(backend).strip().lower()
    key = _LEGACY_VISION_BACKEND_ALIASES.get(key, key)
    if key not in VISION_BACKEND_CHOICES:
        known = ", ".join(sorted(VISION_BACKEND_CHOICES))
        raise ValueError(f"vision_backend 必須為已知後端之一：{known}")
    return key


def preset_for_vision_backend(backend: str) -> dict[str, Any]:
    key = canonicalize_vision_backend(backend)
    return dict(VISION_BACKEND_PRESETS[key])


def preset_for_backend(backend: str) -> dict[str, Any]:
    key = canonicalize_llm_backend(backend)
    if key not in BACKEND_PRESETS:
        known = ", ".join(sorted(BACKEND_PRESETS))
        raise ValueError(f"llm_backend 必須為已知後端之一：{known}")
    return dict(BACKEND_PRESETS[key])


def clamp_uia_findall_max_seconds(value: Any) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = float(UIA_FINDALL_MAX_SECONDS_DEFAULT)
    if seconds != seconds:  # NaN
        seconds = float(UIA_FINDALL_MAX_SECONDS_DEFAULT)
    return max(
        float(UIA_FINDALL_MAX_SECONDS_MIN),
        min(float(UIA_FINDALL_MAX_SECONDS_MAX), float(seconds)),
    )


def clamp_uia_findall_max_hits(value: Any) -> int:
    try:
        hits = int(round(float(value)))
    except (TypeError, ValueError):
        hits = int(UIA_FINDALL_MAX_HITS_DEFAULT)
    return max(int(UIA_FINDALL_MAX_HITS_MIN), min(int(UIA_FINDALL_MAX_HITS_MAX), hits))


def clamp_uia_findall_max_nodes(value: Any) -> int:
    try:
        nodes = int(round(float(value)))
    except (TypeError, ValueError):
        nodes = int(UIA_FINDALL_MAX_NODES_DEFAULT)
    return max(
        int(UIA_FINDALL_MAX_NODES_MIN),
        min(int(UIA_FINDALL_MAX_NODES_MAX), nodes),
    )


def clamp_uia_findall_hover_max_seconds(value: Any) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = float(UIA_FINDALL_HOVER_MAX_SECONDS_DEFAULT)
    if seconds != seconds:  # NaN
        seconds = float(UIA_FINDALL_HOVER_MAX_SECONDS_DEFAULT)
    return max(
        float(UIA_FINDALL_HOVER_MAX_SECONDS_MIN),
        min(float(UIA_FINDALL_HOVER_MAX_SECONDS_MAX), float(seconds)),
    )


def clamp_uia_findall_hover_max_hits(value: Any) -> int:
    try:
        hits = int(round(float(value)))
    except (TypeError, ValueError):
        hits = int(UIA_FINDALL_HOVER_MAX_HITS_DEFAULT)
    return max(
        int(UIA_FINDALL_HOVER_MAX_HITS_MIN),
        min(int(UIA_FINDALL_HOVER_MAX_HITS_MAX), hits),
    )


def clamp_uia_findall_hover_max_nodes(value: Any) -> int:
    try:
        nodes = int(round(float(value)))
    except (TypeError, ValueError):
        nodes = int(UIA_FINDALL_HOVER_MAX_NODES_DEFAULT)
    return max(
        int(UIA_FINDALL_HOVER_MAX_NODES_MIN),
        min(int(UIA_FINDALL_HOVER_MAX_NODES_MAX), nodes),
    )


def clamp_uia_findall_hover_roi_half_px(value: Any) -> int:
    try:
        half = int(round(float(value)))
    except (TypeError, ValueError):
        half = int(UIA_FINDALL_HOVER_ROI_HALF_PX_DEFAULT)
    return max(
        int(UIA_FINDALL_HOVER_ROI_HALF_PX_MIN),
        min(int(UIA_FINDALL_HOVER_ROI_HALF_PX_MAX), half),
    )


def clamp_uia_element_from_point_timeout_s(value: Any) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = float(UIA_ELEMENT_FROM_POINT_TIMEOUT_S_DEFAULT)
    if seconds != seconds:  # NaN
        seconds = float(UIA_ELEMENT_FROM_POINT_TIMEOUT_S_DEFAULT)
    return max(
        float(UIA_ELEMENT_FROM_POINT_TIMEOUT_S_MIN),
        min(float(UIA_ELEMENT_FROM_POINT_TIMEOUT_S_MAX), float(seconds)),
    )


def clamp_script_max_step_retries(value: Any) -> int:
    try:
        retries = int(round(float(value)))
    except (TypeError, ValueError):
        retries = int(SCRIPT_MAX_STEP_RETRIES_DEFAULT)
    return max(
        int(SCRIPT_MAX_STEP_RETRIES_MIN),
        min(int(SCRIPT_MAX_STEP_RETRIES_MAX), retries),
    )


def clamp_script_retry_wait_seconds(value: Any) -> int:
    try:
        seconds = int(round(float(value)))
    except (TypeError, ValueError):
        seconds = int(SCRIPT_RETRY_WAIT_SECONDS_DEFAULT)
    return max(
        int(SCRIPT_RETRY_WAIT_SECONDS_MIN),
        min(int(SCRIPT_RETRY_WAIT_SECONDS_MAX), seconds),
    )


def default_uia_findall_settings() -> dict[str, Any]:
    return {
        "uia_findall_max_seconds": float(UIA_FINDALL_MAX_SECONDS_DEFAULT),
        "uia_findall_max_hits": int(UIA_FINDALL_MAX_HITS_DEFAULT),
        "uia_findall_max_nodes": int(UIA_FINDALL_MAX_NODES_DEFAULT),
        "uia_findall_hover_max_seconds": float(UIA_FINDALL_HOVER_MAX_SECONDS_DEFAULT),
        "uia_findall_hover_max_hits": int(UIA_FINDALL_HOVER_MAX_HITS_DEFAULT),
        "uia_findall_hover_max_nodes": int(UIA_FINDALL_HOVER_MAX_NODES_DEFAULT),
        "uia_findall_hover_roi_half_px": int(UIA_FINDALL_HOVER_ROI_HALF_PX_DEFAULT),
    }


def default_uia_element_from_point_settings() -> dict[str, Any]:
    return {
        "uia_element_from_point_timeout_s": float(
            UIA_ELEMENT_FROM_POINT_TIMEOUT_S_DEFAULT
        ),
    }


def clamp_uia_findall_scenario_values(raw: dict[str, Any]) -> dict[str, Any]:
    """Clamp a settle+hover scenario payload to agent-settings ranges."""
    settle = raw.get("settle") if isinstance(raw.get("settle"), dict) else {}
    hover = raw.get("hover") if isinstance(raw.get("hover"), dict) else {}
    return {
        "uia_findall_max_seconds": clamp_uia_findall_max_seconds(
            settle.get("uia_findall_max_seconds")
        ),
        "uia_findall_max_hits": clamp_uia_findall_max_hits(
            settle.get("uia_findall_max_hits")
        ),
        "uia_findall_max_nodes": clamp_uia_findall_max_nodes(
            settle.get("uia_findall_max_nodes")
        ),
        "uia_findall_hover_max_seconds": clamp_uia_findall_hover_max_seconds(
            hover.get("uia_findall_hover_max_seconds")
        ),
        "uia_findall_hover_max_hits": clamp_uia_findall_hover_max_hits(
            hover.get("uia_findall_hover_max_hits")
        ),
        "uia_findall_hover_max_nodes": clamp_uia_findall_hover_max_nodes(
            hover.get("uia_findall_hover_max_nodes")
        ),
        "uia_findall_hover_roi_half_px": clamp_uia_findall_hover_roi_half_px(
            hover.get("uia_findall_hover_roi_half_px")
        ),
    }


def default_agent_settings_dict() -> dict[str, Any]:
    """Built-in defaults for agent settings (no file required)."""
    base = Settings()
    data = preset_for_backend(base.llm_backend)
    data["vision_backend"] = base.vision_backend
    data["triton_http_url"] = preset_for_vision_backend(base.vision_backend)["triton_http_url"]
    data.update(default_uia_findall_settings())
    data.update(default_uia_element_from_point_settings())
    data["script_max_step_retries"] = int(SCRIPT_MAX_STEP_RETRIES_DEFAULT)
    data["script_retry_wait_seconds"] = int(SCRIPT_RETRY_WAIT_SECONDS_DEFAULT)
    return data


def _runs_dir_from_env() -> Path:
    """Resolve runs_dir from .env / env only (not from agent_settings.json)."""
    return resolve_runs_dir(Settings().runs_dir)


def agent_settings_path() -> Path:
    return _runs_dir_from_env() / _AGENT_SETTINGS_FILENAME


def _legacy_constants_path() -> Path:
    return ROOT_DIR / _LEGACY_CONSTANTS_PATH


def _overlay_agent_keys(target: dict[str, Any], raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return target
    out = dict(target)
    for key in AGENT_SETTINGS_KEYS:
        if key not in raw:
            continue
        value = raw[key]
        if key in ("llm_backend", "brain_lm", "ollama_host", "vision_backend", "triton_http_url"):
            if isinstance(value, str) and value.strip():
                out[key] = value.strip()
        elif key in _UIA_NUMERIC_KEYS:
            out[key] = value
    if isinstance(raw, dict):
        legacy_host = raw.get("vllm_host")
        if isinstance(legacy_host, str) and legacy_host.strip():
            if not str(out.get("ollama_host", "")).strip():
                out["ollama_host"] = legacy_host.strip()
    return out


def normalize_agent_settings_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Apply fixed model/host preset for the selected backend."""
    base = Settings()
    backend = canonicalize_llm_backend(str(data.get("llm_backend", base.llm_backend)))
    out = preset_for_backend(backend)
    vision_key = canonicalize_vision_backend(
        str(data.get("vision_backend", base.vision_backend))
    )
    vision_preset = preset_for_vision_backend(vision_key)
    out["vision_backend"] = vision_key
    out["triton_http_url"] = normalize_triton_http_url(vision_preset["triton_http_url"])
    defaults = default_uia_findall_settings()
    out["uia_findall_max_seconds"] = clamp_uia_findall_max_seconds(
        data.get(
            "uia_findall_max_seconds",
            defaults["uia_findall_max_seconds"],
        )
    )
    out["uia_findall_max_hits"] = clamp_uia_findall_max_hits(
        data.get("uia_findall_max_hits", defaults["uia_findall_max_hits"])
    )
    out["uia_findall_max_nodes"] = clamp_uia_findall_max_nodes(
        data.get("uia_findall_max_nodes", defaults["uia_findall_max_nodes"])
    )
    out["uia_findall_hover_max_seconds"] = clamp_uia_findall_hover_max_seconds(
        data.get(
            "uia_findall_hover_max_seconds",
            defaults["uia_findall_hover_max_seconds"],
        )
    )
    out["uia_findall_hover_max_hits"] = clamp_uia_findall_hover_max_hits(
        data.get(
            "uia_findall_hover_max_hits",
            defaults["uia_findall_hover_max_hits"],
        )
    )
    out["uia_findall_hover_max_nodes"] = clamp_uia_findall_hover_max_nodes(
        data.get(
            "uia_findall_hover_max_nodes",
            defaults["uia_findall_hover_max_nodes"],
        )
    )
    out["uia_findall_hover_roi_half_px"] = clamp_uia_findall_hover_roi_half_px(
        data.get(
            "uia_findall_hover_roi_half_px",
            defaults["uia_findall_hover_roi_half_px"],
        )
    )
    efp_defaults = default_uia_element_from_point_settings()
    out["uia_element_from_point_timeout_s"] = clamp_uia_element_from_point_timeout_s(
        data.get(
            "uia_element_from_point_timeout_s",
            efp_defaults["uia_element_from_point_timeout_s"],
        )
    )
    out["script_max_step_retries"] = clamp_script_max_step_retries(
        data.get("script_max_step_retries", SCRIPT_MAX_STEP_RETRIES_DEFAULT)
    )
    out["script_retry_wait_seconds"] = clamp_script_retry_wait_seconds(
        data.get("script_retry_wait_seconds", SCRIPT_RETRY_WAIT_SECONDS_DEFAULT)
    )
    return out


def findall_walk_settings() -> dict[str, float | int]:
    """Clamped FindAll walk budgets from agent settings (live read)."""
    data = load_agent_settings_dict()
    return {
        "max_seconds": float(data["uia_findall_max_seconds"]),
        "max_hits": int(data["uia_findall_max_hits"]),
        "max_nodes": int(data["uia_findall_max_nodes"]),
    }


def findall_hover_settings() -> dict[str, float | int]:
    """Clamped hover FindAll budgets + ROI from agent settings (live read)."""
    data = load_agent_settings_dict()
    return {
        "max_seconds": float(data["uia_findall_hover_max_seconds"]),
        "max_hits": int(data["uia_findall_hover_max_hits"]),
        "max_nodes": int(data["uia_findall_hover_max_nodes"]),
        "roi_half_px": int(data["uia_findall_hover_roi_half_px"]),
    }


def element_from_point_timeout_s() -> float:
    """Clamped ElementFromPoint probe timeout from agent settings (live read)."""
    data = load_agent_settings_dict()
    return float(data["uia_element_from_point_timeout_s"])


def script_retry_wait_seconds() -> int:
    """Clamped wait duration before retrying a failed script step (live read)."""
    data = load_agent_settings_dict()
    return clamp_script_retry_wait_seconds(
        data.get("script_retry_wait_seconds", SCRIPT_RETRY_WAIT_SECONDS_DEFAULT)
    )


def vllm_host_responds(host: str, *, timeout_seconds: float = _LLM_PROBE_TIMEOUT_SECONDS) -> bool:
    """Return True if an OpenAI-compatible vLLM server responds at ``host`` (GET /v1/models)."""
    base = host.strip().rstrip("/")
    if not base:
        return False
    url = f"{base}/v1/models"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def probe_llm_backend(backend: str) -> tuple[bool, str]:
    """Test connectivity for the selected LLM backend preset. Returns ``(ok, message)``."""
    key = canonicalize_llm_backend(backend)
    preset = preset_for_backend(key)
    host = str(preset["ollama_host"])
    model = str(preset["brain_lm"])
    if vllm_host_responds(host):
        return True, f"連線成功\n主機：{host}\n模型：{model}"
    return False, f"無法連線至 vLLM\n主機：{host}"


def probe_llm_model_alive(
    backend: str,
    *,
    timeout_seconds: float = _LLM_MODEL_ALIVE_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Send a minimal chat completion to verify the configured LLM model is really alive."""
    key = canonicalize_llm_backend(backend)
    preset = preset_for_backend(key)
    host = str(preset["ollama_host"]).strip().rstrip("/")
    model = str(preset["brain_lm"]).strip()
    if not host:
        return False, "LLM 主機未設定"

    url = f"{host}/v1/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            status = int(resp.status)
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            body_text = exc.read().decode("utf-8", errors="replace").strip()
            if body_text:
                detail = f"\n{body_text[:200]}"
        except Exception:
            pass
        return (
            False,
            f"模型測試失敗（HTTP {exc.code}）\n主機：{host}\n模型：{model}{detail}",
        )
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        return False, f"模型測試失敗\n主機：{host}\n模型：{model}\n{exc}"

    elapsed = time.perf_counter() - started
    if not (200 <= status < 300):
        return False, f"模型測試失敗（HTTP {status}）\n主機：{host}\n模型：{model}"

    try:
        body = json.loads(raw)
    except ValueError:
        return False, f"模型回應格式錯誤（非 JSON）\n主機：{host}\n模型：{model}"

    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices:
        return False, f"模型未回傳任何回應（choices 為空）\n主機：{host}\n模型：{model}"

    first = choices[0] if isinstance(choices[0], dict) else {}
    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
    reply = str(
        msg.get("content")
        or msg.get("reasoning_content")
        or msg.get("reasoning")
        or ""
    ).strip()
    if not reply:
        return False, f"模型回傳空白內容\n主機：{host}\n模型：{model}"

    preview = reply.replace("\n", " ")[:80]
    return (
        True,
        f"模型回應正常（{elapsed:.2f}s）\n主機：{host}\n模型：{model}\n回應：{preview}",
    )


def triton_health_responds(
    triton_http_url: str,
    *,
    timeout_seconds: float = _LLM_PROBE_TIMEOUT_SECONDS,
) -> bool:
    """Return True when Triton responds to ``GET /v2/health/ready``."""
    base = normalize_triton_http_url(triton_http_url)
    if not base:
        return False
    url = f"{base}/v2/health/ready"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def local_vision_models_available() -> tuple[bool, str]:
    """Deprecated: local ONNX models are no longer used for inference."""
    return False, "本機 ONNX 推論已停用"


def probe_vision_backend(
    vision_backend: str,
    *,
    triton_http_url: str | None = None,
) -> tuple[bool, str]:
    """Test connectivity for the Triton Vision backend. Returns ``(ok, message)``."""
    key = canonicalize_vision_backend(vision_backend)
    if triton_http_url is None:
        triton_url = normalize_triton_http_url(
            preset_for_vision_backend(key)["triton_http_url"]
        )
    else:
        triton_url = normalize_triton_http_url(triton_http_url)
    if triton_health_responds(triton_url):
        return True, f"Triton 連線成功\n主機：{triton_url}"
    return False, f"無法連線至 Triton\n主機：{triton_url}"


def triton_model_ready(
    triton_http_url: str,
    model_name: str,
    *,
    timeout_seconds: float = _VISION_MODEL_ALIVE_TIMEOUT_SECONDS,
) -> bool:
    """Return True when Triton reports ``model_name`` ready at ``/v2/models/<name>/ready``."""
    base = normalize_triton_http_url(triton_http_url)
    if not base or not model_name.strip():
        return False
    encoded = urllib.parse.quote(model_name.strip(), safe="")
    url = f"{base}/v2/models/{encoded}/ready"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def probe_vision_model_alive(
    vision_backend: str,
    *,
    triton_http_url: str | None = None,
    timeout_seconds: float = _VISION_MODEL_ALIVE_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Verify that the configured Triton vision models (YOLO & CRNN) are loaded and ready."""
    key = canonicalize_vision_backend(vision_backend)
    if triton_http_url is None:
        triton_url = normalize_triton_http_url(
            preset_for_vision_backend(key)["triton_http_url"]
        )
    else:
        triton_url = normalize_triton_http_url(triton_http_url)
    if not triton_url:
        return False, "Triton 主機未設定"

    models = [triton_yolo_model_name(), triton_crnn_model_name()]
    started = time.perf_counter()
    results = [
        (name, triton_model_ready(triton_url, name, timeout_seconds=timeout_seconds))
        for name in models
    ]
    elapsed = time.perf_counter() - started
    all_ready = all(ready for _, ready in results)
    status_lines = [
        f"• {name}：{'就緒' if ready else '未就緒'}" for name, ready in results
    ]
    if all_ready:
        return (
            True,
            f"Vision 模型皆已就緒（{elapsed:.2f}s）\n主機：{triton_url}\n"
            + "\n".join(status_lines),
        )
    return (
        False,
        f"Vision 模型未就緒\n主機：{triton_url}\n" + "\n".join(status_lines),
    )


def apply_startup_triton_probe() -> tuple[bool, str]:
    """Probe Triton readiness at startup. Returns ``(ok, message)`` without raising."""
    settings = load_settings()
    triton_url = settings.triton_http_url
    ok, _detail = probe_vision_backend(settings.vision_backend, triton_http_url=triton_url)
    if ok:
        return True, f"Triton 主機：{triton_url}"
    return False, f"警告：無法連線 Triton（{triton_url}）"


def apply_startup_vllm_host_probe() -> tuple[bool, str]:
    """Report the configured vLLM Gemma 4 host at startup."""
    data = load_agent_settings_dict()
    host = str(data.get("ollama_host") or BACKEND_PRESETS["vllm_server"]["ollama_host"])
    return True, f"vLLM 主機：{host}"


def load_agent_settings_dict() -> dict[str, Any]:
    """Load agent settings: defaults, then agent_settings.json, else legacy constants.json."""
    data = default_agent_settings_dict()
    path = agent_settings_path()
    if path.is_file():
        data = _overlay_agent_keys(data, read_json(path, {}))
        return normalize_agent_settings_dict(data)

    legacy = _legacy_constants_path()
    if legacy.is_file():
        data = _overlay_agent_keys(data, read_json(legacy, {}))
        data = normalize_agent_settings_dict(data)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {k: data[k] for k in AGENT_SETTINGS_KEYS})
        except OSError:
            pass
    return data


def validate_agent_settings_dict(data: dict[str, Any]) -> dict[str, Any]:
    return normalize_agent_settings_dict(data)


def save_agent_settings_dict(data: dict[str, Any]) -> None:
    from src.common.llm_factory import reset_llm_client

    validated = validate_agent_settings_dict(data)
    path = agent_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, validated)
    reset_llm_client()
    apply_vision_env_from_settings()
    try:
        from cua_mcp.vision_triton import reset_triton_client, reset_triton_inflight_limit

        reset_triton_client()
        reset_triton_inflight_limit()
    except ImportError:
        pass


def load_settings() -> Settings:
    agent = load_agent_settings_dict()
    base = Settings()
    data = {
        "llm_backend": agent["llm_backend"],
        "ollama_host": agent["ollama_host"],
        "brain_lm": agent["brain_lm"],
        "runs_dir": str(resolve_runs_dir(base.runs_dir)),
        "recordings_dir": str(resolve_recordings_dir(base.recordings_dir)),
        "log_level": base.log_level,
        "triton_http_url": agent["triton_http_url"],
        "vision_backend": agent["vision_backend"],
        "triton_timeout_seconds": base.triton_timeout_seconds,
        "triton_max_inflight": base.triton_max_inflight,
        "script_max_step_attempts": clamp_script_max_step_retries(
            agent.get("script_max_step_retries", SCRIPT_MAX_STEP_RETRIES_DEFAULT)
        )
        + 1,
    }
    return Settings(**data)


def apply_vision_env_from_settings() -> None:
    """Mirror vision-related Settings into ``os.environ`` for cua_mcp inference modules."""
    import os

    settings = load_settings()
    os.environ["TRITON_HTTP_URL"] = normalize_triton_http_url(settings.triton_http_url)
    os.environ["VISION_BACKEND"] = "triton"
    os.environ["TRITON_TIMEOUT_SECONDS"] = str(settings.triton_timeout_seconds)
    os.environ["TRITON_MAX_INFLIGHT"] = str(max(1, int(settings.triton_max_inflight)))
    os.environ["TRITON_YOLO_MODEL"] = "yolo_ui_small"
