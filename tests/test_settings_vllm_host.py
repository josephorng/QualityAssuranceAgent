from pathlib import Path

from src.common.settings import (
    UIA_FINDALL_SCENARIO_PRESETS,
    apply_startup_triton_probe,
    apply_startup_vllm_host_probe,
    canonicalize_llm_backend,
    canonicalize_vision_backend,
    clamp_script_max_step_retries,
    clamp_script_retry_wait_seconds,
    clamp_uia_element_from_point_timeout_s,
    clamp_uia_findall_hover_max_hits,
    clamp_uia_findall_hover_max_nodes,
    clamp_uia_findall_hover_max_seconds,
    clamp_uia_findall_hover_roi_half_px,
    clamp_uia_findall_max_hits,
    clamp_uia_findall_max_nodes,
    clamp_uia_findall_max_seconds,
    clamp_uia_findall_scenario_values,
    default_agent_settings_dict,
    element_from_point_timeout_s,
    findall_hover_settings,
    findall_walk_settings,
    normalize_agent_settings_dict,
    probe_llm_backend,
    probe_llm_model_alive,
    probe_vision_backend,
    probe_vision_model_alive,
)


def test_normalize_vllm_server_ignores_probed_ollama_host() -> None:
    out = normalize_agent_settings_dict(
        {
            "llm_backend": "vllm_server",
            "brain_lm": "google/gemma-4-26B-A4B-it",
            "ollama_host": "http://localhost:11434",
        }
    )
    assert out["ollama_host"] == "http://192.168.4.134:8000"
    assert out["brain_lm"] == "google/gemma-4-26B-A4B-it"
    assert "debug" not in out


def test_legacy_ollama_backends_map_to_vllm_server() -> None:
    for legacy in ("ollama", "ollama_local", "ollama_local_12b", "ollama_server", "vllm"):
        assert canonicalize_llm_backend(legacy) == "vllm_server"
    out = normalize_agent_settings_dict({"llm_backend": "ollama_local"})
    assert out["llm_backend"] == "vllm_server"
    assert out["brain_lm"] == "google/gemma-4-26B-A4B-it"
    assert out["ollama_host"] == "http://192.168.4.134:8000"


def test_startup_probe_reports_vllm_host(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "src.common.settings.load_agent_settings_dict",
        lambda: {
            "llm_backend": "vllm_server",
            "brain_lm": "google/gemma-4-26B-A4B-it",
            "ollama_host": "http://192.168.4.134:8000",
        },
    )
    saved: list[dict] = []
    monkeypatch.setattr(
        "src.common.settings.save_agent_settings_dict",
        lambda data: saved.append(data),
    )

    ok, message = apply_startup_vllm_host_probe()

    assert saved == []
    assert ok is True
    assert "vLLM" in message
    assert "192.168.4.134:8000" in message


def test_probe_llm_backend_vllm_success(monkeypatch) -> None:
    monkeypatch.setattr("src.common.settings.vllm_host_responds", lambda host: True)
    ok, message = probe_llm_backend("vllm_server")
    assert ok is True
    assert "連線成功" in message
    assert "192.168.4.134:8000" in message
    assert "google/gemma-4-26B-A4B-it" in message


def test_probe_llm_backend_vllm_failure(monkeypatch) -> None:
    monkeypatch.setattr("src.common.settings.vllm_host_responds", lambda host: False)
    ok, message = probe_llm_backend("vllm_server")
    assert ok is False
    assert "無法連線至 vLLM" in message
    assert "192.168.4.134:8000" in message


def test_normalize_agent_settings_includes_vision_fields() -> None:
    out = normalize_agent_settings_dict(
        {
            "llm_backend": "vllm_server",
            "vision_backend": "triton_192_168_0_17",
            "triton_http_url": "http://localhost:9000/",
        }
    )
    assert out["vision_backend"] == "triton_192_168_0_17"
    assert out["triton_http_url"] == "http://192.168.0.17:9000"
    assert out["llm_backend"] == "vllm_server"


def test_legacy_local_vision_backends_map_to_remote_preset() -> None:
    for legacy in ("auto", "local", "triton", "triton_local"):
        assert canonicalize_vision_backend(legacy) == "triton_192_168_0_17"
    out = normalize_agent_settings_dict({"vision_backend": "triton_local"})
    assert out["vision_backend"] == "triton_192_168_0_17"
    assert out["triton_http_url"] == "http://192.168.0.17:9000"


def test_normalize_agent_settings_remote_vision_preset() -> None:
    out = normalize_agent_settings_dict(
        {
            "llm_backend": "vllm_server",
            "vision_backend": "triton_192_168_0_17",
        }
    )
    assert out["vision_backend"] == "triton_192_168_0_17"
    assert out["triton_http_url"] == "http://192.168.0.17:9000"


def test_probe_vision_backend_triton_success(monkeypatch) -> None:
    monkeypatch.setattr("src.common.settings.triton_health_responds", lambda url: True)
    ok, message = probe_vision_backend("triton_192_168_0_17")
    assert ok is True
    assert "Triton 連線成功" in message
    assert "192.168.0.17:9000" in message


def test_probe_vision_backend_remote_preset(monkeypatch) -> None:
    monkeypatch.setattr("src.common.settings.triton_health_responds", lambda url: True)
    ok, message = probe_vision_backend("triton_192_168_0_17")
    assert ok is True
    assert "192.168.0.17:9000" in message


def test_probe_vision_backend_triton_failure(monkeypatch) -> None:
    monkeypatch.setattr("src.common.settings.triton_health_responds", lambda url: False)
    ok, message = probe_vision_backend("triton_192_168_0_17")
    assert ok is False
    assert "無法連線至 Triton" in message


def test_apply_startup_triton_probe_success(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.common.settings.load_settings",
        lambda: type(
            "S",
            (),
            {
                "triton_http_url": "http://192.168.0.17:9000",
                "vision_backend": "triton_192_168_0_17",
            },
        )(),
    )
    monkeypatch.setattr(
        "src.common.settings.probe_vision_backend",
        lambda backend, triton_http_url=None: (True, "ok"),
    )
    ok, message = apply_startup_triton_probe()
    assert ok is True
    assert "Triton 主機" in message


def test_warm_vision_models_returns_status_without_raising(monkeypatch) -> None:
    from cua_mcp.read_screen_text import ocr_image

    monkeypatch.setattr("cua_mcp.vision_triton.triton_ready", lambda **kw: False)
    ok, message = ocr_image.warm_vision_models(quiet=True, timeout_seconds=0.2)
    assert ok is False
    assert "Triton 無回應" in message


def test_default_runs_dir_dev_uses_project_root(monkeypatch) -> None:
    from src.common.settings import application_root, default_runs_dir

    monkeypatch.setattr("src.common.settings.is_frozen_app", lambda: False)
    assert default_runs_dir() == application_root() / "runs"


def test_default_runs_dir_frozen_uses_documents(monkeypatch, tmp_path: Path) -> None:
    from src.common.settings import default_runs_dir

    monkeypatch.setattr("src.common.settings.is_frozen_app", lambda: True)
    monkeypatch.setattr("src.common.settings.user_documents_dir", lambda: tmp_path)
    assert default_runs_dir() == tmp_path / "ComputerUseAgent" / "runs"


def test_default_recordings_dir_dev_uses_project_root(monkeypatch) -> None:
    from src.common.settings import application_root, default_recordings_dir

    monkeypatch.setattr("src.common.settings.is_frozen_app", lambda: False)
    assert default_recordings_dir() == application_root() / "recordings"


def test_default_recordings_dir_frozen_uses_documents(monkeypatch, tmp_path: Path) -> None:
    from src.common.settings import default_recordings_dir

    monkeypatch.setattr("src.common.settings.is_frozen_app", lambda: True)
    monkeypatch.setattr("src.common.settings.user_documents_dir", lambda: tmp_path)
    assert default_recordings_dir() == tmp_path / "ComputerUseAgent" / "recordings"


def test_resolve_runs_dir_absolute_and_relative(monkeypatch, tmp_path: Path) -> None:
    from src.common.settings import application_root, resolve_runs_dir

    monkeypatch.setattr("src.common.settings.is_frozen_app", lambda: False)
    absolute = tmp_path / "custom_runs"
    assert resolve_runs_dir(absolute) == absolute.resolve()
    assert resolve_runs_dir("runs") == (application_root() / "runs").resolve()
    assert resolve_runs_dir("alt_runs") == (application_root() / "alt_runs").resolve()


def test_resolve_recordings_dir_absolute_and_relative(monkeypatch, tmp_path: Path) -> None:
    from src.common.settings import application_root, resolve_recordings_dir

    monkeypatch.setattr("src.common.settings.is_frozen_app", lambda: False)
    absolute = tmp_path / "custom_recordings"
    assert resolve_recordings_dir(absolute) == absolute.resolve()
    assert resolve_recordings_dir("recordings") == (
        application_root() / "recordings"
    ).resolve()
    assert resolve_recordings_dir("alt_recordings") == (
        application_root() / "alt_recordings"
    ).resolve()


def test_reports_serve_root_uses_common_parent(tmp_path: Path) -> None:
    from src.common.settings import reports_serve_root

    runs = tmp_path / "runs"
    recordings = tmp_path / "recordings"
    runs.mkdir()
    recordings.mkdir()
    assert reports_serve_root(runs, recordings) == tmp_path.resolve()


def test_load_settings_runs_dir_is_absolute(monkeypatch) -> None:
    from src.common.settings import application_root, load_settings

    monkeypatch.setattr("src.common.settings.is_frozen_app", lambda: False)
    monkeypatch.setattr(
        "src.common.settings.load_agent_settings_dict",
        lambda: {
            "llm_backend": "vllm_server",
            "brain_lm": "google/gemma-4-26B-A4B-it",
            "ollama_host": "http://192.168.4.134:8000",
            "vision_backend": "triton_192_168_0_17",
            "triton_http_url": "http://192.168.0.17:9000",
        },
    )
    settings = load_settings()
    assert Path(settings.runs_dir).is_absolute()
    assert Path(settings.runs_dir) == (application_root() / "runs").resolve()
    assert Path(settings.recordings_dir).is_absolute()
    assert Path(settings.recordings_dir) == (
        application_root() / "recordings"
    ).resolve()


def test_default_agent_settings_include_findall_budgets() -> None:
    data = default_agent_settings_dict()
    assert data["uia_findall_max_seconds"] == 5.0
    assert data["uia_findall_max_hits"] == 500
    assert data["uia_findall_max_nodes"] == 4000
    assert data["uia_findall_hover_max_seconds"] == 2.0
    assert data["uia_findall_hover_max_hits"] == 120
    assert data["uia_findall_hover_max_nodes"] == 1000
    assert data["uia_findall_hover_roi_half_px"] == 400
    assert data["uia_element_from_point_timeout_s"] == 10.0


def test_normalize_clamps_findall_budgets() -> None:
    out = normalize_agent_settings_dict(
        {
            "llm_backend": "vllm_server",
            "uia_findall_max_seconds": 999,
            "uia_findall_max_hits": 1,
            "uia_findall_max_nodes": 50_000,
            "uia_findall_hover_max_seconds": 99,
            "uia_findall_hover_max_hits": 1,
            "uia_findall_hover_max_nodes": 99_000,
            "uia_findall_hover_roi_half_px": 5,
        }
    )
    assert out["uia_findall_max_seconds"] == 60.0
    assert out["uia_findall_max_hits"] == 50
    assert out["uia_findall_max_nodes"] == 20_000
    assert out["uia_findall_hover_max_seconds"] == 30.0
    assert out["uia_findall_hover_max_hits"] == 20
    assert out["uia_findall_hover_max_nodes"] == 10_000
    assert out["uia_findall_hover_roi_half_px"] == 50


def test_normalize_preserves_findall_budgets() -> None:
    out = normalize_agent_settings_dict(
        {
            "llm_backend": "vllm_server",
            "uia_findall_max_seconds": 10,
            "uia_findall_max_hits": 350,
            "uia_findall_max_nodes": 2500,
            "uia_findall_hover_max_seconds": 3,
            "uia_findall_hover_max_hits": 100,
            "uia_findall_hover_max_nodes": 800,
            "uia_findall_hover_roi_half_px": 350,
        }
    )
    assert out["uia_findall_max_seconds"] == 10.0
    assert out["uia_findall_max_hits"] == 350
    assert out["uia_findall_max_nodes"] == 2500
    assert out["uia_findall_hover_max_seconds"] == 3.0
    assert out["uia_findall_hover_max_hits"] == 100
    assert out["uia_findall_hover_max_nodes"] == 800
    assert out["uia_findall_hover_roi_half_px"] == 350


def test_clamp_uia_findall_helpers() -> None:
    assert clamp_uia_findall_max_seconds("nope") == 5.0
    assert clamp_uia_findall_max_hits("x") == 500
    assert clamp_uia_findall_max_nodes(None) == 4000
    assert clamp_uia_findall_hover_max_seconds("bad") == 2.0
    assert clamp_uia_findall_hover_max_hits(None) == 120
    assert clamp_uia_findall_hover_max_nodes("x") == 1000
    assert clamp_uia_findall_hover_roi_half_px(-1) == 50


def test_clamp_uia_element_from_point_timeout_s() -> None:
    assert clamp_uia_element_from_point_timeout_s("nope") == 10.0
    assert clamp_uia_element_from_point_timeout_s(0) == 1.0
    assert clamp_uia_element_from_point_timeout_s(999) == 60.0
    assert clamp_uia_element_from_point_timeout_s(12.5) == 12.5


def test_normalize_clamps_element_from_point_timeout() -> None:
    out = normalize_agent_settings_dict(
        {"llm_backend": "vllm_server", "uia_element_from_point_timeout_s": 999}
    )
    assert out["uia_element_from_point_timeout_s"] == 60.0
    out = normalize_agent_settings_dict(
        {"llm_backend": "vllm_server", "uia_element_from_point_timeout_s": 15}
    )
    assert out["uia_element_from_point_timeout_s"] == 15.0


def test_element_from_point_timeout_s_reads_defaults(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.common.settings.load_agent_settings_dict",
        lambda: {"uia_element_from_point_timeout_s": 10.0},
    )
    assert element_from_point_timeout_s() == 10.0


def test_uia_findall_scenario_presets_within_clamps() -> None:
    assert len(UIA_FINDALL_SCENARIO_PRESETS) == 3
    labels = {str(row["label"]) for row in UIA_FINDALL_SCENARIO_PRESETS}
    assert labels == {"預設平衡", "慢速 VM", "輕量防卡"}
    for preset in UIA_FINDALL_SCENARIO_PRESETS:
        values = clamp_uia_findall_scenario_values(preset)
        settle = preset["settle"]
        hover = preset["hover"]
        assert values["uia_findall_max_seconds"] == float(
            settle["uia_findall_max_seconds"]
        )
        assert values["uia_findall_max_hits"] == int(settle["uia_findall_max_hits"])
        assert values["uia_findall_max_nodes"] == int(settle["uia_findall_max_nodes"])
        assert values["uia_findall_hover_max_seconds"] == float(
            hover["uia_findall_hover_max_seconds"]
        )
        assert values["uia_findall_hover_max_hits"] == int(
            hover["uia_findall_hover_max_hits"]
        )
        assert values["uia_findall_hover_max_nodes"] == int(
            hover["uia_findall_hover_max_nodes"]
        )
        assert values["uia_findall_hover_roi_half_px"] == int(
            hover["uia_findall_hover_roi_half_px"]
        )


def test_findall_hover_settings_reads_agent_dict(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.common.settings.load_agent_settings_dict",
        lambda: {
            "llm_backend": "vllm_server",
            "brain_lm": "google/gemma-4-26B-A4B-it",
            "ollama_host": "http://192.168.4.134:8000",
            "vision_backend": "triton_192_168_0_17",
            "triton_http_url": "http://192.168.0.17:9000",
            "uia_findall_max_seconds": 5.0,
            "uia_findall_max_hits": 500,
            "uia_findall_max_nodes": 4000,
            "uia_findall_hover_max_seconds": 2.5,
            "uia_findall_hover_max_hits": 90,
            "uia_findall_hover_max_nodes": 700,
            "uia_findall_hover_roi_half_px": 320,
        },
    )
    cfg = findall_hover_settings()
    assert cfg == {
        "max_seconds": 2.5,
        "max_hits": 90,
        "max_nodes": 700,
        "roi_half_px": 320,
    }


def test_findall_walk_settings_reads_agent_dict(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.common.settings.load_agent_settings_dict",
        lambda: {
            "llm_backend": "vllm_server",
            "brain_lm": "google/gemma-4-26B-A4B-it",
            "ollama_host": "http://192.168.4.134:8000",
            "vision_backend": "triton_192_168_0_17",
            "triton_http_url": "http://192.168.0.17:9000",
            "uia_findall_max_seconds": 8.0,
            "uia_findall_max_hits": 300,
            "uia_findall_max_nodes": 2000,
        },
    )
    cfg = findall_walk_settings()
    assert cfg == {"max_seconds": 8.0, "max_hits": 300, "max_nodes": 2000}


def test_overlay_findall_keys_from_json(tmp_path: Path, monkeypatch) -> None:
    from src.common.io_utils import write_json
    from src.common.settings import load_agent_settings_dict

    path = tmp_path / "agent_settings.json"
    write_json(
        path,
        {
            "llm_backend": "vllm_server",
            "brain_lm": "google/gemma-4-26B-A4B-it",
            "ollama_host": "http://192.168.4.134:8000",
            "vision_backend": "triton_192_168_0_17",
            "triton_http_url": "http://192.168.0.17:9000",
            "uia_findall_max_seconds": 12,
            "uia_findall_max_hits": 400,
            "uia_findall_max_nodes": 2200,
        },
    )
    monkeypatch.setattr("src.common.settings.agent_settings_path", lambda: path)
    data = load_agent_settings_dict()
    assert data["uia_findall_max_seconds"] == 12.0
    assert data["uia_findall_max_hits"] == 400
    assert data["uia_findall_max_nodes"] == 2200


def test_clamp_script_max_step_retries() -> None:
    assert clamp_script_max_step_retries("nope") == 2
    assert clamp_script_max_step_retries(-5) == 0
    assert clamp_script_max_step_retries(99) == 20
    assert clamp_script_max_step_retries(4) == 4


def test_load_settings_applies_script_max_step_retries(tmp_path: Path, monkeypatch) -> None:
    from src.common.io_utils import write_json
    from src.common.settings import load_settings

    path = tmp_path / "agent_settings.json"
    write_json(
        path,
        {
            "llm_backend": "vllm_server",
            "vision_backend": "triton_192_168_0_17",
            "script_max_step_retries": 5,
        },
    )
    monkeypatch.setattr("src.common.settings.agent_settings_path", lambda: path)
    settings = load_settings()
    assert settings.script_max_step_attempts == 6


def test_clamp_script_retry_wait_seconds() -> None:
    assert clamp_script_retry_wait_seconds("nope") == 30
    assert clamp_script_retry_wait_seconds(1) == 10
    assert clamp_script_retry_wait_seconds(999) == 120
    assert clamp_script_retry_wait_seconds(45) == 45


def test_script_retry_wait_seconds_reads_saved_value(tmp_path: Path, monkeypatch) -> None:
    from src.common.io_utils import write_json
    from src.common.settings import script_retry_wait_seconds

    path = tmp_path / "agent_settings.json"
    write_json(
        path,
        {
            "llm_backend": "vllm_server",
            "vision_backend": "triton_192_168_0_17",
            "script_retry_wait_seconds": 75,
        },
    )
    monkeypatch.setattr("src.common.settings.agent_settings_path", lambda: path)
    assert script_retry_wait_seconds() == 75


def test_probe_llm_model_alive_success(monkeypatch) -> None:
    import json

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": "OK"}}]}
            ).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "src.common.settings.urllib.request.urlopen",
        lambda req, timeout=None: _FakeResp(),
    )
    ok, message = probe_llm_model_alive("vllm_server")
    assert ok is True
    assert "模型回應正常" in message
    assert "OK" in message


def test_probe_llm_model_alive_empty_reply(monkeypatch) -> None:
    import json

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": ""}}]}).encode(
                "utf-8"
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "src.common.settings.urllib.request.urlopen",
        lambda req, timeout=None: _FakeResp(),
    )
    ok, message = probe_llm_model_alive("vllm_server")
    assert ok is False
    assert "空白" in message


def test_probe_vision_model_alive_all_ready(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.common.settings.triton_model_ready",
        lambda url, name, timeout_seconds=None: True,
    )
    ok, message = probe_vision_model_alive("triton_192_168_0_17")
    assert ok is True
    assert "皆已就緒" in message
    assert "yolo_ui_small" in message
    assert "crnn_ocr" in message


def test_probe_vision_model_alive_partial_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.common.settings.triton_model_ready",
        lambda url, name, timeout_seconds=None: name == "yolo_ui_small",
    )
    ok, message = probe_vision_model_alive("triton_192_168_0_17")
    assert ok is False
    assert "未就緒" in message
    assert "yolo_ui_small：就緒" in message
    assert "crnn_ocr：未就緒" in message

