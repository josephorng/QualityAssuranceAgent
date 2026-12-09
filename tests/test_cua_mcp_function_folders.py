from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# Extend this registry as new function folders are added under `cua_mcp/`.
FUNCTION_FOLDERS: dict[str, dict[str, object]] = {
    "get_coordinates": {
        "path": ROOT / "cua_mcp" / "read_screen_text",
        "required_files": [
            "ocr_image.py",
            "get_coordinates.py",
            "inference_onnx.py",
            "constrained_decode.py",
            "char_dict.json",
            "char_decode_dict.json",
            "model_config.json",
        ],
    }
}


@pytest.mark.parametrize("folder_name,meta", FUNCTION_FOLDERS.items())
def test_function_folder_required_files_exist(folder_name: str, meta: dict[str, object]) -> None:
    base_path = meta["path"]
    assert isinstance(base_path, Path), f"{folder_name}: invalid path metadata"
    assert base_path.exists(), f"{folder_name}: folder missing: {base_path}"

    required_files = meta["required_files"]
    assert isinstance(required_files, list), f"{folder_name}: required_files must be a list"
    for rel in required_files:
        assert (base_path / str(rel)).exists(), f"{folder_name}: missing required file: {rel}"
