from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch: pytest.MonkeyPatch):
    from cua_mcp import vision_triton as vt

    monkeypatch.setenv("VISION_BACKEND", "triton")
    monkeypatch.delenv("CUA_YOLO_INPUT_DTYPE", raising=False)
    vt._YOLO_FP32_ONLY_MODELS.clear()
    vt.reset_triton_client()
    yield
    vt._YOLO_FP32_ONLY_MODELS.clear()
    vt.reset_triton_client()


def _client_returning(expected: np.ndarray, *side_effects: object) -> MagicMock:
    result = MagicMock()
    result.as_numpy.return_value = expected
    client = MagicMock()
    if side_effects:
        client.infer.side_effect = list(side_effects) + [result]
    else:
        client.infer.return_value = result
    return client


def test_uint8_preprocess_matches_float_preprocess() -> None:
    from cua_mcp.yolo_onnx import bgr_to_nchw_normalized, bgr_to_nchw_uint8

    rng = np.random.default_rng(1)
    bgr = rng.integers(0, 256, size=(300, 500, 3), dtype=np.uint8)
    f32, h0, w0 = bgr_to_nchw_normalized(bgr)
    u8, h1, w1 = bgr_to_nchw_uint8(bgr)

    assert (h0, w0) == (h1, w1)
    assert u8.dtype == np.uint8
    assert u8.shape == f32.shape
    assert u8.flags["C_CONTIGUOUS"]
    assert np.array_equal(u8.astype(np.float32) / 255.0, f32)


def test_infer_yolo_sends_uint8_by_default() -> None:
    from cua_mcp import vision_triton as vt

    expected = np.zeros((1, 1000, 6), dtype=np.float32)
    client = _client_returning(expected)
    batch = np.zeros((1, 3, 64, 64), dtype=np.uint8)
    with patch("tritonclient.http.InferenceServerClient", return_value=client):
        out = vt.infer_yolo(batch)

    assert out.shape == expected.shape
    client.infer.assert_called_once()
    sent = client.infer.call_args.kwargs["inputs"][0]
    assert sent.datatype() == "UINT8"


def test_infer_yolo_falls_back_to_fp32_when_server_rejects_uint8() -> None:
    from cua_mcp import vision_triton as vt

    expected = np.zeros((1, 1000, 6), dtype=np.float32)
    result = MagicMock()
    result.as_numpy.return_value = expected

    def infer(**kwargs: object) -> MagicMock:
        if kwargs["inputs"][0].datatype() == "UINT8":
            # Real Triton 24.08 wording.
            raise Exception(
                "[400] [request id: <id_unknown>] inference input 'images' "
                "data-type is 'UINT8', but model 'yolo_ui_small' expects 'FP32'"
            )
        return result

    client = MagicMock()
    client.infer.side_effect = infer
    batch = np.full((1, 3, 64, 64), 255, dtype=np.uint8)
    with patch("tritonclient.http.InferenceServerClient", return_value=client):
        out = vt.infer_yolo(batch)
        assert out.shape == expected.shape
        assert client.infer.call_count == 2
        first = client.infer.call_args_list[0].kwargs["inputs"][0]
        second = client.infer.call_args_list[1].kwargs["inputs"][0]
        assert first.datatype() == "UINT8"
        assert second.datatype() == "FP32"
        assert vt.yolo_input_is_uint8() is False

        # Remembered: the next call goes straight to fp32.
        client.infer.reset_mock()
        vt.infer_yolo(batch)
        assert client.infer.call_count == 1
        assert client.infer.call_args.kwargs["inputs"][0].datatype() == "FP32"


def test_unrelated_triton_errors_do_not_trigger_fp32_fallback() -> None:
    from cua_mcp import vision_triton as vt

    client = MagicMock()
    client.infer.side_effect = Exception("connection reset by peer")
    batch = np.zeros((1, 3, 64, 64), dtype=np.uint8)
    with patch("tritonclient.http.InferenceServerClient", return_value=client):
        with pytest.raises(vt.TritonUnavailableError):
            vt.infer_yolo(batch)

    assert client.infer.call_count == 1
    assert vt.yolo_input_is_uint8() is True


def test_env_forces_fp32(monkeypatch: pytest.MonkeyPatch) -> None:
    from cua_mcp import vision_triton as vt

    monkeypatch.setenv("CUA_YOLO_INPUT_DTYPE", "fp32")
    assert vt.yolo_input_is_uint8() is False

    expected = np.zeros((1, 1000, 6), dtype=np.float32)
    client = _client_returning(expected)
    batch = np.full((1, 3, 8, 8), 255, dtype=np.uint8)
    with patch("tritonclient.http.InferenceServerClient", return_value=client):
        vt.infer_yolo(batch)

    sent = client.infer.call_args.kwargs["inputs"][0]
    assert sent.datatype() == "FP32"


def test_float_batch_is_still_accepted() -> None:
    from cua_mcp import vision_triton as vt

    expected = np.zeros((1, 1000, 6), dtype=np.float32)
    client = _client_returning(expected)
    batch = np.zeros((1, 3, 8, 8), dtype=np.float32)
    with patch("tritonclient.http.InferenceServerClient", return_value=client):
        vt.infer_yolo(batch)

    assert client.infer.call_args.kwargs["inputs"][0].datatype() == "FP32"
